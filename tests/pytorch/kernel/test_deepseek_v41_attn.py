# Copyright (c) OpenMMLab. All rights reserved.
"""Unit and parity tests for DeepSeek-V4.1 attention, compressor, and indexer."""

from __future__ import annotations

import importlib.util
import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata, V41AttentionRunner
from lmdeploy.pytorch.backends.cuda.v4_compressor import _get_v4_packed_index_cache_views
from lmdeploy.pytorch.backends.indexer import V4IndexerOutput
from lmdeploy.pytorch.kernels.cuda.v4_compressor import fill_compressed_kv
from lmdeploy.pytorch.kernels.cuda.v41_compressor import c2_compress_and_update_state
from lmdeploy.pytorch.kernels.cuda.v41_indexer import V41IndexerRunner, select_candidate_blocks

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')

WINDOW_SIZE = 128
BLOCK_SIZE = consts.V41_BLOCK_SIZE
HEAD_DIM = 512
INDEX_HEAD_DIM = 128
PACKED_DIM = consts.V4_PACKED_TOKEN_DIM


def _make_step_meta(
    q_seqlens: list[int],
    kv_seqlens: list[int],
    block_offsets: torch.Tensor,
    slot: torch.Tensor,
    is_decoding: bool,
    window_size: int = WINDOW_SIZE,
    block_size: int = BLOCK_SIZE,
    device: str = 'cuda',
) -> V41AttentionMetadata:
    q_t = torch.tensor(q_seqlens, dtype=torch.int32, device=device)
    kv_t = torch.tensor(kv_seqlens, dtype=torch.int32, device=device)
    cu_q = torch.zeros(len(q_seqlens) + 1, dtype=torch.int32, device=device)
    if q_seqlens:
        torch.cumsum(q_t, dim=0, out=cu_q[1:])
    attn_meta = SimpleNamespace(
        is_decoding=is_decoding,
        block_offsets=block_offsets,
        q_seqlens=q_t,
        kv_seqlens=kv_t,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=None,
    )
    step_ctx = SimpleNamespace(
        is_decoding=is_decoding,
        cache_config=SimpleNamespace(block_size=block_size, num_gpu_blocks=max(int(block_offsets.max().item()) + 2, 4)
                                     if block_offsets.numel() > 0 else 0),
        max_kv_seqlen=max(kv_seqlens) if kv_seqlens else 0,
        max_q_seqlen=max(q_seqlens) if q_seqlens else 0,
        sum_kv_seqlen=sum(kv_seqlens),
    )
    return V41AttentionMetadata.from_step_context(attn_meta, step_ctx, window_size=window_size, slot=slot)


def _dequant_v4_fp8_584(cache: torch.Tensor) -> torch.Tensor:
    """Dequantize [..., entries, 584] V4 FlashMLA FP8 layout to float32 [..., entries, 512]."""
    orig_prefix = cache.shape[:-2]
    entries = cache.size(-2)
    flat = cache.reshape(-1, entries * PACKED_DIM)
    nr_bytes = entries * 576
    nr = flat[:, :nr_bytes].view(-1, entries, 576)
    nope_fp8 = nr[:, :, :448].to(torch.float32).view(-1, entries, 7, 64)
    rope_bf16 = nr[:, :, 448:].view(torch.bfloat16).to(torch.float32)
    sc_u8 = flat[:, nr_bytes:].view(-1, entries, 8)[:, :, :7].view(torch.uint8).to(torch.int32)
    sc_f32 = (sc_u8 << 23).view(torch.float32).unsqueeze(-1)
    nope = (nope_fp8 * sc_f32).reshape(-1, entries, 448)
    out = torch.cat([nope, rope_bf16], dim=-1)
    return out.view(*orig_prefix, entries, 512)


def _ref_c2_pool(kv: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """Exact reference matching meta/inference/model.py:Compressor (ratio=2)."""
    L = kv.size(0)
    n_pairs = L // 2
    if n_pairs == 0:
        return torch.empty((0, kv.size(1)), dtype=torch.bfloat16, device=kv.device)
    kv_p = kv[:2 * n_pairs].float().view(n_pairs, 2, -1)
    sc_p = score[:2 * n_pairs].float().view(n_pairs, 2, -1)
    pooled = (kv_p * sc_p.softmax(dim=1)).sum(dim=1)
    return pooled.to(torch.bfloat16)


def _ref_select_candidate_mask(logits: torch.Tensor, compress_lens: torch.Tensor | int,
                               topk_blocks: int, block_size: int) -> torch.Tensor:
    """Exact copy of meta/inference/model.py:select_candidate_blocks."""
    width = logits.size(-1)
    scores = F.pad(logits.float(), (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    if num_blocks == 0 or topk_blocks == 0:
        return torch.zeros_like(logits, dtype=torch.bool)
    last = (compress_lens - 1) // block_size
    blk = torch.arange(num_blocks, device=logits.device)
    scores = scores.masked_fill(blk == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def _ref_sparse_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor,
                     scale: float = HEAD_DIM**-0.5) -> torch.Tensor:
    """Single-query FP32 reference: q [H, D], kv [M, D], attn_sink [H] -> [H, D]."""
    qf = q.float()
    if kv.size(0) == 0:
        return torch.zeros_like(qf)
    kvf = kv.float()
    logits = (qf @ kvf.T) * scale
    logits_s = torch.cat([logits, attn_sink.float().unsqueeze(-1)], dim=-1)
    probs = logits_s.softmax(dim=-1)[:, :-1]
    return probs @ kvf


def _assert_left_packed(indices: torch.Tensor, lengths: torch.Tensor) -> None:
    """Assert every row has >= 0 in [:length] and -1 in [length:]."""
    for r in range(indices.size(0)):
        n = int(lengths[r].item())
        row = indices[r]
        assert (row[:n] >= 0).all(), f'row {r} has -1 before length {n}: {row[:n + 4]}'
        assert (row[n:] == -1).all(), f'row {r} has valid entry at/after length {n}: {row[max(0, n - 2):n + 8]}'


def _load_official_compressor_ref():
    """Load Compressor class from meta/inference/model.py if available."""
    for path in (
        '/work/scratch/meta/inference/model.py',
        '/work/artifacts/meta/inference/model.py',
        '/home/daixu/GLM5.3-flash/ds-v41-flash-work/meta/inference/model.py',
    ):
        if os.path.isfile(path):
            import sys
            inf_dir = os.path.dirname(path)
            inserted = inf_dir not in sys.path
            if inserted:
                sys.path.insert(0, inf_dir)
            # Pytest may register tests/pytorch/kernel (or similar) under 'kernel'.
            shadow_names = ('kernel', 'engram', 'vision', 'image_processor')
            saved = {k: sys.modules.pop(k) for k in shadow_names if k in sys.modules}
            spec = importlib.util.spec_from_file_location('_v41_meta_model_ref', path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            try:
                spec.loader.exec_module(mod)
                return mod
            except Exception:
                sys.modules.pop(spec.name, None)
                return None
            finally:
                for k in shadow_names:
                    sys.modules.pop(k, None)
                sys.modules.update(saved)
                if inserted and inf_dir in sys.path:
                    sys.path.remove(inf_dir)
    return None


# ---------------------------------------------------------------------------
# 1. Constants
# ---------------------------------------------------------------------------


def test_v41_constants():
    assert consts.V41_BLOCK_SIZE == 64
    assert consts.V41_WINDOW_KV_CACHE_NAME == 'v41_window_kv_fp8'
    assert consts.V41_COMPRESSED_KV_R1_CACHE_NAME == 'v41_compressed_kv_r1_fp8'
    assert consts.V41_COMPRESSED_KV_R2_CACHE_NAME == 'v41_compressed_kv_r2_fp8'
    assert consts.V41_INDEX_KV_R1_CACHE_NAME == 'v41_index_kv_r1'
    assert consts.V41_INDEX_KV_R2_CACHE_NAME == 'v41_index_kv_r2'
    assert consts.V41_COMPRESS_STATE_R2_CACHE_NAME == 'v41_compress_state_r2'
    assert consts.V41_ENGRAM_HISTORY_CACHE_NAME == 'v41_engram_history'


# ---------------------------------------------------------------------------
# 2. fill_compressed_kv explicit is_decoding + r=1/r=2 addressing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('ratio', [1, 2])
def test_fill_compressed_kv_explicit_is_decoding_t_eq_b(ratio: int):
    """When T == B (e.g. q_seqlens=[2, 0]), explicit is_decoding=False avoids misrouting."""
    torch.manual_seed(10 + ratio)
    epb = BLOCK_SIZE // ratio
    fp8_cache = torch.zeros((4, epb, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    ckv = torch.randn((2, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    cu_q = torch.tensor([0, 2, 2], dtype=torch.int32, device='cuda')
    kv_lens = torch.tensor([2, 0], dtype=torch.int32, device='cuda')
    bo = torch.tensor([[3], [1]], dtype=torch.int32, device='cuda')

    fill_compressed_kv(
        ckv, None, cu_q, kv_lens, bo,
        compress_ratio=ratio, block_size=BLOCK_SIZE, max_seqlen_q=2,
        fp8_cache=fp8_cache, is_decoding=False,
    )
    deq = _dequant_v4_fp8_584(fp8_cache)
    if ratio == 1:
        assert torch.allclose(deq[3, 0, 448:], ckv[0, 448:].float(), atol=0, rtol=0)
        assert torch.allclose(deq[3, 1, 448:], ckv[1, 448:].float(), atol=0, rtol=0)
    else:
        assert torch.allclose(deq[3, 0, 448:], ckv[1, 448:].float(), atol=0, rtol=0)
    # Block 1 (seq 1 with seqlen=0) must remain untouched.
    assert (fp8_cache[1].view(torch.uint8) == 0).all()


@pytest.mark.parametrize('start_pos', [0, 1, 2, 3, 62, 63, 64, 65])
def test_fill_compressed_kv_single_token_prefill_chunk_r2(start_pos: int):
    """1-token prefill chunk with is_decoding=False writes only on odd start_pos."""
    torch.manual_seed(100 + start_pos)
    epb = BLOCK_SIZE // 2  # 32
    fp8_cache = torch.zeros((4, epb, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    idx_cache = torch.zeros((4, epb, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device='cuda')
    k_vals, k_scales = _get_v4_packed_index_cache_views(idx_cache, INDEX_HEAD_DIM)

    ckv = torch.randn((1, HEAD_DIM), dtype=torch.bfloat16, device='cuda') + 2.0
    ik = torch.randn((1, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') + 2.0
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device='cuda')
    kv_lens = torch.tensor([start_pos + 1], dtype=torch.int32, device='cuda')
    bo = torch.tensor([[2, 1]], dtype=torch.int32, device='cuda')

    fill_compressed_kv(ckv, None, cu_q, kv_lens, bo, 2, BLOCK_SIZE, 1, fp8_cache=fp8_cache, is_decoding=False)
    fill_compressed_kv(ik, k_vals, cu_q, kv_lens, bo, 2, BLOCK_SIZE, 1, kv_scale_cache=k_scales, is_decoding=False)

    if start_pos % 2 == 0:
        assert (fp8_cache.view(torch.uint8) == 0).all()
        assert (idx_cache == 0).all()
    else:
        p = start_pos // 2
        phys = int(bo[0, (p * 2) // BLOCK_SIZE].item())
        off = p % epb
        deq = _dequant_v4_fp8_584(fp8_cache)
        assert torch.allclose(deq[phys, off, 448:], ckv[0, 448:].float(), atol=0, rtol=0)
        assert k_scales[phys, off, 0].item() > 0


# ---------------------------------------------------------------------------
# 3. c2_compress_and_update_state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('length', [1, 2, 3, 7, 8, 9, 127, 128, 129, 255, 256, 257])
def test_c2_compress_full_vs_chunked_vs_decode(length: int):
    torch.manual_seed(1000 + length)
    gen = torch.Generator(device='cpu').manual_seed(2000 + length)
    kv = torch.randn((length, HEAD_DIM), dtype=torch.float32, device='cuda') * 3.0
    score = torch.randn((length, HEAD_DIM), dtype=torch.float32, device='cuda') * 4.0
    ref = _ref_c2_pool(kv, score)
    n_pairs = length // 2
    slot = torch.tensor([1], dtype=torch.long, device='cuda')
    bo = torch.zeros((1, max(math.ceil(length / BLOCK_SIZE), 1)), dtype=torch.int32, device='cuda')

    # (a) Full prefill
    state_full = torch.full((3, 2, 2, HEAD_DIM), float('nan'), dtype=torch.float32, device='cuda')
    meta_full = _make_step_meta([length], [length], bo, slot, is_decoding=False)
    out_full = c2_compress_and_update_state(kv, score, state_full, slot, meta_full)
    assert out_full.dtype == torch.bfloat16
    assert out_full.shape == (length, HEAD_DIM)
    assert torch.isfinite(out_full).all()
    if n_pairs > 0:
        torch.testing.assert_close(out_full[1::2].float(), ref.float(), atol=0.05, rtol=1e-2)
    assert (out_full[0::2] == 0).all()

    # (b) Random odd-biased chunked prefill (including 1-token chunks with is_decoding=False)
    state_chk = torch.full((3, 2, 2, HEAD_DIM), float('nan'), dtype=torch.float32, device='cuda')
    chunks = []
    pos = 0
    while pos < length:
        c = int(torch.randint(1, 8, (1, ), generator=gen).item())
        c = min(c, length - pos)
        chunks.append((pos, c))
        pos += c
    emitted_chk = []
    for start, c in chunks:
        meta_c = _make_step_meta([c], [start + c], bo, slot, is_decoding=False)
        out_c = c2_compress_and_update_state(kv[start:start + c], score[start:start + c], state_chk, slot, meta_c)
        assert torch.isfinite(out_c).all()
        for i in range(c):
            if (start + i) % 2 == 1:
                emitted_chk.append(out_c[i])
            else:
                assert (out_c[i] == 0).all()
    assert len(emitted_chk) == n_pairs
    if n_pairs > 0:
        torch.testing.assert_close(torch.stack(emitted_chk, dim=0), out_full[1::2], atol=0, rtol=0)

    # (c) 1-token-at-a-time decode
    state_dec = torch.full((3, 2, 2, HEAD_DIM), float('nan'), dtype=torch.float32, device='cuda')
    emitted_dec = []
    for p in range(length):
        meta_d = _make_step_meta([1], [p + 1], bo, slot, is_decoding=True)
        out_d = c2_compress_and_update_state(kv[p:p + 1], score[p:p + 1], state_dec, slot, meta_d)
        if p % 2 == 1:
            emitted_dec.append(out_d[0])
        else:
            assert (out_d[0] == 0).all()
    assert len(emitted_dec) == n_pairs
    if n_pairs > 0:
        torch.testing.assert_close(torch.stack(emitted_dec, dim=0), out_full[1::2], atol=0, rtol=0)
    # Trailing state matches identically across full / chunked / decode
    torch.testing.assert_close(state_chk[1, :, (length - 1) & 1], state_full[1, :, (length - 1) & 1], atol=0, rtol=0)
    torch.testing.assert_close(state_dec[1, :, (length - 1) & 1], state_full[1, :, (length - 1) & 1], atol=0, rtol=0)


def test_c2_compress_multiseq_ragged_and_padded_slot():
    torch.manual_seed(77)
    D = 512
    # 4 sequences: slot 2 (start=3, q=5), slot 0 (start=0, q=1), slot -1 (padded, q=2), slot 3 (start=4, q=0)
    starts = [3, 0, 1, 4]
    qs = [5, 1, 2, 0]
    kv_lens = [s + q for s, q in zip(starts, qs)]
    slots = torch.tensor([2, 0, -1, 3], dtype=torch.long, device='cuda')

    state = torch.zeros((4, 2, 2, D), dtype=torch.float32, device='cuda')
    # Seed seq 0's prior even token (pos 2) in slot 2
    prev_kv = torch.randn((D, ), dtype=torch.float32, device='cuda')
    prev_sc = torch.randn((D, ), dtype=torch.float32, device='cuda')
    state[2, 0, 0] = prev_kv
    state[2, 1, 0] = prev_sc

    # Build tokens
    seq0_kv = torch.randn((5, D), dtype=torch.float32, device='cuda')
    seq0_sc = torch.randn((5, D), dtype=torch.float32, device='cuda')
    seq1_kv = torch.randn((1, D), dtype=torch.float32, device='cuda')
    seq1_sc = torch.randn((1, D), dtype=torch.float32, device='cuda')
    pad_kv = torch.full((2, D), 999.0, dtype=torch.float32, device='cuda')
    pad_sc = torch.full((2, D), 999.0, dtype=torch.float32, device='cuda')

    kv = torch.cat([seq0_kv, seq1_kv, pad_kv], dim=0)
    sc = torch.cat([seq0_sc, seq1_sc, pad_sc], dim=0)
    bo = torch.zeros((4, 1), dtype=torch.int32, device='cuda')
    meta = _make_step_meta(qs, kv_lens, bo, slots, is_decoding=False)
    out = c2_compress_and_update_state(kv, sc, state, slots, meta)

    # Seq 0 spans abs pos 3,4,5,6,7 -> emits at local 0 (pair 2,3), 2 (pair 4,5), 4 (pair 6,7)
    full0_kv = torch.cat([prev_kv.unsqueeze(0), seq0_kv], dim=0)
    full0_sc = torch.cat([prev_sc.unsqueeze(0), seq0_sc], dim=0)
    ref0 = _ref_c2_pool(full0_kv, full0_sc)
    torch.testing.assert_close(out[0].float(), ref0[0].float(), atol=0.05, rtol=1e-2)
    torch.testing.assert_close(out[2].float(), ref0[1].float(), atol=0.05, rtol=1e-2)
    torch.testing.assert_close(out[4].float(), ref0[2].float(), atol=0.05, rtol=1e-2)
    assert (out[1] == 0).all() and (out[3] == 0).all()

    # Seq 1 (slot 0, start=0, q=1): must NOT be overwritten by padded row (slot=-1)!
    assert (out[5] == 0).all()
    torch.testing.assert_close(state[0, 0, 0], seq1_kv[0], atol=0, rtol=0)
    torch.testing.assert_close(state[0, 1, 0], seq1_sc[0], atol=0, rtol=0)
    assert (state[0, :, 1] == 0).all()
    # Padded row outputs stay zero
    assert (out[6:8] == 0).all()
    # Seq 3 (q=0) state untouched
    assert (state[3] == 0).all()


def test_c2_compress_vs_official_meta_compressor():
    mod = _load_official_compressor_ref()
    if mod is None:
        pytest.skip('meta/inference/model.py not importable in this environment')
    torch.manual_seed(321)
    args = mod.ModelArgs(
        max_batch_size=1, max_seq_len=64, dim=64, head_dim=64, rope_head_dim=16,
        compress_ratios=(2, ), kv_source_layers=(0, ), index_source_layers=(0, ),
    )
    comp = mod.Compressor(args, layer_id=0).cuda().eval()
    comp.wkv.weight.data.normal_(0, 0.2)
    comp.wgate.weight.data.normal_(0, 0.2)
    comp.norm.weight.data.uniform_(0.5, 1.5)

    x = torch.randn((1, 15, 64), dtype=torch.bfloat16, device='cuda')
    ref_prefill = comp(x[:, :9], start_pos=0)  # [1, 4, 64]
    ref_dec = []
    for t in range(9, 15):
        y = comp(x[:, t:t + 1], start_pos=t)
        if y is not None:
            ref_dec.append(y)
    ref_all = torch.cat([ref_prefill, *ref_dec], dim=1)[0]  # [7, 64]

    # Run our kernel on chunks of [5, 4] then 6 decode steps, followed by comp.norm
    state = torch.zeros((1, 2, 2, 64), dtype=torch.float32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    bo = torch.zeros((1, 1), dtype=torch.int32, device='cuda')
    got = []
    for start, c, is_dec in [(0, 5, False), (5, 4, False)] + [(t, 1, True) for t in range(9, 15)]:
        xf = x[0, start:start + c].float()
        kv = comp.wkv(xf)
        sc = comp.wgate(xf)
        meta = _make_step_meta([c], [start + c], bo, slot, is_decoding=is_dec)
        out = c2_compress_and_update_state(kv, sc, state, slot, meta)
        out_norm = comp.norm(out)
        for i in range(c):
            if (start + i) % 2 == 1:
                got.append(out_norm[i])
    got_all = torch.stack(got, dim=0)
    torch.testing.assert_close(got_all.float(), ref_all.float(), atol=0.05, rtol=1e-2)


# ---------------------------------------------------------------------------
# 4. select_candidate_blocks (33-case matrix + pinning at 16385)
# ---------------------------------------------------------------------------


CANDIDATE_MATRIX = [
    # (compress_len, width, topk_blocks, block_size)
    (0, 0, 2048, 8),
    (0, 1, 2048, 8),
    (0, 8, 2048, 8),
    (0, 16, 4, 8),
    (1, 1, 2048, 8),
    (1, 8, 2048, 8),
    (1, 17, 2048, 8),
    (2, 8, 1, 8),
    (7, 7, 2048, 8),
    (7, 16, 1, 8),
    (8, 8, 2048, 8),
    (8, 16, 1, 8),
    (9, 9, 2048, 8),
    (9, 9, 1, 8),
    (9, 16, 1, 8),
    (15, 16, 1, 8),
    (16, 16, 2, 8),
    (17, 24, 2, 8),
    (24, 32, 2, 8),
    (25, 32, 2, 8),
    (63, 64, 4, 8),
    (64, 64, 4, 8),
    (65, 128, 4, 8),
    (128, 128, 8, 8),
    (129, 200, 8, 8),
    (512, 512, 16, 8),
    (513, 600, 16, 8),
    (16376, 16384, 2048, 8),
    (16383, 16384, 2048, 8),
    (16384, 16384, 2048, 8),
    (16385, 16385, 2048, 8),
    (16385, 16400, 2048, 8),
    (16393, 16400, 2048, 8),
]


@pytest.mark.parametrize('cl,width,topk_b,bs', CANDIDATE_MATRIX)
def test_select_candidate_blocks_matrix(cl: int, width: int, topk_b: int, bs: int):
    assert len(CANDIDATE_MATRIX) == 33
    torch.manual_seed(cl * 31 + width)
    logits = torch.empty((1, width), dtype=torch.float32, device='cuda')
    if width > 0:
        # Strictly distinct positive scores in [1, width] so topk has no ties.
        logits[0] = torch.arange(1, width + 1, dtype=torch.float32, device='cuda')
        if cl > 0:
            # Make the newest entry the lowest score (-100) to force pin check.
            logits[0, cl - 1] = -100.0
            # Also push the entire newest block to -100 when testing pinning.
            last_blk = (cl - 1) // bs
            logits[0, last_blk * bs:cl] = -100.0
        if cl < width:
            # Put huge unmasked garbage past cl to verify causal masking.
            logits[0, cl:] = 1e9

    cl_t = torch.tensor([cl], dtype=torch.int32, device='cuda')
    got = select_candidate_blocks(logits, cl_t, topk_blocks=topk_b, block_size=bs)
    assert got.dtype == torch.int32
    expected_k = min(topk_b, math.ceil(width / bs))
    assert got.shape == (1, expected_k)

    # Reconstruct bool mask over [0, cl)
    mask_got = torch.zeros((1, width), dtype=torch.bool, device='cuda')
    valid_blks = got[0][got[0] >= 0].tolist()
    assert len(valid_blks) == len(set(valid_blks)), 'duplicate candidate block returned'
    for b in valid_blks:
        mask_got[0, b * bs:min((b + 1) * bs, width)] = True
    if cl < width:
        mask_got[0, cl:] = False

    masked_logits = logits.clone()
    if cl < width:
        masked_logits[0, cl:] = -torch.inf
    mask_ref = _ref_select_candidate_mask(masked_logits, cl_t.unsqueeze(-1), topk_b, bs)
    if cl < width:
        mask_ref[0, cl:] = False
    assert torch.equal(mask_got, mask_ref), f'mismatch for cl={cl}, width={width}, topk_b={topk_b}'

    if cl == 0:
        assert len(valid_blks) == 0
    else:
        last_blk = (cl - 1) // bs
        assert last_blk in valid_blks, f'last block {last_blk} not pinned for cl={cl}'
        assert len(valid_blks) <= topk_b
        assert int(mask_got.sum().item()) <= topk_b * bs


def test_select_candidate_blocks_16385_exact_valid_count():
    cl = 16385
    width = 16385
    logits = torch.arange(width, dtype=torch.float32, device='cuda').unsqueeze(0) + 1.0
    logits[0, 16384] = -100.0  # block 2048 has single entry -100
    got = select_candidate_blocks(logits, torch.tensor([cl], device='cuda'), topk_blocks=2048, block_size=8)
    valid = got[0][got[0] >= 0]
    assert valid.numel() == 2048
    assert 2048 in valid.tolist()
    assert 0 not in valid.tolist()  # lowest full block evicted to make room for pinned 2048
    # 2047 full blocks * 8 + 1 entry in block 2048 = 16377
    total_valid_positions = sum(min((int(b) + 1) * 8, cl) - int(b) * 8 for b in valid.tolist())
    assert total_valid_positions == 16377


def test_select_candidate_blocks_cpu_and_all_neginf_blocks():
    logits = torch.full((2, 24), float('-inf'), dtype=torch.float32)
    logits[0, 1] = 5.0   # block 0 valid
    logits[0, 16] = 2.0  # block 2 valid (and last for cl=17)
    # block 1 all -inf -> must be dropped!
    cl = torch.tensor([17, 0], dtype=torch.int32)
    got_cpu = select_candidate_blocks(logits, cl, topk_blocks=8, block_size=8)
    got_gpu = select_candidate_blocks(logits.cuda(), cl.cuda(), topk_blocks=8, block_size=8).cpu()
    assert torch.equal(got_cpu, got_gpu)
    assert set(got_cpu[0][got_cpu[0] >= 0].tolist()) == {0, 2}
    assert (got_cpu[1] == -1).all()


# ---------------------------------------------------------------------------
# 5. V41IndexerRunner (r=1, r=2, two-level candidate source & consumer, chunked)
# ---------------------------------------------------------------------------


def _populate_index_cache(k_bf16: torch.Tensor, bo: torch.Tensor, ratio: int,
                          num_blocks: int) -> torch.Tensor:
    """Write logical compressed index keys [N, 128] into a 132 B packed uint8 cache."""
    epb = BLOCK_SIZE // ratio
    idx_cache = torch.zeros((num_blocks, epb, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device=k_bf16.device)
    k_vals, k_scales = _get_v4_packed_index_cache_views(idx_cache, INDEX_HEAD_DIM)
    N = k_bf16.size(0)
    raw_len = N * ratio
    ckv = torch.zeros((raw_len, INDEX_HEAD_DIM), dtype=torch.bfloat16, device=k_bf16.device)
    ckv[ratio - 1::ratio] = k_bf16
    cu_q = torch.tensor([0, raw_len], dtype=torch.int32, device=k_bf16.device)
    kv_lens = torch.tensor([raw_len], dtype=torch.int32, device=k_bf16.device)
    fill_compressed_kv(ckv, k_vals, cu_q, kv_lens, bo, ratio, BLOCK_SIZE, raw_len,
                       kv_scale_cache=k_scales, is_decoding=False)
    return idx_cache


@pytest.mark.parametrize('ratio', [1, 2])
@pytest.mark.parametrize('num_heads', [32, 16, 8])
def test_v41_indexer_prefill_and_decode_vs_ref(ratio: int, num_heads: int):
    torch.manual_seed(500 + ratio * 100 + num_heads)
    raw_len = 200 if ratio == 1 else 202
    n_comp = raw_len // ratio
    n_blks = math.ceil(raw_len / BLOCK_SIZE)
    bo_seq = torch.tensor([[3, 0, 2, 1][:n_blks]], dtype=torch.int32, device='cuda')

    # Construct distinct-score keys so top-k recall is unambiguous (and verifies NO Hadamard).
    k_bf16 = torch.randn((n_comp, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.1
    hot_positions = [0, 5, 31, 32, 63, 64, min(90, n_comp - 1)]
    for i, p in enumerate(hot_positions):
        k_bf16[p, :] = 0.0
        k_bf16[p, 0] = 4.0 + i * 0.5
    idx_cache = _populate_index_cache(k_bf16, bo_seq, ratio, num_blocks=5)

    q_len = 16
    q = torch.randn((1, q_len, num_heads, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.1
    q[:, :, :, 0] = 4.0
    w = torch.full((1, q_len, num_heads), 0.1, dtype=torch.float32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')

    meta_p = _make_step_meta([q_len], [raw_len], bo_seq, slot, is_decoding=False)
    runner = V41IndexerRunner(index_topk=4, compress_ratio=ratio, num_heads=num_heads, head_dim=INDEX_HEAD_DIM)
    out_p, cand_p = runner(q, w, idx_cache, meta_p)
    assert cand_p is None
    assert out_p.indices_in_kvcache.shape == (q_len, 4)
    _assert_left_packed(out_p.indices_in_kvcache, out_p.topk_length)
    # Last query sees all n_comp keys -> must pick the 4 hottest positions (not Hadamard-rotated!)
    expected_top4 = set(hot_positions[-4:])
    assert set(out_p.indices_in_kvcache[-1].tolist()) == expected_top4

    # Decode step (single token)
    meta_d = _make_step_meta([1], [raw_len], bo_seq, slot, is_decoding=True)
    out_d, _ = runner(q[:, -1:], w[:, -1:], idx_cache, meta_d)
    assert out_d.indices_in_kvcache.shape == (1, 4)
    assert set(out_d.indices_in_kvcache[0].tolist()) == expected_top4


def test_v41_indexer_two_level_partial_newest_block_masking():
    """L20 source -> L24 consumer must mask future entries inside the partially filled newest block."""
    torch.manual_seed(900)
    # 130 raw tokens, r=1, 3 blocks of 64. Query is a 1-token prefill chunk at pos 12 (cl = 13).
    # Newest candidate block is block 1 (positions 8..15); positions 13, 14, 15 are FUTURE!
    raw_len = 13
    cap_len = 16
    bo_seq = torch.tensor([[1]], dtype=torch.int32, device='cuda')
    k_bf16 = torch.randn((cap_len, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.05
    # Put huge keys at future positions 13, 14, 15 (same candidate block 1 as pos 12!)
    k_bf16[13:16, 0] = 10.0
    # And put strong key at pos 10 (inside block 1, visible)
    k_bf16[10, 0] = 5.0
    idx_cache = _populate_index_cache(k_bf16, bo_seq, ratio=1, num_blocks=2)

    # Also write raw_len=13 metadata while cache holds 16 entries
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    meta = _make_step_meta([1], [raw_len], bo_seq, slot, is_decoding=False)

    q = torch.zeros((1, 1, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    q[:, :, :, 0] = 4.0
    w = torch.full((1, 1, 32), 0.1, dtype=torch.float32, device='cuda')

    src = V41IndexerRunner(index_topk=512, compress_ratio=1, num_heads=32, head_dim=INDEX_HEAD_DIM,
                           is_candidate_source=True, candidate_topk_blocks=1, candidate_block_size=8)
    _, cand = src(q, w, idx_cache, meta)
    assert cand.shape == (1, 1)
    assert cand[0, 0].item() == 1  # pinned newest block (8..15)

    dst = V41IndexerRunner(index_topk=512, compress_ratio=1, num_heads=32, head_dim=INDEX_HEAD_DIM,
                           uses_candidates=True, candidate_topk_blocks=1, candidate_block_size=8)
    out_dst, cand_dst = dst(q, w, idx_cache, meta, candidate_blocks=cand)
    assert cand_dst is None
    _assert_left_packed(out_dst.indices_in_kvcache, out_dst.topk_length)
    valid = out_dst.indices_in_kvcache[0, :out_dst.topk_length[0]].tolist()
    # Must contain ONLY positions 8, 9, 10, 11, 12 (never 13, 14, 15 and never 0..7!)
    assert set(valid) == {8, 9, 10, 11, 12}
    assert out_dst.topk_length[0].item() == 5


@pytest.mark.parametrize('ratio', [1, 2])
def test_v41_indexer_chunked_matches_unchunked(ratio: int):
    torch.manual_seed(1234 + ratio)
    raw_len = 256 if ratio == 1 else 512
    n_comp = raw_len // ratio
    n_blks = math.ceil(raw_len / BLOCK_SIZE)
    bo_seq = torch.arange(n_blks, dtype=torch.int32, device='cuda').unsqueeze(0).flip(1).contiguous()
    k_bf16 = torch.randn((n_comp, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    idx_cache = _populate_index_cache(k_bf16, bo_seq, ratio, num_blocks=n_blks)

    T = 20
    q = torch.randn((1, T, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w = torch.randn((1, T, 32), dtype=torch.float32, device='cuda') * 0.1
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    meta_full = _make_step_meta([T], [raw_len], bo_seq, slot, is_decoding=False)
    meta_chk = _make_step_meta([T], [raw_len], bo_seq, slot, is_decoding=False)

    src_full = V41IndexerRunner(index_topk=512, compress_ratio=ratio, is_candidate_source=True,
                                candidate_topk_blocks=8, candidate_block_size=8)
    src_chk = V41IndexerRunner(index_topk=512, compress_ratio=ratio, is_candidate_source=True,
                               candidate_topk_blocks=8, candidate_block_size=8,
                               max_score_bytes=n_comp * 4 * 3)  # 3 rows per chunk

    out_f, cand_f = src_full(q, w, idx_cache, meta_full)
    out_c, cand_c = src_chk(q, w, idx_cache, meta_chk)
    assert torch.equal(cand_f, cand_c)
    assert torch.equal(out_f.topk_length, out_c.topk_length)
    for r in range(T):
        assert set(out_f.indices_in_kvcache[r].tolist()) == set(out_c.indices_in_kvcache[r].tolist())

    # Consumer with cand_width (8*8=64) <= 512 and chunked
    dst_full = V41IndexerRunner(index_topk=16, compress_ratio=ratio, uses_candidates=True,
                                candidate_topk_blocks=8, candidate_block_size=8)
    dst_chk = V41IndexerRunner(index_topk=16, compress_ratio=ratio, uses_candidates=True,
                               candidate_topk_blocks=8, candidate_block_size=8,
                               max_score_bytes=n_comp * 4 * 3)
    df, _ = dst_full(q, w, idx_cache, meta_full, candidate_blocks=cand_f)
    dc, _ = dst_chk(q, w, idx_cache, meta_chk, candidate_blocks=cand_c)
    _assert_left_packed(df.indices_in_kvcache, df.topk_length)
    _assert_left_packed(dc.indices_in_kvcache, dc.topk_length)
    assert torch.equal(df.topk_length, dc.topk_length)
    for r in range(T):
        assert set(df.indices_in_kvcache[r].tolist()) == set(dc.indices_in_kvcache[r].tolist())


def test_v41_indexer_consumer_sparse_topk_left_packed():
    """Exercise cand_width > 512 (sparse_index_topk path) with valid_count < 512 and == 0."""
    torch.manual_seed(2025)
    raw_len = 1024
    n_blks = raw_len // BLOCK_SIZE
    bo = torch.arange(n_blks, dtype=torch.int32, device='cuda').unsqueeze(0).expand(2, -1).contiguous()
    k_bf16 = torch.randn((raw_len, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    idx_cache = _populate_index_cache(k_bf16, bo[:1], ratio=1, num_blocks=n_blks)
    slot = torch.tensor([0, 1], dtype=torch.long, device='cuda')
    meta = _make_step_meta([1, 1], [raw_len, raw_len], bo, slot, is_decoding=True)
    q = torch.randn((1, 2, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w = torch.ones((1, 2, 32), dtype=torch.float32, device='cuda')

    # 80 candidate block slots -> cand_width = 640 > 512; row 0 has only 5 valid blocks (40 pos), row 1 has 0.
    cand = torch.full((2, 80), -1, dtype=torch.int32, device='cuda')
    cand[0, :5] = torch.tensor([1, 7, 15, 30, 127], dtype=torch.int32, device='cuda')
    dst = V41IndexerRunner(index_topk=512, compress_ratio=1, uses_candidates=True,
                           candidate_topk_blocks=80, candidate_block_size=8)
    out, _ = dst.forward(q, w, idx_cache, meta, candidate_blocks=cand)
    assert out.topk_length.tolist() == [40, 0]
    _assert_left_packed(out.indices_in_kvcache, out.topk_length)
    expected = {b * 8 + o for b in (1, 7, 15, 30, 127) for o in range(8)}
    assert set(out.indices_in_kvcache[0, :40].tolist()) == expected


def test_v41_indexer_empty_compress_len_and_padded_decode():
    bo = torch.tensor([[0], [0]], dtype=torch.int32, device='cuda')
    idx_cache = torch.zeros((2, 32, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device='cuda')
    slot = torch.tensor([0, -1], dtype=torch.long, device='cuda')
    # Seq 0 has raw_len=1, r=2 -> 0 compressed entries. Seq 1 is padded (slot=-1).
    meta = _make_step_meta([1, 1], [1, 10], bo, slot, is_decoding=True)
    q = torch.randn((1, 2, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w = torch.ones((1, 2, 32), dtype=torch.float32, device='cuda')
    runner = V41IndexerRunner(index_topk=512, compress_ratio=2, is_candidate_source=True)
    out, cand = runner(q, w, idx_cache, meta)
    assert (out.topk_length == 0).all()
    assert (out.indices_in_kvcache == -1).all()
    assert (cand == -1).all()


# ---------------------------------------------------------------------------
# 6. V41AttentionRunner (r=0, r=1, r=2, prefill/chunked/1-tok/decode, no-dedup)
# ---------------------------------------------------------------------------


def _populate_main_kv_cache(ckv_bf16: torch.Tensor, bo: torch.Tensor, ratio: int,
                            num_blocks: int) -> torch.Tensor:
    """Write logical compressed KV [N, 512] into a 584 B V4 FP8 paged cache."""
    epb = BLOCK_SIZE // ratio
    cache = torch.zeros((num_blocks, epb, PACKED_DIM), dtype=torch.float8_e4m3fn, device=ckv_bf16.device)
    N = ckv_bf16.size(0)
    if N == 0:
        return cache
    raw_len = N * ratio
    buf = torch.zeros((raw_len, HEAD_DIM), dtype=torch.bfloat16, device=ckv_bf16.device)
    buf[ratio - 1::ratio] = ckv_bf16
    cu_q = torch.tensor([0, raw_len], dtype=torch.int32, device=ckv_bf16.device)
    kv_lens = torch.tensor([raw_len], dtype=torch.int32, device=ckv_bf16.device)
    fill_compressed_kv(buf, None, cu_q, kv_lens, bo, ratio, BLOCK_SIZE, raw_len,
                       fp8_cache=cache, is_decoding=False)
    return cache


def _read_logical_main_kv(cache: torch.Tensor, bo: torch.Tensor, n_comp: int, ratio: int) -> torch.Tensor:
    epb = BLOCK_SIZE // ratio
    deq = _dequant_v4_fp8_584(cache)
    rows = []
    for p in range(n_comp):
        phys = int(bo[0, (p * ratio) // BLOCK_SIZE].item())
        rows.append(deq[phys, p % epb])
    return torch.stack(rows, dim=0) if rows else torch.empty((0, HEAD_DIM), device=cache.device)


@pytest.mark.parametrize('ratio', [0, 1, 2])
@pytest.mark.parametrize('n_heads', [8, 16, 32, 64])
def test_v41_attention_prefill_chunked_1tok_decode(ratio: int, n_heads: int):
    torch.manual_seed(3000 + ratio * 100 + n_heads)
    total_len = 140  # > WINDOW_SIZE (128) to exercise ring-buffer wraparound
    n_comp = total_len // ratio if ratio > 0 else 0
    n_blks = math.ceil(total_len / BLOCK_SIZE)
    bo = torch.tensor([[2, 0, 1]], dtype=torch.int32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')

    q_all = torch.randn((total_len, n_heads, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    kv_all = torch.randn((total_len, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    sink = torch.randn((n_heads, ), dtype=torch.float32, device='cuda') * 0.5
    ckv_all = (torch.randn((n_comp, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
               if ratio > 0 else torch.empty((0, HEAD_DIM), dtype=torch.bfloat16, device='cuda'))

    comp_cache = _populate_main_kv_cache(ckv_all, bo, ratio, num_blocks=n_blks) if ratio > 0 else None
    comp_deq = _read_logical_main_kv(comp_cache, bo, n_comp, ratio) if ratio > 0 else None
    win_cache = torch.zeros((2, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')

    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=ratio)

    # Sequence of steps: odd chunk 75, even chunk 60, 1-token prefill chunk (is_decoding=False), 4 decode steps
    steps = [
        (0, 75, False),
        (75, 60, False),
        (135, 1, False),  # 1-token prefill chunk!
        (136, 1, True),
        (137, 1, True),
        (138, 1, True),
        (139, 1, True),
    ]
    for start, c, is_dec in steps:
        meta = _make_step_meta([c], [start + c], bo, slot, is_decoding=is_dec)
        q_step = q_all[start:start + c].unsqueeze(0)
        kv_step = kv_all[start:start + c].unsqueeze(0)
        out = runner(q_step, kv_step, sink, meta, win_cache, comp_cache, slot, index_out=None)
        assert out.shape == (1, c, n_heads, HEAD_DIM)
        assert torch.isfinite(out).all()

        # Verify against FP32 reference on concat(swa_window, compressed_kv) + attn_sink (NO dedup)
        for i in range(c):
            pos = start + i
            w_start = max(0, pos - WINDOW_SIZE + 1)
            win_ref = kv_all[w_start:pos + 1].float()
            if ratio > 0:
                vis_c = (pos + 1) // ratio
                all_ref = torch.cat([win_ref, comp_deq[:vis_c]], dim=0)
            else:
                all_ref = win_ref
            ref = _ref_sparse_attn(q_all[pos], all_ref, sink)
            diff = (out[0, i].float() - ref).abs()
            # FP8 E4M3 quantization on window ring buffer (when pos >= 128 or decode) allows ~0.08 max
            assert diff.mean().item() < 0.015, (
                f'ratio={ratio} H={n_heads} pos={pos} is_dec={is_dec} mean diff {diff.mean().item()}')
            assert diff.max().item() < 0.12, (
                f'ratio={ratio} H={n_heads} pos={pos} is_dec={is_dec} max diff {diff.max().item()}')


def test_v41_attention_r1_overlap_no_dedup():
    """For r=1, overlapping positions in window and compressed KV are BOTH kept in softmax."""
    torch.manual_seed(4242)
    L = 16
    bo = torch.tensor([[0]], dtype=torch.int32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    q = torch.randn((1, L, 64, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    # Distinct values in window vs compressed at identical positions 0..L-1 prove both enter softmax.
    kv_win = torch.randn((1, L, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    kv_comp = kv_win[0].clone()  # Even when identical, weight doubles vs attn_sink!
    sink = torch.full((64, ), 3.0, dtype=torch.float32, device='cuda')

    comp_cache = _populate_main_kv_cache(kv_comp, bo, ratio=1, num_blocks=1)
    comp_deq = _read_logical_main_kv(comp_cache, bo, L, ratio=1)
    win_cache = torch.zeros((1, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')

    meta = _make_step_meta([L], [L], bo, slot, is_decoding=False)
    # Explicitly select all 0..L-1 via V4IndexerOutput
    idx = torch.full((L, 512), -1, dtype=torch.int32, device='cuda')
    lens = torch.arange(1, L + 1, dtype=torch.int32, device='cuda')
    for r in range(L):
        idx[r, :r + 1] = torch.arange(r + 1, dtype=torch.int32, device='cuda')
    index_out = V4IndexerOutput(indices_in_kvcache=idx, topk_length=lens)

    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=1)
    out = runner(q, kv_win, sink, meta, win_cache, comp_cache, slot, index_out=index_out)

    # Compare last token against (a) no-dedup (2x copies + sink) vs (b) dedup (1x copy + sink)
    ref_nodedup = _ref_sparse_attn(q[0, -1], torch.cat([kv_win[0].float(), comp_deq], dim=0), sink)
    ref_dedup = _ref_sparse_attn(q[0, -1], kv_win[0].float(), sink)
    err_nodedup = (out[0, -1].float() - ref_nodedup).abs().mean().item()
    err_dedup = (out[0, -1].float() - ref_dedup).abs().mean().item()
    assert err_nodedup < 0.01
    assert err_dedup > 3.0 * err_nodedup, f'Expected no-dedup ({err_nodedup}) << dedup ({err_dedup})'

    # Also test decode with overlap
    q_d = torch.randn((1, 1, 64, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    kv_d = torch.randn((1, 1, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    comp_cache_d = _populate_main_kv_cache(torch.cat([kv_comp, kv_d[0]], dim=0), bo, ratio=1, num_blocks=1)
    comp_deq_d = _read_logical_main_kv(comp_cache_d, bo, L + 1, ratio=1)
    meta_d = _make_step_meta([1], [L + 1], bo, slot, is_decoding=True)
    idx_d = torch.full((1, 512), -1, dtype=torch.int32, device='cuda')
    idx_d[0, :L + 1] = torch.arange(L + 1, dtype=torch.int32, device='cuda')
    index_out_d = V4IndexerOutput(indices_in_kvcache=idx_d, topk_length=torch.tensor([L + 1], dtype=torch.int32,
                                                                                     device='cuda'))
    out_d = runner(q_d, kv_d, sink, meta_d, win_cache, comp_cache_d, slot, index_out=index_out_d)
    win_deq_d = _dequant_v4_fp8_584(win_cache)[0, :L + 1]
    ref_d_nodedup = _ref_sparse_attn(q_d[0, 0], torch.cat([win_deq_d, comp_deq_d], dim=0), sink)
    ref_d_dedup = _ref_sparse_attn(q_d[0, 0], win_deq_d, sink)
    err_d_nodedup = (out_d[0, 0].float() - ref_d_nodedup).abs().mean().item()
    err_d_dedup = (out_d[0, 0].float() - ref_d_dedup).abs().mean().item()
    assert err_d_nodedup < 0.01
    assert err_d_dedup > 3.0 * err_d_nodedup


def test_v41_attention_padded_slot_does_not_corrupt_slot0():
    torch.manual_seed(555)
    win_cache = torch.zeros((2, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    bo = torch.zeros((2, 1), dtype=torch.int32, device='cuda')
    slot = torch.tensor([1, -1], dtype=torch.long, device='cuda')
    sink = torch.zeros((16, ), dtype=torch.float32, device='cuda')
    runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=0)

    # Seed slot 0 with sentinel pattern
    win_cache[0].view(torch.uint8).fill_(0x5A)

    # Prefill with padded row 1
    meta_p = _make_step_meta([3, 2], [3, 2], bo, slot, is_decoding=False)
    q_p = torch.randn((1, 5, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    kv_p = torch.randn((1, 5, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    runner(q_p, kv_p, sink, meta_p, win_cache, None, slot)
    assert (win_cache[0].view(torch.uint8) == 0x5A).all(), 'prefill padded row corrupted slot 0'

    # Decode with padded row 1
    meta_d = _make_step_meta([1, 1], [4, 1], bo, slot, is_decoding=True)
    q_d = torch.randn((1, 2, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    kv_d = torch.randn((1, 2, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    runner(q_d, kv_d, sink, meta_d, win_cache, None, slot)
    assert (win_cache[0].view(torch.uint8) == 0x5A).all(), 'decode padded row corrupted slot 0'


def test_v41_end_to_end_two_level_indexer_into_attention():
    """Wire V41IndexerRunner (L20 -> L24) directly into V41AttentionRunner on prefill and decode."""
    torch.manual_seed(777)
    L = 192
    bo = torch.tensor([[2, 0, 1]], dtype=torch.int32, device='cuda')
    slot = torch.tensor([0], dtype=torch.long, device='cuda')
    k_idx = torch.randn((L, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    idx_cache = _populate_index_cache(k_idx, bo, ratio=1, num_blocks=3)
    ckv = torch.randn((L, HEAD_DIM), dtype=torch.bfloat16, device='cuda') * 0.5
    comp_cache = _populate_main_kv_cache(ckv, bo, ratio=1, num_blocks=3)
    win_cache = torch.zeros((1, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')

    src = V41IndexerRunner(index_topk=64, compress_ratio=1, is_candidate_source=True,
                           candidate_topk_blocks=12, candidate_block_size=8)
    dst = V41IndexerRunner(index_topk=64, compress_ratio=1, uses_candidates=True,
                           candidate_topk_blocks=12, candidate_block_size=8)
    attn = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE, compress_ratio=1)

    q_idx = torch.randn((1, L - 1, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w_idx = torch.randn((1, L - 1, 32), dtype=torch.float32, device='cuda') * 0.1
    q = torch.randn((1, L - 1, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    kv = torch.randn((1, L - 1, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    sink = torch.randn((16, ), dtype=torch.float32, device='cuda') * 0.2

    meta_p = _make_step_meta([L - 1], [L - 1], bo, slot, is_decoding=False)
    out20, cand = src(q_idx, w_idx, idx_cache, meta_p)
    out24, _ = dst(q_idx, w_idx, idx_cache, meta_p, candidate_blocks=cand)
    _assert_left_packed(out20.indices_in_kvcache, out20.topk_length)
    _assert_left_packed(out24.indices_in_kvcache, out24.topk_length)
    y_p = attn(q, kv, sink, meta_p, win_cache, comp_cache, slot, index_out=out24)
    assert y_p.shape == (1, L - 1, 16, HEAD_DIM)
    assert torch.isfinite(y_p).all()

    # Decode token L - 1
    meta_d = _make_step_meta([1], [L], bo, slot, is_decoding=True)
    qi_d = torch.randn((1, 1, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    wi_d = torch.randn((1, 1, 32), dtype=torch.float32, device='cuda') * 0.1
    _, cand_d = src(qi_d, wi_d, idx_cache, meta_d)
    out24_d, _ = dst(qi_d, wi_d, idx_cache, meta_d, candidate_blocks=cand_d)
    _assert_left_packed(out24_d.indices_in_kvcache, out24_d.topk_length)
    y_d = attn(torch.randn((1, 1, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda'),
               torch.randn((1, 1, HEAD_DIM), dtype=torch.bfloat16, device='cuda'),
               sink, meta_d, win_cache, comp_cache, slot, index_out=out24_d)
    assert y_d.shape == (1, 1, 16, HEAD_DIM)
    assert torch.isfinite(y_d).all()


@pytest.mark.parametrize('ratio', [1, 2])
def test_v41_decode_zero_cuda_sync(ratio: int):
    """After warmup, the full decode path triggers zero implicit CUDA-CPU syncs."""
    torch.manual_seed(999 + ratio)
    B = 4
    bo = torch.arange(B * 2, dtype=torch.int32, device='cuda').view(B, 2)
    slot = torch.arange(B, dtype=torch.long, device='cuda')
    q_t = torch.ones(B, dtype=torch.int32, device='cuda')
    kv_t = torch.tensor([17, 32, 64, 99], dtype=torch.int32, device='cuda')
    cu_q = torch.arange(B + 1, dtype=torch.int32, device='cuda')
    attn_meta = SimpleNamespace(is_decoding=True, block_offsets=bo, q_seqlens=q_t, kv_seqlens=kv_t,
                                cu_seqlens_q=cu_q, cu_seqlens_k=None)
    step_ctx = SimpleNamespace(
        is_decoding=True,
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, num_gpu_blocks=B * 2),
        max_kv_seqlen=None,
        max_q_seqlen=1,
        sum_kv_seqlen=212,
    )

    epb = BLOCK_SIZE // ratio
    idx_cache = torch.zeros((B * 2, epb, 1, INDEX_HEAD_DIM + 4), dtype=torch.uint8, device='cuda')
    comp_cache = torch.zeros((B * 2, epb, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    win_cache = torch.zeros((B, WINDOW_SIZE, PACKED_DIM), dtype=torch.float8_e4m3fn, device='cuda')
    c2_state = torch.zeros((B, 2, 2, HEAD_DIM), dtype=torch.float32, device='cuda')

    kv_fp32 = torch.randn((B, HEAD_DIM), dtype=torch.float32, device='cuda')
    sc_fp32 = torch.randn((B, HEAD_DIM), dtype=torch.float32, device='cuda')
    q_idx = torch.randn((1, B, 32, INDEX_HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    w_idx = torch.ones((1, B, 32), dtype=torch.float32, device='cuda')
    q = torch.randn((1, B, 16, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    kv = torch.randn((1, B, HEAD_DIM), dtype=torch.bfloat16, device='cuda')
    sink = torch.zeros((16, ), dtype=torch.float32, device='cuda')

    idx_runner = V41IndexerRunner(index_topk=512, compress_ratio=ratio, is_candidate_source=(ratio == 1))
    dst_runner = V41IndexerRunner(index_topk=512, compress_ratio=1, uses_candidates=True) if ratio == 1 else None
    attn_runner = V41AttentionRunner(head_dim=HEAD_DIM, scale=HEAD_DIM**-0.5, window_size=WINDOW_SIZE,
                                     compress_ratio=ratio)

    def _run_step():
        meta = V41AttentionMetadata.from_step_context(attn_meta, step_ctx, window_size=WINDOW_SIZE, slot=slot)
        if ratio == 2:
            c2_compress_and_update_state(kv_fp32, sc_fp32, c2_state, slot, meta)
        idx_out, cand = idx_runner(q_idx, w_idx, idx_cache, meta)
        if dst_runner is not None:
            idx_out, _ = dst_runner(q_idx, w_idx, idx_cache, meta, candidate_blocks=cand)
        return attn_runner(q, kv, sink, meta, win_cache, comp_cache, slot, index_out=idx_out)

    # Warmup JIT compilations
    _run_step()
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode('error')
    try:
        _run_step()
    finally:
        torch.cuda.set_sync_debug_mode('default')
