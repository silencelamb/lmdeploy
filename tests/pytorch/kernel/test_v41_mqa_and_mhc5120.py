# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for SM90 WGMMA V4.1 MQA logits and fused TileLang shifted mHC-5120 kernels."""

from __future__ import annotations

import math
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata
from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl
from lmdeploy.pytorch.backends.cuda.v4_compressor import _get_v4_packed_index_cache_views
from lmdeploy.pytorch.kernels.cuda import v41_indexer as v41_indexer_mod
from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
from lmdeploy.pytorch.kernels.cuda.ds_index import fp8_index
from lmdeploy.pytorch.kernels.cuda.dsv4 import hc_shifted_5120 as hc5120_mod
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_prepost import hc_post_expand, hc_pre_reduce
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_shifted_5120 import (
    SHIFTED_MHC_5120_DIM,
    SHIFTED_MHC_5120_HC,
    SHIFTED_MHC_5120_MAX_TOKENS,
    SHIFTED_MHC_5120_SINKHORN,
    can_use_shifted_mhc_5120,
    l0_hc_mixes,
    presum_hc_fn,
    shifted_mhc_post_proj_norm,
    warmup_shifted_mhc_5120,
)
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_split_sinkhorn import hc_split_sinkhorn
from lmdeploy.pytorch.kernels.cuda.v41_indexer import V41IndexerRunner, _gather_candidate_scores_kernel
from lmdeploy.pytorch.kernels.cuda.v41_mqa_logits import (
    candidate_fp8_paged_mqa_logits,
    r2_fp8_paged_mqa_logits,
    sm90_wgmma_mqa_supported,
)
from lmdeploy.pytorch.nn import rms_scale

try:
    import deep_gemm
except ImportError:
    deep_gemm = None

BLOCK_SIZE = consts.V41_BLOCK_SIZE
HEAD_DIM = 128

_HAS_CUDA = torch.cuda.is_available()
_IS_SM90_PLUS = _HAS_CUDA and torch.cuda.get_device_capability()[0] >= 9

requires_sm90 = pytest.mark.skipif(not _IS_SM90_PLUS, reason='SM90+ CUDA device required')
requires_deep_gemm = pytest.mark.skipif(deep_gemm is None or not _IS_SM90_PLUS,
                                        reason='deep_gemm on SM90+ required')


@contextmanager
def _no_cuda_sync():
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode('error')
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _make_packed_index_cache(num_pages: int, epb: int, seed: int, device: str = 'cuda') -> torch.Tensor:
    """Create a 132 B packed uint8 index-K cache filled with valid UE8M0 FP8 entries."""
    gen = torch.Generator(device=device).manual_seed(seed)
    cache = torch.zeros((num_pages, epb, 1, HEAD_DIM + 4), dtype=torch.uint8, device=device)
    if num_pages == 0:
        return cache
    k_vals, k_scales = _get_v4_packed_index_cache_views(cache, HEAD_DIM)
    raw = torch.randn((num_pages * epb, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device=device)
    k_fp8, k_sc = quant_fp8(raw, group_size=128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0')
    k_vals.copy_(k_fp8.view(num_pages, epb, HEAD_DIM))
    k_scales.squeeze(-1).copy_(k_sc.view(num_pages, epb))
    return cache


def _make_queries(total_tokens: int, num_heads: int, seed: int,
                  device: str = 'cuda') -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create (q_bf16, weights, q_fp8, q_scale_w) for MQA tests."""
    gen = torch.Generator(device=device).manual_seed(seed)
    q_bf16 = torch.randn((total_tokens, num_heads, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device=device)
    weights = torch.randn((total_tokens, num_heads), generator=gen, dtype=torch.bfloat16, device=device) * 0.25 + 0.5
    if total_tokens == 0:
        return (
            q_bf16,
            weights,
            torch.empty((0, num_heads, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((0, num_heads), dtype=torch.float32, device=device),
        )
    q_fp8, q_sc = quant_fp8(q_bf16.view(total_tokens, num_heads * HEAD_DIM),
                            group_size=128,
                            dtype=torch.float8_e4m3fn,
                            scale_fmt='ue8m0')
    q_fp8 = q_fp8.view(total_tokens, num_heads, HEAD_DIM)
    q_scale_w = q_sc.view(total_tokens, num_heads) * weights.float()
    return q_bf16, weights, q_fp8, q_scale_w


def _make_permuted_page_table(rows: int,
                              max_pages: int,
                              num_pages: int,
                              cl_list: list[int],
                              epb: int,
                              seed: int,
                              fill_sentinel: int = -999,
                              device: str = 'cuda') -> torch.Tensor:
    """Build per-row permuted physical page IDs with negative sentinels past ceil(cl/epb)."""
    gen = torch.Generator(device='cpu').manual_seed(seed)
    pt = torch.full((rows, max_pages), fill_sentinel, dtype=torch.int32)
    for r in range(rows):
        n_used = min(max_pages, math.ceil(max(cl_list[r], 0) / epb))
        if n_used > 0:
            perm = torch.randperm(num_pages, generator=gen)[:n_used].to(torch.int32)
            pt[r, :n_used] = perm
    return pt.to(device)


def _ref_candidate_deep_gemm(q_fp8: torch.Tensor,
                             q_scale_w: torch.Tensor,
                             index_k_cache: torch.Tensor,
                             page_table: torch.Tensor,
                             cand_blocks: torch.Tensor,
                             compress_lens: torch.Tensor,
                             max_k_seqlen: int,
                             cand_block_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference via deep_gemm.fp8_paged_mqa_logits + _gather_candidate_scores_kernel."""
    epb = index_k_cache.size(1)
    ctx_2d = compress_lens.clamp(min=0, max=max_k_seqlen).unsqueeze(1).contiguous()
    sched = deep_gemm.get_paged_mqa_logits_metadata(ctx_2d, epb, deep_gemm.get_num_sms())
    scores = deep_gemm.fp8_paged_mqa_logits(
        q_fp8.unsqueeze(1).contiguous(),
        index_k_cache,
        q_scale_w.contiguous(),
        ctx_2d,
        page_table.contiguous(),
        sched,
        max_k_seqlen,
        False,
    )
    n_rows = q_fp8.size(0)
    num_cb = cand_blocks.size(1)
    cand_width = num_cb * cand_block_size
    out_s = torch.empty((n_rows, cand_width), dtype=torch.float32, device=q_fp8.device)
    out_p = torch.empty((n_rows, cand_width), dtype=torch.int32, device=q_fp8.device)
    cb = cand_blocks.contiguous()
    block_kb = 64
    _gather_candidate_scores_kernel[(n_rows, (num_cb + block_kb - 1) // block_kb)](
        scores,
        cb,
        compress_lens.contiguous(),
        out_s,
        out_p,
        scores.stride(0),
        cb.stride(0),
        cb.stride(1),
        out_s.stride(0),
        out_p.stride(0),
        max_k_seqlen,
        num_cb,
        CAND_BLOCK=cand_block_size,
        BLOCK_KB=block_kb,
        num_warps=4,
    )
    return out_s, out_p


def _ref_r2_fp8_index(q_fp8: torch.Tensor, q_scale_w: torch.Tensor, index_k_cache: torch.Tensor,
                      page_table: torch.Tensor, compress_lens: torch.Tensor, max_k_seqlen: int) -> torch.Tensor:
    """Reference via existing Triton ds_index.fp8_index."""
    k_vals, k_scales = _get_v4_packed_index_cache_views(index_k_cache, HEAD_DIM)
    cu_q = torch.arange(q_fp8.size(0) + 1, dtype=torch.int32, device=q_fp8.device)
    return fp8_index(
        q_fp8.contiguous(),
        q_scale_w.contiguous(),
        k_vals,
        k_scales.squeeze(-1),
        cu_q,
        compress_lens.contiguous(),
        page_table.contiguous(),
        max_q_seqlen=1,
        max_k_seqlen=max_k_seqlen,
        causal=False,
    )


def _make_step_meta(q_seqlens: list[int],
                    kv_seqlens: list[int],
                    block_offsets: torch.Tensor,
                    is_decoding: bool,
                    window_size: int = 128,
                    device: str = 'cuda') -> V41AttentionMetadata:
    q_t = torch.tensor(q_seqlens, dtype=torch.int32, device=device)
    kv_t = torch.tensor(kv_seqlens, dtype=torch.int32, device=device)
    cu_q = torch.zeros(len(q_seqlens) + 1, dtype=torch.int32, device=device)
    if q_seqlens:
        torch.cumsum(q_t, dim=0, out=cu_q[1:])
    slot = torch.arange(len(q_seqlens), dtype=torch.long, device=device)
    attn_meta = SimpleNamespace(
        is_decoding=is_decoding,
        block_offsets=block_offsets,
        q_seqlens=q_t,
        kv_seqlens=kv_t,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=None,
    )
    max_blk = int(block_offsets.max().item()) if block_offsets.numel() > 0 else 0
    step_ctx = SimpleNamespace(
        is_decoding=is_decoding,
        cache_config=SimpleNamespace(block_size=BLOCK_SIZE, num_gpu_blocks=max(max_blk + 2, 4)),
        max_kv_seqlen=max(kv_seqlens) if kv_seqlens else 0,
        max_q_seqlen=max(q_seqlens) if q_seqlens else 0,
        sum_kv_seqlen=sum(kv_seqlens),
    )
    return V41AttentionMetadata.from_step_context(attn_meta, step_ctx, window_size=window_size, slot=slot)


def _assert_cand_close(got_s: torch.Tensor, got_p: torch.Tensor, ref_s: torch.Tensor,
                       ref_p: torch.Tensor) -> None:
    assert torch.equal(got_p, ref_p), f'cand_pos mismatch: {(got_p != ref_p).sum().item()} diffs'
    valid = ref_p >= 0
    if valid.any():
        torch.testing.assert_close(got_s[valid], ref_s[valid], atol=1e-6, rtol=1e-6)
    invalid = ~valid
    if invalid.any():
        assert torch.isneginf(got_s[invalid]).all(), 'invalid candidate scores must be -inf'
        assert (got_p[invalid] == -1).all(), 'invalid candidate positions must be -1'


def _assert_cand_bitwise_equal(got_s: torch.Tensor, got_p: torch.Tensor, ref_s: torch.Tensor,
                               ref_p: torch.Tensor) -> None:
    assert torch.equal(got_p, ref_p), f'cand_pos mismatch: {(got_p != ref_p).sum().item()} diffs'
    valid = ref_p >= 0
    if valid.any():
        diff = (got_s[valid] - ref_s[valid]).abs().max().item()
        assert torch.equal(got_s[valid], ref_s[valid]), f'expected bitwise exact (0.0), got max_diff={diff}'
    invalid = ~valid
    if invalid.any():
        assert torch.isneginf(got_s[invalid]).all(), 'invalid candidate scores must be -inf'
        assert (got_p[invalid] == -1).all(), 'invalid candidate positions must be -1'


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return elementwise IEEE-754 ULP distance between two BF16 tensors."""
    ai = a.contiguous().view(torch.uint16).to(torch.int32)
    bi = b.contiguous().view(torch.uint16).to(torch.int32)
    ai = torch.where((ai & 0x8000) != 0, 0x8000 - ai, ai)
    bi = torch.where((bi & 0x8000) != 0, 0x8000 - bi, bi)
    return (ai - bi).abs()


def _assert_bf16_within_1_ulp(got: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    abs_diff = (got.float() - ref.float()).abs()
    # Ignore sub-1e-6 sign crossings near zero where log-spaced IEEE-754 ULPs inflate.
    ulp = torch.where(abs_diff <= 1e-6, torch.zeros(1, dtype=torch.int32, device=got.device), _bf16_ulp_diff(got, ref))
    max_ulp = int(ulp.max().item())
    n_diff = int((ulp > 0).sum().item())
    max_allowed = max(2, int(1e-4 * got.numel()))
    mean_diff = abs_diff.mean().item()
    assert max_ulp <= 1, f'{name}: max BF16 ULP diff={max_ulp} (expected <= 1), n_diff={n_diff}/{got.numel()}'
    assert n_diff <= max_allowed, f'{name}: n_diff={n_diff}/{got.numel()} exceeds {max_allowed}'
    assert mean_diff < 1e-6, f'{name}: mean_diff={mean_diff:.3e} (expected < 1e-6)'


def _ref_shifted_mhc_5120(
    out: torch.Tensor,
    residual: torch.Tensor,
    prev_pre: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    next_hc_fn: torch.Tensor,
    next_hc_scale: torch.Tensor,
    next_hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unfused reference matching the 7 boundary ops in DeepSeek-V4.1."""
    updated = hc_post_expand(out, residual, prev_post, prev_comb, SHIFTED_MHC_5120_HC)
    x_flat = updated.flatten(-2).float()
    w_2d = next_hc_fn.reshape(24, -1).float()
    mixes = F.linear(x_flat, w_2d)
    mixes = rms_scale(mixes, x_flat, eps=rms_norm_eps)
    lead = mixes.shape[:-1]
    mixes_3d = mixes.unsqueeze(0) if mixes.ndim == 2 else mixes
    next_pre, next_post, next_comb = hc_split_sinkhorn(
        mixes_3d, next_hc_scale, next_hc_base, SHIFTED_MHC_5120_HC, SHIFTED_MHC_5120_SINKHORN, hc_eps)
    next_pre = next_pre.reshape(*lead, SHIFTED_MHC_5120_HC)
    next_post = next_post.reshape(*lead, SHIFTED_MHC_5120_HC)
    next_comb = next_comb.reshape(*lead, SHIFTED_MHC_5120_HC, SHIFTED_MHC_5120_HC)
    reduced = hc_pre_reduce(updated, prev_pre, SHIFTED_MHC_5120_HC, out_dtype=torch.bfloat16)
    rf = reduced.float()
    inv_r = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps)
    normed = (rf * inv_r * norm_weight.float()).to(torch.bfloat16)
    return updated, normed, next_pre, next_post, next_comb


def _make_mhc_inputs(lead_shape: tuple[int, ...], seed: int, scale_act: float = 0.5, device: str = 'cuda'):
    gen = torch.Generator(device=device).manual_seed(seed)
    dim = SHIFTED_MHC_5120_DIM
    hc = SHIFTED_MHC_5120_HC
    out = torch.randn((*lead_shape, dim), generator=gen, dtype=torch.bfloat16, device=device) * scale_act
    res = torch.randn((*lead_shape, hc, dim), generator=gen, dtype=torch.bfloat16, device=device) * scale_act
    prev_pre = torch.sigmoid(torch.randn((*lead_shape, hc), generator=gen, dtype=torch.float32, device=device)) + 1e-6
    prev_post = 2.0 * torch.sigmoid(torch.randn((*lead_shape, hc), generator=gen, dtype=torch.float32, device=device))
    raw_c = torch.randn((*lead_shape, hc, hc), generator=gen, dtype=torch.float32, device=device)
    prev_comb = raw_c.softmax(dim=-1)
    fn = torch.randn((24, hc * dim), generator=gen, dtype=torch.float32, device=device) * 0.02
    hc_scale = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32, device=device)
    hc_base = torch.randn((24, ), generator=gen, dtype=torch.float32, device=device) * 0.1
    nw = torch.randn((dim, ), generator=gen, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    return out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw


# ---------------------------------------------------------------------------
# 1. candidate_fp8_paged_mqa_logits
# ---------------------------------------------------------------------------


@requires_sm90
def test_sm90_wgmma_mqa_supported():
    assert sm90_wgmma_mqa_supported(torch.device('cuda'), 128, 32)
    assert sm90_wgmma_mqa_supported(0, 128, 64)
    assert not sm90_wgmma_mqa_supported(torch.device('cpu'), 128, 32)
    assert not sm90_wgmma_mqa_supported(torch.device('cuda'), 64, 32)
    assert not sm90_wgmma_mqa_supported(torch.device('cuda'), 128, 16)
    assert not sm90_wgmma_mqa_supported(torch.device('cuda'), 128, 8)


@requires_deep_gemm
@pytest.mark.parametrize('num_heads', [32, 64])
@pytest.mark.parametrize('is_decoding', [True, False])
def test_candidate_mqa_parity_vs_deep_gemm(num_heads: int, is_decoding: bool):
    epb = 64
    cl_list = [0, 1, 7, 8, 9, 13, 63, 64, 65, 16384, 16385, 18503]
    rows = len(cl_list)
    max_k = 18503
    max_pages = math.ceil(max_k / epb) + 2
    num_pages = max_pages + 16

    cache = _make_packed_index_cache(num_pages, epb, seed=101 + num_heads)
    _, _, q_fp8, q_scale_w = _make_queries(rows, num_heads, seed=202 + num_heads)
    pt = _make_permuted_page_table(rows, max_pages, num_pages, cl_list, epb, seed=303, fill_sentinel=-999)
    cl_t = torch.tensor(cl_list, dtype=torch.int32, device='cuda')

    # Include valid blocks, partial newest block, injected future block, OOB block, and -1.
    gen = torch.Generator(device='cpu').manual_seed(404)
    k_b = 192
    cb = torch.full((rows, k_b), -1, dtype=torch.int32)
    for r, cl in enumerate(cl_list):
        if cl == 0:
            # Inject a future block and OOB block; all must be masked to -inf / -1.
            cb[r, 0] = 0
            cb[r, 5] = max_pages * 8 + 7
            continue
        last_blk = (cl - 1) // 8
        n_valid_blks = last_blk + 1
        pick = min(k_b - 20, n_valid_blks)
        chosen = torch.randperm(n_valid_blks, generator=gen)[:pick].to(torch.int32)
        if last_blk not in chosen:
            chosen[-1] = last_blk
        # Place unsorted with -1 gaps and injected future/OOB blocks.
        cb[r, :pick] = chosen
        cb[r, pick] = last_blk + 1
        cb[r, pick + 1] = max_pages * 8 + 3
        cb[r, pick + 2] = -7
    cb = cb.cuda()

    got_s, got_p = candidate_fp8_paged_mqa_logits(
        q_fp8, q_scale_w, cache, pt, cb, cl_t, candidate_block_size=8, is_decoding=is_decoding, max_k_seqlen=max_k)
    ref_s, ref_p = _ref_candidate_deep_gemm(q_fp8, q_scale_w, cache, pt, cb, cl_t, max_k_seqlen=max_k)
    _assert_cand_close(got_s, got_p, ref_s, ref_p)


@requires_deep_gemm
def test_candidate_mqa_long_prefill_tiles_per_cta_2():
    epb = 64
    rows = 1024
    max_k = 8192
    k_b = 512  # total_tiles = 32, rows = 1024 -> tiles_per_cta = 2
    max_pages = max_k // epb
    num_pages = max_pages + 8

    cache = _make_packed_index_cache(num_pages, epb, seed=501)
    _, _, q_fp8, q_scale_w = _make_queries(rows, 32, seed=502)
    cl_t = torch.linspace(1, max_k, rows, dtype=torch.int32, device='cuda')
    cl_list = cl_t.tolist()
    pt = _make_permuted_page_table(rows, max_pages, num_pages, cl_list, epb, seed=503)

    gen = torch.Generator(device='cpu').manual_seed(504)
    cb = torch.randint(-100, max_k // 8 + 16, (rows, k_b), generator=gen, dtype=torch.int32).cuda()

    got_s, got_p = candidate_fp8_paged_mqa_logits(
        q_fp8, q_scale_w, cache, pt, cb, cl_t, is_decoding=False, max_k_seqlen=max_k)
    ref_s, ref_p = _ref_candidate_deep_gemm(q_fp8, q_scale_w, cache, pt, cb, cl_t, max_k_seqlen=max_k)
    _assert_cand_close(got_s, got_p, ref_s, ref_p)


@requires_deep_gemm
def test_candidate_mqa_non_multiple_kb_and_non_contiguous():
    epb = 64
    rows = 4
    max_k = 517
    k_b = 19  # non-multiple of CB_PER_TILE=16
    max_pages = math.ceil(max_k / epb)
    cache = _make_packed_index_cache(max_pages + 4, epb, seed=601)
    _, _, q_fp8, q_scale_w = _make_queries(rows, 32, seed=602)
    cl_list = [517, 13, 64, 0]
    pt = _make_permuted_page_table(rows, max_pages, max_pages + 4, cl_list, epb, seed=603)
    cl_t = torch.tensor(cl_list, dtype=torch.int32, device='cuda')
    cb = torch.randint(-2, 70, (rows, k_b), dtype=torch.int32, device='cuda')

    # Non-contiguous last dims and row strides.
    q_nc = q_fp8.permute(2, 1, 0).contiguous().permute(2, 1, 0)
    qw_nc = q_scale_w.t().contiguous().t()
    pt_nc = pt.t().contiguous().t()
    cb_nc = cb.t().contiguous().t()
    cl_nc = torch.stack([cl_t, cl_t + 10], dim=1)[:, 0]
    assert q_nc.stride(-1) != 1 and cb_nc.stride(-1) != 1 and not cl_nc.is_contiguous()

    got_s, got_p = candidate_fp8_paged_mqa_logits(
        q_nc, qw_nc, cache, pt_nc, cb_nc, cl_nc, is_decoding=True, max_k_seqlen=max_k)
    ref_s, ref_p = _ref_candidate_deep_gemm(q_fp8, q_scale_w, cache, pt, cb, cl_t, max_k_seqlen=max_k)
    _assert_cand_close(got_s, got_p, ref_s, ref_p)


@requires_sm90
def test_candidate_mqa_edge_cases_and_negative_page_table():
    epb = 64
    cache = _make_packed_index_cache(4, epb, seed=701)

    # T = 0
    _, _, q0, qw0 = _make_queries(0, 32, seed=702)
    s0, p0 = candidate_fp8_paged_mqa_logits(
        q0, qw0, cache, torch.empty((0, 4), dtype=torch.int32, device='cuda'),
        torch.empty((0, 8), dtype=torch.int32, device='cuda'),
        torch.empty((0, ), dtype=torch.int32, device='cuda'))
    assert s0.shape == (0, 64) and p0.shape == (0, 64)

    _, _, q2, qw2 = _make_queries(2, 32, seed=703)
    pt = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.int32, device='cuda')
    cl = torch.tensor([100, 50], dtype=torch.int32, device='cuda')

    # K_b = 0
    sk, pk = candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, torch.empty((2, 0), dtype=torch.int32, device='cuda'),
                                            cl)
    assert sk.shape == (2, 0) and pk.shape == (2, 0)

    # max_pages = 0
    cb = torch.tensor([[0, 1], [0, -1]], dtype=torch.int32, device='cuda')
    sp, pp = candidate_fp8_paged_mqa_logits(q2, qw2, cache, torch.empty((2, 0), dtype=torch.int32, device='cuda'), cb,
                                            cl)
    assert sp.shape == (2, 16) and torch.isneginf(sp).all() and (pp == -1).all()

    # max_k_seqlen = 0
    sm, pm = candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl, max_k_seqlen=0)
    assert torch.isneginf(sm).all() and (pm == -1).all()

    # Negative page_table sentinel for an in-bounds block (< cl): no OOB, outputs (-inf, -1).
    pt_bad = torch.tensor([[-999, 1, 2, 3], [0, -1, 2, 3]], dtype=torch.int32, device='cuda')
    cb_bad = torch.tensor([[0, 8], [0, 8]], dtype=torch.int32, device='cuda')
    sb, pb = candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt_bad, cb_bad, torch.tensor([128, 128],
                                                                                         dtype=torch.int32,
                                                                                         device='cuda'))
    torch.cuda.synchronize()
    assert torch.isneginf(sb[0, :8]).all() and (pb[0, :8] == -1).all()
    assert torch.isfinite(sb[0, 8:16]).all() and (pb[0, 8:16] == torch.arange(64, 72, device='cuda')).all()
    assert torch.isfinite(sb[1, :8]).all() and (pb[1, :8] == torch.arange(0, 8, device='cuda')).all()
    assert torch.isneginf(sb[1, 8:16]).all() and (pb[1, 8:16] == -1).all()

    # Invalid argument checks.
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(q2[:, :16, :], qw2[:, :16], cache, pt, cb, cl)
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(q2[:, :, :64], qw2, cache, pt, cb, cl)
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl, candidate_block_size=12)

    # Preallocated out=(out_s, out_p) parity (including non-contiguous row stride with unit last stride).
    out_s_pad = torch.empty((2, 32), dtype=torch.float32, device='cuda')[:, :16]
    out_p_pad = torch.empty((2, 24), dtype=torch.int32, device='cuda')[:, :16]
    got_s, got_p = candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl, out=(out_s_pad, out_p_pad))
    ref_s, ref_p = candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl)
    assert got_s.data_ptr() == out_s_pad.data_ptr() and got_p.data_ptr() == out_p_pad.data_ptr()
    _assert_cand_bitwise_equal(got_s, got_p, ref_s, ref_p)

    # A07 negative validation for candidate_fp8_paged_mqa_logits out & input shapes/strides/devices.
    good_s = torch.empty((2, 16), dtype=torch.float32, device='cuda')
    good_p = torch.empty((2, 16), dtype=torch.int32, device='cuda')
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl, out=(good_s[:, :8], good_p))
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl, out=(good_s.to(torch.bfloat16), good_p))
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl, out=(good_s.cpu(), good_p))
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cb, cl, out=(torch.empty((2, 32), dtype=torch.float32, device='cuda')[:, ::2], good_p))
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl, out=(good_s, good_p.to(torch.int64)))
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cb, cl, out=(good_s, torch.empty((2, 32), dtype=torch.int32, device='cuda')[:, ::2]))
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(q2, qw2[:1], cache, pt, cb, cl)
    with pytest.raises(ValueError):
        candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl[:1])
    # N11: zero/overlapping row strides, overlapping out_scores/out_pos storage, and input aliasing.
    with pytest.raises(ValueError, match='row stride'):
        candidate_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cb, cl, out=(torch.empty((1, 16), dtype=torch.float32, device='cuda').expand(2, 16),
                                             good_p))
    with pytest.raises(ValueError, match='row stride'):
        candidate_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cb, cl,
            out=(good_s, torch.empty((24, ), dtype=torch.int32, device='cuda').as_strided((2, 16), (8, 1))))
    shared_raw = torch.empty((2, 16), dtype=torch.float32, device='cuda')
    with pytest.raises(ValueError, match='overlap'):
        candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl, out=(shared_raw, shared_raw.view(torch.int32)))
    shared_wide = torch.empty((2, 24), dtype=torch.float32, device='cuda')
    with pytest.raises(ValueError, match='overlap'):
        candidate_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cb, cl, out=(shared_wide[:, :16], shared_wide[:, 8:24].view(torch.int32)))
    with pytest.raises(ValueError, match='alias'):
        candidate_fp8_paged_mqa_logits(q2, qw2, cache, pt, cb, cl, out=(qw2[:, :16], good_p))


@requires_sm90
def test_candidate_mqa_cuda_graph_zero_sync():
    epb = 64
    rows = 4
    max_pages = 16
    cache = _make_packed_index_cache(max_pages + 2, epb, seed=801)
    _, _, q_fp8, q_scale_w = _make_queries(rows, 32, seed=802)
    pt = _make_permuted_page_table(rows, max_pages, max_pages + 2, [500] * rows, epb, seed=803)
    cb = torch.randint(0, 64, (rows, 32), dtype=torch.int32, device='cuda')
    cl = torch.tensor([500, 129, 0, 255], dtype=torch.int32, device='cuda')

    # Warmup outside capture.
    for _ in range(2):
        candidate_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cb, cl, is_decoding=True)
    torch.cuda.synchronize()

    with _no_cuda_sync():
        candidate_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cb, cl, is_decoding=True)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            out_s, out_p = candidate_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cb, cl, is_decoding=True)

    # Mutate inputs in-place and replay.
    _, _, q_new, qw_new = _make_queries(rows, 32, seed=809)
    q_fp8.copy_(q_new)
    q_scale_w.copy_(qw_new)
    cb.copy_(torch.randint(-1, 64, (rows, 32), dtype=torch.int32, device='cuda'))
    cl.copy_(torch.tensor([17, 500, 64, 0], dtype=torch.int32, device='cuda'))
    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()

    ref_s, ref_p = candidate_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cb, cl, is_decoding=True)
    _assert_cand_bitwise_equal(out_s, out_p, ref_s, ref_p)


# ---------------------------------------------------------------------------
# 2. r2_fp8_paged_mqa_logits
# ---------------------------------------------------------------------------


@requires_sm90
@pytest.mark.parametrize('rows,max_k,num_heads,is_decoding', [
    (1, 1003, 32, True),   # tiny decode -> pages_per_tile=2
    (2, 1003, 32, True),   # tiny decode -> pages_per_tile=2
    (1, 33000, 32, True),  # tiny decode > 32768 -> pages_per_tile=4
    (8, 1003, 32, True),   # decode -> pages_per_tile=4, tiles_per_cta=1
    (32, 8192, 32, True),  # decode -> pages_per_tile=4, tiles_per_cta=2
    (4, 1003, 64, True),   # decode H=64
    (1, 1003, 32, False),  # prefill split-N
    (16, 1003, 32, False),
    (4, 1003, 64, False),
])
def test_r2_mqa_parity_vs_fp8_index(rows: int, max_k: int, num_heads: int, is_decoding: bool):
    epb = 32
    max_pages = math.ceil(max_k / epb) + 1
    num_pages = max_pages + 8
    cache = _make_packed_index_cache(num_pages, epb, seed=900 + rows + max_k)
    _, _, q_fp8, q_scale_w = _make_queries(rows, num_heads, seed=950 + rows + num_heads)

    edge_cls = [0, 1, 31, 32, 33, 63, 64, 127, 128, 129, max_k]
    cl_list = [edge_cls[r % len(edge_cls)] if rows > 2 else max_k - r * 37 for r in range(rows)]
    cl_list = [max(0, min(c, max_k)) for c in cl_list]
    pt = _make_permuted_page_table(rows, max_pages, num_pages, cl_list, epb, seed=970, fill_sentinel=-999)
    cl_t = torch.tensor(cl_list, dtype=torch.int32, device='cuda')

    sentinel = 1234.5
    out = torch.full((rows, max_k), sentinel, dtype=torch.float32, device='cuda')
    got = r2_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cl_t, max_k, is_decoding=is_decoding, out=out)
    assert got.data_ptr() == out.data_ptr()

    ref = _ref_r2_fp8_index(q_fp8, q_scale_w, cache, pt, cl_t, max_k)
    for r, cl in enumerate(cl_list):
        if cl > 0:
            diff = (got[r, :cl] - ref[r, :cl]).abs().max().item()
            scale = max(1.0, ref[r, :cl].abs().max().item())
            # Hopper FP8 WGMMA (14-bit accumulator) vs non-WGMMA fp8_index (H=32) differs by ~2e-4 rel;
            # H=64 uses WGMMA in both paths and matches within ~1e-6 rel.
            assert diff <= 5e-4 * scale, f'row {r} (cl={cl}) max_diff={diff} (scale={scale})'
        if cl < max_k:
            assert (got[r, cl:] == sentinel).all(), f'row {r} overwrote entries >= cl ({cl})'


@requires_sm90
def test_r2_mqa_parity_vs_fp32_dequant_prod_scale():
    epb = 32
    rows = 4
    max_k = 275
    max_pages = math.ceil(max_k / epb)
    cache = _make_packed_index_cache(max_pages + 4, epb, seed=990)
    _, _, q_fp8, q_scale_w = _make_queries(rows, 32, seed=991)
    q_scale_w = q_scale_w * (HEAD_DIM**-0.5 * 32**-0.5)
    cl_list = [275, 129, 32, 0]
    pt = _make_permuted_page_table(rows, max_pages, max_pages + 4, cl_list, epb, seed=992)
    cl_t = torch.tensor(cl_list, dtype=torch.int32, device='cuda')

    k_vals, k_scales = _get_v4_packed_index_cache_views(cache, HEAD_DIM)
    k_scales_2d = k_scales.squeeze(-1)
    for is_dec in (True, False):
        got = r2_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cl_t, max_k, is_decoding=is_dec)
        for r, cl in enumerate(cl_list):
            if cl == 0:
                continue
            n_p = math.ceil(cl / epb)
            phys = pt[r, :n_p].long()
            k_f32 = k_vals[phys].reshape(-1, HEAD_DIM)[:cl].float()
            ks_f32 = k_scales_2d[phys].reshape(-1)[:cl].float()
            dots = torch.relu(k_f32 @ q_fp8[r].float().T) * q_scale_w[r].unsqueeze(0)
            ref = dots.sum(dim=-1) * ks_f32
            assert (got[r, :cl] - ref).abs().max().item() < 1e-3


@requires_sm90
def test_r2_mqa_edge_cases_and_negative_page_table():
    epb = 32
    cache = _make_packed_index_cache(4, epb, seed=1001)

    _, _, q0, qw0 = _make_queries(0, 32, seed=1002)
    o0 = r2_fp8_paged_mqa_logits(q0, qw0, cache, torch.empty((0, 4), dtype=torch.int32, device='cuda'),
                                 torch.empty((0, ), dtype=torch.int32, device='cuda'), 64)
    assert o0.shape == (0, 64)

    _, _, q2, qw2 = _make_queries(2, 32, seed=1003)
    pt = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.int32, device='cuda')
    cl = torch.tensor([64, 64], dtype=torch.int32, device='cuda')

    om = r2_fp8_paged_mqa_logits(q2, qw2, cache, pt, cl, 0)
    assert om.shape == (2, 0)
    op = r2_fp8_paged_mqa_logits(q2, qw2, cache, torch.empty((2, 0), dtype=torch.int32, device='cuda'), cl, 64)
    assert op.shape == (2, 64)

    # max_k < BLOCK_N and non-contiguous inputs.
    q_nc = q2.permute(2, 1, 0).contiguous().permute(2, 1, 0)
    qw_nc = qw2.t().contiguous().t()
    pt_nc = pt.t().contiguous().t()
    cl_nc = torch.stack([torch.tensor([17, 0], dtype=torch.int32, device='cuda'), cl], dim=1)[:, 0]
    for is_dec in (True, False):
        got = r2_fp8_paged_mqa_logits(q_nc, qw_nc, cache, pt_nc, cl_nc, 17, is_decoding=is_dec)
        ref = _ref_r2_fp8_index(q2, qw2, cache, pt, torch.tensor([17, 0], dtype=torch.int32, device='cuda'), 17)
        scale = max(1.0, ref[0, :17].abs().max().item())
        assert (got[0, :17] - ref[0, :17]).abs().max().item() <= 5e-4 * scale

    # Negative page_table sentinel inside cl: no OOB and those entries stay untouched.
    pt_bad = torch.tensor([[-999, 1], [0, -1]], dtype=torch.int32, device='cuda')
    sentinel = -777.25
    for is_dec in (True, False):
        out = torch.full((2, 64), sentinel, dtype=torch.float32, device='cuda')
        r2_fp8_paged_mqa_logits(q2, qw2, cache, pt_bad, cl, 64, is_decoding=is_dec, out=out)
        torch.cuda.synchronize()
        assert (out[0, :32] == sentinel).all()
        assert (out[1, 32:64] == sentinel).all()
        assert torch.isfinite(out[0, 32:64]).all() and (out[0, 32:64] != sentinel).any()
        assert torch.isfinite(out[1, :32]).all() and (out[1, :32] != sentinel).any()

    # Invalid arguments.
    cache64 = _make_packed_index_cache(2, 64, seed=1004)
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(q2, qw2, cache64, pt, cl, 64)
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(q2[:, :16, :], qw2[:, :16], cache, pt, cl, 64)
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(q2[:, :, :64], qw2, cache, pt, cl, 64)
    # A07 negative validation for r2_fp8_paged_mqa_logits out & input shapes/strides/devices.
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cl, 64, out=torch.empty((2, 32), dtype=torch.float32, device='cuda'))
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cl, 64, out=torch.empty((2, 64), dtype=torch.bfloat16, device='cuda'))
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(q2, qw2, cache, pt, cl, 64, out=torch.empty((2, 64), dtype=torch.float32, device='cpu'))
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cl, 64, out=torch.empty((2, 128), dtype=torch.float32, device='cuda')[:, ::2])
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cl, 64, out=torch.empty((64, 2), dtype=torch.float32, device='cuda').t())
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(q2, qw2[:1], cache, pt, cl, 64)
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(q2, qw2, cache, pt[:1], cl, 64)
    with pytest.raises(ValueError):
        r2_fp8_paged_mqa_logits(q2, qw2, cache, pt, cl[:1], 64)
    # N11: zero/overlapping row strides and input aliasing on r2_fp8_paged_mqa_logits out.
    with pytest.raises(ValueError, match='row stride'):
        r2_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cl, 64, out=torch.empty((1, 64), dtype=torch.float32, device='cuda').expand(2, 64))
    with pytest.raises(ValueError, match='row stride'):
        r2_fp8_paged_mqa_logits(
            q2, qw2, cache, pt, cl, 64,
            out=torch.empty((96, ), dtype=torch.float32, device='cuda').as_strided((2, 64), (32, 1)))
    with pytest.raises(ValueError, match='alias'):
        r2_fp8_paged_mqa_logits(q2, qw2, cache, pt, cl, 32, out=qw2)


@requires_sm90
def test_r2_mqa_cuda_graph_zero_sync():
    epb = 32
    rows = 4
    max_k = 1003
    max_pages = math.ceil(max_k / epb)
    cache = _make_packed_index_cache(max_pages + 4, epb, seed=1101)
    _, _, q_fp8, q_scale_w = _make_queries(rows, 32, seed=1102)
    pt = _make_permuted_page_table(rows, max_pages, max_pages + 4, [max_k] * rows, epb, seed=1103)
    cl = torch.tensor([1003, 33, 0, 256], dtype=torch.int32, device='cuda')
    out = torch.zeros((rows, max_k), dtype=torch.float32, device='cuda')

    for _ in range(2):
        r2_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cl, max_k, is_decoding=True, out=out)
    torch.cuda.synchronize()

    with _no_cuda_sync():
        r2_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cl, max_k, is_decoding=True, out=out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            r2_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cl, max_k, is_decoding=True, out=out)

    _, _, q_new, qw_new = _make_queries(rows, 32, seed=1109)
    q_fp8.copy_(q_new)
    q_scale_w.copy_(qw_new)
    cl.copy_(torch.tensor([128, 1003, 65, 31], dtype=torch.int32, device='cuda'))
    out.zero_()
    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()

    ref = torch.zeros_like(out)
    r2_fp8_paged_mqa_logits(q_fp8, q_scale_w, cache, pt, cl, max_k, is_decoding=True, out=ref)
    for r, c in enumerate(cl.tolist()):
        assert torch.equal(out[r, :c], ref[r, :c])


# ---------------------------------------------------------------------------
# 3. V41IndexerRunner dispatch, head_dim assertion, zero-sync
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('bad_dim', [64, 96, 256])
def test_indexer_runner_rejects_non_128_head_dim(bad_dim: int):
    with pytest.raises(ValueError, match='head_dim == 128'):
        V41IndexerRunner(head_dim=bad_dim)


@requires_sm90
def test_indexer_runner_empty_candidates_returns_neg1():
    cache = _make_packed_index_cache(4, 64, seed=1201)
    q, w, _, _ = _make_queries(2, 32, seed=1202)
    bo = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device='cuda')
    meta = _make_step_meta([1, 1], [100, 80], bo, is_decoding=True)
    runner = V41IndexerRunner(index_topk=16, compress_ratio=1, num_heads=32, uses_candidates=True)
    empty_cb = torch.empty((2, 0), dtype=torch.int32, device='cuda')
    out, cand = runner(q.unsqueeze(1), w.unsqueeze(1), cache, meta, candidate_blocks=empty_cb)
    assert cand is None
    assert out.indices_in_kvcache.shape == (2, 16)
    assert (out.indices_in_kvcache == -1).all()
    assert (out.topk_length == 0).all()


@requires_deep_gemm
def test_indexer_runner_candidate_dispatch_and_parity(monkeypatch: pytest.MonkeyPatch):
    counts = {'cand_mqa': 0, 'gather': 0}
    orig_cand = v41_indexer_mod.candidate_fp8_paged_mqa_logits
    orig_gather = v41_indexer_mod._select_from_candidates

    def _spy_cand(*args, **kwargs):
        counts['cand_mqa'] += 1
        return orig_cand(*args, **kwargs)

    def _spy_gather(*args, **kwargs):
        counts['gather'] += 1
        return orig_gather(*args, **kwargs)

    monkeypatch.setattr(v41_indexer_mod, 'candidate_fp8_paged_mqa_logits', _spy_cand)
    monkeypatch.setattr(v41_indexer_mod, '_select_from_candidates', _spy_gather)

    runner = V41IndexerRunner(index_topk=64, compress_ratio=1, num_heads=32, uses_candidates=True,
                              candidate_topk_blocks=16, candidate_block_size=8)
    k_b = 16  # cand_width = 128

    # (a) Decode below/at threshold: max_k = 128 == cand_width -> deep_gemm + gather.
    cache_s = _make_packed_index_cache(8, 64, seed=1301)
    q2, w2, _, _ = _make_queries(2, 32, seed=1302)
    bo_s = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device='cuda')
    meta_at = _make_step_meta([1, 1], [128, 70], bo_s, is_decoding=True)
    cb_s = torch.arange(k_b, dtype=torch.int32, device='cuda').unsqueeze(0).expand(2, k_b).contiguous()
    counts['cand_mqa'] = counts['gather'] = 0
    runner(q2.unsqueeze(1), w2.unsqueeze(1), cache_s, meta_at, candidate_blocks=cb_s)
    assert counts['cand_mqa'] == 0 and counts['gather'] == 1

    # (b) Decode above threshold: max_k = 256 > cand_width -> candidate WGMMA, matches deep_gemm + gather.
    bo_d = torch.tensor([[7, 5, 3, 1], [6, 4, 2, 0]], dtype=torch.int32, device='cuda')
    meta_above = _make_step_meta([1, 1], [256, 195], bo_d, is_decoding=True)
    cb_d = torch.tensor(
        [list(range(0, 32, 2)), [0, 3, 7, 12, 15, 20, 23, 24, 25, -1, -1, -1, 1, 2, 4, 5]],
        dtype=torch.int32,
        device='cuda',
    )
    counts['cand_mqa'] = counts['gather'] = 0
    out_fast, cand_fast = runner(q2.unsqueeze(1), w2.unsqueeze(1), cache_s, meta_above, candidate_blocks=cb_d)
    assert cand_fast is None and counts['cand_mqa'] == 1 and counts['gather'] == 0

    with monkeypatch.context() as mp:
        mp.setattr(v41_indexer_mod, 'sm90_wgmma_mqa_supported', lambda *a, **kw: False)
        out_ref, _ = runner(q2.unsqueeze(1), w2.unsqueeze(1), cache_s, meta_above, candidate_blocks=cb_d)
    assert torch.equal(out_fast.topk_length, out_ref.topk_length)
    assert torch.equal(out_fast.indices_in_kvcache, out_ref.indices_in_kvcache)

    # (c) Prefill at threshold: max_k = 32768 -> deep_gemm + gather.
    max_pages_l = math.ceil(33000 / 64)
    cache_l = _make_packed_index_cache(max_pages_l + 4, 64, seed=1303)
    bo_32k = torch.arange(512, dtype=torch.int32, device='cuda').unsqueeze(0)
    meta_p32k = _make_step_meta([2], [32768], bo_32k, is_decoding=False)
    cb_p2 = torch.randint(0, 4096, (2, k_b), dtype=torch.int32, device='cuda')
    counts['cand_mqa'] = counts['gather'] = 0
    runner(q2.unsqueeze(0), w2.unsqueeze(0), cache_l, meta_p32k, candidate_blocks=cb_p2)
    assert counts['cand_mqa'] == 0 and counts['gather'] == 1

    # (d) Prefill above threshold: max_k = 33000 -> candidate WGMMA; chunked matches unchunked.
    q4, w4, _, _ = _make_queries(4, 32, seed=1304)
    bo_33k = torch.arange(max_pages_l, dtype=torch.int32, device='cuda').unsqueeze(0)
    meta_p33k = _make_step_meta([4], [33000], bo_33k, is_decoding=False)
    cb_p4 = torch.randint(0, 4125, (4, k_b), dtype=torch.int32, device='cuda')
    counts['cand_mqa'] = counts['gather'] = 0
    out_unchunked, _ = runner(q4.unsqueeze(0), w4.unsqueeze(0), cache_l, meta_p33k, candidate_blocks=cb_p4)
    assert counts['cand_mqa'] == 1 and counts['gather'] == 0

    runner_chunked = V41IndexerRunner(index_topk=64, compress_ratio=1, num_heads=32, uses_candidates=True,
                                      candidate_topk_blocks=16, candidate_block_size=8, max_score_bytes=1024)
    counts['cand_mqa'] = counts['gather'] = 0
    out_chunked, _ = runner_chunked(q4.unsqueeze(0), w4.unsqueeze(0), cache_l, meta_p33k, candidate_blocks=cb_p4)
    assert counts['cand_mqa'] == 2 and counts['gather'] == 0
    assert torch.equal(out_chunked.topk_length, out_unchunked.topk_length)
    assert torch.equal(out_chunked.indices_in_kvcache, out_unchunked.indices_in_kvcache)


@requires_sm90
def test_indexer_runner_r2_dispatch_and_fallback(monkeypatch: pytest.MonkeyPatch):
    counts = {'r2': 0, 'triton': 0}
    orig_r2 = v41_indexer_mod.r2_fp8_paged_mqa_logits
    orig_triton = V41IndexerRunner._score_chunk_triton

    def _spy_r2(*args, **kwargs):
        counts['r2'] += 1
        return orig_r2(*args, **kwargs)

    def _spy_triton(self, *args, **kwargs):
        counts['triton'] += 1
        return orig_triton(self, *args, **kwargs)

    monkeypatch.setattr(v41_indexer_mod, 'r2_fp8_paged_mqa_logits', _spy_r2)
    monkeypatch.setattr(V41IndexerRunner, '_score_chunk_triton', _spy_triton)

    cache = _make_packed_index_cache(8, 32, seed=1401)
    bo = torch.tensor([[3, 1, 2, 0]], dtype=torch.int32, device='cuda')
    meta = _make_step_meta([4], [250], bo, is_decoding=False)

    # H=32 single-chunk -> r2 WGMMA.
    q32, w32, _, _ = _make_queries(4, 32, seed=1402)
    r_32 = V41IndexerRunner(index_topk=32, compress_ratio=2, num_heads=32)
    out_single, _ = r_32(q32.unsqueeze(0), w32.unsqueeze(0), cache, meta)
    assert counts['r2'] == 1 and counts['triton'] == 0

    # H=32 chunked -> r2 WGMMA called multiple times, matches single-chunk.
    r_32c = V41IndexerRunner(index_topk=32, compress_ratio=2, num_heads=32, max_score_bytes=1024)
    counts['r2'] = counts['triton'] = 0
    out_chunk, _ = r_32c(q32.unsqueeze(0), w32.unsqueeze(0), cache, meta)
    assert counts['r2'] == 2 and counts['triton'] == 0
    assert torch.equal(out_chunk.topk_length, out_single.topk_length)
    assert torch.equal(out_chunk.indices_in_kvcache, out_single.indices_in_kvcache)

    # H=16 -> falls back to fp8_index.
    q16, w16, _, _ = _make_queries(4, 16, seed=1403)
    r_16 = V41IndexerRunner(index_topk=32, compress_ratio=2, num_heads=16)
    counts['r2'] = counts['triton'] = 0
    r_16(q16.unsqueeze(0), w16.unsqueeze(0), cache, meta)
    assert counts['r2'] == 0 and counts['triton'] == 1


@requires_sm90
def test_indexer_runner_decode_zero_sync_and_cuda_graph():
    # r=1 candidate consumer above threshold (max_k=256 > cand_width=128).
    cache_r1 = _make_packed_index_cache(8, 64, seed=1501)
    q, w, _, _ = _make_queries(2, 32, seed=1502)
    q_in = q.unsqueeze(1).contiguous()
    w_in = w.unsqueeze(1).contiguous()
    bo = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32, device='cuda')
    meta_r1 = _make_step_meta([1, 1], [256, 200], bo, is_decoding=True)
    cb = torch.arange(16, dtype=torch.int32, device='cuda').unsqueeze(0).expand(2, 16).contiguous()
    runner_r1 = V41IndexerRunner(index_topk=64, compress_ratio=1, num_heads=32, uses_candidates=True,
                                 candidate_topk_blocks=16, candidate_block_size=8)

    for _ in range(2):
        runner_r1(q_in, w_in, cache_r1, meta_r1, candidate_blocks=cb)
    torch.cuda.synchronize()

    with _no_cuda_sync():
        runner_r1(q_in, w_in, cache_r1, meta_r1, candidate_blocks=cb)
    torch.cuda.synchronize()

    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        with _no_cuda_sync():
            out_r1, _ = runner_r1(q_in, w_in, cache_r1, meta_r1, candidate_blocks=cb)

    q_new, w_new, _, _ = _make_queries(2, 32, seed=1503)
    q_in.copy_(q_new.unsqueeze(1))
    w_in.copy_(w_new.unsqueeze(1))
    with _no_cuda_sync():
        g1.replay()
    torch.cuda.synchronize()
    ref_r1, _ = runner_r1(q_in, w_in, cache_r1, meta_r1, candidate_blocks=cb)
    assert torch.equal(out_r1.indices_in_kvcache, ref_r1.indices_in_kvcache)
    assert torch.equal(out_r1.topk_length, ref_r1.topk_length)

    # r=2 decode (H=32 -> r2 WGMMA).
    cache_r2 = _make_packed_index_cache(8, 32, seed=1504)
    meta_r2 = _make_step_meta([1, 1], [256, 180], bo, is_decoding=True)
    runner_r2 = V41IndexerRunner(index_topk=64, compress_ratio=2, num_heads=32)

    for _ in range(2):
        runner_r2(q_in, w_in, cache_r2, meta_r2)
    torch.cuda.synchronize()

    with _no_cuda_sync():
        runner_r2(q_in, w_in, cache_r2, meta_r2)
    torch.cuda.synchronize()

    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        with _no_cuda_sync():
            out_r2, _ = runner_r2(q_in, w_in, cache_r2, meta_r2)

    q_new2, w_new2, _, _ = _make_queries(2, 32, seed=1505)
    q_in.copy_(q_new2.unsqueeze(1))
    w_in.copy_(w_new2.unsqueeze(1))
    with _no_cuda_sync():
        g2.replay()
    torch.cuda.synchronize()
    ref_r2, _ = runner_r2(q_in, w_in, cache_r2, meta_r2)
    assert torch.equal(out_r2.indices_in_kvcache, ref_r2.indices_in_kvcache)
    assert torch.equal(out_r2.topk_length, ref_r2.topk_length)


# ---------------------------------------------------------------------------
# 4. Fused TileLang shifted mHC-5120 & TritonHCPrePostImpl wrapper
# ---------------------------------------------------------------------------


@requires_sm90
def test_can_use_shifted_mhc_5120():
    assert SHIFTED_MHC_5120_MAX_TOKENS == 128
    assert can_use_shifted_mhc_5120(1, 4, 5120, 20, torch.bfloat16, 'cuda')
    assert can_use_shifted_mhc_5120(128, 4, 5120, 20, torch.bfloat16, torch.device('cuda:0'))
    assert not can_use_shifted_mhc_5120(0, 4, 5120, 20, torch.bfloat16, 'cuda')
    assert not can_use_shifted_mhc_5120(129, 4, 5120, 20, torch.bfloat16, 'cuda')
    assert not can_use_shifted_mhc_5120(4, 2, 5120, 20, torch.bfloat16, 'cuda')
    assert not can_use_shifted_mhc_5120(4, 4, 4096, 20, torch.bfloat16, 'cuda')
    assert not can_use_shifted_mhc_5120(4, 4, 5120, 10, torch.bfloat16, 'cuda')
    assert not can_use_shifted_mhc_5120(4, 4, 5120, 20, torch.float16, 'cuda')
    assert not can_use_shifted_mhc_5120(4, 4, 5120, 20, torch.bfloat16, 'cpu')
    assert not can_use_shifted_mhc_5120(4, 4, 5120, 20, torch.bfloat16, None)  # type: ignore[arg-type]


@requires_sm90
@pytest.mark.parametrize('num_tokens', [1, 4, 8, 15, 16, 32, 64, 128])
def test_shifted_mhc_5120_parity(num_tokens: int):
    inputs = _make_mhc_inputs((1, num_tokens), seed=2000 + num_tokens)
    out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw = inputs

    got = shifted_mhc_post_proj_norm(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw,
                                     rms_norm_eps=1e-20, hc_eps=1e-6)
    ref = _ref_shifted_mhc_5120(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw,
                                rms_norm_eps=1e-20, hc_eps=1e-6)

    g_upd, g_norm, g_pre, g_post, g_comb = got
    r_upd, r_norm, r_pre, r_post, r_comb = ref
    assert g_upd.shape == res.shape and g_upd.dtype == torch.bfloat16
    assert g_norm.shape == out.shape and g_norm.dtype == torch.bfloat16
    assert g_pre.shape == prev_pre.shape and g_pre.dtype == torch.float32
    assert g_post.shape == prev_post.shape and g_post.dtype == torch.float32
    assert g_comb.shape == prev_comb.shape and g_comb.dtype == torch.float32

    _assert_bf16_within_1_ulp(g_upd, r_upd, 'updated')
    # Given g_upd, the fused pre_reduce + RMSNorm matches standalone within 1 BF16 ULP.
    # (Comparing against r_norm directly can amplify a 1-ULP updated flip by cancellation
    # when 4 O(1) streams sum near zero, so check both exact-on-g_upd and end-to-end bounds.)
    red_ref = hc_pre_reduce(g_upd, prev_pre, SHIFTED_MHC_5120_HC, out_dtype=torch.bfloat16).float()
    norm_from_g = (red_ref * torch.rsqrt(red_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-20)
                   * nw.float()).to(torch.bfloat16)
    _assert_bf16_within_1_ulp(g_norm, norm_from_g, 'normed(from g_upd)')
    norm_abs = (g_norm.float() - r_norm.float()).abs()
    assert norm_abs.max().item() <= 1e-2
    assert int((norm_abs > 0).sum().item()) <= max(2, int(1e-4 * g_norm.numel()))
    assert norm_abs.mean().item() < 1e-6
    # A single 1-ULP flip in 2.6M updated BF16 values shifts F.linear/Sinkhorn by ~2-8e-6 (else ~1e-7).
    assert (g_pre - r_pre).abs().max().item() <= 1e-5
    assert (g_post - r_post).abs().max().item() <= 1e-5
    assert (g_comb - r_comb).abs().max().item() <= 1e-5


@requires_sm90
def test_shifted_mhc_5120_shapes_3d_weight_and_non_contiguous():
    for lead_shape in ((5, ), (4, 1)):
        inputs = _make_mhc_inputs(lead_shape, seed=2100 + lead_shape[0])
        out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw = inputs
        fn_3d = fn.view(24, SHIFTED_MHC_5120_HC, SHIFTED_MHC_5120_DIM)
        got = shifted_mhc_post_proj_norm(out, res, prev_pre, prev_post, prev_comb, fn_3d, hc_scale, hc_base, nw)
        ref = _ref_shifted_mhc_5120(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw)
        assert got[0].shape == res.shape and got[1].shape == out.shape
        _assert_bf16_within_1_ulp(got[0], ref[0], 'updated')
        _assert_bf16_within_1_ulp(got[1], ref[1], 'normed')
        for g_t, r_t in zip(got[2:], ref[2:]):
            assert (g_t - r_t).abs().max().item() <= 1e-6

    # Non-contiguous inputs match contiguous.
    out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw = _make_mhc_inputs((1, 4), seed=2199)
    res_nc = res.transpose(2, 3).contiguous().transpose(2, 3)
    comb_nc = prev_comb.transpose(-1, -2).contiguous().transpose(-1, -2)
    got_nc = shifted_mhc_post_proj_norm(out, res_nc, prev_pre, prev_post, comb_nc, fn, hc_scale, hc_base, nw)
    got_c = shifted_mhc_post_proj_norm(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw)
    for g_a, g_b in zip(got_nc, got_c):
        assert torch.equal(g_a, g_b)


@requires_sm90
@pytest.mark.parametrize('shape_2d', [True, False])
@pytest.mark.parametrize('fn_3d', [True, False])
@pytest.mark.parametrize('fn_dtype', [torch.float32, torch.bfloat16])
def test_l0_hc_mixes_and_presum_hc_fn(shape_2d: bool, fn_3d: bool, fn_dtype: torch.dtype):
    gen = torch.Generator(device='cuda').manual_seed(2200 + int(shape_2d) + 2 * int(fn_3d))
    hc = SHIFTED_MHC_5120_HC
    dim = SHIFTED_MHC_5120_DIM
    lead = (6, ) if shape_2d else (1, 6)
    h_emb = torch.randn((*lead, dim), generator=gen, dtype=torch.bfloat16, device='cuda') * 0.5
    hc_fn = (torch.randn((24, hc * dim), generator=gen, dtype=torch.float32, device='cuda') * 0.02).to(fn_dtype)
    hc_scale = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32, device='cuda')
    hc_base = torch.randn((24, ), generator=gen, dtype=torch.float32, device='cuda') * 0.1

    fn_in = hc_fn.view(24, hc, dim) if fn_3d else hc_fn
    fn_sum = presum_hc_fn(fn_in, hc_mult=hc)
    assert fn_sum.shape == (24, dim) and fn_sum.dtype == fn_dtype and fn_sum.is_contiguous()

    pre, post, comb = l0_hc_mixes(h_emb, fn_sum, hc_scale, hc_base, rms_norm_eps=1e-20, hc_eps=1e-6)
    assert pre.shape == (*lead, hc) and post.shape == (*lead, hc) and comb.shape == (*lead, hc, hc)

    # Reference over 4x-repeated embeddings.
    x_rep = h_emb.unsqueeze(-2).expand(*lead, hc, dim).reshape(*lead, hc * dim).float()
    mixes_ref = rms_scale(F.linear(x_rep, hc_fn.float()), x_rep, eps=1e-20)
    mixes_ref_3d = mixes_ref.unsqueeze(0) if mixes_ref.ndim == 2 else mixes_ref
    pre_ref, post_ref, comb_ref = hc_split_sinkhorn(
        mixes_ref_3d, hc_scale, hc_base, hc, SHIFTED_MHC_5120_SINKHORN, 1e-6)
    pre_ref = pre_ref.reshape(*lead, hc)
    post_ref = post_ref.reshape(*lead, hc)
    comb_ref = comb_ref.reshape(*lead, hc, hc)
    tol = 1e-6 if fn_dtype == torch.float32 else 1e-3
    assert (pre - pre_ref).abs().max().item() <= tol
    assert (post - post_ref).abs().max().item() <= tol
    assert (comb - comb_ref).abs().max().item() <= tol


@requires_sm90
def test_warmup_and_tilelang_cache_bounded():
    warmup_shifted_mhc_5120('cuda', rms_norm_eps=1e-20, hc_eps=1e-6)
    torch.cuda.synchronize()

    proj_cache = hc5120_mod._tl_shifted_post_proj_reduce._kernel_cache
    fin_cache = hc5120_mod._tl_shifted_finalize_kernel._kernel_cache
    n_proj_before = len(proj_cache)
    n_fin_before = len(fin_cache)
    assert 2 <= n_proj_before <= 4
    assert 1 <= n_fin_before <= 2

    m_values = (1, 2, 4, 7, 15, 16, 32, 64, 128)
    for layer_idx in range(80):
        m = m_values[layer_idx % len(m_values)]
        inputs = _make_mhc_inputs((1, m), seed=2300 + layer_idx)
        shifted_mhc_post_proj_norm(*inputs, rms_norm_eps=1e-20, hc_eps=1e-6)
    torch.cuda.synchronize()

    assert len(proj_cache) == n_proj_before, f'post_proj cache grew: {n_proj_before} -> {len(proj_cache)}'
    assert len(fin_cache) == n_fin_before, f'finalize cache grew: {n_fin_before} -> {len(fin_cache)}'


@requires_sm90
def test_shifted_mhc_5120_backend_wrapper():
    impl = TritonHCPrePostImpl(hc_mult=4, sinkhorn_iters=20, eps=1e-6)
    impl.warmup_shifted_mhc_5120('cuda', rms_norm_eps=1e-20)

    out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw = _make_mhc_inputs((1, 8), seed=2401)
    assert impl.supports_shifted_mhc_5120(res, nw)
    assert not impl.supports_shifted_mhc_5120(out, nw)  # ndim < 3
    assert not impl.supports_shifted_mhc_5120(res, nw.float())  # wrong dtype
    assert not impl.supports_shifted_mhc_5120(res, nw[:4096])  # wrong shape
    assert not impl.supports_shifted_mhc_5120(
        torch.empty((1, 129, 4, 5120), dtype=torch.bfloat16, device='cuda'), nw)
    assert not impl.supports_shifted_mhc_5120(
        torch.empty((1, 8, 4, 4096), dtype=torch.bfloat16, device='cuda'),
        torch.ones(4096, dtype=torch.bfloat16, device='cuda'))
    assert not TritonHCPrePostImpl(hc_mult=2, sinkhorn_iters=20, eps=1e-6).supports_shifted_mhc_5120(res, nw)

    got = impl.shifted_post_proj_norm(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw, 1e-20)
    ref = shifted_mhc_post_proj_norm(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw,
                                     rms_norm_eps=1e-20, hc_eps=1e-6)
    for g_t, r_t in zip(got, ref):
        assert torch.equal(g_t, r_t)


@requires_sm90
@pytest.mark.parametrize('num_tokens', [4, 32])
def test_shifted_mhc_5120_cuda_graph_zero_sync(num_tokens: int):
    warmup_shifted_mhc_5120('cuda', rms_norm_eps=1e-20, hc_eps=1e-6)
    out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw = _make_mhc_inputs(
        (1, num_tokens), seed=2500 + num_tokens)

    for _ in range(2):
        shifted_mhc_post_proj_norm(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw)
    torch.cuda.synchronize()

    with _no_cuda_sync():
        shifted_mhc_post_proj_norm(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        with _no_cuda_sync():
            g_out = shifted_mhc_post_proj_norm(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw)

    n_out, n_res, n_pre, n_post, n_comb, *_ = _make_mhc_inputs((1, num_tokens), seed=2600 + num_tokens)
    out.copy_(n_out)
    res.copy_(n_res)
    prev_pre.copy_(n_pre)
    prev_post.copy_(n_post)
    prev_comb.copy_(n_comb)
    with _no_cuda_sync():
        g.replay()
    torch.cuda.synchronize()

    ref = shifted_mhc_post_proj_norm(out, res, prev_pre, prev_post, prev_comb, fn, hc_scale, hc_base, nw)
    for g_t, r_t in zip(g_out, ref):
        assert torch.equal(g_t, r_t)
