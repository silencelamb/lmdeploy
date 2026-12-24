# Copyright (c) OpenMMLab. All rights reserved.
"""Two-level FP8 sparse indexer for DeepSeek-V4.1.

Differences vs DeepSeek-V4:
  - No Hadamard rotation on Q or K.
  - Supports both ``compress_ratio=1`` (``entries_per_block=64``) and
    ``compress_ratio=2`` (``entries_per_block=32``) under ``V41_BLOCK_SIZE=64``.
  - On SM90, ``deep_gemm 2.5.0`` ``fp8_paged_mqa_logits`` only accepts
    ``block_kv == 64`` (and its ``indices`` kwarg is SM100-only). SM90 therefore
    uses transposed Hopper FP8 WGMMA Triton kernels (``v41_mqa_logits.py``) for
    candidate-only scoring (when ``max_k_seqlen`` exceeds the candidate width in
    decode, or ``> 32768`` in prefill) and for ``entries_per_block == 32``
    (``r=2``), falling back to ``ds_index.fp8_index`` for ``num_heads < 32`` or
    non-SM90 GPUs.
  - Level-1 candidate source (L20) pools causal logits in blocks of 8 via
    ``amax``, force-pins ``last = (compress_lens - 1) // 8`` to ``+inf`` when
    ``compress_lens > 0``, and returns compact ``[T, <=2048]`` ``int32`` block
    IDs (invalid entries marked ``-1``).
  - Level-2 consumers (L24/28/32/36) restrict scoring to the selected candidate
    blocks while still masking out future positions inside a partially filled
    newest block, then emit left-packed top-``index_topk`` logical indices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from lmdeploy.pytorch.backends.cuda.v4_compressor import _get_v4_packed_index_cache_views
from lmdeploy.pytorch.backends.indexer import V4IndexerOutput
from lmdeploy.pytorch.consts import V4_INDEX_SCALE_BYTES
from lmdeploy.pytorch.kernels.cuda.bitonic_topk import bitonic_topk
from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
from lmdeploy.pytorch.kernels.cuda.ds_index import fp8_index
from lmdeploy.pytorch.kernels.cuda.sparse_index_topk import (
    is_sparse_index_topk_supported,
    sparse_index_topk,
)
from lmdeploy.pytorch.kernels.cuda.utils import get_device_props
from lmdeploy.pytorch.kernels.cuda.v41_mqa_logits import (
    candidate_fp8_paged_mqa_logits,
    r2_fp8_paged_mqa_logits,
    sm90_wgmma_mqa_supported,
)

if TYPE_CHECKING:
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata

# Cap transient FP32 score buffers to ~256 MiB per chunk during long prefill.
V41_INDEX_MAX_SCORE_BYTES = 256 * 1024 * 1024
# Prefill crossover where candidate-only WGMMA beats full deep_gemm + gather.
V41_CAND_MQA_PREFILL_MIN_SEQ = 32768

try:
    import deep_gemm as _deep_gemm
except ImportError:
    _deep_gemm = None


def deep_gemm_paged_mqa_supported(device: torch.device | int,
                                  entries_per_block: int,
                                  num_heads: int = 32) -> bool:
    """Return whether ``deep_gemm.fp8_paged_mqa_logits`` supports this shape."""
    if _deep_gemm is None:
        return False
    if num_heads not in (32, 64) or entries_per_block not in (32, 64):
        return False
    if isinstance(device, torch.device):
        if device.type != 'cuda':
            return False
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        dev_idx = device
    cc_major, _ = get_device_props(dev_idx)['compute_capability']
    if entries_per_block == 32:
        # deep_gemm 2.5.0 asserts: block_kv == 64 or (arch_major == 10 and block_kv == 32).
        return cc_major == 10
    return cc_major in (9, 10)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@triton.jit
def _candidate_block_amax_kernel(
    logits_ptr,
    compress_lens_ptr,
    block_scores_ptr,
    stride_l_r,
    stride_bs_r,
    width,
    num_blocks,
    CAND_BLOCK: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Causal per-block max over ``logits`` with last-block ``+inf`` pinning."""
    row = tl.program_id(0).to(tl.int64)
    tile_b = tl.program_id(1)

    cl = tl.load(compress_lens_ptr + row).to(tl.int32)
    cl = tl.minimum(tl.maximum(cl, 0), width)
    last = (cl - 1) // CAND_BLOCK  # valid only when cl > 0

    blk_offs = tile_b * BLOCK_B + tl.arange(0, BLOCK_B)
    blk_valid = blk_offs < num_blocks
    sub_offs = tl.arange(0, CAND_BLOCK)

    pos = blk_offs[:, None] * CAND_BLOCK + sub_offs[None, :]
    in_bounds = blk_valid[:, None] & (pos < cl) & (pos < width)
    safe_pos = tl.where(in_bounds, pos, 0)
    vals = tl.load(logits_ptr + row * stride_l_r + safe_pos, mask=in_bounds, other=float('-inf')).to(tl.float32)

    scores = tl.max(vals, axis=1)
    is_last = (cl > 0) & (blk_offs == last)
    scores = tl.where(is_last, float('inf'), scores)
    tl.store(block_scores_ptr + row * stride_bs_r + blk_offs, scores, mask=blk_valid)


@triton.jit
def _gather_candidate_scores_kernel(
    scores_ptr,
    cand_blocks_ptr,
    compress_lens_ptr,
    out_scores_ptr,
    out_pos_ptr,
    stride_s_r,
    stride_cb_r,
    stride_cb_k: tl.constexpr,
    stride_os_r,
    stride_op_r,
    width,
    num_cand_blocks,
    CAND_BLOCK: tl.constexpr,
    BLOCK_KB: tl.constexpr,
):
    """Gather candidate-block logits with strict ``pos < compress_lens`` mask."""
    row = tl.program_id(0).to(tl.int64)
    tile_kb = tl.program_id(1)

    cl = tl.load(compress_lens_ptr + row).to(tl.int32)
    cl = tl.minimum(tl.maximum(cl, 0), width)

    kb_offs = tile_kb * BLOCK_KB + tl.arange(0, BLOCK_KB)
    kb_valid = kb_offs < num_cand_blocks
    blk = tl.load(cand_blocks_ptr + row * stride_cb_r + kb_offs * stride_cb_k, mask=kb_valid, other=-1).to(tl.int32)

    sub_offs = tl.arange(0, CAND_BLOCK)
    pos = blk[:, None] * CAND_BLOCK + sub_offs[None, :]
    valid = kb_valid[:, None] & (blk[:, None] >= 0) & (pos < cl) & (pos < width)
    safe_pos = tl.where(valid, pos, 0)

    vals = tl.load(scores_ptr + row * stride_s_r + safe_pos, mask=valid, other=float('-inf')).to(tl.float32)
    out_cols = kb_offs[:, None] * CAND_BLOCK + sub_offs[None, :]
    out_mask = kb_valid[:, None]
    tl.store(out_scores_ptr + row * stride_os_r + out_cols, tl.where(valid, vals, float('-inf')), mask=out_mask)
    tl.store(out_pos_ptr + row * stride_op_r + out_cols, tl.where(valid, pos, -1).to(tl.int32), mask=out_mask)


def _normalize_compress_lens(compress_lens: torch.Tensor | int,
                             leading_shape: tuple[int, ...],
                             device: torch.device) -> torch.Tensor:
    """Broadcast ``compress_lens`` to a contiguous 1D ``int32`` tensor."""
    n_rows = 1
    for dim in leading_shape:
        n_rows *= dim
    if isinstance(compress_lens, int):
        return torch.full((n_rows, ), compress_lens, dtype=torch.int32, device=device)
    cl = compress_lens.to(device=device, dtype=torch.int32)
    if cl.ndim == 0:
        return cl.expand(n_rows).contiguous()
    if cl.ndim == len(leading_shape) + 1 and cl.size(-1) == 1:
        cl = cl.squeeze(-1)
    if tuple(cl.shape) != leading_shape:
        cl = torch.broadcast_to(cl, leading_shape)
    return cl.reshape(n_rows).contiguous()


def select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens: torch.Tensor | int,
    topk_blocks: int = 2048,
    block_size: int = 8,
    *,
    deterministic: bool = False,
) -> torch.Tensor:
    """Select level-1 candidate block indices with newest-block pinning.

    Pools causal logits in chunks of ``block_size`` via ``amax`` (padding with
    ``-inf`` and masking positions ``>= compress_lens``), force-pins the block
    ``last = (compress_lens - 1) // block_size`` to ``+inf`` when
    ``compress_lens > 0``, takes ``topk(min(topk_blocks, num_blocks))``, and
    replaces ``-inf`` picks with ``-1``.

    Args:
        logits: ``[..., width]`` score tensor.
        compress_lens: Per-row visible compressed length (int, scalar tensor,
            ``[...]``, or ``[..., 1]``).
        topk_blocks: Maximum number of candidate blocks per row.
        block_size: Number of compressed entries per candidate block (8).

    Returns:
        ``[..., min(topk_blocks, ceil(width / block_size))]`` ``int32`` tensor
        of block indices, with unreachable/dropped entries set to ``-1``.
    """
    if block_size <= 0:
        raise ValueError(f'block_size must be positive, got {block_size}.')
    leading = tuple(logits.shape[:-1])
    width = logits.size(-1)
    num_blocks = (width + block_size - 1) // block_size
    k = min(topk_blocks, num_blocks)
    if k <= 0 or logits.numel() == 0:
        return torch.empty((*leading, max(k, 0)), dtype=torch.int32, device=logits.device)

    logits_2d = logits.reshape(-1, width)
    if logits_2d.stride(-1) != 1:
        logits_2d = logits_2d.contiguous()
    n_rows = logits_2d.size(0)
    cl = _normalize_compress_lens(compress_lens, leading, logits.device).clamp(min=0, max=width)

    if logits_2d.is_cuda and _is_power_of_two(block_size) and block_size <= 64:
        block_scores = torch.empty((n_rows, num_blocks), dtype=torch.float32, device=logits.device)
        block_b = 128
        _candidate_block_amax_kernel[(n_rows, triton.cdiv(num_blocks, block_b))](
            logits_2d,
            cl,
            block_scores,
            logits_2d.stride(0),
            block_scores.stride(0),
            width,
            num_blocks,
            CAND_BLOCK=block_size,
            BLOCK_B=block_b,
            num_warps=4,
        )
    else:
        pad = (-width) % block_size
        padded = F.pad(logits_2d.float(), (0, pad), value=float('-inf'))
        pos = torch.arange(num_blocks * block_size, device=logits.device).unsqueeze(0)
        padded = padded.masked_fill(pos >= cl.unsqueeze(1), float('-inf'))
        block_scores = padded.view(n_rows, num_blocks, block_size).amax(dim=-1)
        last = torch.div(cl - 1, block_size, rounding_mode='floor')
        blk_idx = torch.arange(num_blocks, device=logits.device).unsqueeze(0)
        block_scores = block_scores.masked_fill(
            (cl > 0).unsqueeze(1) & (blk_idx == last.unsqueeze(1)), float('inf'))

    if num_blocks <= topk_blocks:
        blk_ids = torch.arange(num_blocks, dtype=torch.int32, device=logits.device).unsqueeze(0)
        selected = torch.where(block_scores > float('-inf'), blk_ids, -1)
    elif block_scores.is_cuda and is_sparse_index_topk_supported(k):
        ones_q = torch.ones((n_rows, ), dtype=torch.int32, device=logits.device)
        full_lens = torch.full((n_rows, ), num_blocks, dtype=torch.int32, device=logits.device)
        top_idx = sparse_index_topk(
            block_scores, ones_q, full_lens, k=k, fill=-1, descending=True, deterministic=deterministic)
        top_vals = block_scores.gather(1, top_idx.clamp_min(0).to(torch.long))
        selected = torch.where((top_idx >= 0) & (top_vals > float('-inf')), top_idx, -1)
    else:
        top = block_scores.topk(k, dim=-1)
        selected = torch.where(top.values > float('-inf'), top.indices.to(torch.int32), -1)
    return selected.reshape(*leading, k)


def _select_topk_left_packed(
    scores: torch.Tensor,
    row_seqlens: torch.Tensor,
    k: int,
    ones_q: torch.Tensor,
    prefer_torch: bool = False,
    deterministic: bool = False,
) -> torch.Tensor:
    """Select ``k`` highest-scoring column indices per row, left-packed."""
    n_rows, width = scores.shape
    if not prefer_torch and is_sparse_index_topk_supported(k) and scores.dtype == torch.float32:
        return sparse_index_topk(
            scores, ones_q, row_seqlens, k=k, fill=-1, descending=True, deterministic=deterministic)
    if not prefer_torch and _is_power_of_two(k) and k <= 2048:
        # bitonic_topk assumes matching row strides between scores, tmp_scores,
        # and tmp_ids (deep_gemm returns padded row strides when width % 64 != 0).
        scores_contig = scores if scores.is_contiguous() else scores.contiguous()
        return bitonic_topk(scores_contig, ones_q, row_seqlens, k=k, fill=-1, descending=True, sorted=True,
                            threshold=float('-inf'))

    # General exact fallback (e.g. non-power-of-two k or sorting when width <= k).
    k_eff = min(k, width)
    pos = torch.arange(width, device=scores.device, dtype=torch.int32).unsqueeze(0)
    masked = scores.masked_fill(pos >= row_seqlens.unsqueeze(1), float('-inf'))
    top = masked.topk(k_eff, dim=-1, largest=True, sorted=True)
    idx = torch.where(top.values > float('-inf'), top.indices.to(torch.int32), -1)
    if k_eff < k:
        pad = torch.full((n_rows, k - k_eff), -1, dtype=torch.int32, device=scores.device)
        idx = torch.cat([idx, pad], dim=-1)
    return idx


def _topk_from_gathered_candidates(
    cand_scores: torch.Tensor,
    cand_pos: torch.Tensor,
    index_topk: int,
    ones_q: torch.Tensor,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select left-packed top-``index_topk`` logical indices from gathered
    candidate ``(scores, pos)`` pairs."""
    n_rows, cand_width = cand_scores.shape
    full_lens = torch.full((n_rows, ), cand_width, dtype=torch.int32, device=cand_scores.device)
    # When cand_width <= index_topk, sparse_index_topk emits 0..cand_width-1 in
    # order without skipping -inf slots from partially filled blocks; use sorted
    # torch.topk in that small regime so valid entries stay strictly left-packed.
    local_topk = _select_topk_left_packed(
        cand_scores,
        full_lens,
        index_topk,
        ones_q,
        prefer_torch=(cand_width <= index_topk),
        deterministic=deterministic,
    )
    valid_local = local_topk >= 0
    mapped = cand_pos.gather(1, local_topk.clamp_min(0).to(torch.long))
    mapped = torch.where(valid_local, mapped, -1)
    if deterministic and cand_width > index_topk:
        # Deterministic sparse_index_topk emits selected slots in ascending
        # column order, which can interleave -1 slots from partially filled or
        # padded candidate blocks before valid entries when valid_count < k.
        pack_order = (mapped < 0).to(torch.int8).argsort(dim=-1, stable=True)
        mapped = mapped.gather(1, pack_order)
    topk_len = (mapped >= 0).sum(dim=-1, dtype=torch.int32)
    return mapped, topk_len


def _select_from_candidates(
    scores: torch.Tensor,
    cand_blocks: torch.Tensor,
    compress_lens: torch.Tensor,
    index_topk: int,
    block_size: int,
    ones_q: torch.Tensor,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather candidate-block scores, mask future entries, return left-packed
    top-``index_topk`` logical indices and valid counts."""
    n_rows, width = scores.shape
    num_cb = cand_blocks.size(1)
    cand_width = num_cb * block_size
    if cand_width == 0:
        return (
            torch.full((n_rows, index_topk), -1, dtype=torch.int32, device=scores.device),
            torch.zeros((n_rows, ), dtype=torch.int32, device=scores.device),
        )

    if scores.is_cuda and _is_power_of_two(block_size) and block_size <= 64:
        cand_scores = torch.empty((n_rows, cand_width), dtype=torch.float32, device=scores.device)
        cand_pos = torch.empty((n_rows, cand_width), dtype=torch.int32, device=scores.device)
        block_kb = 64
        _gather_candidate_scores_kernel[(n_rows, triton.cdiv(num_cb, block_kb))](
            scores,
            cand_blocks,
            compress_lens,
            cand_scores,
            cand_pos,
            scores.stride(0),
            cand_blocks.stride(0),
            cand_blocks.stride(1),
            cand_scores.stride(0),
            cand_pos.stride(0),
            width,
            num_cb,
            CAND_BLOCK=block_size,
            BLOCK_KB=block_kb,
            num_warps=4,
        )
    else:
        sub = torch.arange(block_size, device=scores.device, dtype=torch.int32).view(1, 1, block_size)
        pos = (cand_blocks.to(torch.int32).unsqueeze(-1) * block_size + sub).reshape(n_rows, cand_width)
        blk_valid = cand_blocks.unsqueeze(-1).expand(n_rows, num_cb, block_size).reshape(n_rows, cand_width) >= 0
        cl = compress_lens.clamp(min=0, max=width).unsqueeze(1)
        valid = blk_valid & (pos < cl) & (pos < width)
        safe_pos = pos.clamp(min=0, max=max(width - 1, 0)).to(torch.long)
        gathered = scores.gather(1, safe_pos)
        cand_scores = torch.where(valid, gathered, float('-inf'))
        cand_pos = torch.where(valid, pos, -1)

    return _topk_from_gathered_candidates(
        cand_scores, cand_pos, index_topk, ones_q, deterministic=deterministic)


class V41IndexerRunner:
    """DeepSeek-V4.1 FP8 paged indexer (no Hadamard rotation, two-level)."""

    def __init__(
        self,
        index_topk: int = 512,
        compress_ratio: int = 1,
        num_heads: int = 32,
        head_dim: int = 128,
        is_candidate_source: bool = False,
        uses_candidates: bool = False,
        candidate_topk_blocks: int = 2048,
        candidate_block_size: int = 8,
        max_score_bytes: int = V41_INDEX_MAX_SCORE_BYTES,
        deterministic: bool = False,
    ) -> None:
        if compress_ratio not in (1, 2):
            raise ValueError(f'V41IndexerRunner supports compress_ratio in (1, 2), got {compress_ratio}.')
        if is_candidate_source and uses_candidates:
            raise ValueError('An indexer layer cannot be both is_candidate_source and uses_candidates.')
        if head_dim != 128:
            raise ValueError(f'V41IndexerRunner requires head_dim == 128, got {head_dim}.')
        self.index_topk = index_topk
        self.compress_ratio = compress_ratio
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.is_candidate_source = is_candidate_source
        self.uses_candidates = uses_candidates
        self.candidate_topk_blocks = candidate_topk_blocks
        self.candidate_block_size = candidate_block_size
        self.max_score_bytes = max_score_bytes
        self.deterministic = bool(deterministic)

    def _score_chunk_triton(
        self,
        q_fp8: torch.Tensor,
        q_scale_w: torch.Tensor,
        k_vals: torch.Tensor,
        k_scales: torch.Tensor,
        topk_seqlens: torch.Tensor,
        block_offsets: torch.Tensor,
        cu_q_rows: torch.Tensor,
        max_k_seqlen: int,
    ) -> torch.Tensor:
        num_heads = q_fp8.size(1)
        pad_h = max(16, triton.next_power_of_2(num_heads))
        if pad_h != num_heads:
            q_in = torch.zeros((q_fp8.size(0), pad_h, q_fp8.size(2)), dtype=q_fp8.dtype, device=q_fp8.device)
            q_in[:, :num_heads, :].copy_(q_fp8)
            w_in = torch.zeros((q_scale_w.size(0), pad_h), dtype=q_scale_w.dtype, device=q_scale_w.device)
            w_in[:, :num_heads].copy_(q_scale_w)
        else:
            q_in = q_fp8
            w_in = q_scale_w
        return fp8_index(
            q_in,
            w_in,
            k_vals,
            k_scales,
            cu_q_rows,
            topk_seqlens,
            block_offsets,
            max_q_seqlen=1,
            max_k_seqlen=max_k_seqlen,
            causal=False,
        )

    def forward(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        meta: V41AttentionMetadata,
        candidate_blocks: torch.Tensor | None = None,
    ) -> tuple[V4IndexerOutput, torch.Tensor | None]:
        """Run DeepSeek-V4.1 index scoring and top-k selection.

        Args:
            q: ``[1, T, H, D]`` (or ``[B, 1, H, D]``) post-RoPE query tensor.
            weights: ``[1, T, H]`` (or ``[B, 1, H]`` / ``[T, H]``) head weights.
            index_k_cache: ``[num_blocks, entries_per_block, 1, D + 4]``
                packed ``uint8`` FP8 index-K cache (132 B for ``D = 128``).
            meta: ``V41AttentionMetadata`` for the current step.
            candidate_blocks: ``[T, K_b]`` ``int32`` level-1 candidate block IDs
                (required when ``uses_candidates=True``).

        Returns:
            ``(V4IndexerOutput(indices_in_kvcache, topk_length), candidates)``
            where ``candidates`` is ``[T, <=candidate_topk_blocks]`` ``int32``
            when ``is_candidate_source=True`` else ``None``.
        """
        if index_k_cache.dtype != torch.uint8:
            raise TypeError(f'V41IndexerRunner requires packed uint8 index_k_cache, got {index_k_cache.dtype}.')
        if index_k_cache.size(-1) != self.head_dim + V4_INDEX_SCALE_BYTES:
            raise ValueError(f'Expected index_k_cache last dim {self.head_dim + V4_INDEX_SCALE_BYTES}, '
                             f'got {index_k_cache.size(-1)}.')

        q_3d = q.flatten(0, 1) if q.dim() == 4 else q
        total_tokens, num_heads, head_dim = q_3d.shape
        device = q_3d.device
        if num_heads != self.num_heads or head_dim != self.head_dim:
            raise ValueError(f'Expected q heads/dim ({self.num_heads}, {self.head_dim}), '
                             f'got ({num_heads}, {head_dim}).')

        score_meta = meta.get_ratio_meta(self.compress_ratio).index_score_meta
        if score_meta is None:
            raise RuntimeError(f'Missing index_score_meta for compress_ratio={self.compress_ratio}.')
        max_k_seqlen = score_meta.max_k_seqlen or 0

        cand_cap = self.candidate_topk_blocks * self.candidate_block_size
        skip_candidates = max_k_seqlen <= cand_cap

        if self.uses_candidates:
            if candidate_blocks is None:
                if not skip_candidates:
                    raise ValueError('candidate_blocks is required when uses_candidates=True.')
                cand_2d = None
            else:
                cand_2d = candidate_blocks.flatten(0, 1) if candidate_blocks.dim() == 3 else candidate_blocks
        else:
            cand_2d = None

        if (total_tokens == 0 or max_k_seqlen == 0 or score_meta.block_offsets.size(1) == 0
                or (cand_2d is not None and cand_2d.size(1) == 0)):
            out_idx = torch.full((total_tokens, self.index_topk), -1, dtype=torch.int32, device=device)
            out_len = torch.zeros((total_tokens, ), dtype=torch.int32, device=device)
            out_cand = (torch.empty((total_tokens, 0), dtype=torch.int32, device=device)
                        if (self.is_candidate_source and not skip_candidates) else None)
            return V4IndexerOutput(indices_in_kvcache=out_idx, topk_length=out_len), out_cand

        weights_2d = weights.reshape(total_tokens, num_heads)
        q_2d = q_3d.reshape(total_tokens, num_heads * head_dim)
        q_fp8, q_scale_2d = quant_fp8(q_2d, group_size=128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0')
        q_fp8_3d = q_fp8.view(total_tokens, num_heads, head_dim)
        q_scale = q_scale_2d.view(total_tokens, num_heads)
        q_scale_weighted = q_scale * weights_2d.to(torch.float32)

        entries_per_block = index_k_cache.size(1)
        topk_seqlens = score_meta.topk_seqlens
        context_lens_2d = score_meta.context_lens
        page_table = score_meta.block_offsets
        wgmma_ok = sm90_wgmma_mqa_supported(device, head_dim, num_heads)

        cached_ones = (meta.decode_ones
                       if (meta.is_decoding and meta.decode_ones is not None
                           and meta.decode_ones.numel() == total_tokens) else None)

        # Candidate-only Hopper FP8 WGMMA fast path (bypasses full deep_gemm + gather).
        # Uses strictly host-side Python ints (zero CUDA syncs in decode).
        if (cand_2d is not None and wgmma_ok and self.candidate_block_size == 8
                and entries_per_block % self.candidate_block_size == 0):
            cand_width = cand_2d.size(1) * self.candidate_block_size
            use_cand_mqa = (max_k_seqlen > cand_width if meta.is_decoding
                            else (max_k_seqlen > V41_CAND_MQA_PREFILL_MIN_SEQ and max_k_seqlen > cand_width))
            if use_cand_mqa:
                cand_chunk = max(1, min(total_tokens, self.max_score_bytes // (cand_width * 4)))
                if cand_chunk >= total_tokens:
                    cand_scores, cand_pos = candidate_fp8_paged_mqa_logits(
                        q_fp8_3d, q_scale_weighted, index_k_cache, page_table, cand_2d, topk_seqlens,
                        candidate_block_size=self.candidate_block_size, is_decoding=meta.is_decoding,
                        max_k_seqlen=max_k_seqlen)
                    ones_q = (cached_ones if cached_ones is not None
                              else torch.ones((total_tokens, ), dtype=torch.int32, device=device))
                    topk_idx, topk_len = _topk_from_gathered_candidates(
                        cand_scores, cand_pos, self.index_topk, ones_q, deterministic=self.deterministic)
                    return V4IndexerOutput(indices_in_kvcache=topk_idx, topk_length=topk_len), None

                out_idx = torch.empty((total_tokens, self.index_topk), dtype=torch.int32, device=device)
                out_len = torch.empty((total_tokens, ), dtype=torch.int32, device=device)
                base_ones = torch.ones((cand_chunk, ), dtype=torch.int32, device=device)
                for start in range(0, total_tokens, cand_chunk):
                    end = min(start + cand_chunk, total_tokens)
                    cand_scores, cand_pos = candidate_fp8_paged_mqa_logits(
                        q_fp8_3d[start:end], q_scale_weighted[start:end], index_k_cache,
                        page_table[start:end], cand_2d[start:end], topk_seqlens[start:end],
                        candidate_block_size=self.candidate_block_size, is_decoding=meta.is_decoding,
                        max_k_seqlen=max_k_seqlen)
                    idx_c, len_c = _topk_from_gathered_candidates(
                        cand_scores,
                        cand_pos,
                        self.index_topk,
                        base_ones[:end - start],
                        deterministic=self.deterministic,
                    )
                    out_idx[start:end] = idx_c
                    out_len[start:end] = len_c
                return V4IndexerOutput(indices_in_kvcache=out_idx, topk_length=out_len), None

        use_deep_gemm = deep_gemm_paged_mqa_supported(device, entries_per_block, num_heads)
        use_r2_wgmma = (not use_deep_gemm) and entries_per_block == 32 and wgmma_ok
        if not use_deep_gemm and not use_r2_wgmma:
            k_vals, k_scales = _get_v4_packed_index_cache_views(index_k_cache, head_dim)
            k_scales_2d = k_scales.squeeze(-1)
        else:
            k_vals = k_scales_2d = None

        row_bytes = max_k_seqlen * 4
        chunk_size = max(1, min(total_tokens, self.max_score_bytes // row_bytes))
        num_cand_blocks = min(
            self.candidate_topk_blocks,
            (max_k_seqlen + self.candidate_block_size - 1) // self.candidate_block_size,
        )

        # Single-chunk fast path (always taken for decode and short/medium prefill).
        if chunk_size >= total_tokens:
            ones_q = (cached_ones if cached_ones is not None
                      else torch.ones((total_tokens, ), dtype=torch.int32, device=device))
            if use_deep_gemm:
                sched_meta = score_meta.schedule_metadata
                if sched_meta is None:
                    sched_meta = _deep_gemm.get_paged_mqa_logits_metadata(
                        context_lens_2d, entries_per_block, _deep_gemm.get_num_sms())
                    score_meta.schedule_metadata = sched_meta
                scores = _deep_gemm.fp8_paged_mqa_logits(
                    q_fp8_3d.unsqueeze(1),
                    index_k_cache,
                    q_scale_weighted,
                    context_lens_2d,
                    page_table,
                    sched_meta,
                    max_k_seqlen,
                    False,
                )
            elif use_r2_wgmma:
                scores = r2_fp8_paged_mqa_logits(
                    q_fp8_3d, q_scale_weighted, index_k_cache, page_table, topk_seqlens,
                    max_k_seqlen, is_decoding=meta.is_decoding)
            else:
                cu_q_rows = (meta.cu_q_seqlens if meta.is_decoding and meta.cu_q_seqlens.dtype == torch.int32
                             else torch.arange(total_tokens + 1, dtype=torch.int32, device=device))
                scores = self._score_chunk_triton(
                    q_fp8_3d, q_scale_weighted, k_vals, k_scales_2d,
                    topk_seqlens, page_table, cu_q_rows, max_k_seqlen)

            out_cand = None
            if self.is_candidate_source and not skip_candidates:
                out_cand = select_candidate_blocks(
                    scores,
                    topk_seqlens,
                    self.candidate_topk_blocks,
                    self.candidate_block_size,
                    deterministic=self.deterministic,
                )

            if cand_2d is not None:
                topk_idx, topk_len = _select_from_candidates(
                    scores,
                    cand_2d,
                    topk_seqlens,
                    self.index_topk,
                    self.candidate_block_size,
                    ones_q,
                    deterministic=self.deterministic,
                )
            else:
                topk_idx = _select_topk_left_packed(
                    scores,
                    topk_seqlens,
                    self.index_topk,
                    ones_q,
                    deterministic=self.deterministic,
                )
                topk_len = topk_seqlens.clamp(max=min(self.index_topk, max_k_seqlen))
            return V4IndexerOutput(indices_in_kvcache=topk_idx, topk_length=topk_len), out_cand

        # Chunked path to bound transient [chunk_size, max_k_seqlen] FP32 logits.
        out_idx = torch.empty((total_tokens, self.index_topk), dtype=torch.int32, device=device)
        out_len = torch.empty((total_tokens, ), dtype=torch.int32, device=device)
        emit_cand = self.is_candidate_source and not skip_candidates
        out_cand = (torch.empty((total_tokens, num_cand_blocks), dtype=torch.int32, device=device)
                    if emit_cand else None)

        chunk_scheds = getattr(score_meta, 'chunk_schedule_metadata', None)
        if use_deep_gemm and (chunk_scheds is None or getattr(score_meta, 'chunk_size', None) != chunk_size):
            chunk_scheds = []
            num_sms = _deep_gemm.get_num_sms()
            for start in range(0, total_tokens, chunk_size):
                end = min(start + chunk_size, total_tokens)
                chunk_scheds.append(
                    _deep_gemm.get_paged_mqa_logits_metadata(
                        context_lens_2d[start:end], entries_per_block, num_sms))
            score_meta.chunk_schedule_metadata = chunk_scheds
            score_meta.chunk_size = chunk_size

        base_ones = torch.ones((chunk_size, ), dtype=torch.int32, device=device)
        base_cu_q = (None if (use_deep_gemm or use_r2_wgmma)
                     else torch.arange(chunk_size + 1, dtype=torch.int32, device=device))

        for chunk_i, start in enumerate(range(0, total_tokens, chunk_size)):
            end = min(start + chunk_size, total_tokens)
            cur = end - start
            sl_c = topk_seqlens[start:end]
            bo_c = page_table[start:end]
            ones_c = base_ones[:cur]

            if use_deep_gemm:
                scores = _deep_gemm.fp8_paged_mqa_logits(
                    q_fp8_3d[start:end].unsqueeze(1),
                    index_k_cache,
                    q_scale_weighted[start:end],
                    context_lens_2d[start:end],
                    bo_c,
                    chunk_scheds[chunk_i],
                    max_k_seqlen,
                    False,
                )
            elif use_r2_wgmma:
                scores = r2_fp8_paged_mqa_logits(
                    q_fp8_3d[start:end], q_scale_weighted[start:end], index_k_cache,
                    bo_c, sl_c, max_k_seqlen, is_decoding=meta.is_decoding)
            else:
                scores = self._score_chunk_triton(
                    q_fp8_3d[start:end], q_scale_weighted[start:end], k_vals, k_scales_2d,
                    sl_c, bo_c, base_cu_q[:cur + 1], max_k_seqlen)

            if emit_cand:
                out_cand[start:end] = select_candidate_blocks(
                    scores,
                    sl_c,
                    self.candidate_topk_blocks,
                    self.candidate_block_size,
                    deterministic=self.deterministic,
                )

            if cand_2d is not None:
                idx_c, len_c = _select_from_candidates(
                    scores,
                    cand_2d[start:end],
                    sl_c,
                    self.index_topk,
                    self.candidate_block_size,
                    ones_c,
                    deterministic=self.deterministic,
                )
            else:
                idx_c = _select_topk_left_packed(
                    scores,
                    sl_c,
                    self.index_topk,
                    ones_c,
                    deterministic=self.deterministic,
                )
                len_c = sl_c.clamp(max=min(self.index_topk, max_k_seqlen))
            out_idx[start:end] = idx_c
            out_len[start:end] = len_c

        return V4IndexerOutput(indices_in_kvcache=out_idx, topk_length=out_len), out_cand

    __call__ = forward
