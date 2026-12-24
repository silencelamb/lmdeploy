# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA FlashMLA attention metadata and runner for DeepSeek-V4.1.

Reuses the existing 584 B V4 FP8 layout and Triton helpers
(``pack_window_tokens_fp8``, ``flatten_v4_kv``, ``build_*_sparse_indices``)
with DeepSeek-V4.1's compression ratios ``(0, 1, 2)`` and ``block_size = 64``
(``entries_per_block = 64`` for ``r = 1``, ``32`` for ``r = 2``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl

from lmdeploy.pytorch.backends.attention import V4AttentionMetadata
from lmdeploy.pytorch.backends.cuda.attention.v4 import (
    _V4DecodeCompressMeta,
    _V4DecodeWindowMeta,
    _V4IndexScoreMeta,
    _V4PrefillRatioMeta,
    _V4PrefillSharedMeta,
    _V4PrefillWindowMeta,
    _V4RatioMeta,
)
from lmdeploy.pytorch.backends.cuda.attention.v4_utils import build_prefill_token_meta
from lmdeploy.pytorch.backends.indexer import V4IndexerOutput
from lmdeploy.pytorch.kernels.cuda.v4_sparse_indices import (
    build_decode_compressed_sparse_indices,
    build_decode_prefix_compressed_sparse_indices,
    build_decode_window_sparse_indices,
    build_prefill_sparse_indices,
)
from lmdeploy.pytorch.kernels.cuda.v41_indexer import (
    V41_INDEX_MAX_SCORE_BYTES,
    deep_gemm_paged_mqa_supported,
)


@dataclass
class V41IndexScoreMeta(_V4IndexScoreMeta):
    """Per-ratio index-score metadata with optional cached chunk schedules."""

    entries_per_block: int = 0
    chunk_schedule_metadata: list | None = None
    chunk_size: int | None = None


@dataclass
class V41AttentionMetadata(V4AttentionMetadata):
    """Step-level DeepSeek-V4.1 attention metadata shared across all layers."""

    decode_window: _V4DecodeWindowMeta | None = None
    prefill_window: _V4PrefillWindowMeta | None = None
    prefill_shared: _V4PrefillSharedMeta | None = None
    ratio_meta: dict[int, _V4RatioMeta] = field(default_factory=dict)
    kv_floor: torch.Tensor | None = None
    sum_q_seqlen: int | None = None
    decode_ones: torch.Tensor | None = None
    decode_comp_cache: dict[tuple[int, int], tuple[V4IndexerOutput, torch.Tensor, torch.Tensor]] = field(
        default_factory=dict)

    def get_ratio_meta(self, ratio: int) -> _V4RatioMeta:
        ratio_meta = self.ratio_meta.get(ratio)
        if ratio_meta is None:
            ratio_meta = _V4RatioMeta()
            self.ratio_meta[ratio] = ratio_meta
        return ratio_meta

    @classmethod
    def from_step_context(
        cls,
        attn_metadata,
        step_ctx,
        window_size: int = 128,
        slot: torch.Tensor | None = None,
    ) -> V41AttentionMetadata:
        """Precompute metadata for ``ratio in (0, 1, 2)`` once per step.

        Uses ``step_ctx.is_decoding`` explicitly so 1-token prefill chunks
        (``T == B == 1``) are never misrouted as decode.
        """
        is_decoding = bool(step_ctx.is_decoding)
        cache_config = step_ctx.cache_config
        block_size = int(cache_config.block_size)
        if block_size <= 0 or block_size % 2 != 0:
            raise ValueError(f'DeepSeek-V4.1 requires a positive even block_size, got {block_size}.')

        kv_seqlens = attn_metadata.kv_seqlens
        bsz = kv_seqlens.numel()
        device = kv_seqlens.device
        block_offsets = attn_metadata.block_offsets

        q_seqlens = attn_metadata.q_seqlens
        if q_seqlens is None:
            if not is_decoding:
                raise ValueError('attn_metadata.q_seqlens is required for prefill.')
            q_seqlens = torch.ones_like(kv_seqlens)

        cu_q_seqlens = attn_metadata.cu_seqlens_q
        if cu_q_seqlens is None:
            if is_decoding:
                cu_q_seqlens = torch.arange(bsz + 1, dtype=torch.int32, device=device)
            else:
                cu_q_seqlens = torch.zeros(bsz + 1, dtype=torch.int32, device=device)
                torch.cumsum(q_seqlens.to(torch.int32), dim=0, out=cu_q_seqlens[1:])

        if is_decoding:
            max_kv_seqlen = block_offsets.size(1) * block_size
            max_q_seqlen = 1
            sum_kv_seqlen = step_ctx.sum_kv_seqlen
            sum_q_seqlen = getattr(step_ctx, 'sum_q_seqlen', None)
            if sum_q_seqlen is None:
                sum_q_seqlen = bsz
        else:
            max_kv_seqlen = step_ctx.max_kv_seqlen
            if max_kv_seqlen is None:
                max_kv_seqlen = int(kv_seqlens.max().item()) if bsz > 0 else 0
            max_q_seqlen = step_ctx.max_q_seqlen
            if max_q_seqlen is None:
                max_q_seqlen = int(q_seqlens.max().item()) if bsz > 0 else 0
            sum_kv_seqlen = step_ctx.sum_kv_seqlen
            if sum_kv_seqlen is None:
                sum_kv_seqlen = int(kv_seqlens.sum().item()) if bsz > 0 else 0
            sum_q_seqlen = getattr(step_ctx, 'sum_q_seqlen', None)

        start_pos = (kv_seqlens.to(torch.long) - q_seqlens.to(torch.long)).clamp_min(0)
        meta = cls(
            is_decoding=is_decoding,
            block_offsets=block_offsets,
            cu_q_seqlens=cu_q_seqlens,
            kv_seqlens=kv_seqlens,
            q_seqlens=q_seqlens,
            max_kv_seqlen=max_kv_seqlen,
            max_q_seqlen=max_q_seqlen,
            block_size=block_size,
            sum_kv_seqlen=sum_kv_seqlen,
            cu_seqlens_k=getattr(attn_metadata, 'cu_seqlens_k', None),
            start_pos=start_pos,
            sum_q_seqlen=sum_q_seqlen,
        )

        if window_size > 0 and slot is not None:
            if is_decoding:
                cls._precompute_decode(meta, window_size, slot)
            else:
                cls._precompute_prefill(meta, window_size, slot.to(torch.long))
        return meta

    @classmethod
    def build_replay(
        cls,
        meta: V41AttentionMetadata,
        kept_q_seqlens: torch.Tensor,
        kv_floor: torch.Tensor,
        slot: torch.Tensor,
        window_size: int = 128,
        *,
        max_q_seqlen: int | None = None,
        sum_uncompressed_kv: int | None = None,
    ) -> V41AttentionMetadata:
        """Build trimmed prefill metadata for decoder SWA bounded replay.

        Retains full ``kv_seqlens`` and ``block_offsets`` for compressed KV and
        indexer scoring while replacing ``q_seqlens`` with ``kept_q_seqlens``
        and flooring sliding-window reads at ``kv_floor`` so trimmed sequences
        do not read skipped ring-buffer slots in ``window_state_fp8``.
        """
        if meta.is_decoding:
            raise ValueError('V41AttentionMetadata.build_replay is only supported for prefill.')
        if window_size <= 0:
            raise ValueError(f'window_size must be positive, got {window_size}.')

        kv_seqlens = meta.kv_seqlens
        device = kv_seqlens.device
        bsz = kv_seqlens.numel()
        kept_q = kept_q_seqlens.to(device=device, dtype=meta.q_seqlens.dtype).contiguous()
        if kept_q.numel() != bsz:
            raise ValueError(f'kept_q_seqlens length {kept_q.numel()} != batch size {bsz}.')
        kv_floor_t = kv_floor.to(device=device, dtype=torch.long).clamp_min(0).contiguous()
        if kv_floor_t.numel() != bsz:
            raise ValueError(f'kv_floor length {kv_floor_t.numel()} != batch size {bsz}.')

        cu_q = torch.zeros(bsz + 1, dtype=torch.int32, device=device)
        if bsz > 0:
            torch.cumsum(kept_q.to(torch.int32), dim=0, out=cu_q[1:])
        if max_q_seqlen is None:
            max_q_seqlen = int(kept_q.max().item()) if bsz > 0 else 0
        start_pos = (kv_seqlens.to(torch.long) - kept_q.to(torch.long)).clamp_min(0)

        replay = cls(
            is_decoding=False,
            block_offsets=meta.block_offsets,
            cu_q_seqlens=cu_q,
            kv_seqlens=kv_seqlens,
            q_seqlens=kept_q,
            max_kv_seqlen=meta.max_kv_seqlen,
            max_q_seqlen=int(max_q_seqlen),
            block_size=meta.block_size,
            sum_kv_seqlen=meta.sum_kv_seqlen,
            cu_seqlens_k=meta.cu_seqlens_k,
            start_pos=start_pos,
        )
        cls._precompute_prefill(
            replay,
            window_size,
            slot.to(device=device, dtype=torch.long),
            kv_floor=kv_floor_t,
            sum_uncompressed_kv=sum_uncompressed_kv,
        )
        return replay

    @staticmethod
    def _build_index_score_meta(
        meta: V41AttentionMetadata,
        ratio: int,
        topk_seqlens: torch.Tensor,
        page_table: torch.Tensor,
    ) -> V41IndexScoreMeta:
        if page_table.dtype != torch.int32:
            page_table = page_table.to(torch.int32)
        if not page_table.is_contiguous():
            page_table = page_table.contiguous()

        entries_per_block = meta.block_size // ratio
        topk_seqlens = topk_seqlens.to(torch.int32)
        # DeepGEMM's metadata scheduler cannot represent an all-empty workload.
        # Clamping to 1 reads a dummy slot that top-k / candidate selection
        # discards using the true ``topk_seqlens``.
        context_lens = topk_seqlens.clamp_min(1).unsqueeze(-1)
        n_rows = topk_seqlens.numel()
        max_blocks = page_table.size(1)
        if max_blocks == 0 or n_rows == 0:
            max_k_seqlen = 0
        else:
            max_kv = (max_blocks * meta.block_size if meta.is_decoding or meta.max_kv_seqlen is None
                      else min(meta.max_kv_seqlen, max_blocks * meta.block_size))
            max_k_seqlen = max(max_kv // ratio, 1)

        schedule_metadata = None
        if (n_rows > 0 and max_k_seqlen > 0 and max_blocks > 0
                and n_rows * max_k_seqlen * 4 <= V41_INDEX_MAX_SCORE_BYTES
                and deep_gemm_paged_mqa_supported(topk_seqlens.device, entries_per_block)):
            import deep_gemm

            schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
                context_lens, entries_per_block, deep_gemm.get_num_sms())

        return V41IndexScoreMeta(
            context_lens=context_lens,
            topk_seqlens=topk_seqlens,
            block_offsets=page_table,
            schedule_metadata=schedule_metadata,
            max_k_seqlen=max_k_seqlen,
            entries_per_block=entries_per_block,
        )

    @staticmethod
    def _precompute_decode(meta: V41AttentionMetadata, window_size: int, slot: torch.Tensor) -> None:
        kv_seqlens = meta.kv_seqlens
        block_offsets = meta.block_offsets
        block_size = meta.block_size
        is_padded = slot < 0
        bsz = kv_seqlens.numel()
        device = kv_seqlens.device

        window_indices, window_topk_length, window_pos, disabled_indices, disabled_topk_length = (
            build_decode_window_sparse_indices(kv_seqlens, meta.start_pos, is_padded, window_size))
        if bsz > 0:
            # Offset window indices once per step so decode indexes window_state_fp8
            # directly as extra_k_cache without a per-layer index_select copy.
            slot_safe = slot.clamp_min(0).to(torch.int32)
            batch_idx = torch.arange(bsz, dtype=torch.int32, device=device)
            delta = (slot_safe - batch_idx).view(bsz, 1, 1) * window_size
            window_indices = torch.where(window_indices >= 0, window_indices + delta, window_indices)
        meta.decode_ones = torch.ones((bsz, ), dtype=torch.int32, device=device)
        meta.decode_window = _V4DecodeWindowMeta(
            is_padded=is_padded,
            window_pos=window_pos,
            indices=window_indices,
            topk_length=window_topk_length,
            disabled_indices=disabled_indices,
            disabled_topk_length=disabled_topk_length,
        )

        # Ensure ratio 0 entry exists so callers can read it uniformly.
        meta.get_ratio_meta(0)

        max_blocks = block_offsets.size(1)
        for ratio in (1, 2):
            entries_per_block = block_size // ratio
            num_compressed = torch.div(kv_seqlens, ratio, rounding_mode='floor').to(torch.int32)
            num_compressed = torch.where(is_padded, torch.zeros_like(num_compressed), num_compressed)
            if max_blocks > 0:
                num_compressed = num_compressed.clamp(min=0, max=max_blocks * entries_per_block)
            else:
                num_compressed = torch.zeros_like(num_compressed)
            ratio_meta = meta.get_ratio_meta(ratio)
            ratio_meta.decode = _V4DecodeCompressMeta(
                indices=None,
                topk_length=num_compressed,
            )
            ratio_meta.index_score_meta = V41AttentionMetadata._build_index_score_meta(
                meta, ratio, num_compressed, block_offsets)

    @staticmethod
    def _precompute_prefill(
        meta: V41AttentionMetadata,
        window_size: int,
        slot: torch.Tensor,
        kv_floor: torch.Tensor | None = None,
        sum_uncompressed_kv: int | None = None,
    ) -> None:
        kv_seqlens = meta.kv_seqlens
        q_seqlens = meta.q_seqlens
        start_pos = meta.start_pos
        bsz = kv_seqlens.numel()
        device = kv_seqlens.device

        if kv_floor is not None:
            kv_floor_l = kv_floor.to(device=device, dtype=torch.long).clamp_min(0).contiguous()
            prev_window_lens = (start_pos - kv_floor_l).clamp(min=0, max=window_size)
            meta.kv_floor = kv_floor_l
        else:
            prev_window_lens = start_pos.clamp(max=window_size)
            meta.kv_floor = None
        raw_kv_lens = q_seqlens.to(torch.long)
        uncompressed_kv_lens = prev_window_lens + raw_kv_lens

        max_kv = meta.max_kv_seqlen or 0
        sum_kv = meta.sum_kv_seqlen or 0
        max_q = meta.max_q_seqlen or 0
        max_unkv = min(window_size, max_kv) + max_q

        if bsz > 0 and max_q > 0:
            token_meta = build_prefill_token_meta(q_seqlens, meta.cu_q_seqlens)
            token_seq = token_meta.seq_id.to(torch.long)
            token_pos = token_meta.token_pos.to(torch.long)
        else:
            token_seq = torch.empty((0, ), dtype=torch.long, device=device)
            token_pos = torch.empty((0, ), dtype=torch.long, device=device)

        actual_q = token_seq.numel()
        if meta.sum_q_seqlen is not None and meta.sum_q_seqlen < actual_q:
            raise ValueError(f'Inconsistent sum_q_seqlen={meta.sum_q_seqlen} < actual token count {actual_q}')

        if sum_uncompressed_kv is not None:
            sum_uncomp = min(sum_kv, max(int(sum_uncompressed_kv), 0))
        elif kv_floor is not None:
            sum_uncomp = int(uncompressed_kv_lens.sum().item()) if bsz > 0 else 0
        else:
            sum_uncomp = min(sum_kv, actual_q + bsz * window_size)

        meta.prefill_shared = _V4PrefillSharedMeta(
            token_seq=token_seq,
            token_pos=token_pos,
            uncompressed_kv_lens=uncompressed_kv_lens,
        )

        flat_kv_lens_r0 = uncompressed_kv_lens.to(torch.int32)
        cu_seqlens_k_r0 = torch.zeros(bsz + 1, dtype=torch.int32, device=device)
        if bsz > 0:
            torch.cumsum(flat_kv_lens_r0, dim=0, out=cu_seqlens_k_r0[1:])
        meta.get_ratio_meta(0).prefill = _V4PrefillRatioMeta(
            max_flat_kv_len=max_unkv,
            total_flat_kv_tokens=sum_uncomp,
            flat_kv_lens=flat_kv_lens_r0,
            cu_seqlens_k=cu_seqlens_k_r0,
        )

        is_padded = slot < 0
        token_padded = is_padded.index_select(0, token_seq) if token_seq.numel() > 0 else None
        page_table = (meta.block_offsets.index_select(0, token_seq) if token_seq.numel() > 0
                      else meta.block_offsets.new_empty((0, meta.block_offsets.size(1))))
        max_blocks = meta.block_offsets.size(1)

        for ratio in (1, 2):
            entries_per_block = meta.block_size // ratio
            num_compressed = torch.div(kv_seqlens.to(torch.long), ratio, rounding_mode='floor')
            flat_kv_lens = (uncompressed_kv_lens + num_compressed).to(torch.int32)
            cu_seqlens_k = torch.zeros(bsz + 1, dtype=torch.int32, device=device)
            if bsz > 0:
                torch.cumsum(flat_kv_lens, dim=0, out=cu_seqlens_k[1:])
            ratio_meta = meta.get_ratio_meta(ratio)
            ratio_meta.prefill = _V4PrefillRatioMeta(
                max_flat_kv_len=max_unkv + max_kv // ratio,
                total_flat_kv_tokens=sum_uncomp + sum_kv // ratio,
                compress_width=max_kv // ratio,
                flat_kv_lens=flat_kv_lens,
                cu_seqlens_k=cu_seqlens_k,
            )

            if token_seq.numel() > 0:
                visible_raw = start_pos.index_select(0, token_seq) + token_pos + 1
                row_cl = torch.div(visible_raw, ratio, rounding_mode='floor')
                row_cl = torch.minimum(row_cl, num_compressed.index_select(0, token_seq))
                max_cap = max_blocks * entries_per_block
                row_cl = row_cl.clamp(min=0, max=max_cap)
                row_cl = torch.where(token_padded, torch.zeros_like(row_cl), row_cl)
            else:
                row_cl = torch.empty((0, ), dtype=torch.int32, device=device)

            ratio_meta.index_score_meta = V41AttentionMetadata._build_index_score_meta(
                meta, ratio, row_cl, page_table)

        if token_seq.numel() > 0:
            token_slot = slot.index_select(0, token_seq)
            token_abs_pos = start_pos.index_select(0, token_seq) + token_pos
            cutoff_pos = (kv_seqlens.to(torch.long).index_select(0, token_seq) - window_size).clamp_min(0)
            ring_pos = torch.remainder(token_abs_pos, window_size)
            invalid = (token_slot < 0) | (token_abs_pos < cutoff_pos)
            meta.prefill_window = _V4PrefillWindowMeta(
                slot=token_slot,
                ring_pos=torch.where(invalid, -1, ring_pos),
            )
        else:
            meta.prefill_window = _V4PrefillWindowMeta(
                slot=torch.empty((0, ), dtype=torch.long, device=device),
                ring_pos=torch.empty((0, ), dtype=torch.long, device=device),
            )


@triton.jit(do_not_specialize=['num_tokens', 'stride_q_t'])
def _pad_q_and_sink_kernel(
    q_ptr,
    sink_ptr,
    out_q_ptr,
    out_s_ptr,
    stride_q_t,
    stride_q_h: tl.constexpr,
    stride_oq_t: tl.constexpr,
    stride_oq_h: tl.constexpr,
    num_tokens,
    NUM_HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Copy query heads and zero-pad ``attn_sink`` in one fused Triton launch."""
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    if tok >= num_tokens:
        return
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM
    val = tl.load(q_ptr + tok * stride_q_t + head * stride_q_h + offs_d, mask=mask_d, other=0.0)
    tl.store(out_q_ptr + tok * stride_oq_t + head * stride_oq_h + offs_d, val, mask=mask_d)
    if tok == 0 and head == 0:
        offs_s = tl.arange(0, PADDED_HEADS)
        s_val = tl.load(sink_ptr + offs_s, mask=offs_s < NUM_HEADS, other=0.0)
        tl.store(out_s_ptr + offs_s, s_val)


def _pad_query_heads(query: torch.Tensor, attn_sink: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pad query heads to 64 or 128 for FlashMLA SM90 sparse kernels."""
    num_heads = query.size(2) if query.dim() == 4 else query.size(1)
    if num_heads in (64, 128):
        return query, attn_sink, num_heads
    if num_heads < 64:
        padded_heads = 64
    elif num_heads < 128:
        padded_heads = 128
    else:
        raise RuntimeError(f'Unsupported h_q for FlashMLA sparse attention: {num_heads}.')

    head_dim = query.size(-1)
    if query.dim() == 4:
        padded_q = torch.empty(query.size(0), query.size(1), padded_heads, head_dim,
                               dtype=query.dtype, device=query.device)
        q_3d = query.reshape(-1, num_heads, head_dim)
        oq_3d = padded_q.view(-1, padded_heads, head_dim)
    else:
        padded_q = torch.empty(query.size(0), padded_heads, head_dim,
                               dtype=query.dtype, device=query.device)
        q_3d = query
        oq_3d = padded_q
    padded_s = torch.empty(padded_heads, dtype=attn_sink.dtype, device=attn_sink.device)
    num_tokens = q_3d.size(0)
    if num_tokens == 0:
        padded_s[:num_heads].copy_(attn_sink)
        padded_s[num_heads:].zero_()
        return padded_q, padded_s, num_heads
    if q_3d.stride(-1) != 1:
        q_3d = q_3d.contiguous()
    _pad_q_and_sink_kernel[(num_tokens, num_heads)](
        q_3d,
        attn_sink,
        oq_3d,
        padded_s,
        q_3d.stride(0),
        q_3d.stride(1),
        oq_3d.stride(0),
        oq_3d.stride(1),
        num_tokens,
        NUM_HEADS=num_heads,
        PADDED_HEADS=padded_heads,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )
    return padded_q, padded_s, num_heads


class V41AttentionRunner:
    """DeepSeek-V4.1 sparse FlashMLA attention runner.

    Computes a single softmax over ``concat(swa_window, selected_compressed_kv)``
    plus ``attn_sink`` without deduplicating overlapping positions. When
    ``compress_ratio == 0`` (L0, L1), executes pure SWA + ``attn_sink``.
    """

    def __init__(
        self,
        head_dim: int = 512,
        scale: float = 512**-0.5,
        window_size: int = 128,
        compress_ratio: int = 0,
    ) -> None:
        if compress_ratio not in (0, 1, 2):
            raise ValueError(f'V41AttentionRunner supports compress_ratio in (0, 1, 2), got {compress_ratio}.')
        self.head_dim = head_dim
        self.scale = scale
        self.window_size = window_size
        self.compress_ratio = compress_ratio
        self._flash_mla = None
        self._flatten_v4_kv_fn = None
        self._pack_window_fp8_fn = None

    @property
    def flash_mla(self):
        if self._flash_mla is None:
            import flash_mla

            self._flash_mla = flash_mla
        return self._flash_mla

    @flash_mla.setter
    def flash_mla(self, value) -> None:
        self._flash_mla = value

    @property
    def _flatten_v4_kv(self):
        if self._flatten_v4_kv_fn is None:
            from lmdeploy.pytorch.kernels.cuda.v4_flatten_kv import flatten_v4_kv

            self._flatten_v4_kv_fn = flatten_v4_kv
        return self._flatten_v4_kv_fn

    @_flatten_v4_kv.setter
    def _flatten_v4_kv(self, value) -> None:
        self._flatten_v4_kv_fn = value

    @property
    def _pack_window_fp8(self):
        if self._pack_window_fp8_fn is None:
            from lmdeploy.pytorch.kernels.cuda.v4_pack_window import pack_window_tokens_fp8

            self._pack_window_fp8_fn = pack_window_tokens_fp8
        return self._pack_window_fp8_fn

    @_pack_window_fp8.setter
    def _pack_window_fp8(self, value) -> None:
        self._pack_window_fp8_fn = value

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        meta: V41AttentionMetadata,
        window_state_fp8: torch.Tensor,
        compressed_kv_cache: torch.Tensor | None,
        slot: torch.Tensor,
        index_out: V4IndexerOutput | None,
    ) -> torch.Tensor:
        bsz = meta.kv_seqlens.numel()
        num_heads = q.size(-2)
        if bsz == 0:
            return q.new_empty((1, 0, num_heads, self.head_dim))

        q_dec = q.reshape(bsz, 1, num_heads, self.head_dim)
        if not q_dec.is_contiguous():
            q_dec = q_dec.contiguous()
        kv_dec = kv.reshape(bsz, self.head_dim)

        decode_window = meta.decode_window
        # Pass unclamped slot so pack_window_tokens_fp8 skips padded (slot < 0)
        # rows without overwriting slot 0's ring buffer. Index the global ring
        # buffer directly via slot-offset decode_window.indices (zero copy).
        self._pack_window_fp8(kv_dec, window_state_fp8, slot, decode_window.window_pos)
        extra_k_cache = window_state_fp8.unsqueeze(2) if window_state_fp8.dim() == 3 else window_state_fp8

        is_padded = decode_window.is_padded
        if self.compress_ratio and meta.block_offsets.size(1) > 0:
            if compressed_kv_cache is None:
                raise ValueError(f'compressed_kv_cache is required for compress_ratio={self.compress_ratio}.')
            block_offsets = meta.block_offsets
            block_size = meta.block_size
            ones_b = meta.decode_ones
            if index_out is not None:
                cache_key = (id(index_out), self.compress_ratio)
                cached = meta.decode_comp_cache.get(cache_key)
                if cached is not None and cached[0] is index_out:
                    _, indices_in_kvcache, topk_length = cached
                else:
                    logical = index_out.indices_in_kvcache.unsqueeze(1)
                    indices_in_kvcache = build_decode_compressed_sparse_indices(
                        logical, block_offsets, block_size, self.compress_ratio)
                    if ones_b is None:
                        ones_b = torch.ones_like(index_out.topk_length)
                    topk_length = torch.where(is_padded, ones_b, index_out.topk_length)
                    meta.decode_comp_cache[cache_key] = (index_out, indices_in_kvcache, topk_length)
            else:
                decode_ratio = meta.get_ratio_meta(self.compress_ratio).decode
                topk_length = decode_ratio.topk_length
                indices_in_kvcache = decode_ratio.indices
                if indices_in_kvcache is None:
                    indices_in_kvcache = build_decode_prefix_compressed_sparse_indices(
                        topk_length, block_offsets, block_size, self.compress_ratio)
                    decode_ratio.indices = indices_in_kvcache
                if ones_b is None:
                    ones_b = torch.ones_like(topk_length)
                topk_length = torch.where(is_padded, ones_b, topk_length)
            k_cache = compressed_kv_cache if compressed_kv_cache.dim() == 4 else compressed_kv_cache.unsqueeze(2)
        else:
            indices_in_kvcache = decode_window.disabled_indices
            topk_length = decode_window.disabled_topk_length
            k_cache = extra_k_cache

        padded_q, padded_sink, orig_heads = _pad_query_heads(q_dec, attn_sink)
        ratio_meta = meta.get_ratio_meta(self.compress_ratio)
        sched_meta = ratio_meta.flash_mla_sched_meta
        if sched_meta is None:
            sched_meta, _ = self.flash_mla.get_mla_metadata()
            ratio_meta.flash_mla_sched_meta = sched_meta

        output, _ = self.flash_mla.flash_mla_with_kvcache(
            padded_q,
            k_cache=k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=self.head_dim,
            tile_scheduler_metadata=sched_meta,
            softmax_scale=self.scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices_in_kvcache,
            attn_sink=padded_sink,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=decode_window.indices,
            topk_length=topk_length,
            extra_topk_length=decode_window.topk_length,
        )
        return output[:, :, :orig_heads].transpose(0, 1).contiguous()

    def _forward_prefill(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        meta: V41AttentionMetadata,
        window_state_fp8: torch.Tensor,
        compressed_kv_cache: torch.Tensor | None,
        slot: torch.Tensor,
        index_out: V4IndexerOutput | None,
    ) -> torch.Tensor:
        q_3d = q.flatten(0, 1) if q.dim() == 4 else q
        total_tokens, num_heads, _ = q_3d.shape
        if total_tokens == 0:
            return q.new_empty((1, 0, num_heads, self.head_dim))

        prefill_ratio = meta.get_ratio_meta(self.compress_ratio).prefill
        if self.compress_ratio:
            if compressed_kv_cache is None:
                raise ValueError(f'compressed_kv_cache is required for compress_ratio={self.compress_ratio}.')
            fp8_comp = compressed_kv_cache.squeeze(2) if compressed_kv_cache.dim() == 4 else compressed_kv_cache
            if index_out is not None:
                compress_topk = index_out.indices_in_kvcache
                compress_width = compress_topk.size(1)
            else:
                compress_topk = None
                compress_width = prefill_ratio.compress_width
        else:
            fp8_comp = None
            compress_topk = None
            compress_width = 0

        raw_kv = kv.reshape(total_tokens, self.head_dim)
        # Flatten before writing the new window tokens so chunked prefill sees
        # the previous ring-buffer contents.
        flat_kv, cu_seqlens_k = self._flatten_v4_kv(
            window_state_fp8,
            meta.block_offsets,
            meta.kv_seqlens,
            self.window_size,
            self.compress_ratio,
            prefill_ratio.total_flat_kv_tokens,
            prefill_ratio.max_flat_kv_len,
            cu_seqlens_k=prefill_ratio.cu_seqlens_k,
            flat_kv_lens=prefill_ratio.flat_kv_lens,
            cu_q_seqlens=meta.cu_q_seqlens,
            fp8_compressed_kv_cache=fp8_comp,
            slot=slot,
            raw_kv=raw_kv,
            raw_kv_lens=meta.q_seqlens,
            start_pos=meta.start_pos,
            kv_floor=meta.kv_floor,
        )

        prefill_window = meta.prefill_window
        self._pack_window_fp8(raw_kv, window_state_fp8, prefill_window.slot, prefill_window.ring_pos)

        prefill_shared = meta.prefill_shared
        topk_indices, topk_length = build_prefill_sparse_indices(
            start_pos=meta.start_pos,
            total_lens=meta.kv_seqlens,
            token_seq=prefill_shared.token_seq,
            token_pos=prefill_shared.token_pos,
            cu_seqlens_k=cu_seqlens_k,
            uncompressed_kv_lens=prefill_shared.uncompressed_kv_lens,
            window_size=self.window_size,
            compress_ratio=self.compress_ratio,
            compress_topk=compress_topk,
            compress_width=compress_width,
            kv_floor=meta.kv_floor,
        )

        q_flat, padded_sink, orig_heads = _pad_query_heads(q_3d, attn_sink)
        if not q_flat.is_contiguous():
            q_flat = q_flat.contiguous()
        out = self.flash_mla.flash_mla_sparse_fwd(
            q_flat,
            flat_kv,
            topk_indices,
            sm_scale=self.scale,
            attn_sink=padded_sink,
            topk_length=topk_length,
        )
        return out[0][:, :orig_heads].unsqueeze(0)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        attn_sink: torch.Tensor,
        meta: V41AttentionMetadata,
        window_state_fp8: torch.Tensor,
        compressed_kv_cache: torch.Tensor | None,
        slot: torch.Tensor,
        index_out: V4IndexerOutput | None = None,
    ) -> torch.Tensor:
        """Run DeepSeek-V4.1 sparse attention, returning ``[1, T, H, D]``."""
        if attn_sink.dtype != torch.float32:
            attn_sink = attn_sink.to(torch.float32)
        if not attn_sink.is_contiguous():
            attn_sink = attn_sink.contiguous()
        if meta.is_decoding:
            return self._forward_decode(
                q, kv, attn_sink, meta, window_state_fp8, compressed_kv_cache, slot, index_out)
        return self._forward_prefill(
            q, kv, attn_sink, meta, window_state_fp8, compressed_kv_cache, slot, index_out)

    __call__ = forward
