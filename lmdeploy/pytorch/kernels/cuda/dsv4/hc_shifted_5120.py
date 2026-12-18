# Copyright (c) OpenMMLab. All rights reserved.
# Projection tiling adapted from hc_post_pre.py / vLLM's mhc_fused_tilelang (Apache-2.0).
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused 2-kernel TileLang shifted mHC decode kernels for DeepSeek-V4.1 (dim=5120).

Because DeepSeek-V4.1 hyper-connections are shifted, the next sublayer's
collapse weights ``prev_pre`` are already known before projecting
``next_hc_fn @ updated_h``.  That fuses all 7 boundary ops
(``hc_post_expand`` + ``float()`` + ``F.linear`` + ``rms_scale`` +
``hc_split_sinkhorn`` + ``hc_pre_reduce`` + ``RMSNorm``) into 2 TileLang
launches for the 77 interior boundaries while reading ``next_hc_fn``
(``[24, 4, 5120]`` FP32) in-place with zero transpose.

Note: Do NOT add ``from __future__ import annotations`` here; TileLang 0.1.11
evaluates ``@T.prim_func`` parameter annotations via ``get_type_hints()``
against closure locals (``hidden``, ``hc``, ``splits``).
"""

import tilelang
import tilelang.language as T
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..utils import get_device_props
from .hc_split_sinkhorn import hc_split_sinkhorn, pass_configs

SHIFTED_MHC_5120_DIM = 5120
SHIFTED_MHC_5120_HC = 4
SHIFTED_MHC_5120_SINKHORN = 20
SHIFTED_MHC_5120_MAX_TOKENS = 128
_SPLITS = 8  # 5120 // 8 == 640 == 5 * 128 threads


def can_use_shifted_mhc_5120(
    num_tokens: int,
    hc_mult: int,
    dim: int,
    sinkhorn_iters: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> bool:
    """Return whether the fused TileLang shifted mHC-5120 path is supported."""
    if not (1 <= num_tokens <= SHIFTED_MHC_5120_MAX_TOKENS):
        return False
    if (hc_mult != SHIFTED_MHC_5120_HC or dim != SHIFTED_MHC_5120_DIM
            or sinkhorn_iters != SHIFTED_MHC_5120_SINKHORN or dtype != torch.bfloat16):
        return False
    if device is None:
        return False
    if isinstance(device, str):
        device = torch.device(device)
    if device.type != 'cuda':
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return get_device_props(dev_idx)['compute_capability'][0] >= 9


@tilelang.jit(pass_configs=pass_configs)
def _tl_shifted_post_proj_reduce(hidden: int, hc: int, splits: int, tile_n: int):
    tokens = T.symbolic('tokens')
    channels = hc * (2 + hc)
    threads = 128
    warps = threads // 32
    width = hidden // splits

    @T.prim_func
    def shifted_post_proj_reduce_kernel(
        x: T.Tensor[(tokens, hidden), T.bfloat16],
        residual: T.Tensor[(tokens, hc, hidden), T.bfloat16],
        prev_pre: T.Tensor[(tokens, hc), T.float32],
        prev_post: T.Tensor[(tokens, hc), T.float32],
        prev_comb: T.Tensor[(tokens, hc, hc), T.float32],
        weight: T.Tensor[(channels, hc, hidden), T.float32],
        updated: T.Tensor[(tokens, hc, hidden), T.bfloat16],
        reduced: T.Tensor[(tokens, hidden), T.bfloat16],
        partials: T.Tensor[(tokens, splits, channels + 2), T.float32],
    ):
        with T.Kernel(tokens, channels // tile_n, splits, threads=threads) as (row, tile, split):
            tid = T.get_thread_binding()
            lane = tid % 32
            warp = tid // 32
            ppre = T.alloc_shared(hc, T.float32)
            p = T.alloc_shared(hc, T.float32)
            c = T.alloc_shared((hc, hc), T.float32)
            T.copy(prev_pre[row, :], ppre)
            T.copy(prev_post[row, :], p)
            T.copy(prev_comb[row, :, :], c)
            acc = T.alloc_local(tile_n, T.float32)
            sq = T.alloc_local(1, T.float32)
            red_sq = T.alloc_local(1, T.float32)
            r = T.alloc_local(hc, T.float32)
            T.clear(acc)
            T.clear(sq)
            T.clear(red_sq)
            for i in T.serial(width // threads):
                d = split * width + i * threads + tid
                xv = T.float32(x[row, d])
                for dst in T.unroll(hc):
                    r[dst] = p[dst] * xv
                    for src in T.unroll(hc):
                        r[dst] += c[src, dst] * T.float32(residual[row, src, d])
                    # Retain the BF16 rounding of standalone hc_post_expand.
                    r[dst] = T.float32(T.bfloat16(r[dst]))
                if tile == 0:
                    red = T.alloc_var(T.float32, init=0.0)
                    for dst in T.unroll(hc):
                        updated[row, dst, d] = T.bfloat16(r[dst])
                        sq[0] += r[dst] * r[dst]
                        red += ppre[dst] * r[dst]
                    # Retain the BF16 rounding of standalone hc_pre_reduce.
                    red_bf16 = T.bfloat16(red)
                    reduced[row, d] = red_bf16
                    rf = T.float32(red_bf16)
                    red_sq[0] += rf * rf
                for n in T.unroll(tile_n):
                    for dst in T.unroll(hc):
                        acc[n] += weight[tile * tile_n + n, dst, d] * r[dst]

            sums = T.alloc_shared((warps, tile_n + 2), T.float32)
            for n in T.unroll(tile_n):
                acc[n] = T.warp_reduce_sum(acc[n])
            if tile == 0:
                sq[0] = T.warp_reduce_sum(sq[0])
                red_sq[0] = T.warp_reduce_sum(red_sq[0])
            if lane == 0:
                for n in T.unroll(tile_n):
                    sums[warp, n] = acc[n]
                if tile == 0:
                    sums[warp, tile_n] = sq[0]
                    sums[warp, tile_n + 1] = red_sq[0]
            T.sync_threads()
            if warp == 0:
                if lane < tile_n:
                    total = T.alloc_var(T.float32, init=0.0)
                    for w in T.unroll(warps):
                        total += sums[w, lane]
                    partials[row, split, tile * tile_n + lane] = total
                if tile == 0 and lane == 0:
                    tsq = T.alloc_var(T.float32, init=0.0)
                    trsq = T.alloc_var(T.float32, init=0.0)
                    for w in T.unroll(warps):
                        tsq += sums[w, tile_n]
                        trsq += sums[w, tile_n + 1]
                    partials[row, split, channels] = tsq
                    partials[row, split, channels + 1] = trsq

    return shifted_post_proj_reduce_kernel


@tilelang.jit(pass_configs=pass_configs)
def _tl_shifted_finalize_kernel(dim: int, hc: int, splits: int, sinkhorn_iters: int,
                                eps: float, norm_eps: float):
    """Warp-split finalize: 4 warps apply RMSNorm(reduced), 1 warp runs Sinkhorn."""
    n = T.symbolic('n')
    channels = (2 + hc) * hc
    threads = 160  # 128 threads for RMSNorm + 32 threads for Sinkhorn

    @T.prim_func
    def shifted_finalize_kernel(
        partials: T.Tensor[(n, splits, channels + 2), T.float32],
        hc_scale: T.Tensor[(3,), T.float32],
        hc_base: T.Tensor[(channels,), T.float32],
        reduced: T.Tensor[(n, dim), T.bfloat16],
        norm_weight: T.Tensor[(dim,), T.bfloat16],
        normed: T.Tensor[(n, dim), T.bfloat16],
        out_pre: T.Tensor[(n, hc), T.float32],
        out_post: T.Tensor[(n, hc), T.float32],
        out_comb: T.Tensor[(n, hc, hc), T.float32],
    ):
        with T.Kernel(n, threads=threads) as i:
            tid = T.get_thread_binding()
            sh = T.alloc_shared(channels + 2, 'float32')
            if tid < channels + 2:
                acc = T.alloc_var('float32', init=0.0)
                for s in T.serial(splits):
                    acc += partials[i, s, tid]
                sh[tid] = acc
            T.sync_threads()

            if tid < 128:
                inv_r = T.rsqrt(sh[channels + 1] * (1.0 / dim) + norm_eps)
                for k in T.serial(dim // 128):
                    d = k * 128 + tid
                    normed[i, d] = T.bfloat16(T.float32(reduced[i, d]) * inv_r * T.float32(norm_weight[d]))
            else:
                inv_x = T.rsqrt(sh[channels] * (1.0 / (hc * dim)) + norm_eps)
                cm = T.alloc_fragment((hc, hc), 'float32')
                for j in T.Parallel(hc):
                    out_pre[i, j] = T.sigmoid(sh[j] * inv_x * hc_scale[0] + hc_base[j]) + eps
                for j in T.Parallel(hc):
                    out_post[i, j] = 2 * T.sigmoid(sh[j + hc] * inv_x * hc_scale[1] + hc_base[j + hc])
                for j, k in T.Parallel(hc, hc):
                    cm[j, k] = sh[j * hc + k + hc * 2] * inv_x * hc_scale[2] + hc_base[j * hc + k + hc * 2]
                row_max = T.alloc_fragment(hc, 'float32')
                row_sum = T.alloc_fragment(hc, 'float32')
                col_sum = T.alloc_fragment(hc, 'float32')
                T.reduce_max(cm, row_max, dim=1)
                for j, k in T.Parallel(hc, hc):
                    cm[j, k] = T.exp(cm[j, k] - row_max[j])
                T.reduce_sum(cm, row_sum, dim=1)
                for j, k in T.Parallel(hc, hc):
                    cm[j, k] = cm[j, k] / row_sum[j] + eps
                T.reduce_sum(cm, col_sum, dim=0)
                for j, k in T.Parallel(hc, hc):
                    cm[j, k] = cm[j, k] / (col_sum[k] + eps)
                for _ in T.serial(sinkhorn_iters - 1):
                    T.reduce_sum(cm, row_sum, dim=1)
                    for j, k in T.Parallel(hc, hc):
                        cm[j, k] = cm[j, k] / (row_sum[j] + eps)
                    T.reduce_sum(cm, col_sum, dim=0)
                    for j, k in T.Parallel(hc, hc):
                        cm[j, k] = cm[j, k] / (col_sum[k] + eps)
                T.copy(cm, out_comb[i, :, :])

    return shifted_finalize_kernel


def shifted_mhc_post_proj_norm(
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
    """Fuse shifted mHC post-expand, next projection, collapse, Sinkhorn, and RMSNorm.

    Args:
        out: ``[..., 5120]`` BF16 sublayer output.
        residual: ``[..., 4, 5120]`` BF16 4-stream residual before sublayer.
        prev_pre: ``[..., 4]`` FP32 collapse weights for the next sublayer.
        prev_post: ``[..., 4]`` FP32 expansion weights for ``out``.
        prev_comb: ``[..., 4, 4]`` FP32 doubly-stochastic mixing matrix.
        next_hc_fn: ``[24, 20480]`` (or ``[24, 4, 5120]``) FP32 projection weight.
        next_hc_scale: ``[3]`` FP32 scale vector.
        next_hc_base: ``[24]`` FP32 bias vector.
        norm_weight: ``[5120]`` BF16 RMSNorm weight for the next sublayer.
        rms_norm_eps: Epsilon for both ``rms_scale`` and ``RMSNorm`` (``1e-20``).
        hc_eps: Epsilon for ``pre`` offset and Sinkhorn (``1e-6``).

    Returns:
        ``(updated_h, normed_reduced, next_pre, next_post, next_comb)`` with
        the exact leading dimensions of ``residual`` / ``out`` / ``prev_*``.
    """
    hc, hidden = residual.shape[-2:]
    if hc != SHIFTED_MHC_5120_HC or hidden != SHIFTED_MHC_5120_DIM:
        raise ValueError(f'shifted_mhc_post_proj_norm expects (hc=4, dim=5120), got ({hc}, {hidden}).')
    if out.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16 or norm_weight.dtype != torch.bfloat16:
        raise TypeError('out, residual, and norm_weight must be bfloat16.')

    channels = hc * (2 + hc)
    tokens = out.numel() // hidden
    out_shape = out.shape
    res_shape = residual.shape
    pre_shape = prev_pre.shape
    post_shape = prev_post.shape
    comb_shape = prev_comb.shape

    x_2d = out.reshape(tokens, hidden)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    res_3d = residual.reshape(tokens, hc, hidden)
    if not res_3d.is_contiguous():
        res_3d = res_3d.contiguous()
    ppre_2d = prev_pre.reshape(tokens, hc).contiguous() if not prev_pre.is_contiguous() else prev_pre.view(tokens, hc)
    ppost_2d = (prev_post.reshape(tokens, hc).contiguous()
                if not prev_post.is_contiguous() else prev_post.view(tokens, hc))
    pcomb_3d = (prev_comb.reshape(tokens, hc, hc).contiguous()
                if not prev_comb.is_contiguous() else prev_comb.view(tokens, hc, hc))
    w_3d = next_hc_fn.reshape(channels, hc, hidden)
    if not w_3d.is_contiguous():
        w_3d = w_3d.contiguous()
    nw_1d = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()

    updated = torch.empty(res_shape, dtype=torch.bfloat16, device=out.device)
    reduced = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=out.device)
    partials = torch.empty((tokens, _SPLITS, channels + 2), dtype=torch.float32, device=out.device)
    # Small batches need more output tiles to saturate all SMs.
    tile_n = 2 if tokens < 16 else 6
    _tl_shifted_post_proj_reduce(hidden, hc, _SPLITS, tile_n)(
        x_2d,
        res_3d,
        ppre_2d,
        ppost_2d,
        pcomb_3d,
        w_3d,
        updated.view(tokens, hc, hidden),
        reduced,
        partials,
    )

    normed = torch.empty(out_shape, dtype=torch.bfloat16, device=out.device)
    next_pre = torch.empty(pre_shape, dtype=torch.float32, device=out.device)
    next_post = torch.empty(post_shape, dtype=torch.float32, device=out.device)
    next_comb = torch.empty(comb_shape, dtype=torch.float32, device=out.device)
    _tl_shifted_finalize_kernel(hidden, hc, _SPLITS, SHIFTED_MHC_5120_SINKHORN, float(hc_eps), float(rms_norm_eps))(
        partials,
        next_hc_scale,
        next_hc_base,
        reduced,
        nw_1d,
        normed.view(tokens, hidden),
        next_pre.view(tokens, hc),
        next_post.view(tokens, hc),
        next_comb.view(tokens, hc, hc),
    )
    return updated, normed, next_pre, next_post, next_comb


def presum_hc_fn(hc_fn: torch.Tensor, hc_mult: int = SHIFTED_MHC_5120_HC) -> torch.Tensor:
    """Pre-sum ``hc_attn_fn`` across ``hc_mult`` identical L0 input streams.

    Args:
        hc_fn: ``[channels, hc_mult * dim]`` or ``[channels, hc_mult, dim]``.
        hc_mult: Number of hyper-connection streams (4).

    Returns:
        Contiguous ``[channels, dim]`` tensor with the same dtype as ``hc_fn``.
    """
    if hc_fn.dim() == 3:
        if hc_fn.size(1) != hc_mult:
            raise ValueError(f'Expected hc_fn.size(1) == {hc_mult}, got {hc_fn.size(1)}.')
        view = hc_fn
    elif hc_fn.dim() == 2:
        if hc_fn.size(1) % hc_mult != 0:
            raise ValueError(f'hc_fn.size(1)={hc_fn.size(1)} is not divisible by hc_mult={hc_mult}.')
        view = hc_fn.view(hc_fn.size(0), hc_mult, hc_fn.size(1) // hc_mult)
    else:
        raise ValueError(f'Expected 2D or 3D hc_fn, got shape {tuple(hc_fn.shape)}.')
    return view.float().sum(dim=1).to(hc_fn.dtype).contiguous()


def l0_hc_mixes(
    h_emb: torch.Tensor,
    hc_fn_sum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_mult: int = SHIFTED_MHC_5120_HC,
    sinkhorn_iters: int = SHIFTED_MHC_5120_SINKHORN,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute L0 attention ``(pre, post, comb)`` directly from single-stream embeddings.

    Exploits the fact that all ``hc_mult`` streams equal ``h_emb`` at layer 0:
    ``rms(repeat(h_emb, hc_mult)) == rms(h_emb)`` and
    ``repeat(h_emb) @ hc_fn^T == h_emb @ presum_hc_fn(hc_fn)^T``.
    """
    from lmdeploy.pytorch.nn.norm import rms_scale

    squeezed = h_emb.dim() == 2
    x = h_emb.unsqueeze(0) if squeezed else h_emb
    x_f32 = x.float()
    fn_f32 = hc_fn_sum if hc_fn_sum.dtype == torch.float32 else hc_fn_sum.float()
    mixes = F.linear(x_f32, fn_f32)
    mixes = rms_scale(mixes, x_f32, eps=rms_norm_eps)
    pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
    if squeezed:
        return pre.squeeze(0), post.squeeze(0), comb.squeeze(0)
    return pre, post, comb


def warmup_shifted_mhc_5120(
    device: torch.device | str = 'cuda',
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
) -> None:
    """Pre-compile both ``tile_n=2`` and ``tile_n=6`` TileLang kernels before graph capture."""
    dev = torch.device(device) if isinstance(device, str) else device
    if not can_use_shifted_mhc_5120(1, SHIFTED_MHC_5120_HC, SHIFTED_MHC_5120_DIM,
                                    SHIFTED_MHC_5120_SINKHORN, torch.bfloat16, dev):
        return
    with torch.cuda.device(dev):
        fn = torch.zeros((24, 20480), dtype=torch.float32, device=dev)
        scale = torch.zeros((3, ), dtype=torch.float32, device=dev)
        base = torch.zeros((24, ), dtype=torch.float32, device=dev)
        nw = torch.ones((SHIFTED_MHC_5120_DIM, ), dtype=torch.bfloat16, device=dev)
        for m in (1, 16):
            out = torch.zeros((1, m, SHIFTED_MHC_5120_DIM), dtype=torch.bfloat16, device=dev)
            res = torch.zeros((1, m, SHIFTED_MHC_5120_HC, SHIFTED_MHC_5120_DIM), dtype=torch.bfloat16, device=dev)
            pre = torch.full((1, m, SHIFTED_MHC_5120_HC), 0.25, dtype=torch.float32, device=dev)
            post = torch.ones((1, m, SHIFTED_MHC_5120_HC), dtype=torch.float32, device=dev)
            comb = torch.eye(SHIFTED_MHC_5120_HC, dtype=torch.float32, device=dev).view(1, 1, 4, 4).expand(1, m, 4, 4)
            shifted_mhc_post_proj_norm(out, res, pre, post, comb, fn, scale, base, nw,
                                       rms_norm_eps=rms_norm_eps, hc_eps=hc_eps)


def split_hc_fn_bf16x2(hc_fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an FP32 (or BF16) weight tensor into contiguous ``(hi_bf16, lo_bf16)``.

    ``hi + lo`` retains ~16 bits of mantissa so prefill projections can execute
    on BF16 Tensor Cores (with FP32 accumulation and FP32 output) instead of
    non-TF32 SIMT FP32 GEMM.
    """
    wf = hc_fn if hc_fn.dtype == torch.float32 else hc_fn.float()
    hi = wf.to(torch.bfloat16)
    lo = (wf - hi.float()).to(torch.bfloat16)
    return hi.contiguous(), lo.contiguous()


@triton.jit(do_not_specialize=['num_rows', 'stride_x_r'])
def _fused_bf16_rms_scale_kernel(
    x_ptr,
    out_ptr,
    stride_x_r,
    num_rows,
    DIM: tl.constexpr,
    eps,
    BLOCK_K: tl.constexpr,
):
    """Compute ``rsqrt(mean(x_fp32^2) + eps)`` per row without an ``x.float()`` copy."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    base = x_ptr + row * stride_x_r
    sq = tl.zeros((BLOCK_K, ), dtype=tl.float32)
    for k in range(0, DIM, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        x = tl.load(base + offs_k, mask=offs_k < DIM, other=0.0).to(tl.float32)
        sq += x * x
    inv_rms = tl.rsqrt(tl.sum(sq, axis=0) * (1.0 / DIM) + eps)
    tl.store(out_ptr + row, inv_rms)


def fused_bf16_rms_scale(x_flat_bf16: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    """Compute per-row FP32 ``rsqrt(mean(x^2) + eps)`` directly from BF16 ``[M, D]``."""
    if x_flat_bf16.dim() != 2:
        raise ValueError(f'fused_bf16_rms_scale expects 2D [M, D], got {tuple(x_flat_bf16.shape)}.')
    num_rows, dim = x_flat_bf16.shape
    out = torch.empty((num_rows, 1), dtype=torch.float32, device=x_flat_bf16.device)
    if num_rows == 0:
        return out
    if dim == 0:
        out.fill_(float(eps)**-0.5 if eps > 0 else float('inf'))
        return out
    if not x_flat_bf16.is_cuda:
        xf = x_flat_bf16.float()
        return torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    x_in = x_flat_bf16 if x_flat_bf16.stride(-1) == 1 else x_flat_bf16.contiguous()
    block_k = min(1024, triton.next_power_of_2(max(dim, 16)))
    _fused_bf16_rms_scale_kernel[(num_rows, )](
        x_in,
        out,
        x_in.stride(0),
        num_rows,
        DIM=dim,
        eps=float(eps),
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out


@triton.jit(do_not_specialize=['num_rows', 'stride_x_r'])
def _bf16x2_proj_splitk_kernel(
    x_ptr,
    hi_ptr,
    lo_ptr,
    part_ptr,
    stride_x_r,
    stride_w_c: tl.constexpr,
    num_rows,
    CHANNELS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Split-K BF16x2 tensor-core projection with FP32 accumulation & FP32 output."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < num_rows
    mask_n = offs_n < CHANNELS

    acc_hi = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_per_split = tl.cdiv(DIM, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, DIM)

    for k in range(k_start, k_end, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        if EVEN_K:
            x = tl.load(x_ptr + offs_m[:, None].to(tl.int64) * stride_x_r + offs_k[None, :],
                        mask=mask_m[:, None], other=0.0)
            w_hi = tl.load(hi_ptr + offs_n[:, None].to(tl.int64) * stride_w_c + offs_k[None, :],
                           mask=mask_n[:, None], other=0.0)
            w_lo = tl.load(lo_ptr + offs_n[:, None].to(tl.int64) * stride_w_c + offs_k[None, :],
                           mask=mask_n[:, None], other=0.0)
        else:
            km = offs_k < k_end
            x = tl.load(x_ptr + offs_m[:, None].to(tl.int64) * stride_x_r + offs_k[None, :],
                        mask=mask_m[:, None] & km[None, :], other=0.0)
            w_hi = tl.load(hi_ptr + offs_n[:, None].to(tl.int64) * stride_w_c + offs_k[None, :],
                           mask=mask_n[:, None] & km[None, :], other=0.0)
            w_lo = tl.load(lo_ptr + offs_n[:, None].to(tl.int64) * stride_w_c + offs_k[None, :],
                           mask=mask_n[:, None] & km[None, :], other=0.0)
        acc_hi = tl.dot(x, tl.trans(w_hi), acc=acc_hi, out_dtype=tl.float32)
        acc_lo = tl.dot(x, tl.trans(w_lo), acc=acc_lo, out_dtype=tl.float32)

    base = (offs_m.to(tl.int64) * SPLIT_K + pid_k) * CHANNELS
    tl.store(part_ptr + base[:, None] + offs_n[None, :], acc_hi + acc_lo, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit(do_not_specialize=['num_rows'])
def _reduce_splitk_scale_kernel(
    part_ptr,
    inv_rms_ptr,
    out_ptr,
    num_rows,
    CHANNELS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reduce split-K FP32 partials and apply per-row ``inv_rms``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    offs_s = tl.arange(0, SPLIT_K)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < CHANNELS
    base = row * SPLIT_K * CHANNELS + offs_s[:, None] * CHANNELS + offs_c[None, :]
    vals = tl.load(part_ptr + base, mask=mask_c[None, :], other=0.0)
    inv_r = tl.load(inv_rms_ptr + row)
    tl.store(out_ptr + row * CHANNELS + offs_c, tl.sum(vals, axis=0) * inv_r, mask=mask_c)


def hc_mixes_prefill(
    x_bf16: torch.Tensor,
    hc_fn_hi_bf16: torch.Tensor,
    hc_fn_lo_bf16: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_mult: int = SHIFTED_MHC_5120_HC,
    sinkhorn_iters: int = SHIFTED_MHC_5120_SINKHORN,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast prefill ``(pre, post, comb)`` for ``M > 128`` without ``x.float()``.

    Uses a split-K BF16x2 tensor-core Triton projection with FP32 accumulation
    and FP32 output (avoiding BF16 output rounding of ``F.linear``) paired with
    :func:`fused_bf16_rms_scale` and :func:`hc_split_sinkhorn`.
    """
    lead = x_bf16.shape[:-2]
    hc, dim = x_bf16.shape[-2:]
    if hc != hc_mult:
        raise ValueError(f'Expected hc_mult={hc_mult}, got x_bf16.shape[-2]={hc}.')
    flat_dim = hc * dim
    channels = hc * (2 + hc)
    num_tokens = x_bf16.numel() // flat_dim
    device = x_bf16.device

    if num_tokens == 0:
        return (
            torch.empty((*lead, hc), dtype=torch.float32, device=device),
            torch.empty((*lead, hc), dtype=torch.float32, device=device),
            torch.empty((*lead, hc, hc), dtype=torch.float32, device=device),
        )

    x_2d = x_bf16.reshape(num_tokens, flat_dim)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    hi_2d = hc_fn_hi_bf16.reshape(channels, flat_dim)
    if not hi_2d.is_contiguous():
        hi_2d = hi_2d.contiguous()
    lo_2d = hc_fn_lo_bf16.reshape(channels, flat_dim)
    if not lo_2d.is_contiguous():
        lo_2d = lo_2d.contiguous()

    inv_rms = fused_bf16_rms_scale(x_2d, eps=rms_norm_eps)
    if x_2d.is_cuda and x_2d.dtype == torch.bfloat16 and flat_dim >= 16 and channels <= 64:
        split_k = 16 if (num_tokens <= 1024 and flat_dim >= 2048) else (8 if flat_dim >= 1024 else 1)
        block_m = 64
        block_n = max(16, triton.next_power_of_2(channels))
        block_k = min(128, triton.next_power_of_2(max(flat_dim // split_k, 16)))
        even_k = (flat_dim % (split_k * block_k)) == 0
        part = torch.empty((num_tokens, split_k, channels), dtype=torch.float32, device=device)
        _bf16x2_proj_splitk_kernel[(triton.cdiv(num_tokens, block_m), split_k)](
            x_2d,
            hi_2d,
            lo_2d,
            part,
            x_2d.stride(0),
            hi_2d.stride(0),
            num_tokens,
            CHANNELS=channels,
            DIM=flat_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=split_k,
            EVEN_K=even_k,
            num_warps=4,
            num_stages=3 if flat_dim >= 256 else 2,
        )
        mixes = torch.empty((num_tokens, channels), dtype=torch.float32, device=device)
        _reduce_splitk_scale_kernel[(num_tokens, )](
            part,
            inv_rms,
            mixes,
            num_tokens,
            CHANNELS=channels,
            SPLIT_K=split_k,
            BLOCK_C=block_n,
            num_warps=2,
        )
    else:
        w_f32 = hi_2d.float() + lo_2d.float()
        mixes = F.linear(x_2d.float(), w_f32) * inv_rms

    pre, post, comb = hc_split_sinkhorn(
        mixes.unsqueeze(0), hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
    return pre.reshape(*lead, hc), post.reshape(*lead, hc), comb.reshape(*lead, hc, hc)
