# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton MoE router and clamped SwiGLU kernels for DeepSeek-V4.1."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

V41_ROUTER_MAX_EXPERTS = 512
V41_ROUTER_MAX_TOPK = 8


@triton.jit(do_not_specialize=['num_tokens', 'num_experts', 'layer_id', 'stride_l_t', 'stride_re_t', 'stride_re_l'])
def _v41_fused_router_kernel(
    logits_ptr,
    bias_ptr,
    bias_vl_ptr,
    img_mask_ptr,
    out_w_ptr,
    out_ids_ptr,
    out_re_ptr,
    stride_l_t,
    stride_l_e: tl.constexpr,
    stride_im_t,
    stride_w_t: tl.constexpr,
    stride_i_t: tl.constexpr,
    stride_re_t,
    stride_re_l,
    stride_re_k: tl.constexpr,
    num_tokens,
    num_experts,
    layer_id,
    routed_scaling_factor,
    eps,
    BLOCK_E: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NORM_TOPK: tl.constexpr,
    HAS_IMAGE_MASK: tl.constexpr,
    HAS_OUT_RE: tl.constexpr,
):
    """Single-pass FP32 ``sqrt(softplus(x))`` + bias top-k router per token."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        return

    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < num_experts

    x = tl.load(logits_ptr + row * stride_l_t + offs_e * stride_l_e, mask=mask_e, other=0.0).to(tl.float32)
    # Numerically stable softplus (beta=1, threshold=20, matching torch.nn.functional.softplus).
    is_large = x > 20.0
    safe_x = tl.where(is_large, 0.0, x)
    sp = tl.where(is_large, x, libdevice.log1p(tl.exp(safe_x)))
    scores = tl.sqrt(sp)

    if HAS_IMAGE_MASK:
        is_img = tl.load(img_mask_ptr + row * stride_im_t).to(tl.int1)
        b_txt = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        b_vl = tl.load(bias_vl_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        bias = tl.where(is_img, b_vl, b_txt)
    else:
        bias = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)

    biased = tl.where(mask_e, scores + bias, float('-inf'))

    offs_k = tl.arange(0, BLOCK_K)
    acc_w = tl.zeros((BLOCK_K, ), dtype=tl.float32)
    acc_i = tl.zeros((BLOCK_K, ), dtype=tl.int32)
    for k in tl.static_range(TOPK):
        best_i = tl.argmax(biased, axis=0, tie_break_left=True).to(tl.int32)
        best_w = tl.sum(tl.where(offs_e == best_i, scores, 0.0), axis=0)
        acc_w = tl.where(offs_k == k, best_w, acc_w)
        acc_i = tl.where(offs_k == k, best_i, acc_i)
        biased = tl.where(offs_e == best_i, float('-inf'), biased)

    if NORM_TOPK and TOPK > 1:
        denom = tl.sum(acc_w, axis=0) + eps
        acc_w = acc_w / denom
    acc_w = acc_w * routed_scaling_factor

    mask_k = offs_k < TOPK
    tl.store(out_w_ptr + row * stride_w_t + offs_k, acc_w, mask=mask_k)
    tl.store(out_ids_ptr + row * stride_i_t + offs_k, acc_i.to(out_ids_ptr.dtype.element_ty), mask=mask_k)
    if HAS_OUT_RE:
        tl.store(
            out_re_ptr + row * stride_re_t + layer_id * stride_re_l + offs_k * stride_re_k,
            acc_i.to(out_re_ptr.dtype.element_ty),
            mask=mask_k,
        )


def v41_fused_router(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int = 6,
    routed_scaling_factor: float = 1.5,
    norm_topk_prob: bool = True,
    eps: float = 1e-20,
    bias_vl: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    out_routed_experts: torch.Tensor | None = None,
    layer_id: int = 0,
    ids_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``sqrtsoftplus`` + bias top-k router replacing 10 PyTorch ops.

    Computes ``scores = sqrt(softplus(logits))`` in FP32, selects the ``topk``
    largest entries of ``scores + bias`` (using ``bias_vl`` where
    ``image_mask[t]`` is True), gathers the unbiased ``scores``, optionally
    normalizes by ``sum + eps``, multiplies by ``routed_scaling_factor``, and
    optionally records the logical expert IDs directly into
    ``out_routed_experts[:T, layer_id, :]``.

    Args:
        logits: ``[T, E]`` BF16 or FP32 router logits (``E <= 512``).
        bias: ``[E]`` FP32 text routing bias.
        topk: Number of experts selected per token (``1 <= topk <= 8``).
        routed_scaling_factor: Output weight multiplier (default ``1.5``).
        norm_topk_prob: Normalize selected weights when ``topk > 1``.
        eps: Denominator epsilon (default ``1e-20``).
        bias_vl: Optional ``[E]`` FP32 vision-language routing bias.
        image_mask: Optional ``[T]`` boolean mask selecting ``bias_vl``.
        out_routed_experts: Optional ``[T, n_layers, topk]`` (e.g. ``uint16``)
            buffer to populate in-place with logical expert IDs.
        layer_id: Layer index along dim 1 of ``out_routed_experts``.
        ids_dtype: Output dtype for ``topk_ids`` (default ``torch.int32`` to
            avoid an extra cast inside FlashInfer MoE; supports ``int64``).

    Returns:
        ``(topk_weights, topk_ids)`` with shapes ``[T, topk]``, dtypes
        ``float32`` and ``ids_dtype``.
    """
    if logits.dim() != 2:
        raise ValueError(f'v41_fused_router expects 2D logits [T, E], got {tuple(logits.shape)}.')
    if not logits.is_cuda:
        raise ValueError(f'v41_fused_router requires CUDA logits, got {logits.device}.')
    num_tokens, num_experts = logits.shape
    device = logits.device
    if not (1 <= num_experts <= V41_ROUTER_MAX_EXPERTS):
        raise ValueError(f'v41_fused_router supports 1 <= E <= {V41_ROUTER_MAX_EXPERTS}, got {num_experts}.')
    if not (1 <= topk <= V41_ROUTER_MAX_TOPK) or topk > num_experts:
        raise ValueError(f'v41_fused_router requires 1 <= topk <= min({V41_ROUTER_MAX_TOPK}, E={num_experts}), '
                         f'got {topk}.')
    if ids_dtype not in (torch.int32, torch.int64):
        raise ValueError(f'ids_dtype must be torch.int32 or torch.int64, got {ids_dtype}.')
    if bias.numel() < num_experts:
        raise ValueError(f'bias has {bias.numel()} elements, expected >= {num_experts}.')
    if bias.device != device:
        raise ValueError(f'bias device {bias.device} != logits device {device}.')
    if image_mask is not None and bias_vl is None:
        raise ValueError('bias_vl is required when image_mask is provided.')
    if bias_vl is not None:
        if bias_vl.numel() < num_experts:
            raise ValueError(f'bias_vl has {bias_vl.numel()} elements, expected >= {num_experts}.')
        if bias_vl.device != device:
            raise ValueError(f'bias_vl device {bias_vl.device} != logits device {device}.')
    if image_mask is not None:
        if image_mask.numel() < num_tokens:
            raise ValueError(f'image_mask has {image_mask.numel()} elements, expected >= {num_tokens}.')
        if image_mask.device != device:
            raise ValueError(f'image_mask device {image_mask.device} != logits device {device}.')

    has_out_re = out_routed_experts is not None
    if has_out_re:
        if out_routed_experts.ndim != 3:
            raise ValueError(f'out_routed_experts must be 3D [T, L, topk], got {tuple(out_routed_experts.shape)}.')
        if out_routed_experts.device != device:
            raise ValueError(f'out_routed_experts device {out_routed_experts.device} != logits device {device}.')
        if not (0 <= int(layer_id) < out_routed_experts.size(1)):
            raise ValueError(
                f'layer_id={layer_id} out of range for out_routed_experts with {out_routed_experts.size(1)} layers.'
            )
        if out_routed_experts.size(0) < num_tokens or out_routed_experts.size(2) < topk:
            raise ValueError(f'out_routed_experts shape {tuple(out_routed_experts.shape)} incompatible with '
                             f'T={num_tokens}, topk={topk}.')

    out_w = torch.empty((num_tokens, topk), dtype=torch.float32, device=device)
    out_ids = torch.empty((num_tokens, topk), dtype=ids_dtype, device=device)
    if num_tokens == 0:
        return out_w, out_ids

    bias_1d = bias.reshape(-1)
    if not bias_1d.is_contiguous():
        bias_1d = bias_1d.contiguous()
    has_img = image_mask is not None
    if has_img:
        bias_vl_1d = bias_vl.reshape(-1)
        if not bias_vl_1d.is_contiguous():
            bias_vl_1d = bias_vl_1d.contiguous()
        img_mask_1d = image_mask.reshape(-1)
        stride_im_t = img_mask_1d.stride(0)
        b_vl_ptr = bias_vl_1d
    else:
        img_mask_1d = out_ids  # Never loaded when HAS_IMAGE_MASK=False.
        stride_im_t = 0
        b_vl_ptr = bias_1d

    if has_out_re:
        re_ptr = out_routed_experts
        stride_re_t = out_routed_experts.stride(0)
        stride_re_l = out_routed_experts.stride(1)
        stride_re_k = out_routed_experts.stride(2)
    else:
        re_ptr = out_ids  # Never written when HAS_OUT_RE=False.
        stride_re_t = 0
        stride_re_l = 0
        stride_re_k = 1

    block_e = triton.next_power_of_2(num_experts)
    block_k = triton.next_power_of_2(topk)
    num_warps = 2 if block_e <= 128 else 4

    _v41_fused_router_kernel[(num_tokens, )](
        logits,
        bias_1d,
        b_vl_ptr,
        img_mask_1d,
        out_w,
        out_ids,
        re_ptr,
        logits.stride(0),
        logits.stride(1),
        stride_im_t,
        out_w.stride(0),
        out_ids.stride(0),
        stride_re_t,
        stride_re_l,
        stride_re_k,
        num_tokens,
        num_experts,
        int(layer_id),
        float(routed_scaling_factor),
        float(eps),
        BLOCK_E=block_e,
        TOPK=topk,
        BLOCK_K=block_k,
        NORM_TOPK=norm_topk_prob,
        HAS_IMAGE_MASK=has_img,
        HAS_OUT_RE=has_out_re,
        num_warps=num_warps,
    )
    return out_w, out_ids


@triton.jit(do_not_specialize=['num_rows', 'stride_x_r', 'stride_o_r'])
def _v41_swiglu_clamp_kernel(
    x_ptr,
    out_ptr,
    stride_x_r,
    stride_o_r,
    num_rows,
    hidden,
    limit,
    HAS_LIMIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute ``silu(clamp(gate, max=limit)) * clamp(up, -limit, limit)``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < hidden
    base = x_ptr + row * stride_x_r
    gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base + hidden + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
    y = (gate * tl.sigmoid(gate)) * up
    tl.store(out_ptr + row * stride_o_r + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def v41_swiglu_clamp(gate_up: torch.Tensor, limit: float | None = 10.0) -> torch.Tensor:
    """Fused asymmetric clamped SwiGLU matching DeepSeek-V4/V4.1 shared experts.

    Args:
        gate_up: ``[..., 2 * I]`` BF16/FP16/FP32 concatenated ``[gate, up]``.
        limit: Asymmetric clamp threshold (``gate <= limit``,
            ``-limit <= up <= limit``). Disabled when ``None`` or ``<= 0``.

    Returns:
        ``[..., I]`` tensor with the same dtype as ``gate_up``.
    """
    if gate_up.size(-1) % 2 != 0:
        raise ValueError(f'v41_swiglu_clamp requires even last dim, got {gate_up.size(-1)}.')
    hidden = gate_up.size(-1) // 2
    out_shape = (*gate_up.shape[:-1], hidden)
    out = torch.empty(out_shape, dtype=gate_up.dtype, device=gate_up.device)
    if out.numel() == 0:
        return out

    x_2d = gate_up.reshape(-1, 2 * hidden)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    num_rows = x_2d.size(0)
    block_n = 256 if hidden <= 512 else 512
    grid = (num_rows, triton.cdiv(hidden, block_n))
    has_limit = limit is not None and limit > 0.0
    _v41_swiglu_clamp_kernel[grid](
        x_2d,
        out.view(num_rows, hidden),
        x_2d.stride(0),
        hidden,
        num_rows,
        hidden,
        float(limit) if has_limit else 0.0,
        HAS_LIMIT=has_limit,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out
