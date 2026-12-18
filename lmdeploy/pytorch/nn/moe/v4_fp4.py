# Copyright (c) OpenMMLab. All rights reserved.

import torch
from torch import nn

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.moe import FusedMoEV4FP4BuildSpec
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.distributed import get_dist_manager, get_ep_world_rank, get_tp_world_rank
from lmdeploy.pytorch.models.patch import get_build_model_context

from .base import moe_reduce
from .base import split_size as _split_size

_RAW_FP4_DTYPES = (torch.int8, torch.uint8)
if hasattr(torch, 'float4_e2m1fn_x2'):
    _RAW_FP4_DTYPES = (*_RAW_FP4_DTYPES, torch.float4_e2m1fn_x2)
_RAW_E8M0_DTYPES = (torch.float8_e8m0fnu, torch.uint8)


def _copy_raw_or_cast(dst: torch.Tensor, src: torch.Tensor, raw_dtypes: tuple[torch.dtype, ...]):
    """Copy packed 1-byte tensors via uint8 views so raw bit patterns stay exact."""
    assert dst.shape == src.shape, f'Shape mismatch: target {dst.shape}, loaded {src.shape}'
    if dst.dtype in raw_dtypes and src.dtype in raw_dtypes:
        if src.ndim > 0 and src.stride(-1) != 1:
            src = src.contiguous()
        dst.view(torch.uint8).copy_(src.view(torch.uint8))
    else:
        dst.copy_(src.to(dst.device, dtype=dst.dtype))


class V4ExpertWeights(nn.Module):
    """Local expert-sharded V4 expert weights.

    The checkpoint-native storage is packed FP4 and is consumed directly by the Triton V4 FP4 MoE kernel.
    """

    def __init__(self,
                 num_local_experts: int,
                 in_features: int,
                 out_features: int,
                 expert_offset: int,
                 weight_type: str,
                 device: torch.device):
        super().__init__()
        self.num_local_experts = num_local_experts
        self.in_features = in_features
        self.out_features = out_features
        self.expert_offset = expert_offset
        self.weight_type = weight_type
        self.half_out = out_features // 2

        weight = torch.empty((num_local_experts, out_features, in_features // 2), dtype=torch.int8, device=device)
        scale = torch.empty((num_local_experts, out_features, in_features // 32),
                            dtype=torch.float8_e8m0fnu,
                            device=device)
        self._canonical_weight_shape = tuple(weight.shape)
        self._canonical_scale_shape = tuple(scale.shape)
        self._weight_repacked = False
        self._scale_repacked = False
        self.register_parameter('weight', nn.Parameter(weight, requires_grad=False))
        self.register_parameter('scale', nn.Parameter(scale, requires_grad=False))

        self.weight.weight_loader = self.weight_loader
        self.scale.weight_loader = self.scale_loader

    @property
    def _repacked(self) -> bool:
        return self._weight_repacked and self._scale_repacked

    def _reset_if_repacked(self, param: nn.Parameter, *, is_scale: bool):
        if is_scale:
            if not self._scale_repacked:
                return
            self._scale_repacked = False
            canon_shape, canon_dtype = self._canonical_scale_shape, torch.float8_e8m0fnu
        else:
            if not self._weight_repacked:
                return
            self._weight_repacked = False
            canon_shape, canon_dtype = self._canonical_weight_shape, torch.int8
        if tuple(param.data.shape) != canon_shape or param.data.dtype != canon_dtype:
            param.data = torch.empty(canon_shape, dtype=canon_dtype, device=param.device)

    def _get_local_param(self, param: nn.Parameter, expert_id: int, shard_id: str):
        local_id = expert_id - self.expert_offset
        if local_id < 0 or local_id >= self.num_local_experts:
            return None
        if self.weight_type == 'gate_up':
            if shard_id == 'gate':
                return param.data[local_id, :self.half_out]
            if shard_id == 'up':
                return param.data[local_id, self.half_out:]
        elif self.weight_type == 'down' and shard_id == 'down':
            return param.data[local_id]
        raise RuntimeError(f'Unsupported shard_id={shard_id} for weight_type={self.weight_type}')

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, expert_id: int, shard_id: str):
        local_id = expert_id - self.expert_offset
        if local_id < 0 or local_id >= self.num_local_experts:
            return
        self._reset_if_repacked(param, is_scale=False)
        param_data = self._get_local_param(param, expert_id, shard_id)
        _copy_raw_or_cast(param_data, loaded_weight, _RAW_FP4_DTYPES)

    def scale_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, expert_id: int, shard_id: str):
        local_id = expert_id - self.expert_offset
        if local_id < 0 or local_id >= self.num_local_experts:
            return
        self._reset_if_repacked(param, is_scale=True)
        param_data = self._get_local_param(param, expert_id, shard_id)
        _copy_raw_or_cast(param_data, loaded_weight, _RAW_E8M0_DTYPES)

    def update(self, weight: torch.Tensor, scale: torch.Tensor, *, repacked: bool = False):
        if weight is not self.weight:
            weight_loader = self.weight.weight_loader
            weight = nn.Parameter(weight, requires_grad=False)
            weight.weight_loader = weight_loader
            self.register_parameter('weight', weight)
        if scale is not self.scale:
            scale_loader = self.scale.weight_loader
            scale = nn.Parameter(scale, requires_grad=False)
            scale.weight_loader = scale_loader
            self.register_parameter('scale', scale)
        self._weight_repacked = repacked
        self._scale_repacked = repacked


class V4ExpertTPWeights(nn.Module):
    """Checkpoint-native V4 expert weights for TP-sharded fused MoE.

    Unlike the older experimental implementation, these tensors keep all routed experts and shard only the expert FFN
    dimension across TP ranks. That matches lmdeploy's generic fused-MoE runtime and the vLLM integration strategy we
    are aligning to.
    """

    def __init__(self,
                 num_experts: int,
                 hidden_dim: int,
                 ffn_dim: int,
                 weight_type: str,
                 device: torch.device):
        super().__init__()
        tp, rank = get_tp_world_rank('moe')
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.weight_type = weight_type
        self.tp = tp
        self.rank = rank
        self.local_ffn_dim = _split_size(ffn_dim, tp, 128)[rank]
        self.ffn_split_sizes = _split_size(ffn_dim, tp, 128)

        if weight_type == 'gate_up':
            weight = torch.empty((num_experts, self.local_ffn_dim * 2, hidden_dim // 2),
                                  dtype=torch.int8, device=device)
            scale = torch.empty((num_experts, self.local_ffn_dim * 2, hidden_dim // 32),
                                dtype=torch.float8_e8m0fnu,
                                device=device)
        elif weight_type == 'down':
            weight = torch.empty((num_experts, hidden_dim, self.local_ffn_dim // 2),
                                 dtype=torch.int8, device=device)
            scale = torch.empty((num_experts, hidden_dim, self.local_ffn_dim // 32),
                                dtype=torch.float8_e8m0fnu,
                                device=device)
        else:
            raise RuntimeError(f'Unsupported V4 expert weight_type: {weight_type}')

        self._canonical_weight_shape = tuple(weight.shape)
        self._canonical_scale_shape = tuple(scale.shape)
        self._weight_repacked = False
        self._scale_repacked = False
        self.register_parameter('weight', nn.Parameter(weight, requires_grad=False))
        self.register_parameter('scale', nn.Parameter(scale, requires_grad=False))
        self.weight.weight_loader = self.weight_loader
        self.scale.weight_loader = self.scale_loader

    @property
    def _repacked(self) -> bool:
        return self._weight_repacked and self._scale_repacked

    def _reset_if_repacked(self, param: nn.Parameter, *, is_scale: bool):
        if is_scale:
            if not self._scale_repacked:
                return
            self._scale_repacked = False
            canon_shape, canon_dtype = self._canonical_scale_shape, torch.float8_e8m0fnu
        else:
            if not self._weight_repacked:
                return
            self._weight_repacked = False
            canon_shape, canon_dtype = self._canonical_weight_shape, torch.int8
        if tuple(param.data.shape) != canon_shape or param.data.dtype != canon_dtype:
            param.data = torch.empty(canon_shape, dtype=canon_dtype, device=param.device)

    def _split_loaded_weight(self, loaded_weight: torch.Tensor, dim: int, sizes: list[int]):
        return loaded_weight.split(sizes, dim=dim)[self.rank].contiguous()

    def _chunk_loaded_weight(self, loaded_weight: torch.Tensor, shard_id: str, is_scale: bool):
        if self.tp == 1:
            return loaded_weight
        if self.weight_type == 'gate_up':
            assert shard_id in ('gate', 'up')
            return self._split_loaded_weight(loaded_weight, dim=0, sizes=self.ffn_split_sizes)
        assert shard_id == 'down'
        if is_scale:
            sizes = [size // 32 for size in self.ffn_split_sizes]
        else:
            sizes = [size // 2 for size in self.ffn_split_sizes]
        return self._split_loaded_weight(loaded_weight, dim=1, sizes=sizes)

    def _get_target_slice(self, param: nn.Parameter, expert_id: int, shard_id: str):
        if self.weight_type == 'gate_up':
            half_out = self.local_ffn_dim
            if shard_id == 'gate':
                return param.data[expert_id, :half_out]
            if shard_id == 'up':
                return param.data[expert_id, half_out:]
        elif self.weight_type == 'down' and shard_id == 'down':
            return param.data[expert_id]
        raise RuntimeError(f'Unsupported shard_id={shard_id} for weight_type={self.weight_type}')

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, expert_id: int, shard_id: str):
        self._reset_if_repacked(param, is_scale=False)
        loaded_weight = self._chunk_loaded_weight(loaded_weight, shard_id, is_scale=False)
        target = self._get_target_slice(param, expert_id, shard_id)
        _copy_raw_or_cast(target, loaded_weight, _RAW_FP4_DTYPES)

    def scale_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, expert_id: int, shard_id: str):
        self._reset_if_repacked(param, is_scale=True)
        loaded_weight = self._chunk_loaded_weight(loaded_weight, shard_id, is_scale=True)
        target = self._get_target_slice(param, expert_id, shard_id)
        _copy_raw_or_cast(target, loaded_weight, _RAW_E8M0_DTYPES)

    def update(self, weight: torch.Tensor, scale: torch.Tensor, *, repacked: bool = False):
        if weight is not self.weight:
            weight_loader = self.weight.weight_loader
            weight = nn.Parameter(weight, requires_grad=False)
            weight.weight_loader = weight_loader
            self.register_parameter('weight', weight)
        if scale is not self.scale:
            scale_loader = self.scale.weight_loader
            scale = nn.Parameter(scale, requires_grad=False)
            scale.weight_loader = scale_loader
            self.register_parameter('scale', scale)
        self._weight_repacked = repacked
        self._scale_repacked = repacked


class FusedMoEV4FP4(nn.Module):
    """Fused MoE for DeepSeek-V4 routed experts with TP + EP support.

    Follows the same pattern as FusedMoEBlockedF8: one class handles both
    TP and EP modes internally. The weight attribute names (gate_up, down)
    are the same regardless of mode; the weight_loader on each parameter
    handles TP/EP sharding internally.

    - TP mode (ep_size == 1): V4ExpertTPWeights — all experts, FFN dim sharded by TP rank.
      Uses TritonFusedMoEV4TPImpl + moe_reduce all-reduce.
    - EP mode (ep_size > 1): V4ExpertWeights — subset of experts, full FFN dim.
      Uses TritonFusedMoEV4FP4EPImpl (handles dispatch/combine internally, no all-reduce).
    """

    def __init__(self,
                 hidden_dim: int,
                 ffn_dim: int,
                 num_experts: int,
                 top_k: int,
                 swiglu_limit: float = 0.0,
                 device: torch.device | None = None,
                 act_group_size: int = 128):
        super().__init__()
        if act_group_size not in (32, 128):
            raise ValueError(f'Unsupported act_group_size={act_group_size}; expected 32 or 128.')
        device = device or torch.device('cpu')

        dist_ctx = get_dist_manager().current_context()
        dist_config = dist_ctx.dist_config

        self.ep_size, ep_rank = get_ep_world_rank()
        tp, tp_rank = get_tp_world_rank('moe')
        _, tp_mode = dist_config.get_tp_by_layer('moe')

        self.tp = tp
        self.tp_rank = tp_rank
        self.tp_mode = tp_mode
        self.tp_group = dist_ctx.moe_tp_group.gpu_group
        self.attn_tp_group = getattr(dist_ctx, 'attn_tp_group', None)
        self.ep_group = getattr(dist_ctx, 'ep_gpu_group', None)
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.top_k = top_k

        if self.ep_size > 1 and dist_config.enable_eplb:
            raise NotImplementedError('DeepSeek-V4 FP4 EP does not support enable_eplb yet.')

        build_ctx = get_build_model_context()

        if self.ep_size > 1:
            # EP mode: each rank holds num_experts // ep_size experts.
            if num_experts % self.ep_size != 0:
                raise RuntimeError(f'Number of experts ({num_experts}) must be divisible by ep ({self.ep_size}).')
            num_local_experts = num_experts // self.ep_size
            expert_offset = ep_rank * num_local_experts
            self.expert_offset = expert_offset

            self.gate_up = V4ExpertWeights(num_local_experts,
                                           hidden_dim,
                                           ffn_dim * 2,
                                           expert_offset=expert_offset,
                                           weight_type='gate_up',
                                           device=device)
            self.down = V4ExpertWeights(num_local_experts,
                                        ffn_dim,
                                        hidden_dim,
                                        expert_offset=expert_offset,
                                        weight_type='down',
                                        device=device)

            self.impl = get_backend().build_op(
                FusedMoEV4FP4BuildSpec(
                    top_k=top_k,
                    num_experts=num_experts,
                    hidden_dim=hidden_dim,
                    ffn_dim=ffn_dim,
                    expert_offset=expert_offset,
                    swiglu_limit=swiglu_limit,
                    scale_fmt='ue8m0',
                    ep_size=self.ep_size,
                    ep_group=dist_ctx.ep_gpu_group,
                    num_max_dispatch_tokens_per_rank=build_ctx.deep_ep_max_tokens_per_rank,
                ),
                enable_deterministic=build_ctx.enable_deterministic,
            )
        else:
            # TP-only mode: all experts, FFN dim sharded by TP rank.
            self.expert_offset = 0
            local_ffn_dim = _split_size(ffn_dim, tp, 128)[tp_rank]

            self.gate_up = V4ExpertTPWeights(num_experts,
                                             hidden_dim,
                                             ffn_dim,
                                             weight_type='gate_up',
                                             device=device)
            self.down = V4ExpertTPWeights(num_experts,
                                          hidden_dim,
                                          ffn_dim,
                                          weight_type='down',
                                          device=device)

            self.impl = get_backend().build_op(
                FusedMoEV4FP4BuildSpec(
                    top_k=top_k,
                    num_experts=num_experts,
                    hidden_dim=hidden_dim,
                    ffn_dim=local_ffn_dim,
                    expert_offset=0,
                    swiglu_limit=swiglu_limit,
                    scale_fmt='ue8m0',
                    ep_size=1,
                    ep_group=None,
                    num_max_dispatch_tokens_per_rank=build_ctx.deep_ep_max_tokens_per_rank,
                ),
                enable_deterministic=build_ctx.enable_deterministic,
            )

        self.act_group_size = act_group_size
        self._requires_ep_all_reduce = bool(getattr(self.impl, 'requires_ep_all_reduce', False))
        if hasattr(self.impl, 'set_act_group_size'):
            self.impl.set_act_group_size(act_group_size)

    def update_weights(self):
        mark_unrepacked = getattr(self.impl, 'mark_unrepacked', None)
        if mark_unrepacked is not None:
            mark_unrepacked(gate_up=not self.gate_up._repacked, down=not self.down._repacked)
        gate_up_weight, gate_up_scale, down_weight, down_scale = self.impl.update_weights(
            self.gate_up.weight, self.gate_up.scale, self.down.weight, self.down.scale)
        repacked = bool(getattr(self.impl, '_repacked', False))
        self.gate_up.update(gate_up_weight, gate_up_scale, repacked=repacked)
        self.down.update(down_weight, down_scale, repacked=repacked)

    @property
    def needs_post_all_reduce(self) -> bool:
        """True when forward() sums partial outputs across TP ranks after MoE."""
        if self.ep_size > 1:
            return self._requires_ep_all_reduce
        return self.tp > 1 and self.tp_mode == TPMode.DEFAULT

    def release_weights(self, *, drop_residuals: bool = False):
        release = getattr(self.impl, 'release_weights', None)
        if release is not None:
            release(drop_residuals=drop_residuals)
        if drop_residuals:
            for mod in (self.gate_up, self.down):
                mod._weight_repacked = False
                mod._scale_repacked = False

    def _apply(self, fn, recurse=True):
        """Release transient GPU buffers on offload and restore/repack on return to CUDA."""
        gate_up = self._modules.get('gate_up')
        weight = gate_up._parameters.get('weight') if gate_up is not None else None
        was_cuda = weight is not None and weight.is_cuda
        result = super()._apply(fn, recurse=recurse)
        impl = getattr(self, 'impl', None)
        if impl is None or gate_up is None:
            return result
        weight = gate_up._parameters.get('weight')
        if weight is None:
            return result
        is_cuda = weight.is_cuda
        if was_cuda and not is_cuda:
            if weight.device.type == 'meta':
                self.release_weights(drop_residuals=True)
            else:
                offload = getattr(impl, 'offload_residuals', None)
                if offload is not None:
                    offload(weight.device)
                self.release_weights(drop_residuals=False)
        elif not was_cuda and is_cuda:
            if getattr(impl, '_needs_repack', False):
                self.update_weights()
            elif getattr(impl, '_repacked', False):
                ensure = getattr(impl, 'ensure_buffers', None)
                if ensure is not None:
                    ensure(weight.device)
        elif was_cuda and is_cuda and getattr(impl, '_repacked', False):
            ensure = getattr(impl, 'ensure_buffers', None)
            if ensure is not None:
                ensure(weight.device)
        return result

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        shared_out: torch.Tensor | None = None,
        all_reduce: bool = True,
    ):
        out = self.impl.forward(hidden_states,
                                topk_weights,
                                topk_ids,
                                self.gate_up.weight,
                                self.gate_up.scale,
                                self.down.weight,
                                self.down.scale)
        if shared_out is not None:
            if shared_out.dtype != out.dtype:
                shared_out = shared_out.to(out.dtype)
            out.add_(shared_out)
        if not all_reduce:
            return out
        if self.ep_size > 1:
            if self._requires_ep_all_reduce:
                if self.attn_tp_group is not None and self.attn_tp_group.gpu_group is not None:
                    self.attn_tp_group.all_reduce_(out)
                elif self.ep_group is not None:
                    torch.distributed.all_reduce(out, group=self.ep_group)
            return out
        return moe_reduce(out, rank=self.tp_rank, tp_mode=self.tp_mode, group=self.tp_group)
