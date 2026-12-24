# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata, V41AttentionRunner
from lmdeploy.pytorch.backends.cuda.v4_compressor import _get_v4_packed_index_cache_views
from lmdeploy.pytorch.backends.rotary_embedding import RopeType, YarnParameters
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.configurations.deepseek_v41 import (
    get_v41_compress_ratios,
    get_v41_index_source_layer_ids,
    get_v41_kv_source_layer_ids,
)
from lmdeploy.pytorch.consts import (
    V4_PACKED_TOKEN_DIM,
    V41_BLOCK_SIZE,
    V41_COMPRESS_STATE_R2_CACHE_NAME,
    V41_COMPRESSED_KV_R1_CACHE_NAME,
    V41_COMPRESSED_KV_R2_CACHE_NAME,
    V41_ENGRAM_HISTORY_CACHE_NAME,
    V41_INDEX_KV_R1_CACHE_NAME,
    V41_INDEX_KV_R2_CACHE_NAME,
    V41_WINDOW_KV_CACHE_NAME,
    v4_packed_index_cache_shape,
)
from lmdeploy.pytorch.distributed import get_dcp_world_rank, get_dist_manager, get_tp_world_rank
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheBinding, BlockCacheRequest, BlockCacheRequestContext
from lmdeploy.pytorch.engine.input_process import BaseModelInputProcessor, PreprocessInputResult
from lmdeploy.pytorch.kernels.cuda.dsv4.hc_shifted_5120 import (
    SHIFTED_MHC_5120_MAX_TOKENS,
    can_use_shifted_mhc_5120,
    hc_mixes_prefill,
    l0_hc_mixes,
    presum_hc_fn,
    shifted_mhc_post_proj_norm,
    split_hc_fn_bf16x2,
    warmup_shifted_mhc_5120,
)
from lmdeploy.pytorch.kernels.cuda.v4_compressor import fill_compressed_kv
from lmdeploy.pytorch.kernels.cuda.v41_compressor import c2_compress_and_update_state
from lmdeploy.pytorch.kernels.cuda.v41_indexer import V41IndexerRunner
from lmdeploy.pytorch.kernels.cuda.v41_router import (
    V41_ROUTER_MAX_EXPERTS,
    V41_ROUTER_MAX_TOPK,
    v41_fused_router,
    v41_swiglu_clamp,
)
from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager
from lmdeploy.pytorch.models.deepseek_v4 import DeepseekV4BMM, V4Caches, _load_vector_shard, _v4_swiglu_impl
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMeta, CudaGraphMixin
from lmdeploy.pytorch.models.utils.model import DeployModelMixinV1, build_embedding
from lmdeploy.pytorch.multimodal.data_type import MultiModalData
from lmdeploy.pytorch.nn import ApplyRotaryEmb, HcPrePost, RMSNorm, SiluAndMul
from lmdeploy.pytorch.nn.linear import (
    build_colwise_linear,
    build_merged_colwise_linear,
    build_o_proj,
    build_rowwise_linear,
)
from lmdeploy.pytorch.nn.moe import FusedMoEV4FP4
from lmdeploy.pytorch.nn.moe.route import RouterGemm
from lmdeploy.pytorch.nn.rotary_embedding import build_rotary_embedding
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight
from lmdeploy.utils import get_logger
from lmdeploy.vl.constants import Modality

from .engram import EngramHasher, EngramLayout, V41Engram
from .engram_loader import clear_persistent_engram_shm_cache
from .image_processor import image_token_types, llm_grid
from .vision import (
    VL_DELIMITER_KEYS,
    V41Aligner,
    V41VisionArgs,
    V41VisionModel,
    build_image_span_embeddings,
    expected_vl_weight_names,
)

logger = get_logger('lmdeploy')

_LAYER_PREFIX_RE = re.compile(r'^layers\.(\d+)\.')
_EXPERT_PARAM_RE = re.compile(r'\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$')
_IMAGE_EXACT_KEYS = frozenset(VL_DELIMITER_KEYS)
_VISION_PREFIXES = ('vision.', 'aligner.')
_UNUSED_PREFIXES = ('mtp.',)
_STACKED_ATTN_MAPPING = (
    ('.attn.wq_a_wkv.', '.attn.wq_a.', 0),
    ('.attn.wq_a_wkv.', '.attn.wkv.', 1),
)
_STACKED_SHARED_EXPERT_MAPPING = (
    ('.w13', '.w1', 0),
    ('.w13', '.w3', 1),
)
# Minimum paged block-table bucket for decode CUDA graphs (256 * 64 = 16,384 tokens,
# matching the default candidate window) so graphs never size index buffers to
# num_gpu_blocks (~320K blocks on 4x H200 due to V4.1's 1,790 B/tok KV footprint).
_V41_CUDAGRAPH_MIN_BLOCK_BUCKET = 256
_DENSE_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@contextmanager
def _set_default_dtype(dtype: torch.dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _apply_rotary_single_inplace(
    apply_rotary: ApplyRotaryEmb,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    """Apply complex RoPE in place without ``forward_single``'s copy-back."""
    if x.numel() == 0:
        return
    if x.is_cuda:
        x_3d: torch.Tensor | None = None
        if x.dim() == 3:
            x_3d = x
        elif x.dim() == 4 and x.size(0) == 1:
            x_3d = x[0]
        elif x.dim() == 4 and x.stride(0) == x.size(1) * x.stride(1):
            x_3d = x.view(x.size(0) * x.size(1), x.size(2), x.size(3))
        if x_3d is not None:
            dummy_k = x_3d.new_empty(x_3d.size(0), 0, x_3d.size(-1))
            apply_rotary(x_3d, dummy_k, cos, sin, inplace=True, complex_mode=True)
            return
    apply_rotary.forward_single(x, cos, sin, inplace=True, complex_mode=True)


def _can_fuse_shared_all_reduce(experts: FusedMoEV4FP4, attn_tp: int, dist_cfg: Any) -> bool:
    """Return whether ``shared_experts`` partial output can piggyback on ``experts``'s single AR."""
    if attn_tp <= 1 or not experts.needs_post_all_reduce or dist_cfg.dp != 1:
        return False
    attn_group = getattr(experts, 'attn_tp_group', None)
    attn_gpu_group = None if attn_group is None else attn_group.gpu_group
    if experts.ep_size > 1:
        return experts.ep_size == attn_tp and attn_gpu_group is not None
    return experts.tp == attn_tp and experts.tp_mode == TPMode.DEFAULT and experts.tp_group is attn_gpu_group


def _dequantize_wo_a_shard(
    weight: torch.Tensor,
    scale: torch.Tensor,
    world_size: int = 1,
    rank: int = 0,
) -> torch.Tensor:
    """Dequantize block-FP8 ``wo_a`` weight+scale into BF16, inferring block size."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(f'Expected 2D wo_a weight and scale, got {tuple(weight.shape)} and {tuple(scale.shape)}.')
    if weight.size(0) % scale.size(0) != 0 or weight.size(1) % scale.size(1) != 0:
        raise ValueError(f'Incompatible wo_a weight {tuple(weight.shape)} and scale {tuple(scale.shape)} shapes.')
    block_m = weight.size(0) // scale.size(0)
    block_n = weight.size(1) // scale.size(1)
    if world_size > 1:
        weight = weight.chunk(world_size, dim=0)[rank].contiguous()
        scale = scale.chunk(world_size, dim=0)[rank].contiguous()
    dequant = weight.unflatten(0, (-1, block_m)).unflatten(-1, (-1, block_n)).float()
    dequant = dequant * scale[:, None, :, None].float()
    return dequant.flatten(2, 3).flatten(0, 1).bfloat16()


def _resolve_engram_placement() -> str:
    """Resolve Engram placement from ``LMDEPLOY_ENGRAM_PLACEMENT`` (auto|cpu|gpu)."""
    raw = os.environ.get('LMDEPLOY_ENGRAM_PLACEMENT', envs.engram_placement).strip().lower()
    if raw not in ('auto', 'cpu', 'gpu'):
        raise ValueError(f'Invalid LMDEPLOY_ENGRAM_PLACEMENT={raw!r}; expected auto, cpu, or gpu.')
    if raw == 'auto':
        tp_world_size, _ = get_tp_world_rank('attn')
        return 'cpu' if tp_world_size < 8 else 'gpu'
    return raw


def _has_tokenizer_json(model_path: str | None) -> bool:
    if not model_path:
        return False
    return os.path.isfile(os.path.join(model_path, 'tokenizer.json'))


def _map_v41_expert_param_name(name: str) -> tuple[str, int, str] | None:
    """Map checkpoint ``layers.L.ffn.experts.E.w{1,2,3}.{weight,scale}`` to FusedMoEV4FP4."""
    match = _EXPERT_PARAM_RE.search(name)
    if match is None:
        return None
    expert_id = int(match.group(1))
    proj = match.group(2)
    suffix = match.group(3)
    prefix = name[:match.start()]
    if proj == 'w1':
        return f'{prefix}.ffn.experts.gate_up.{suffix}', expert_id, 'gate'
    if proj == 'w3':
        return f'{prefix}.ffn.experts.gate_up.{suffix}', expert_id, 'up'
    return f'{prefix}.ffn.experts.down.{suffix}', expert_id, 'down'


@dataclass
class V41Args:
    dim: int
    n_heads: int
    vocab_size: int
    moe_inter_dim: int
    n_layers: int
    n_routed_experts: int
    n_shared_experts: int
    n_activated_experts: int
    score_func: str
    norm_topk_prob: bool
    route_scale: float
    swiglu_limit: float
    q_lora_rank: int
    head_dim: int
    rope_head_dim: int
    norm_eps: float
    o_groups: int
    o_lora_rank: int
    window_size: int
    compress_ratios: tuple[int, ...]
    kv_source_layer_ids: tuple[int, ...]
    index_source_layer_ids: tuple[int, ...]
    compress_rope_theta: float
    original_seq_len: int
    max_position_embeddings: int
    rope_theta: float
    rope_factor: float
    beta_fast: int
    beta_slow: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    attention_bias: bool
    engram_compressed_vocab_size: int
    engram_pad_token_id: int

    @classmethod
    def from_config(cls, config: Any) -> V41Args:
        text_cfg = getattr(config, 'text_config', config)
        rope_scaling = getattr(text_cfg, 'rope_scaling', None) or getattr(text_cfg, 'rope_parameters', None) or {}
        if not isinstance(rope_scaling, Mapping):
            rope_scaling = {}
        original_seq_len = int(rope_scaling.get('original_max_position_embeddings', 0) or 0)
        rope_factor = float(rope_scaling.get('factor', 1.0))
        beta_fast = int(rope_scaling.get('beta_fast', 32))
        beta_slow = int(rope_scaling.get('beta_slow', 1))
        return cls(
            dim=text_cfg.hidden_size,
            n_heads=text_cfg.num_attention_heads,
            vocab_size=text_cfg.vocab_size,
            moe_inter_dim=text_cfg.moe_intermediate_size,
            n_layers=text_cfg.num_hidden_layers,
            n_routed_experts=text_cfg.n_routed_experts,
            n_shared_experts=getattr(text_cfg, 'n_shared_experts', 1),
            n_activated_experts=text_cfg.num_experts_per_tok,
            score_func=getattr(text_cfg, 'scoring_func', 'sqrtsoftplus'),
            norm_topk_prob=getattr(text_cfg, 'norm_topk_prob', True),
            route_scale=float(getattr(text_cfg, 'routed_scaling_factor', 1.5)),
            swiglu_limit=float(getattr(text_cfg, 'swiglu_limit', 10.0)),
            q_lora_rank=text_cfg.q_lora_rank,
            head_dim=text_cfg.head_dim,
            rope_head_dim=text_cfg.qk_rope_head_dim,
            norm_eps=float(getattr(text_cfg, 'rms_norm_eps', 1e-20)),
            o_groups=text_cfg.o_groups,
            o_lora_rank=text_cfg.o_lora_rank,
            window_size=text_cfg.sliding_window,
            compress_ratios=tuple(get_v41_compress_ratios(config)),
            kv_source_layer_ids=tuple(get_v41_kv_source_layer_ids(config)),
            index_source_layer_ids=tuple(get_v41_index_source_layer_ids(config)),
            compress_rope_theta=float(getattr(text_cfg, 'compress_rope_theta', 160000.0)),
            original_seq_len=original_seq_len,
            max_position_embeddings=int(getattr(text_cfg, 'max_position_embeddings', 1048576)),
            rope_theta=float(getattr(text_cfg, 'rope_theta', 10000.0)),
            rope_factor=rope_factor,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            index_n_heads=text_cfg.index_n_heads,
            index_head_dim=text_cfg.index_head_dim,
            index_topk=text_cfg.index_topk,
            candidate_source_layer_id=int(getattr(text_cfg, 'candidate_source_layer_id', -1)),
            candidate_topk_blocks=int(getattr(text_cfg, 'candidate_topk_blocks', 2048)),
            candidate_block_size=int(getattr(text_cfg, 'candidate_block_size', 8)),
            hc_mult=text_cfg.hc_mult,
            hc_sinkhorn_iters=text_cfg.hc_sinkhorn_iters,
            hc_eps=float(text_cfg.hc_eps),
            attention_bias=bool(getattr(text_cfg, 'attention_bias', False)),
            engram_compressed_vocab_size=int(getattr(text_cfg, 'engram_compressed_vocab_size', 99092)),
            engram_pad_token_id=int(getattr(text_cfg, 'engram_pad_token_id', 2)),
        )


@dataclass
class V41SharedStepState:
    """Per-forward cross-layer attention sharing state (never persisted on ``self``)."""

    main_kv: torch.Tensor | None = None
    index_k: torch.Tensor | None = None
    index_out: Any = None
    candidate_blocks: torch.Tensor | None = None


class V41CacheOwner(nn.Module):
    """Block-cache owner attached solely to ``kv_source_layer_ids``."""

    def __init__(self, compress_ratio: int, head_dim: int, index_head_dim: int):
        super().__init__()
        if compress_ratio not in (1, 2):
            raise ValueError(f'V41CacheOwner requires compress_ratio in (1, 2), got {compress_ratio}.')
        self.compress_ratio = compress_ratio
        self.head_dim = head_dim
        self.index_head_dim = index_head_dim
        self.kv_cache_name = (
            V41_COMPRESSED_KV_R1_CACHE_NAME if compress_ratio == 1 else V41_COMPRESSED_KV_R2_CACHE_NAME
        )
        self.index_cache_name = (
            V41_INDEX_KV_R1_CACHE_NAME if compress_ratio == 1 else V41_INDEX_KV_R2_CACHE_NAME
        )
        self._bindings: dict[str, BlockCacheBinding] = {}

    def get_block_cache_requests(self, context: BlockCacheRequestContext) -> tuple[BlockCacheRequest, ...]:
        """Request one compressed-KV row and one packed index-K row."""
        kernel_block_size = context.geometry.kernel_block_size
        if kernel_block_size % self.compress_ratio != 0:
            raise ValueError(
                f'kernel_block_size={kernel_block_size} must be divisible by compress_ratio={self.compress_ratio}.'
            )
        entries_per_block = kernel_block_size // self.compress_ratio
        return (
            BlockCacheRequest(
                name=self.kv_cache_name,
                shape=(entries_per_block, V4_PACKED_TOKEN_DIM),
                dtype=torch.float8_e4m3fn,
                per_row_contiguous=True,
            ),
            BlockCacheRequest(
                name=self.index_cache_name,
                shape=v4_packed_index_cache_shape(entries_per_block, self.index_head_dim),
                dtype=torch.uint8,
                per_row_contiguous=True,
            ),
        )

    def bind_block_cache(self, binding: BlockCacheBinding) -> None:
        """Retain the consumer-row binding assigned by the cache collector."""
        self._bindings[binding.cache_name] = binding

    def resolve(self, block_caches: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve owned compressed-KV and index-K physical tensors."""
        if self.kv_cache_name not in self._bindings or self.index_cache_name not in self._bindings:
            raise RuntimeError('V41CacheOwner block caches have not been bound.')
        kv_binding = self._bindings[self.kv_cache_name]
        idx_binding = self._bindings[self.index_cache_name]
        get_row = getattr(block_caches, 'row', None)
        if get_row is not None:
            return (
                get_row(kv_binding.cache_name, kv_binding.consumer_row),
                get_row(idx_binding.cache_name, idx_binding.consumer_row),
            )
        return (
            block_caches[kv_binding.cache_name][kv_binding.consumer_row],
            block_caches[idx_binding.cache_name][idx_binding.consumer_row],
        )


class V41Compressor(nn.Module):
    """DeepSeek-V4.1 ratio-1 or ratio-2 KV compressor returning pre-RoPE latents."""

    def __init__(
        self,
        args: V41Args,
        layer_id: int,
        compress_ratio: int,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.compress_ratio = compress_ratio
        self.head_dim = args.head_dim
        self.enable_deterministic = get_build_model_context().enable_deterministic
        self.norm = RMSNorm(args.head_dim, args.norm_eps, dtype=dtype, device=device)
        self.register_buffer('_wkv_hi', None, persistent=False)
        self.register_buffer('_wkv_lo', None, persistent=False)
        self.register_buffer('_wgate_hi', None, persistent=False)
        self.register_buffer('_wgate_lo', None, persistent=False)
        self.router_gemm: RouterGemm | None = None
        self._can_use_router_gemm = False
        if compress_ratio == 1:
            self.wkv = build_colwise_linear(args.dim, args.head_dim, False, dtype=dtype, device=device, is_tp=False)
            self.wgate = None
        elif compress_ratio == 2:
            # Ratio-2 pair softmax pooling runs in FP32; cast pooled KV back to BF16 before RMSNorm.
            self.wkv = build_colwise_linear(
                args.dim, args.head_dim, False, dtype=torch.float32, device=device, is_tp=False
            )
            self.wgate = build_colwise_linear(
                args.dim, args.head_dim, False, dtype=torch.float32, device=device, is_tp=False
            )
            self._ensure_router_gemm(device)
        else:
            raise ValueError(f'V41Compressor requires compress_ratio in (1, 2), got {compress_ratio}.')

    def _ensure_router_gemm(self, device: torch.device | str | None) -> bool:
        if self.compress_ratio != 2 or self.enable_deterministic:
            return False
        if self.router_gemm is None:
            if not torch.cuda.is_available() or device is None or torch.device(device).type != 'cuda':
                return False
            self.router_gemm = RouterGemm(out_dtype=torch.float32)
            self._can_use_router_gemm = bool(getattr(self.router_gemm.impl, 'allow_cublas_router_gemm', False))
        return self._can_use_router_gemm

    def update_weights(self) -> None:
        """Cache BF16x2 splits of ratio-2 FP32 weights for Hopper/Blackwell BF16->FP32 GEMM."""
        if (
            self.compress_ratio != 2
            or self.enable_deterministic
            or self.wkv.weight.device.type != 'cuda'
            or not self._ensure_router_gemm(self.wkv.weight.device)
        ):
            self._wkv_hi = self._wkv_lo = self._wgate_hi = self._wgate_lo = None
            return
        assert self.wgate is not None
        wkv_hi, wkv_lo = split_hc_fn_bf16x2(self.wkv.weight.detach())
        wgate_hi, wgate_lo = split_hc_fn_bf16x2(self.wgate.weight.detach())
        self._wkv_hi = wkv_hi
        self._wkv_lo = wkv_lo if bool(wkv_lo.any().item()) else None
        self._wgate_hi = wgate_hi
        self._wgate_lo = wgate_lo if bool(wgate_lo.any().item()) else None

    def forward(
        self,
        x: torch.Tensor,
        slot: torch.Tensor,
        caches: V4Caches,
        v41_meta: V41AttentionMetadata,
    ) -> torch.Tensor:
        if self.compress_ratio == 1:
            return self.norm(self.wkv(x)).view(-1, self.head_dim)

        if (
            not self.enable_deterministic
            and self._wkv_hi is not None
            and self._wgate_hi is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.numel() > 0
            and self._wkv_hi.device == x.device
            and self._ensure_router_gemm(x.device)
            and self.router_gemm is not None
        ):
            x_2d = x.reshape(-1, x.size(-1))
            kv = self.router_gemm(x_2d, self._wkv_hi)
            if self._wkv_lo is not None:
                kv = kv + self.router_gemm(x_2d, self._wkv_lo)
            score = self.router_gemm(x_2d, self._wgate_hi)
            if self._wgate_lo is not None:
                score = score + self.router_gemm(x_2d, self._wgate_lo)
        else:
            x_f32 = x.float()
            kv = self.wkv(x_f32).view(-1, self.head_dim)
            score = self.wgate(x_f32).view(-1, self.head_dim)
        state = caches.state_cache(V41_COMPRESS_STATE_R2_CACHE_NAME, self.layer_id)
        pooled = c2_compress_and_update_state(kv, score, state, slot, v41_meta)
        return self.norm(pooled.to(x.dtype))


class V41Indexer(nn.Module):
    """DeepSeek-V4.1 sparse indexer (no Hadamard transform, no separate compressor)."""

    def __init__(
        self,
        config: Any,
        args: V41Args,
        layer_id: int,
        compress_ratio: int,
        owns_k: bool,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.compress_ratio = compress_ratio
        self.owns_k = owns_k
        self.is_candidate_source = layer_id == args.candidate_source_layer_id
        self.uses_candidates = 0 <= args.candidate_source_layer_id < layer_id
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim

        quant_config = getattr(config, 'quantization_config', None)
        self.wq_b = build_colwise_linear(
            args.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=False,
            quant_config=quant_config,
            prefix=f'layers.{layer_id}.attn.indexer.wq_b',
        )
        self.weights_proj = build_colwise_linear(
            args.dim,
            self.n_heads,
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=False,
        )
        if owns_k:
            self.wk = build_colwise_linear(
                args.head_dim,
                self.head_dim,
                bias=False,
                dtype=dtype,
                device=device,
                is_tp=False,
            )
            self.k_norm = RMSNorm(self.head_dim, args.norm_eps, dtype=dtype, device=device)
        else:
            self.wk = None
            self.k_norm = None

        self.runner = V41IndexerRunner(
            index_topk=args.index_topk,
            compress_ratio=compress_ratio,
            num_heads=self.n_heads,
            head_dim=self.head_dim,
            is_candidate_source=self.is_candidate_source,
            uses_candidates=self.uses_candidates,
            candidate_topk_blocks=args.candidate_topk_blocks,
            candidate_block_size=args.candidate_block_size,
            deterministic=get_build_model_context().enable_deterministic,
        )
        self.apply_rotary = ApplyRotaryEmb(enable_fp32_compute=True)

    def write_k(
        self,
        latent: torch.Tensor,
        index_k_cache: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Project, rotate, and scatter pre-RoPE latent keys into ``index_k_cache``."""
        assert self.wk is not None and self.k_norm is not None
        rd = self.rope_head_dim
        cos_c, sin_c = compress_pos_emb
        k = self.k_norm(self.wk(latent))
        k_rope = k[..., -rd:].unsqueeze(1)
        _apply_rotary_single_inplace(self.apply_rotary, k_rope, cos_c, sin_c)
        k_values, k_scales = _get_v4_packed_index_cache_views(index_k_cache, self.head_dim)
        fill_compressed_kv(
            k,
            k_values,
            v41_meta.cu_q_seqlens,
            v41_meta.kv_seqlens,
            v41_meta.block_offsets,
            self.compress_ratio,
            v41_meta.block_size,
            v41_meta.max_q_seqlen,
            kv_scale_cache=k_scales,
            is_decoding=v41_meta.is_decoding,
        )

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        index_k_cache: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor],
        shared_state: V41SharedStepState,
        skip_k_write: bool = False,
    ):
        rd = self.rope_head_dim
        if self.owns_k and not skip_k_write:
            assert latent is not None
            self.write_k(latent, index_k_cache, v41_meta, compress_pos_emb)

        cos, sin, _ = rotary_pos_emb
        q = self.wq_b(qr).unflatten(-1, (self.n_heads, self.head_dim))
        _apply_rotary_single_inplace(self.apply_rotary, q[..., -rd:], cos, sin)
        weights = self.weights_proj(x) * (self.head_dim**-0.5 * self.n_heads**-0.5)

        candidates = shared_state.candidate_blocks if self.uses_candidates else None
        index_out, new_candidates = self.runner(q, weights, index_k_cache, v41_meta, candidate_blocks=candidates)
        if self.is_candidate_source:
            shared_state.candidate_blocks = new_candidates
        return index_out


class V41Attention(nn.Module):
    """DeepSeek-V4.1 latent attention with sliding window and shared compressed KV."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        args: V41Args,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__()
        quant_config = getattr(config, 'quantization_config', None)
        world_size, _ = get_tp_world_rank('attn')
        if args.o_groups % world_size != 0:
            raise ValueError(f'o_groups={args.o_groups} must be divisible by attn_tp={world_size}.')
        if args.n_heads % world_size != 0:
            raise ValueError(f'n_heads={args.n_heads} must be divisible by attn_tp={world_size}.')

        self.layer_id = layer_id
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size
        self.head_dim = args.head_dim
        self.q_lora_rank = args.q_lora_rank
        self.rope_head_dim = args.rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = args.o_groups // world_size
        self.o_lora_rank = args.o_lora_rank
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer_id]
        self.softmax_scale = self.head_dim**-0.5
        self.is_kv_source = layer_id in args.kv_source_layer_ids
        self.is_index_source = layer_id in args.index_source_layer_ids

        self.attn_sink = nn.Parameter(
            torch.empty(self.n_local_heads, dtype=torch.float32, device=device), requires_grad=False
        )
        self.attn_sink.weight_loader = _load_vector_shard

        self.wq_a_wkv = build_merged_colwise_linear(
            args.dim,
            [args.q_lora_rank, args.head_dim],
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=False,
            check_dist=False,
            quant_config=quant_config,
            layer_type='attn',
            prefix=f'layers.{layer_id}.attn.wq_a_wkv',
        )
        block_size = getattr(self.wq_a_wkv, 'block_size', 1)
        if block_size > 1 and args.q_lora_rank % block_size != 0:
            raise ValueError(
                f'q_lora_rank={args.q_lora_rank} must be divisible by block_size={block_size} for fused wq_a_wkv.'
            )
        self.q_norm = RMSNorm(args.q_lora_rank, args.norm_eps, dtype=dtype, device=device)
        self.wq_b = build_colwise_linear(
            args.q_lora_rank,
            args.n_heads * args.head_dim,
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=True,
            quant_config=quant_config,
            prefix=f'layers.{layer_id}.attn.wq_b',
        )
        self.kv_norm = RMSNorm(args.head_dim, args.norm_eps, dtype=dtype, device=device)
        self.wo_a = DeepseekV4BMM(
            self.n_groups,
            args.n_heads * args.head_dim // self.n_groups,
            args.o_lora_rank,
            dtype=dtype,
            device=device,
        )
        self.wo_b = build_o_proj(
            args.o_groups * args.o_lora_rank,
            args.dim,
            bias=args.attention_bias,
            dtype=dtype,
            device=device,
            is_tp=True,
            quant_config=quant_config,
            prefix=f'layers.{layer_id}.attn.wo_b',
        )

        self.cache_owner: V41CacheOwner | None = None
        self.compressor: V41Compressor | None = None
        self.indexer: V41Indexer | None = None
        if self.is_kv_source:
            self.cache_owner = V41CacheOwner(self.compress_ratio, self.head_dim, args.index_head_dim)
            self.compressor = V41Compressor(args, layer_id, self.compress_ratio, dtype=dtype, device=device)
        if self.is_index_source:
            self.indexer = V41Indexer(
                config, args, layer_id, self.compress_ratio, owns_k=self.is_kv_source, dtype=dtype, device=device
            )

        self.attn_runner = V41AttentionRunner(
            head_dim=self.head_dim,
            scale=self.softmax_scale,
            window_size=self.window_size,
            compress_ratio=self.compress_ratio,
        )
        self.apply_rotary = ApplyRotaryEmb(enable_fp32_compute=True)

    def forward_kv(
        self,
        x: torch.Tensor,
        caches: V4Caches,
        v41_meta: V41AttentionMetadata,
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor],
        shared_state: V41SharedStepState,
        slot: torch.Tensor | None = None,
    ) -> None:
        """Write full-sequence ratio-1 compressed KV and index K prior to decoder replay trim."""
        if not self.is_kv_source or self.compress_ratio != 1:
            raise ValueError(
                f'forward_kv requires a ratio-1 KV source layer, got layer {self.layer_id} '
                f'(is_kv_source={self.is_kv_source}, compress_ratio={self.compress_ratio}).'
            )
        assert self.cache_owner is not None and self.compressor is not None
        main_kv_cache, index_k_cache = self.cache_owner.resolve(caches.block_caches)
        shared_state.main_kv = main_kv_cache
        shared_state.index_k = index_k_cache
        latent = self.compressor(x, slot, caches, v41_meta)
        if self.is_index_source and self.indexer is not None and self.indexer.owns_k:
            self.indexer.write_k(latent, index_k_cache, v41_meta, compress_pos_emb)
        rd = self.rope_head_dim
        cos_c, sin_c = compress_pos_emb
        latent_rope = latent[..., -rd:].unsqueeze(1)
        _apply_rotary_single_inplace(self.apply_rotary, latent_rope, cos_c, sin_c)
        fill_compressed_kv(
            latent,
            None,
            v41_meta.cu_q_seqlens,
            v41_meta.kv_seqlens,
            v41_meta.block_offsets,
            self.compress_ratio,
            v41_meta.block_size,
            v41_meta.max_q_seqlen,
            fp8_cache=main_kv_cache,
            is_decoding=v41_meta.is_decoding,
        )

    def forward(
        self,
        x: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        slot: torch.Tensor,
        caches: V4Caches,
        shared_state: V41SharedStepState,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        skip_kv_write: bool = False,
    ) -> torch.Tensor:
        rd = self.rope_head_dim
        cos, sin, neg_sin = rotary_pos_emb

        q_a, kv_in = self.wq_a_wkv(x).split((self.q_lora_rank, self.head_dim), dim=-1)
        qr = self.q_norm(q_a)
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        kv = self.kv_norm(kv_in)

        if q.numel() > 0:
            if q.is_cuda and q.size(0) == 1:
                self.apply_rotary(
                    q[0, :, :, -rd:],
                    kv[0, :, None, -rd:],
                    cos,
                    sin,
                    inplace=True,
                    complex_mode=True,
                )
            else:
                q_rope = q[..., -rd:]
                kv_rope = kv[..., -rd:]
                n_tokens = q_rope.shape[0] * q_rope.shape[1]
                q_rope_3d, kv_rope_3d = self.apply_rotary(
                    q_rope.reshape(n_tokens, self.n_local_heads, rd),
                    kv_rope.reshape(n_tokens, 1, rd),
                    cos,
                    sin,
                    inplace=False,
                    complex_mode=True,
                )
                q[..., -rd:] = q_rope_3d.reshape_as(q_rope)
                kv[..., -rd:] = kv_rope_3d.reshape_as(kv_rope)

        main_kv_cache = None
        index_out = None
        if self.compress_ratio > 0:
            assert compress_pos_emb is not None
            latent = None
            if self.is_kv_source and not skip_kv_write:
                assert self.cache_owner is not None and self.compressor is not None
                main_kv_cache, index_k_cache = self.cache_owner.resolve(caches.block_caches)
                shared_state.main_kv = main_kv_cache
                shared_state.index_k = index_k_cache
                latent = self.compressor(x, slot, caches, v41_meta)
            else:
                main_kv_cache = shared_state.main_kv
                index_k_cache = shared_state.index_k

            # Indexer must consume pre-RoPE latent before Attention rotates and writes main KV.
            if self.is_index_source:
                assert self.indexer is not None and index_k_cache is not None
                index_out = self.indexer(
                    x,
                    qr,
                    latent,
                    index_k_cache,
                    v41_meta,
                    rotary_pos_emb,
                    compress_pos_emb,
                    shared_state,
                    skip_k_write=skip_kv_write,
                )
                shared_state.index_out = index_out
            else:
                index_out = shared_state.index_out

            if self.is_kv_source and not skip_kv_write and latent is not None:
                cos_c, sin_c = compress_pos_emb
                latent_rope = latent[..., -rd:].unsqueeze(1)
                _apply_rotary_single_inplace(self.apply_rotary, latent_rope, cos_c, sin_c)
                fill_compressed_kv(
                    latent,
                    None,
                    v41_meta.cu_q_seqlens,
                    v41_meta.kv_seqlens,
                    v41_meta.block_offsets,
                    self.compress_ratio,
                    v41_meta.block_size,
                    v41_meta.max_q_seqlen,
                    fp8_cache=main_kv_cache,
                    is_decoding=v41_meta.is_decoding,
                )

        window_state_fp8 = caches.state_cache(V41_WINDOW_KV_CACHE_NAME, self.layer_id)
        out = self.attn_runner(
            q, kv, self.attn_sink, v41_meta, window_state_fp8, main_kv_cache, slot, index_out=index_out
        )

        # Inverse RoPE (conjugate) on the rotary tail prior to grouped wo_a BMM.
        _apply_rotary_single_inplace(self.apply_rotary, out[..., -rd:], cos, neg_sin)
        total_tokens = out.size(0) * out.size(1)
        proj_in = out.view(total_tokens, self.n_local_groups, -1)
        proj_out = proj_in.new_empty(*proj_in.shape[:-1], self.o_lora_rank)
        self.wo_a(proj_in, proj_out)
        return self.wo_b(proj_out.flatten(-2, -1).view(out.size(0), out.size(1), -1))


class V41Gate(nn.Module):
    """Ungrouped MoE router (``sqrtsoftplus`` + ``noaux_tc`` with text/VL bias)."""

    def __init__(self, args: V41Args, dtype: torch.dtype, device: torch.device | str | None):
        super().__init__()
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.norm_topk_prob = args.norm_topk_prob
        self.route_scale = args.route_scale
        self.enable_deterministic = get_build_model_context().enable_deterministic
        self.weight = nn.Parameter(
            torch.empty(args.n_routed_experts, args.dim, dtype=dtype, device=device), requires_grad=False
        )
        self.bias = nn.Parameter(
            torch.empty(args.n_routed_experts, dtype=torch.float32, device=device), requires_grad=False
        )
        # Always allocate bias_vl even in text-only mode for strict weight accounting.
        self.bias_vl = nn.Parameter(
            torch.empty(args.n_routed_experts, dtype=torch.float32, device=device), requires_grad=False
        )
        self.router_gemm: RouterGemm | None = None
        self._can_use_router_gemm = False
        self._ensure_router_gemm(device)
        self.register_buffer('_weight_hi', None, persistent=False)
        self.register_buffer('_weight_lo', None, persistent=False)

    def _ensure_router_gemm(self, device: torch.device | str | None) -> bool:
        if self.enable_deterministic:
            return False
        if self.router_gemm is None:
            if not torch.cuda.is_available() or device is None or torch.device(device).type != 'cuda':
                return False
            self.router_gemm = RouterGemm(out_dtype=torch.float32)
            self._can_use_router_gemm = bool(getattr(self.router_gemm.impl, 'allow_cublas_router_gemm', False))
        return self._can_use_router_gemm

    def update_weights(self) -> None:
        """Cache BF16x2 split only when ``weight`` is non-BF16 (BF16 runs ``RouterGemm`` directly)."""
        if (
            self.enable_deterministic
            or self.weight.device.type != 'cuda'
            or not self._ensure_router_gemm(self.weight.device)
            or self.weight.dtype == torch.bfloat16
        ):
            self._weight_hi = None
            self._weight_lo = None
            return
        w_hi, w_lo = split_hc_fn_bf16x2(self.weight.detach())
        self._weight_hi = w_hi
        self._weight_lo = w_lo if bool(w_lo.any().item()) else None

    def forward(
        self,
        x: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        out_routed_experts: torch.Tensor | None = None,
        layer_id: int = 0,
        ids_dtype: torch.dtype = torch.int64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            not self.enable_deterministic
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.numel() > 0
            and self._ensure_router_gemm(x.device)
            and self.router_gemm is not None
        ):
            if self.weight.dtype == torch.bfloat16:
                logits = self.router_gemm(x, self.weight)
            elif self._weight_hi is not None and self._weight_hi.device == x.device:
                logits = self.router_gemm(x, self._weight_hi)
                if self._weight_lo is not None:
                    logits = logits + self.router_gemm(x, self._weight_lo)
            else:
                logits = F.linear(x.float(), self.weight.float())
        else:
            logits = F.linear(x.float(), self.weight.float())

        if (
            logits.is_cuda
            and logits.dim() == 2
            and not self.enable_deterministic
            and self.score_func == 'sqrtsoftplus'
            and 1 <= logits.size(-1) <= V41_ROUTER_MAX_EXPERTS
            and 1 <= self.topk <= V41_ROUTER_MAX_TOPK
            and self.topk <= logits.size(-1)
        ):
            return v41_fused_router(
                logits,
                self.bias,
                topk=self.topk,
                routed_scaling_factor=self.route_scale,
                norm_topk_prob=self.norm_topk_prob,
                eps=1e-20,
                bias_vl=self.bias_vl,
                image_mask=image_mask,
                out_routed_experts=out_routed_experts,
                layer_id=layer_id,
                ids_dtype=ids_dtype,
            )

        if self.score_func == 'sqrtsoftplus':
            scores = F.softplus(logits).sqrt()
        elif self.score_func == 'sigmoid':
            scores = logits.sigmoid()
        elif self.score_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise ValueError(f'Unsupported DeepSeek-V4.1 scoring_func: {self.score_func!r}.')

        bias = self.bias
        if image_mask is not None:
            bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
        indices = (scores + bias).topk(self.topk, dim=-1).indices
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale
        if out_routed_experts is not None and x.size(0) > 0:
            # Record logical expert ids before EP dispatch.
            out_routed_experts[: x.size(0), layer_id, :] = indices.to(out_routed_experts.dtype)
        if indices.dtype != ids_dtype:
            indices = indices.to(ids_dtype)
        return weights, indices


class V41SharedExpert(nn.Module):
    """DeepSeek-V4.1 shared SwiGLU expert sharded across ``attn_tp``."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        dim: int,
        inter_dim: int,
        swiglu_limit: float | None = None,
        all_reduce: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        attn_tp, _ = get_tp_world_rank('attn')
        is_tp = attn_tp > 1
        if is_tp and inter_dim % attn_tp != 0:
            raise ValueError(f'shared_experts inter_dim={inter_dim} must be divisible by attn_tp={attn_tp}.')
        quant_config = getattr(config, 'quantization_config', None)
        self.is_tp = is_tp
        self.swiglu_limit = swiglu_limit
        self.enable_deterministic = get_build_model_context().enable_deterministic
        self.w13 = build_merged_colwise_linear(
            dim,
            [inter_dim, inter_dim],
            bias=False,
            dtype=dtype,
            device=device,
            quant_config=quant_config,
            is_tp=is_tp,
            dp_gather=False,
            check_dist=False,
            layer_type='attn',
            prefix=f'layers.{layer_id}.ffn.shared_experts.w13',
        )
        block_size = getattr(self.w13, 'block_size', 1)
        if is_tp and block_size > 1 and (inter_dim // attn_tp) % block_size != 0:
            raise ValueError(
                f'shared_experts inter_dim={inter_dim} must be divisible by attn_tp * block_size '
                f'({attn_tp} * {block_size}).'
            )
        self.w2 = build_rowwise_linear(
            inter_dim,
            dim,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=is_tp,
            quant_config=quant_config,
            all_reduce=all_reduce and is_tp,
            check_dist=False,
            layer_type='attn',
            prefix=f'layers.{layer_id}.ffn.shared_experts.w2',
        )
        self.act_fn = SiluAndMul(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.w13(x)
        if self.swiglu_limit is not None:
            if self.swiglu_limit > 0 and gate_up.is_cuda and not self.enable_deterministic:
                x = v41_swiglu_clamp(gate_up, limit=self.swiglu_limit)
            else:
                x = _v4_swiglu_impl(gate_up, self.swiglu_limit)
        else:
            x = self.act_fn(gate_up)
        return self.w2(x)


class V41MoE(nn.Module):
    """DeepSeek-V4.1 MoE with MXFP4 routed experts, shared expert, and R3 capture."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        args: V41Args,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.gate = V41Gate(args, dtype=dtype, device=device)
        self.experts = FusedMoEV4FP4(
            args.dim,
            args.moe_inter_dim,
            args.n_routed_experts,
            args.n_activated_experts,
            swiglu_limit=args.swiglu_limit,
            enable_v41_mxfp4=True,
            device=device,
        )
        dist_cfg = get_dist_manager().current_config()
        attn_tp, _ = get_tp_world_rank('attn')
        self._fuse_shared_ar = _can_fuse_shared_all_reduce(self.experts, attn_tp, dist_cfg)
        self._gate_ids_dtype = (
            torch.int32 if getattr(getattr(self.experts, 'impl', None), 'prefers_int32_topk_ids', False)
            else torch.int64
        )
        self.shared_experts = V41SharedExpert(
            config,
            layer_id,
            args.dim,
            args.moe_inter_dim,
            swiglu_limit=args.swiglu_limit,
            all_reduce=not self._fuse_shared_ar,
            dtype=dtype,
            device=device,
        )

    def forward(
        self,
        x: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        all_routed_experts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shape = x.shape
        x_flat = x.view(-1, self.dim)
        flat_image_mask = None if image_mask is None else image_mask.flatten()
        weights, indices = self.gate(
            x_flat,
            flat_image_mask,
            out_routed_experts=all_routed_experts,
            layer_id=self.layer_id,
            ids_dtype=self._gate_ids_dtype,
        )
        if self._fuse_shared_ar:
            shared_out = self.shared_experts(x_flat)
            y = self.experts(x_flat, weights, indices, shared_out=shared_out)
        else:
            y = self.experts(x_flat, weights, indices)
            y = y + self.shared_experts(x_flat)
        return y.view(shape)


class V41Block(nn.Module):
    """DeepSeek-V4.1 transformer block with shifted mHC and optional Engram."""

    def __init__(
        self,
        config: Any,
        layer_id: int,
        args: V41Args,
        engram_layout: EngramLayout | None,
        engram_placement: str,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.hc_mult = args.hc_mult
        self.hc_eps = args.hc_eps
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.enable_deterministic = get_build_model_context().enable_deterministic
        self.attn = V41Attention(config, layer_id, args, dtype=dtype, device=device)
        self.ffn = V41MoE(config, layer_id, args, dtype=dtype, device=device)
        self.engram: V41Engram | None = None
        if engram_layout is not None and layer_id in engram_layout.layer_ids:
            self.engram = V41Engram(
                layer_id=layer_id,
                layer_hash_index=engram_layout.layer_ids.index(layer_id),
                layout=engram_layout,
                hidden_size=args.dim,
                hc_mult=args.hc_mult,
                norm_eps=args.norm_eps,
                quant_config=getattr(config, 'quantization_config', None),
                dtype=dtype,
                device=device,
                placement=engram_placement,
            )

        self.attn_norm = RMSNorm(args.dim, args.norm_eps, dtype=dtype, device=device)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps, dtype=dtype, device=device)
        self.hc_prepost = HcPrePost(args.hc_mult, args.hc_sinkhorn_iters, args.hc_eps)

        mix_hc = (2 + args.hc_mult) * args.hc_mult
        hc_dim = args.hc_mult * args.dim
        with _set_default_dtype(torch.float32):
            self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, device=device), requires_grad=False)
            self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, device=device), requires_grad=False)
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, device=device), requires_grad=False)
            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, device=device), requires_grad=False)
            self.hc_attn_scale = nn.Parameter(torch.empty(3, device=device), requires_grad=False)
            self.hc_ffn_scale = nn.Parameter(torch.empty(3, device=device), requires_grad=False)
        self.register_buffer('_hc_attn_fn_hi', None, persistent=False)
        self.register_buffer('_hc_attn_fn_lo', None, persistent=False)
        self.register_buffer('_hc_ffn_fn_hi', None, persistent=False)
        self.register_buffer('_hc_ffn_fn_lo', None, persistent=False)
        self._updated_since_load = False

    def update_weights(self) -> None:
        """Cache BF16x2 splits of ``hc_{attn,ffn}_fn`` for fast prefill mHC (``M > 128``)."""
        self._updated_since_load = True
        if self.enable_deterministic or self.hc_attn_fn.device.type != 'cuda':
            self._hc_attn_fn_hi = self._hc_attn_fn_lo = None
            self._hc_ffn_fn_hi = self._hc_ffn_fn_lo = None
            return
        self._hc_attn_fn_hi, self._hc_attn_fn_lo = split_hc_fn_bf16x2(self.hc_attn_fn.detach())
        self._hc_ffn_fn_hi, self._hc_ffn_fn_lo = split_hc_fn_bf16x2(self.hc_ffn_fn.detach())

    def compute_hc_mixes(
        self,
        x: torch.Tensor,
        fn: torch.Tensor,
        fn_hi: torch.Tensor | None,
        fn_lo: torch.Tensor | None,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute shifted mHC mixes, using BF16x2 ``hc_mixes_prefill`` for ``M > 128``."""
        num_tokens = x.numel() // (x.size(-2) * x.size(-1))
        if (
            not self.enable_deterministic
            and fn_hi is not None
            and fn_lo is not None
            and num_tokens > SHIFTED_MHC_5120_MAX_TOKENS
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and fn_hi.device == x.device
        ):
            return hc_mixes_prefill(
                x,
                fn_hi,
                fn_lo,
                scale,
                base,
                rms_norm_eps=self.norm_eps,
                hc_eps=self.hc_eps,
                hc_mult=self.hc_mult,
                sinkhorn_iters=self.hc_sinkhorn_iters,
            )
        return self.hc_prepost.hc_mixes(x, fn, scale, base, self.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        v41_meta: V41AttentionMetadata,
        slot: torch.Tensor,
        caches: V4Caches,
        shared_state: V41SharedStepState,
        pre_mix: torch.Tensor,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        compress_pos_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        image_mask: torch.Tensor | None = None,
        all_routed_experts: torch.Tensor | None = None,
        skip_kv_write: bool = False,
        pre_attn_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        attn_pre, attn_post, attn_comb = self.compute_hc_mixes(
            x, self.hc_attn_fn, self._hc_attn_fn_hi, self._hc_attn_fn_lo, self.hc_attn_scale, self.hc_attn_base
        )
        attn_in = pre_attn_in if pre_attn_in is not None else self.attn_norm(
            self.hc_prepost.pre_reduce(x, pre_mix, x.dtype)
        )
        x = self.attn(
            attn_in,
            v41_meta,
            slot,
            caches,
            shared_state,
            rotary_pos_emb=rotary_pos_emb,
            compress_pos_emb=compress_pos_emb,
            skip_kv_write=skip_kv_write,
        )
        x = self.hc_prepost.post_expand(x, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.compute_hc_mixes(
            x, self.hc_ffn_fn, self._hc_ffn_fn_hi, self._hc_ffn_fn_lo, self.hc_ffn_scale, self.hc_ffn_base
        )
        x = self.hc_prepost.pre_reduce(x, attn_pre, x.dtype)
        x = self.ffn_norm(x)
        x = self.ffn(x, image_mask=image_mask, all_routed_experts=all_routed_experts)
        x = self.hc_prepost.post_expand(x, residual, ffn_post, ffn_comb)
        return x, ffn_pre


@dataclass(frozen=True)
class _V41VisionSpan:
    """One image (or mid-image chunk slice) overlapping the current packed prefill batch."""

    pixel_values: torch.Tensor
    n_h: int
    n_w: int
    token_types: torch.Tensor
    span_lo: int
    span_hi: int
    dst_lo: int
    dst_hi: int


class V41InputProcessor(BaseModelInputProcessor):
    """Validate DeepSeek-V4.1 image payloads and wrap each image into ``MultiModalData``."""

    def __init__(self, config: Any, dtype: torch.dtype | None = None):
        self.image_token_id = int(getattr(config, 'image_token_id', 129264))
        vcfg = getattr(config, 'vision_config', None)
        if isinstance(vcfg, Mapping):
            self.downsample_ratio = int(vcfg.get('downsample_ratio', 3))
        else:
            self.downsample_ratio = int(getattr(vcfg, 'downsample_ratio', 3))
        self.dtype = dtype

    @staticmethod
    def _normalize_offset(offset: Any, image_tokens: int) -> tuple[int, int]:
        if isinstance(offset, torch.Tensor):
            offset = offset.tolist()
        if isinstance(offset, (tuple, list)):
            if len(offset) != 2:
                raise ValueError(f'DeepSeek-V4.1 image offset must be a (start, end) pair, got {offset!r}.')
            start, end = int(offset[0]), int(offset[1])
        else:
            start = int(offset)
            end = start + image_tokens
        if start < 0 or end < start:
            raise ValueError(f'Invalid DeepSeek-V4.1 image token span: ({start}, {end}).')
        return start, end

    def preprocess_input(
        self,
        input_ids: list[int],
        input_multimodals: list[dict[str, Any]] | None = None,
        **kwargs,
    ) -> PreprocessInputResult:
        del kwargs
        if not input_multimodals:
            return PreprocessInputResult(input_ids=input_ids, input_multimodals=input_multimodals)

        image_inputs: list[MultiModalData] = []
        ids_tensor = torch.as_tensor(input_ids, dtype=torch.long)
        previous_end = 0
        for idx, input_mm in enumerate(input_multimodals):
            modality = input_mm.get('modality', Modality.IMAGE)
            if modality not in (Modality.IMAGE, Modality.IMAGE.value):
                raise NotImplementedError(
                    f'DeepSeek-V4.1 supports static images only, got modality {modality!r} at index {idx}.'
                )
            try:
                pixel_values = input_mm['pixel_values']
                grid_raw = input_mm['image_grid_thw']
                image_token_id = int(input_mm['image_token_id'])
                offset = input_mm['offset']
            except KeyError as exc:
                raise ValueError(
                    f'Missing DeepSeek-V4.1 image field {exc.args[0]!r} at index {idx}.'
                ) from exc

            if image_token_id != self.image_token_id:
                raise ValueError(
                    f'DeepSeek-V4.1 image token id {image_token_id} does not match '
                    f'config image_token_id={self.image_token_id}.'
                )
            if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim != 4 or pixel_values.shape[1] != 3:
                raise ValueError(
                    f'DeepSeek-V4.1 pixel_values must have shape [patches, 3, P, P], '
                    f'got {getattr(pixel_values, "shape", None)}.'
                )
            grid_thw = torch.as_tensor(grid_raw, dtype=torch.int64)
            if grid_thw.numel() != 3:
                raise ValueError(
                    f'Each DeepSeek-V4.1 image requires one [t, h, w] grid, got {tuple(grid_thw.shape)}.'
                )
            grid_thw = grid_thw.reshape(1, 3)
            t, n_h, n_w = (int(v) for v in grid_thw[0].tolist())
            if t != 1 or n_h <= 0 or n_w <= 0:
                raise ValueError(f'Invalid DeepSeek-V4.1 image grid {(t, n_h, n_w)}.')
            if pixel_values.shape[0] != n_h * n_w:
                raise ValueError(
                    f'DeepSeek-V4.1 pixel patch count mismatch: grid {(n_h, n_w)} expects {n_h * n_w}, '
                    f'got {pixel_values.shape[0]}.'
                )

            raw_types = input_mm.get('token_types')
            if raw_types is None:
                n_llm_h, n_llm_w = llm_grid(n_h, n_w, 1, self.downsample_ratio)
                token_types = image_token_types(n_llm_h, n_llm_w).to(dtype=torch.int64)
            else:
                token_types = torch.as_tensor(raw_types, dtype=torch.int64).reshape(-1)

            raw_count = input_mm.get('image_tokens', token_types.numel())
            image_tokens = int(raw_count.item() if isinstance(raw_count, torch.Tensor) else raw_count)
            if token_types.numel() != image_tokens:
                raise ValueError(
                    f'DeepSeek-V4.1 token_types length {token_types.numel()} != image_tokens={image_tokens}.'
                )
            start, end = self._normalize_offset(offset, image_tokens)
            if start < previous_end:
                raise ValueError(
                    f'DeepSeek-V4.1 image spans must be non-overlapping and ordered; '
                    f'image {idx} starts at {start} before {previous_end}.'
                )
            if end - start != image_tokens:
                raise ValueError(
                    f'DeepSeek-V4.1 image span length {end - start} != image_tokens={image_tokens}.'
                )
            if end > ids_tensor.numel():
                raise ValueError(
                    f'DeepSeek-V4.1 image span ({start}, {end}) exceeds {ids_tensor.numel()} input tokens.'
                )
            if not torch.all(ids_tensor[start:end] == image_token_id):
                raise ValueError(
                    f'DeepSeek-V4.1 image span ({start}, {end}) must contain only image token id {image_token_id}.'
                )
            previous_end = end

            if self.dtype is not None and pixel_values.is_floating_point():
                pixel_values = pixel_values.to(dtype=self.dtype)
            image_inputs.append(
                MultiModalData(
                    data=pixel_values,
                    start=start,
                    end=end,
                    content_hash=input_mm.get('content_hash'),
                    meta={
                        'image_grid_thw': grid_thw,
                        'token_types': token_types,
                        'image_token_id': image_token_id,
                    },
                )
            )
        return PreprocessInputResult(input_ids=input_ids, input_multimodals={'image': image_inputs})


class DeepseekV41ForCausalLM(nn.Module, DeployModelMixinV1, CudaGraphMixin):
    """DeepSeek-V4.1-Flash causal language model."""

    prefer_pageable_cpu_offload: bool = True

    def __init__(
        self,
        config: Any,
        ctx_mgr: StepContextManager,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.config = config
        self.ctx_mgr = ctx_mgr
        self.dtype = dtype or torch.bfloat16
        if isinstance(device, str):
            device = torch.device(device)
        self.device = device
        self.args = V41Args.from_config(config)
        args = self.args

        build_ctx = get_build_model_context()
        self.language_model_only = bool(build_ctx.language_model_only)
        self.image_token_id = int(getattr(config, 'image_token_id', 129264))
        self.routed_experts_shape = (args.n_layers, args.n_activated_experts)
        self.enable_return_routed_experts = build_ctx.enable_return_routed_experts
        self.enable_deterministic = build_ctx.enable_deterministic
        self._has_target_aux_hidden_states = bool(build_ctx.spec_model_ctx.target_aux_hidden_state_layers)
        self._decoder_replay_cut: int | None = max(args.kv_source_layer_ids) if args.kv_source_layer_ids else None

        raw_vcfg = getattr(config, 'vision_config', None)
        self.vision_args: V41VisionArgs | None = None
        if not self.language_model_only and raw_vcfg is not None:
            vargs = V41VisionArgs.from_config(config, text_hidden_size=args.dim)
            if vargs.vision_enabled:
                self.vision_args = vargs
        self.has_vision: bool = self.vision_args is not None

        text_cfg = getattr(config, 'text_config', config)
        engram_layout = EngramLayout.from_config(text_cfg)
        if engram_layout is not None and not any(lid < args.n_layers for lid in engram_layout.layer_ids):
            engram_layout = None
        self.engram_layout = engram_layout
        self.engram_placement = _resolve_engram_placement()
        self._engram_embed_names: frozenset[str] = frozenset(
            name
            for lid in (self.engram_layout.layer_ids if self.engram_layout is not None else ())
            if lid < args.n_layers
            for name in V41Engram.embed_tensor_names(lid)
        )
        self.engram_hasher: EngramHasher | None = None
        if self.engram_layout is not None and (self.device is None or self.device.type != 'meta'):
            model_path = self._resolve_model_path()
            if _has_tokenizer_json(model_path):
                self._init_engram_hasher(model_path)

        # Plain RoPE for cr == 0 (no YaRN scaling).
        self.rotary_emb_plain = build_rotary_embedding(
            dim=args.rope_head_dim,
            max_position_embeddings=args.max_position_embeddings,
            base=args.rope_theta,
            emb_type=RopeType.Default,
            device=self.device,
        )
        # Compressed RoPE for cr > 0 (YaRN with attention_factor=1.0, no mscale).
        if args.original_seq_len > 0:
            yarn_params = YarnParameters(
                beta_fast=args.beta_fast,
                beta_slow=args.beta_slow,
                attention_factor=1.0,
                truncate=True,
            )
            self.rotary_emb_compress = build_rotary_embedding(
                dim=args.rope_head_dim,
                max_position_embeddings=args.original_seq_len,
                base=args.compress_rope_theta,
                scaling_factor=args.rope_factor,
                emb_type=RopeType.Yarn,
                yarn_params=yarn_params,
                device=self.device,
            )
        else:
            self.rotary_emb_compress = build_rotary_embedding(
                dim=args.rope_head_dim,
                max_position_embeddings=args.max_position_embeddings,
                base=args.compress_rope_theta,
                emb_type=RopeType.Default,
                device=self.device,
            )

        self.embed = build_embedding(
            args.vocab_size,
            args.dim,
            None,
            device=self.device,
            dtype=self.dtype,
            is_tp=True,
        )
        self.layers = nn.ModuleList([
            V41Block(
                config,
                layer_idx,
                args,
                engram_layout=self.engram_layout,
                engram_placement=self.engram_placement,
                dtype=self.dtype,
                device=self.device,
            )
            for layer_idx in range(args.n_layers)
        ])
        self.norm = RMSNorm(args.dim, args.norm_eps, dtype=self.dtype, device=self.device)
        fp32_head_env = (
            envs.env_to_bool('LMDEPLOY_V41_FP32_LM_HEAD', False)
            if 'LMDEPLOY_V41_FP32_LM_HEAD' in os.environ
            else envs.v41_fp32_lm_head
        )
        use_fp32_lm_head = bool(
            getattr(build_ctx, 'fp32_lm_head', False)
            or getattr(config, 'fp32_lm_head', False)
            or getattr(getattr(config, 'text_config', config), 'fp32_lm_head', False)
            or fp32_head_env
        )
        head_dtype = torch.float32 if use_fp32_lm_head else self.dtype
        self.head = self.build_lm_head(
            args.dim,
            args.vocab_size,
            bias=False,
            dtype=head_dtype,
            device=self.device,
        )
        if self.has_vision:
            assert self.vision_args is not None
            self.vision: V41VisionModel | None = V41VisionModel(
                self.vision_args, dtype=self.dtype, device=self.device
            )
            self.aligner: V41Aligner | None = V41Aligner(
                self.vision_args, text_hidden_size=args.dim, dtype=self.dtype, device=self.device
            )
            self.image_start: nn.Parameter | None = nn.Parameter(
                torch.empty(args.dim, dtype=self.dtype, device=self.device), requires_grad=False
            )
            self.image_end: nn.Parameter | None = nn.Parameter(
                torch.empty(args.dim, dtype=self.dtype, device=self.device), requires_grad=False
            )
            self.image_newline: nn.Parameter | None = nn.Parameter(
                torch.empty(args.dim, dtype=self.dtype, device=self.device), requires_grad=False
            )
        else:
            self.vision = None
            self.aligner = None
            self.image_start = None
            self.image_end = None
            self.image_newline = None
        self.input_processor = V41InputProcessor(config, dtype=self.dtype)

        self._has_r2_layers = any(r == 2 for r in args.compress_ratios)
        self._load_buffers: dict[str, torch.Tensor] = {}
        self._loaded_checkpoint_keys: set[str] = set()
        self._auto_quantized_scale_keys: set[str] = set()
        self._loaded_external_keys: set[str] = set()
        self._has_completed_initial_load: bool = False
        self._initial_load_completed_this_update: bool = False
        self._in_online_weight_update: bool = False
        self._external_weights_ctx: dict[str, Any] | None = None
        self._cache_config: Any = None
        self._any_rank_return_routed_experts: bool = bool(self.enable_return_routed_experts)
        self.register_buffer('_l0_hc_attn_fn_sum', None, persistent=False)
        self._shifted_mhc_warmed = False
        self._engram_stream: torch.cuda.Stream | None = None
        self._engram_stream_device: torch.device | None = None
        self._engram_fork_ev: torch.cuda.Event | None = None
        self._engram_done_events: dict[int, torch.cuda.Event] = {}

    @property
    def enable_deterministic(self) -> bool:
        return self._enable_deterministic

    @enable_deterministic.setter
    def enable_deterministic(self, value: bool) -> None:
        flag = bool(value)
        self._enable_deterministic = flag
        layers = self._modules.get('layers')
        if layers is None:
            return
        for layer in layers:
            layer.enable_deterministic = flag
            layer.ffn.gate.enable_deterministic = flag
            layer.ffn.shared_experts.enable_deterministic = flag
            if layer.attn.compressor is not None:
                layer.attn.compressor.enable_deterministic = flag
            if layer.attn.indexer is not None:
                layer.attn.indexer.runner.deterministic = flag

    def set_external_weights_context(self, ctx: dict[str, Any] | None) -> None:
        """Store external checkpoint source metadata (used for ``empty_init`` / level-2 Engram loads)."""
        self._external_weights_ctx = dict(ctx) if ctx is not None else None
        if ctx and ctx.get('model_path') and not getattr(self.config, '_model_path', None):
            self.config._model_path = ctx['model_path']

    def set_global_return_routed_experts(self, enabled: bool) -> None:
        """Record whether ANY TP/EP rank collects routed experts (keeps replay collective-consistent)."""
        self._any_rank_return_routed_experts = bool(enabled) or bool(self.enable_return_routed_experts)

    def set_cache_config(self, cache_config: Any) -> None:
        """Store active cache configuration so warmup variants see ``num_gpu_blocks`` before ``StepContext``."""
        self._cache_config = cache_config

    def begin_weight_update(self) -> None:
        """Enter online weight-update mode (idempotent across buckets until finalized)."""
        if not self._in_online_weight_update:
            self._in_online_weight_update = True
            self._initial_load_completed_this_update = False
            self._load_buffers.clear()
            if not self._has_completed_initial_load:
                self._loaded_checkpoint_keys.clear()
                self._auto_quantized_scale_keys.clear()

    def abort_weight_update(self) -> None:
        """Discard in-flight online weight-update state after a mid-bucket, finalize, or vote failure."""
        self._in_online_weight_update = False
        self._load_buffers.clear()
        if self._initial_load_completed_this_update:
            self._has_completed_initial_load = False
            self._initial_load_completed_this_update = False
        if not self._has_completed_initial_load:
            self._loaded_checkpoint_keys.clear()
            self._auto_quantized_scale_keys.clear()

    def _resolve_model_path(self, model_path: str | None = None) -> str | None:
        if model_path:
            return model_path
        cfg_path = getattr(self.config, '_model_path', None)
        if cfg_path:
            return cfg_path
        name_or_path = getattr(self.config, '_name_or_path', None)
        return name_or_path or None

    def _init_engram_hasher(self, model_path: str, device: torch.device | str | None = None) -> None:
        if self.engram_layout is None:
            return
        target_device = device if device is not None else self.device
        if target_device is not None and torch.device(target_device).type == 'meta':
            return
        self.engram_hasher = EngramHasher(
            layout=self.engram_layout,
            model_path=model_path,
            compressed_vocab_size=self.args.engram_compressed_vocab_size,
            pad_token_id=self.args.engram_pad_token_id,
            device=target_device,
        )

    def get_input_embeddings(self):
        return self.embed

    def get_input_processor(self) -> BaseModelInputProcessor:
        return self.input_processor

    def get_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.norm(hidden_states)
        head_dtype = self.head.weight.dtype
        if hidden_states.dtype != head_dtype:
            hidden_states = hidden_states.to(dtype=head_dtype)
        return self.head(hidden_states)

    def _refresh_l0_hc_presum(self) -> None:
        """Cache ``presum_hc_fn(layers[0].hc_attn_fn)`` for identical L0 input streams."""
        if self.enable_deterministic or len(self.layers) == 0 or self.layers[0].engram is not None:
            self._l0_hc_attn_fn_sum = None
            return
        hc_fn = self.layers[0].hc_attn_fn
        if hc_fn.device.type == 'meta':
            self._l0_hc_attn_fn_sum = None
            return
        self._l0_hc_attn_fn_sum = presum_hc_fn(hc_fn.detach(), self.args.hc_mult)

    def _ensure_engram_stream(self, device: torch.device) -> None:
        """Lazily allocate per-device side stream and reusable fork/join events."""
        if device.type != 'cuda':
            return
        dev_idx = torch.cuda.current_device() if device.index is None else device.index
        norm_device = torch.device('cuda', dev_idx)
        if self._engram_stream is not None and self._engram_stream_device == norm_device:
            return
        self._engram_stream = torch.cuda.Stream(device=norm_device)
        self._engram_fork_ev = torch.cuda.Event()
        self._engram_done_events = {
            layer.layer_id: torch.cuda.Event()
            for layer in self.layers
            if layer.engram is not None
        }
        # Sentinel event used only if a forked stream produces zero prefetches.
        self._engram_done_events[-1] = torch.cuda.Event()
        self._engram_stream_device = norm_device

    @staticmethod
    def _can_prefetch_engram(layer: V41Block, num_tokens: int, is_decoding: bool, is_capturing: bool) -> bool:
        del num_tokens, is_decoding, is_capturing
        engram = layer.engram
        if engram is None or not engram.store.is_loaded:
            return False
        # Prefetch on the side stream for all T whenever GPU placement or CPU UVA is active,
        # avoiding synchronous D2H + CPU index_select + main-stream queue drain on long prefills.
        return engram.store.placement == 'gpu' or bool(engram.store.has_uva)

    def _launch_engram_prefetch(
        self,
        engram_hashes: torch.Tensor,
        out_dtype: torch.dtype,
        num_tokens: int,
        is_decoding: bool,
    ) -> dict[int, tuple[torch.Tensor, torch.cuda.Event]]:
        """Fork side stream for async local Engram gather+dequant (no NCCL collectives)."""
        device = engram_hashes.device
        if self.enable_deterministic or device.type != 'cuda' or num_tokens == 0:
            return {}
        is_capturing = torch.cuda.is_current_stream_capturing()
        eligible = [
            layer
            for layer in self.layers
            if self._can_prefetch_engram(layer, num_tokens, is_decoding, is_capturing)
        ]
        if not eligible:
            return {}
        if self._engram_stream is None or self._engram_stream_device != device:
            if is_capturing:
                return {}
            self._ensure_engram_stream(device)

        side = self._engram_stream
        fork_ev = self._engram_fork_ev
        assert side is not None and fork_ev is not None
        main = torch.cuda.current_stream(device)
        fork_ev.record(main)
        side.wait_event(fork_ev)

        prefetched: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}
        for layer in eligible:
            engram = layer.engram
            assert engram is not None
            pf = engram.prefetch_local(
                engram_hashes[:, engram.layer_hash_index, :],
                side,
                out_dtype=out_dtype,
            )
            if pf is not None:
                done_ev = self._engram_done_events.get(layer.layer_id)
                if done_ev is None:
                    done_ev = torch.cuda.Event()
                    self._engram_done_events[layer.layer_id] = done_ev
                done_ev.record(side)
                prefetched[layer.layer_id] = (pf, done_ev)

        if not prefetched:
            # Keep every forked side stream joined back to main for CUDA graph capture.
            join_ev = self._engram_done_events.get(-1)
            if join_ev is None:
                join_ev = torch.cuda.Event()
                self._engram_done_events[-1] = join_ev
            join_ev.record(side)
            main.wait_event(join_ev)
        return prefetched

    def _cudagraph_block_bucket(
        self,
        context: StepContext | None,
        *,
        attn_metadata: Any = None,
        max_gpu_blocks: int | None = None,
        block_size: int | None = None,
        cudagraph_block_bucket: int | None = None,
    ) -> int:
        """Compute a power-of-two paged block-table width bucket for decode CUDA graphs."""
        cache_cfg = (None if context is None else getattr(context, 'cache_config', None)) or self._cache_config
        bs = block_size if block_size is not None else getattr(cache_cfg, 'block_size', None)
        bs = int(bs) if bs is not None and int(bs) > 0 else V41_BLOCK_SIZE

        max_pos_blocks = max(1, (self.args.max_position_embeddings + bs - 1) // bs)
        session_len = getattr(cache_cfg, 'session_len', None) or getattr(cache_cfg, 'max_session_len', None)
        if session_len is not None and int(session_len) > 0:
            max_pos_blocks = min(max_pos_blocks, max(1, (int(session_len) + bs - 1) // bs))
        gpu_blocks = max_gpu_blocks if max_gpu_blocks is not None else getattr(cache_cfg, 'num_gpu_blocks', None)
        cap = min(max_pos_blocks, int(gpu_blocks)) if gpu_blocks is not None and int(gpu_blocks) > 0 else max_pos_blocks

        if cudagraph_block_bucket is not None:
            cur_blocks = max(1, int(cudagraph_block_bucket))
            target = max(_V41_CUDAGRAPH_MIN_BLOCK_BUCKET, cur_blocks)
            bucket = 1 << (target - 1).bit_length()
            return max(1, min(bucket, cap))

        dp_meta = None if context is None else getattr(context, 'dp_meta', None)
        if dp_meta is not None:
            # All DP ranks must select the same graph key (including dummy ranks).
            # Warmup leaves dp_meta.max_kv_seqlen unset -> default to the base bucket instead of full cap.
            dp_max_kv = getattr(dp_meta, 'max_kv_seqlen', None)
            cur_blocks = (
                (int(dp_max_kv) + bs - 1) // bs
                if dp_max_kv is not None and int(dp_max_kv) > 0
                else _V41_CUDAGRAPH_MIN_BLOCK_BUCKET
            )
        else:
            bo = getattr(attn_metadata, 'block_offsets', None)
            if bo is None and context is not None:
                bo = getattr(context, 'block_offsets', None)
                if bo is None:
                    bo = getattr(getattr(context, 'attn_metadata', None), 'block_offsets', None)
            cur_blocks = int(bo.size(1)) if bo is not None and bo.ndim >= 2 else 1

        cur_blocks = max(1, cur_blocks)
        target = max(_V41_CUDAGRAPH_MIN_BLOCK_BUCKET, cur_blocks)
        bucket = 1 << (target - 1).bit_length()
        return max(cur_blocks, min(bucket, cap))

    def get_decode_warmup_variants(self) -> tuple[dict[str, int], ...]:
        """Pre-capture decode CUDA graph block-table buckets up to ``v41_cudagraph_warmup_max_len``."""
        context = self.ctx_mgr.current_context()
        cache_cfg = (None if context is None else getattr(context, 'cache_config', None)) or self._cache_config
        bs_raw = getattr(cache_cfg, 'block_size', None)
        bs = int(bs_raw) if bs_raw is not None and int(bs_raw) > 0 else V41_BLOCK_SIZE
        warmup_max_len = (
            max(0, envs.env_to_int('LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN', 32768))
            if 'LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN' in os.environ
            else int(envs.v41_cudagraph_warmup_max_len)
        )
        max_pos_blocks = max(1, (self.args.max_position_embeddings + bs - 1) // bs)
        if cache_cfg is not None:
            session_len = getattr(cache_cfg, 'session_len', None) or getattr(cache_cfg, 'max_session_len', None)
            if session_len is not None and int(session_len) > 0:
                max_pos_blocks = min(max_pos_blocks, max(1, (int(session_len) + bs - 1) // bs))
            gpu_blocks = getattr(cache_cfg, 'num_gpu_blocks', None)
            if gpu_blocks is not None and int(gpu_blocks) > 0:
                max_pos_blocks = min(max_pos_blocks, int(gpu_blocks))
        if warmup_max_len <= 0:
            return ({},)
        target_cap = min(max_pos_blocks, max(1, (warmup_max_len + bs - 1) // bs))
        min_bucket = min(_V41_CUDAGRAPH_MIN_BLOCK_BUCKET, max_pos_blocks)
        buckets: list[int] = [min_bucket]
        cur = _V41_CUDAGRAPH_MIN_BLOCK_BUCKET
        while cur < target_cap:
            cur *= 2
            b = min(cur, max_pos_blocks)
            if b > buckets[-1]:
                buckets.append(b)
        return tuple({'cudagraph_block_bucket': b} for b in buckets)

    def support_cuda_graph(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[list[torch.Tensor]],
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        """Disable CUDA graphs outside text-only decode or when CPU Engram lacks UVA."""
        if (
            inputs_embeds is not None
            or kwargs.get('vision_items') is not None
            or kwargs.get('image_mask') is not None
        ):
            return False
        context = self.ctx_mgr.current_context()
        if context is None or not context.global_is_decoding():
            return False
        for layer in self.layers:
            engram = layer.engram
            if (
                engram is not None
                and engram.store.is_loaded
                and engram.store.placement == 'cpu'
                and not engram.store.has_uva
            ):
                return False
        return True

    def get_cudagraph_extra_key(self, **kwargs) -> tuple:
        """Key decode CUDA graphs by paged block-table bucket width."""
        context = self.ctx_mgr.current_context()
        return (
            self._cudagraph_block_bucket(
                context,
                attn_metadata=kwargs.get('attn_metadata'),
                cudagraph_block_bucket=kwargs.get('cudagraph_block_bucket'),
            ),
        )

    def make_buffers_cudagraph(
        self,
        graph_meta: CudaGraphMeta,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[list[torch.Tensor]],
        attn_metadata: Any,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        """Cap ``graph_meta.num_blocks`` to the active bucket before allocating graph buffers."""
        context = self.ctx_mgr.current_context()
        bucket = self._cudagraph_block_bucket(
            context,
            attn_metadata=attn_metadata,
            max_gpu_blocks=graph_meta.num_blocks,
            block_size=graph_meta.block_size,
            cudagraph_block_bucket=kwargs.get('cudagraph_block_bucket'),
        )
        if bucket < graph_meta.num_blocks:
            graph_meta.num_blocks = bucket
        dev = torch.device(graph_meta.device)
        if self.engram_layout is not None and dev.type == 'cuda':
            self._ensure_engram_stream(dev)
        return super().make_buffers_cudagraph(
            graph_meta,
            input_ids,
            position_ids,
            past_key_values,
            attn_metadata,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def fill_buffers_cudagraph(
        self,
        graph_meta: CudaGraphMeta,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[list[torch.Tensor]],
        attn_metadata: Any,
        inputs_embeds: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Fill decode CUDA graph buffers, guarding trailing DP padding columns."""
        graph_cols = graph_meta.input_buffers['block_offsets'].size(1)
        bo = attn_metadata.block_offsets
        if bo.size(1) > graph_cols:
            context = self.ctx_mgr.current_context()
            dp_meta = None if context is None else getattr(context, 'dp_meta', None)
            dp_max_kv = None if dp_meta is None else getattr(dp_meta, 'max_kv_seqlen', None)
            if dp_max_kv is not None and int(dp_max_kv) <= graph_cols * graph_meta.block_size:
                attn_metadata.block_offsets = bo[:, :graph_cols]
            else:
                raise ValueError(
                    f'block_offsets width {bo.size(1)} exceeds CUDA graph bucket capacity {graph_cols}.'
                )
        return super().fill_buffers_cudagraph(
            graph_meta, input_ids, position_ids, past_key_values, attn_metadata, inputs_embeds, **kwargs
        )

    def _can_use_decoder_replay(self) -> bool:
        """Return whether the model's static architecture allows SWA bounded replay at ``cut``."""
        cut = self._decoder_replay_cut
        if cut is None or cut <= 0 or self.args.n_layers <= cut + 1 or len(self.layers) != self.args.n_layers:
            return False
        if self.args.window_size <= 0:
            return False
        if self.engram_layout is not None and any(lid >= cut for lid in self.engram_layout.layer_ids):
            return False
        return all(
            self.layers[lid].attn.compress_ratio == 1 and self.layers[lid].engram is None
            for lid in range(cut, self.args.n_layers)
        )

    def _build_decoder_replay_plan(
        self,
        context: StepContext,
        v41_meta: V41AttentionMetadata,
        safe_state_ids: torch.Tensor,
        batch_dim: int,
    ) -> tuple[int, torch.Tensor, V41AttentionMetadata] | None:
        """Build ``(cut, kept_rows, replay_meta)`` for opt-in prefill decoder replay, or ``None``."""
        if not envs.v41_decoder_replay:
            return None
        if v41_meta.is_decoding or batch_dim != 1:
            return None
        if v41_meta.q_seqlens.is_cuda and torch.cuda.is_current_stream_capturing():
            return None
        if self.enable_return_routed_experts or self._any_rank_return_routed_experts or self.enable_deterministic:
            return None
        if self._has_target_aux_hidden_states or bool(getattr(self, 'target_aux_hidden_state_layers', ())):
            return None
        if getattr(context, 'require_all_logits', False) or getattr(context, 'has_logits_indices', False):
            return None
        if getattr(context, 'is_chunk', False) and not getattr(context, 'is_last_chunk', True):
            return None
        cache_cfg = getattr(context, 'cache_config', None)
        if getattr(cache_cfg, 'enable_prefix_caching', False):
            return None
        kv_transfer = getattr(cache_cfg, 'kv_transfer_config', None)
        if kv_transfer is not None and getattr(kv_transfer, 'kv_connector', None) == 'MooncakeStoreConnector':
            return None
        if getattr(context, 'dp_meta', None) is not None or getattr(context, 'enable_microbatch', False):
            return None
        if get_dcp_world_rank()[0] > 1:
            return None
        if not self._can_use_decoder_replay():
            return None

        window_size = self.args.window_size
        if (v41_meta.max_q_seqlen or 0) <= window_size:
            return None

        q_lens_host = [int(x) for x in v41_meta.q_seqlens.tolist()]
        kept_lens_host = [min(q, window_size) for q in q_lens_host]
        total_dropped = sum(q - k for q, k in zip(q_lens_host, kept_lens_host))
        total_kept = sum(kept_lens_host)
        if total_dropped <= 0 or total_dropped < envs.v41_decoder_replay_min_dropped or total_kept == 0:
            return None

        device = v41_meta.q_seqlens.device
        row_chunks: list[torch.Tensor] = []
        offset = 0
        for q, k in zip(q_lens_host, kept_lens_host):
            if k > 0:
                row_chunks.append(torch.arange(offset + (q - k), offset + q, dtype=torch.long, device=device))
            offset += q
        rows = torch.cat(row_chunks, dim=0)
        kept_q_seqlens = torch.tensor(kept_lens_host, dtype=v41_meta.q_seqlens.dtype, device=device)
        kept_q_l = kept_q_seqlens.to(torch.long)
        kept_start = v41_meta.kv_seqlens.to(torch.long) - kept_q_l
        kv_floor = torch.where(kept_q_l < v41_meta.q_seqlens.to(torch.long), kept_start, torch.zeros_like(kept_start))
        untrimmed_seqs = sum(1 for q, k in zip(q_lens_host, kept_lens_host) if q == k and k > 0)
        replay_meta = V41AttentionMetadata.build_replay(
            v41_meta,
            kept_q_seqlens,
            kv_floor,
            safe_state_ids,
            window_size=window_size,
            max_q_seqlen=max(kept_lens_host),
            sum_uncompressed_kv=total_kept + untrimmed_seqs * window_size,
        )
        cut = self._decoder_replay_cut
        assert cut is not None
        return cut, rows, replay_meta

    def _refresh_derived_weights(self, *, skip_children: bool = False) -> None:
        """Refresh cached derived buffers after initial load or online RL updates."""
        self._refresh_l0_hc_presum()
        if skip_children:
            return
        for layer in self.layers:
            layer.update_weights()
            layer.ffn.gate.update_weights()
            projs: list[Any] = [
                layer.attn.wq_a_wkv,
                layer.attn.wq_b,
                layer.attn.wo_b,
                layer.ffn.shared_experts.w13,
                layer.ffn.shared_experts.w2,
            ]
            if layer.attn.indexer is not None:
                projs.append(layer.attn.indexer.wq_b)
            if layer.engram is not None:
                projs.append(layer.engram.wkv)
            for proj in projs:
                updater = getattr(proj, 'update_weights', None)
                if updater is not None:
                    updater()
            if layer.ffn.experts.gate_up.weight.device.type != 'meta':
                layer.ffn.experts.update_weights()
            if layer.attn.compressor is not None:
                layer.attn.compressor.update_weights()

    def update_weights(self):
        if getattr(self.config, 'tie_word_embeddings', False):
            self.head.weight = self.embed.weight
        # Child modules are visited individually by model_weight_loader.process_weights_after_loading;
        # avoid re-running their update_weights() here (standalone process_weights_after_loading()
        # still refreshes all children when _updated_since_load is False).
        self._refresh_l0_hc_presum()

    def on_sleep(self, level: int = 1) -> None:
        if level >= 2:
            self._load_buffers.clear()
            self._auto_quantized_scale_keys.clear()
            self._in_online_weight_update = False
            self._initial_load_completed_this_update = False
        if self.vision is not None:
            self.vision.clear_cache()
        for layer in self.layers:
            if layer.engram is not None:
                layer.engram.on_sleep(level)

    def on_wakeup(self) -> None:
        for layer in self.layers:
            if layer.engram is not None:
                layer.engram.on_wakeup()

    def on_release(self) -> None:
        """Hard-release model resources including persistent CPU /dev/shm Engram mappings."""
        self._load_buffers.clear()
        self._auto_quantized_scale_keys.clear()
        self._in_online_weight_update = False
        self._initial_load_completed_this_update = False
        if self.vision is not None:
            self.vision.clear_cache()
        for layer in self.layers:
            if layer.engram is not None:
                on_rel = getattr(layer.engram, 'on_release', None)
                if on_rel is not None:
                    on_rel()
                else:
                    layer.engram.on_sleep(2)
        clear_persistent_engram_shm_cache()

    @staticmethod
    def _has_multimodal_values(input_multimodals: Any) -> bool:
        return bool(input_multimodals) and any(
            bool(v)
            for item in input_multimodals
            if item
            for v in (item.values() if isinstance(item, dict) else (item,))
        )

    @staticmethod
    def _reject_image_inputs(
        context: StepContext,
        kwargs: Mapping[str, Any],
        vision_items: Any = None,
        image_mask: torch.Tensor | None = None,
    ) -> None:
        if vision_items is not None or image_mask is not None:
            raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')
        for key in ('pixel_values', 'images', 'vision_groups', 'grid_thw', 'image_grid_thw'):
            val = kwargs.get(key)
            if val is not None and (not isinstance(val, (list, tuple)) or len(val) > 0):
                raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')
        if context is None:
            return
        if getattr(context, 'is_chunk_multimodal', False):
            raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')
        if DeepseekV41ForCausalLM._has_multimodal_values(getattr(context, 'input_multimodals', None)):
            raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')
        vis = getattr(context, 'vision_inputs', None)
        if vis is not None:
            if DeepseekV41ForCausalLM._has_multimodal_values(vis.input_multimodals) or (
                vis.input_embeddings and any(bool(item) for item in vis.input_embeddings)
            ):
                raise NotImplementedError('DeepSeek-V4.1 vision/image inputs are not supported in text-only mode.')

    @staticmethod
    def _extract_vision_items(
        context: StepContext | None,
        q_seqlens: torch.Tensor | None,
        start_pos: torch.Tensor | None,
    ) -> list[_V41VisionSpan] | None:
        """Resolve per-chunk overlapping image slices (supports mid-image chunked prefill)."""
        if context is None:
            return None
        input_multimodals = getattr(context, 'input_multimodals', None)
        if not DeepseekV41ForCausalLM._has_multimodal_values(input_multimodals):
            return None
        if q_seqlens is None or start_pos is None:
            raise ValueError('DeepSeek-V4.1 multimodal prefill requires q_seqlens and start_pos.')

        q_lens = [int(v) for v in q_seqlens.reshape(-1).tolist()]
        starts = [int(v) for v in start_pos.reshape(-1).tolist()]
        spans: list[_V41VisionSpan] = []
        cursor = 0
        for req_mm, q_len, hist_len in zip(input_multimodals, q_lens, starts):
            if req_mm:
                unsupported = [k for k, v in req_mm.items() if k != 'image' and v]
                if unsupported:
                    raise NotImplementedError(
                        f'DeepSeek-V4.1 only supports image inputs, got {sorted(unsupported)}.'
                    )
                req_end = hist_len + q_len
                for mm in req_mm.get('image', ()):
                    mm_end = mm.start if mm.end is None else mm.end
                    ov_start = max(int(mm.start), hist_len)
                    ov_end = min(int(mm_end), req_end)
                    if ov_start >= ov_end:
                        continue
                    meta = mm.meta or {}
                    grid_thw = meta['image_grid_thw'].reshape(-1).tolist()
                    n_h, n_w = int(grid_thw[1]), int(grid_thw[2])
                    spans.append(
                        _V41VisionSpan(
                            pixel_values=mm.data,
                            n_h=n_h,
                            n_w=n_w,
                            token_types=meta['token_types'],
                            span_lo=ov_start - int(mm.start),
                            span_hi=ov_end - int(mm.start),
                            dst_lo=cursor + (ov_start - hist_len),
                            dst_hi=cursor + (ov_end - hist_len),
                        )
                    )
            cursor += q_len
        return spans or None

    @staticmethod
    def _build_image_mask(
        total_tokens: int,
        vision_items: list[_V41VisionSpan],
        device: torch.device,
    ) -> torch.Tensor:
        mask = torch.zeros((1, total_tokens), dtype=torch.bool, device=device)
        for item in vision_items:
            types_slice = item.token_types[item.span_lo:item.span_hi].to(device=device)
            mask[0, item.dst_lo:item.dst_hi] = types_slice >= 0
        return mask

    def _apply_vision_embeddings(
        self,
        h_emb: torch.Tensor,
        vision_items: list[_V41VisionSpan],
    ) -> torch.Tensor:
        if h_emb.size(0) != 1:
            raise ValueError(f'DeepSeek-V4.1 multimodal prefill expects packed batch dim 1, got {tuple(h_emb.shape)}.')
        assert (
            self.vision is not None
            and self.aligner is not None
            and self.image_start is not None
            and self.image_end is not None
            and self.image_newline is not None
        )
        device = h_emb.device
        dtype = h_emb.dtype
        align_dtype = self.aligner.w1.weight.dtype
        for item in vision_items:
            feats = self.vision(item.pixel_values.to(device=device), item.n_h, item.n_w)
            if feats.dtype != align_dtype:
                feats = feats.to(dtype=align_dtype)
            aligned = self.aligner(feats, item.n_h, item.n_w)
            span = build_image_span_embeddings(
                aligned,
                item.token_types,
                self.image_start,
                self.image_end,
                self.image_newline,
                out_dtype=dtype,
            )
            h_emb[0, item.dst_lo:item.dst_hi] = span[item.span_lo:item.span_hi]
        return h_emb

    def _compute_rotary_pair(
        self,
        rotary_emb: nn.Module,
        rope_ref: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.args.rope_head_dim // 2
        cos, sin = rotary_emb(rope_ref, position_ids)
        return cos[0, :, :half].contiguous(), sin[0, :, :half].contiguous()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_values: list | None = None,
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        state_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if state_ids is None:
            raise RuntimeError('DeepSeek-V4.1 requires state_ids to provide stable cache slots.')

        context = self.ctx_mgr.current_context()
        kwargs.pop('cudagraph_block_bucket', None)
        vision_items: list[_V41VisionSpan] | None = kwargs.pop('vision_items', None)
        image_mask: torch.Tensor | None = kwargs.pop('image_mask', None)
        if not self.has_vision:
            self._reject_image_inputs(context, kwargs, vision_items=vision_items, image_mask=image_mask)
        else:
            for key in ('pixel_values', 'images', 'vision_groups', 'grid_thw', 'image_grid_thw'):
                val = kwargs.get(key)
                if val is not None and (not isinstance(val, (list, tuple)) or len(val) > 0):
                    raise NotImplementedError(
                        f'DeepSeek-V4.1 expects multimodal payloads via StepContext.input_multimodals, not {key!r}.'
                    )

        safe_state_ids = state_ids.to(torch.long)
        v41_meta = V41AttentionMetadata.from_step_context(
            attn_metadata, context, window_size=self.args.window_size, slot=safe_state_ids
        )
        caches = V4Caches(
            named_state_caches=context.named_state_caches,
            block_caches=context.block_caches,
        )

        if (
            self.has_vision
            and vision_items is None
            and context is not None
            and self._has_multimodal_values(context.input_multimodals)
        ):
            vision_items = self._extract_vision_items(context, context.q_seqlens, v41_meta.start_pos)

        ext_embeddings = None
        if self.has_vision and context is not None:
            cand_emb = getattr(context, 'input_embeddings', None)
            if cand_emb is not None and len(cand_emb) > 0:
                if vision_items is not None:
                    raise ValueError('DeepSeek-V4.1 image payloads cannot be mixed with external input_embeddings.')
                ext_embeddings = cand_emb

        if vision_items is not None:
            if v41_meta.is_decoding:
                raise ValueError('DeepSeek-V4.1 image payloads must not be replayed during decode.')
            if inputs_embeds is not None:
                raise ValueError('DeepSeek-V4.1 image inputs cannot be combined with precomputed inputs_embeds.')
            if input_ids is None:
                raise ValueError('DeepSeek-V4.1 image inputs require input_ids.')
            image_mask = self._build_image_mask(
                input_ids.size(0) * input_ids.size(1), vision_items, input_ids.device
            )
        elif ext_embeddings is not None:
            emb_idx = context.input_embedding_indexing
            if emb_idx is None:
                raise ValueError('DeepSeek-V4.1 external input_embeddings require input_embedding_indexing.')
            if image_mask is None:
                ref_shape = inputs_embeds.shape[:2] if inputs_embeds is not None else input_ids.shape[:2]
                image_mask = torch.zeros(ref_shape, dtype=torch.bool, device=position_ids.device)
                image_mask[:, emb_idx] = True
        elif image_mask is not None:
            image_mask = image_mask.to(device=position_ids.device, dtype=torch.bool)

        engram_hashes = None
        engram_prefetched: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}
        if self.engram_layout is not None:
            if self.engram_hasher is None:
                model_path = self._resolve_model_path()
                if not _has_tokenizer_json(model_path):
                    raise RuntimeError(
                        'DeepSeek-V4.1 Engram requires tokenizer.json via config._model_path or load_external_weights.'
                    )
                self._init_engram_hasher(model_path, device=position_ids.device)
            if input_ids is None:
                raise ValueError('DeepSeek-V4.1 with Engram requires input_ids alongside inputs_embeds.')
            history_cache = caches.state_cache(V41_ENGRAM_HISTORY_CACHE_NAME, 0)
            history_lengths = v41_meta.start_pos
            engram_hashes = self.engram_hasher(
                input_ids,
                context.q_seqlens,
                history_lengths,
                safe_state_ids,
                history_cache,
                image_mask=image_mask,
            )
            prefetch_dtype = inputs_embeds.dtype if inputs_embeds is not None else self.embed.weight.dtype
            engram_prefetched = self._launch_engram_prefetch(
                engram_hashes,
                out_dtype=prefetch_dtype,
                num_tokens=engram_hashes.size(0),
                is_decoding=v41_meta.is_decoding,
            )

        if inputs_embeds is not None:
            h_emb = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError('Either input_ids or inputs_embeds must be provided.')
            h_emb = self.embed(input_ids)
        if vision_items is not None:
            h_emb = self._apply_vision_embeddings(h_emb, vision_items)
        elif ext_embeddings is not None:
            h_emb[:, context.input_embedding_indexing, :] = ext_embeddings.to(device=h_emb.device, dtype=h_emb.dtype)

        num_tokens = h_emb.size(0) * h_emb.size(1)
        rope_ref = torch.empty(0, dtype=torch.float32, device=h_emb.device)
        cos_plain, sin_plain = self._compute_rotary_pair(self.rotary_emb_plain, rope_ref, position_ids)
        rotary_pos_emb_plain = (cos_plain, sin_plain, -sin_plain)

        cos_comp, sin_comp = self._compute_rotary_pair(self.rotary_emb_compress, rope_ref, position_ids)
        rotary_pos_emb_compress = (cos_comp, sin_comp, -sin_comp)

        compress_pos_emb: dict[int, tuple[torch.Tensor, torch.Tensor]] = {1: (cos_comp, sin_comp)}
        if self._has_r2_layers:
            cidx_r2 = (position_ids // 2) * 2
            compress_pos_emb[2] = self._compute_rotary_pair(self.rotary_emb_compress, rope_ref, cidx_r2)

        all_routed_experts = None
        if self.enable_return_routed_experts:
            all_routed_experts = position_ids.new_full(
                (num_tokens, self.args.n_layers, self.args.n_activated_experts),
                torch.iinfo(torch.uint16).max,
                dtype=torch.uint16,
            )

        args = self.args
        use_fused_mhc = (
            not self.enable_deterministic
            and self.dtype == torch.bfloat16
            and can_use_shifted_mhc_5120(
                num_tokens, args.hc_mult, args.dim, args.hc_sinkhorn_iters, h_emb.dtype, h_emb.device
            )
        )
        l0_fn_sum = self._l0_hc_attn_fn_sum
        use_l0_presum = (
            not self.enable_deterministic
            and num_tokens > 0
            and l0_fn_sum is not None
            and len(self.layers) > 0
            and self.layers[0].engram is None
            and h_emb.is_cuda
            and l0_fn_sum.device == h_emb.device
        )

        h = h_emb.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        l0_attn_mixes: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        l0_attn_in: torch.Tensor | None = None
        pre_mix: torch.Tensor | None = None
        if use_l0_presum:
            assert l0_fn_sum is not None
            l0 = self.layers[0]
            l0_attn_mixes = l0_hc_mixes(
                h_emb,
                l0_fn_sum,
                l0.hc_attn_scale,
                l0.hc_attn_base,
                rms_norm_eps=args.norm_eps,
                hc_eps=args.hc_eps,
                hc_mult=args.hc_mult,
                sinkhorn_iters=args.hc_sinkhorn_iters,
            )
            l0_attn_in = l0.attn_norm(h_emb)
        else:
            pre_mix = h.new_zeros(h.size(0), h.size(1), args.hc_mult, dtype=torch.float32)
            pre_mix[..., 0] = 1.0

        replay_plan = self._build_decoder_replay_plan(context, v41_meta, safe_state_ids, h_emb.size(0))
        replay_cut: int | None = None
        replay_rows: torch.Tensor | None = None
        replay_meta: V41AttentionMetadata | None = None
        if replay_plan is not None:
            replay_cut, replay_rows, replay_meta = replay_plan

        # Deferred (sublayer_out, residual, prev_pre, prev_post, prev_comb) fused into
        # the next interior boundary when shifted_mhc_post_proj_norm is active.
        pending_post: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        shared_state = V41SharedStepState()
        for lid, layer in enumerate(self.layers):
            if layer.engram is not None:
                assert engram_hashes is not None
                if pending_post is not None:
                    sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                    h = layer.hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
                    pre_mix = prev_pre
                    pending_post = None
                pf_entry = engram_prefetched.pop(layer.layer_id, None)
                pf_tensor = None
                if pf_entry is not None:
                    pf_tensor, done_ev = pf_entry
                    torch.cuda.current_stream(h.device).wait_event(done_ev)
                h = layer.engram(
                    h,
                    engram_hashes[:, layer.engram.layer_hash_index, :],
                    image_mask=image_mask,
                    prefetched=pf_tensor,
                )

            skip_kv_write = False
            pre_attn_in: torch.Tensor | None = None
            if replay_cut is not None and lid == replay_cut:
                assert replay_rows is not None and replay_meta is not None
                if pending_post is not None:
                    sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                    h = layer.hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
                    pre_mix = prev_pre
                    pending_post = None
                assert pre_mix is not None
                attn_in_full = layer.attn_norm(layer.hc_prepost.pre_reduce(h, pre_mix, h.dtype))
                layer.attn.forward_kv(attn_in_full, caches, v41_meta, compress_pos_emb[1], shared_state, safe_state_ids)
                pre_attn_in = attn_in_full.index_select(1, replay_rows).contiguous()
                h = h.index_select(1, replay_rows).contiguous()
                pre_mix = pre_mix.index_select(1, replay_rows).contiguous()
                if image_mask is not None:
                    image_mask = image_mask.index_select(1, replay_rows).contiguous()
                cos_p, sin_p, neg_sin_p = rotary_pos_emb_plain
                rotary_pos_emb_plain = (
                    cos_p.index_select(0, replay_rows).contiguous(),
                    sin_p.index_select(0, replay_rows).contiguous(),
                    neg_sin_p.index_select(0, replay_rows).contiguous(),
                )
                cos_c, sin_c, neg_sin_c = rotary_pos_emb_compress
                cos_c = cos_c.index_select(0, replay_rows).contiguous()
                sin_c = sin_c.index_select(0, replay_rows).contiguous()
                neg_sin_c = neg_sin_c.index_select(0, replay_rows).contiguous()
                rotary_pos_emb_compress = (cos_c, sin_c, neg_sin_c)
                compress_pos_emb[1] = (cos_c, sin_c)
                v41_meta = replay_meta
                skip_kv_write = True
                kept_tokens = replay_rows.numel()
                use_fused_mhc = (
                    not self.enable_deterministic
                    and self.dtype == torch.bfloat16
                    and can_use_shifted_mhc_5120(
                        kept_tokens, args.hc_mult, args.dim, args.hc_sinkhorn_iters, h.dtype, h.device
                    )
                )

            ratio = layer.attn.compress_ratio
            if ratio > 0:
                rot_emb = rotary_pos_emb_compress
                comp_emb = compress_pos_emb[ratio]
            else:
                rot_emb = rotary_pos_emb_plain
                comp_emb = None

            if not use_fused_mhc and not (lid == 0 and l0_attn_mixes is not None):
                assert pre_mix is not None
                h, pre_mix = layer(
                    h,
                    v41_meta,
                    safe_state_ids,
                    caches,
                    shared_state,
                    pre_mix,
                    rotary_pos_emb=rot_emb,
                    compress_pos_emb=comp_emb,
                    image_mask=image_mask,
                    all_routed_experts=all_routed_experts,
                    skip_kv_write=skip_kv_write,
                    pre_attn_in=pre_attn_in,
                )
                continue

            if lid == 0 and l0_attn_mixes is not None:
                assert l0_attn_in is not None
                attn_in = l0_attn_in
                attn_pre, attn_post, attn_comb = l0_attn_mixes
            elif pending_post is not None:
                sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
                h, attn_in, attn_pre, attn_post, attn_comb = shifted_mhc_post_proj_norm(
                    sub_out,
                    prev_res,
                    prev_pre,
                    prev_post,
                    prev_comb,
                    layer.hc_attn_fn,
                    layer.hc_attn_scale,
                    layer.hc_attn_base,
                    layer.attn_norm.weight,
                    rms_norm_eps=args.norm_eps,
                    hc_eps=args.hc_eps,
                )
                pending_post = None
            else:
                assert pre_mix is not None
                attn_pre, attn_post, attn_comb = layer.compute_hc_mixes(
                    h,
                    layer.hc_attn_fn,
                    layer._hc_attn_fn_hi,
                    layer._hc_attn_fn_lo,
                    layer.hc_attn_scale,
                    layer.hc_attn_base,
                )
                attn_in = (
                    pre_attn_in
                    if pre_attn_in is not None
                    else layer.attn_norm(layer.hc_prepost.pre_reduce(h, pre_mix, h.dtype))
                )

            attn_out = layer.attn(
                attn_in,
                v41_meta,
                safe_state_ids,
                caches,
                shared_state,
                rotary_pos_emb=rot_emb,
                compress_pos_emb=comp_emb,
                skip_kv_write=skip_kv_write,
            )

            if use_fused_mhc:
                h, ffn_in, ffn_pre, ffn_post, ffn_comb = shifted_mhc_post_proj_norm(
                    attn_out,
                    h,
                    attn_pre,
                    attn_post,
                    attn_comb,
                    layer.hc_ffn_fn,
                    layer.hc_ffn_scale,
                    layer.hc_ffn_base,
                    layer.ffn_norm.weight,
                    rms_norm_eps=args.norm_eps,
                    hc_eps=args.hc_eps,
                )
                ffn_out = layer.ffn(ffn_in, image_mask=image_mask, all_routed_experts=all_routed_experts)
                pending_post = (ffn_out, h, ffn_pre, ffn_post, ffn_comb)
            else:
                h = layer.hc_prepost.post_expand(attn_out, h, attn_post, attn_comb)
                ffn_pre, ffn_post, ffn_comb = layer.compute_hc_mixes(
                    h,
                    layer.hc_ffn_fn,
                    layer._hc_ffn_fn_hi,
                    layer._hc_ffn_fn_lo,
                    layer.hc_ffn_scale,
                    layer.hc_ffn_base,
                )
                ffn_in = layer.ffn_norm(layer.hc_prepost.pre_reduce(h, attn_pre, h.dtype))
                ffn_out = layer.ffn(ffn_in, image_mask=image_mask, all_routed_experts=all_routed_experts)
                h = layer.hc_prepost.post_expand(ffn_out, h, ffn_post, ffn_comb)
                pre_mix = ffn_pre

        if pending_post is not None:
            sub_out, prev_res, prev_pre, prev_post, prev_comb = pending_post
            h = self.layers[-1].hc_prepost.post_expand(sub_out, prev_res, prev_post, prev_comb)
            pre_mix = prev_pre
        assert pre_mix is not None
        h = self.layers[-1].hc_prepost.pre_reduce(h, pre_mix, h.dtype)
        if replay_rows is not None:
            h_full = h.new_zeros((1, num_tokens, args.dim))
            h_full[0].index_copy_(0, replay_rows, h[0])
            h = h_full
        if all_routed_experts is not None:
            return dict(hidden_states=h, all_routed_experts=all_routed_experts)
        return h

    def prepare_inputs_for_generation(
        self,
        past_key_values: list[list[torch.Tensor]],
        inputs_embeds: torch.Tensor | None = None,
        context: StepContext = None,
    ):
        model_inputs = dict(
            input_ids=context.input_ids,
            position_ids=context.position_ids,
            past_key_values=past_key_values,
            attn_metadata=context.attn_metadata,
            inputs_embeds=inputs_embeds,
            state_ids=context.state_offsets,
        )
        if not self.has_vision:
            return model_inputs
        if self._has_multimodal_values(getattr(context, 'input_multimodals', None)):
            is_decoding = getattr(context, 'is_decoding', getattr(context.attn_metadata, 'is_decoding', False))
            if is_decoding:
                raise ValueError('DeepSeek-V4.1 image payloads must not be replayed during decode.')
            q_seqlens = context.q_seqlens
            start_pos = context.kv_seqlens - q_seqlens
            vision_items = self._extract_vision_items(context, q_seqlens, start_pos)
            if vision_items is not None:
                model_inputs['vision_items'] = vision_items
        return model_inputs

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Return whether ``name`` is excluded from Pass-1 streaming (symmetric across ranks)."""
        if name in self._engram_embed_names:
            return True
        if name.startswith(_UNUSED_PREFIXES):
            return True
        if not self.has_vision and (name in _IMAGE_EXACT_KEYS or name.startswith(_VISION_PREFIXES)):
            return True
        match = _LAYER_PREFIX_RE.match(name)
        if match is not None and int(match.group(1)) >= self.args.n_layers:
            return True
        return False

    def load_external_weights(
        self,
        model_path: str,
        runai_uri: str | None = None,
        device: torch.device | str | None = None,
        runai_config: dict | None = None,
    ) -> None:
        """Pass-2 loader for huge Engram embedding tables excluded from Pass-1 streaming."""
        if model_path:
            self.config._model_path = model_path
        if self.engram_layout is None:
            return

        resolved_path = self._resolve_model_path(model_path)
        if not resolved_path:
            raise RuntimeError('DeepSeek-V4.1 load_external_weights requires a valid local metadata model_path.')
        if self.engram_hasher is None:
            if not _has_tokenizer_json(resolved_path):
                raise FileNotFoundError(
                    f'DeepSeek-V4.1 Engram requires tokenizer.json in {resolved_path!r}.'
                )
            self._init_engram_hasher(resolved_path, device=device)

        dist_ctx = get_dist_manager().current_context()
        tp_world_size, _ = get_tp_world_rank('attn')
        tp_group = dist_ctx.tp_group if tp_world_size > 1 else None
        for layer in self.layers:
            if layer.engram is None:
                continue
            weight_name, scale_name = V41Engram.embed_tensor_names(layer.layer_id)
            prefix = f'layers.{layer.layer_id}.engram.embed'
            layer.engram.load_embed_from_source(
                model_path=resolved_path,
                runai_uri=runai_uri,
                tensor_name_prefix=prefix,
                tp_group=tp_group,
                device=device,
                runai_config=runai_config,
            )
            if not layer.engram.store.is_loaded:
                raise RuntimeError(f'Failed to load external Engram weights for layer {layer.layer_id}.')
            self._loaded_external_keys.add(weight_name)
            self._loaded_external_keys.add(scale_name)

        missing_external = self._engram_embed_names - self._loaded_external_keys
        if missing_external:
            raise RuntimeError(f'Missing external Engram weights: {sorted(missing_external)}.')

    def _is_quantized(self) -> bool:
        return getattr(self.config, 'quantization_config', None) is not None

    def expected_checkpoint_weight_names(self, include_external: bool = False) -> set[str]:
        """Return the exact set of checkpoint tensor names owned by this model."""
        args = self.args
        quantized = self._is_quantized()
        kv_sources = set(args.kv_source_layer_ids)
        idx_sources = set(args.index_source_layer_ids)
        engram_layers = set(self.engram_layout.layer_ids) if self.engram_layout is not None else set()

        expected = {'embed.weight', 'norm.weight', 'head.weight'}
        if self.has_vision:
            assert self.vision_args is not None
            expected.update(expected_vl_weight_names(self.vision_args))
        for lid in range(args.n_layers):
            prefix = f'layers.{lid}'
            expected.update((
                f'{prefix}.attn_norm.weight',
                f'{prefix}.ffn_norm.weight',
                f'{prefix}.hc_attn_base',
                f'{prefix}.hc_attn_fn',
                f'{prefix}.hc_attn_scale',
                f'{prefix}.hc_ffn_base',
                f'{prefix}.hc_ffn_fn',
                f'{prefix}.hc_ffn_scale',
                f'{prefix}.attn.attn_sink',
                f'{prefix}.attn.q_norm.weight',
                f'{prefix}.attn.kv_norm.weight',
                f'{prefix}.ffn.gate.weight',
                f'{prefix}.ffn.gate.bias',
                f'{prefix}.ffn.gate.bias_vl',
            ))
            for proj in ('wq_a', 'wq_b', 'wkv', 'wo_a', 'wo_b'):
                expected.add(f'{prefix}.attn.{proj}.weight')
                if quantized:
                    expected.add(f'{prefix}.attn.{proj}.scale')
            if lid in kv_sources:
                expected.add(f'{prefix}.attn.compressor.norm.weight')
                expected.add(f'{prefix}.attn.compressor.wkv.weight')
                if args.compress_ratios[lid] > 1:
                    expected.add(f'{prefix}.attn.compressor.wgate.weight')
            if lid in idx_sources:
                expected.add(f'{prefix}.attn.indexer.wq_b.weight')
                if quantized:
                    expected.add(f'{prefix}.attn.indexer.wq_b.scale')
                expected.add(f'{prefix}.attn.indexer.weights_proj.weight')
                if lid in kv_sources:
                    expected.add(f'{prefix}.attn.indexer.wk.weight')
                    expected.add(f'{prefix}.attn.indexer.k_norm.weight')
            if lid in engram_layers:
                expected.add(f'{prefix}.engram.wkv.weight')
                if quantized:
                    expected.add(f'{prefix}.engram.wkv.scale')
                expected.add(f'{prefix}.engram.q_weight')
                expected.add(f'{prefix}.engram.k_weight')
                if include_external:
                    expected.update(V41Engram.embed_tensor_names(lid))
            for proj in ('w1', 'w2', 'w3'):
                expected.add(f'{prefix}.ffn.shared_experts.{proj}.weight')
                if quantized:
                    expected.add(f'{prefix}.ffn.shared_experts.{proj}.scale')
            for eid in range(args.n_routed_experts):
                for proj in ('w1', 'w2', 'w3'):
                    expected.add(f'{prefix}.ffn.experts.{eid}.{proj}.weight')
                    expected.add(f'{prefix}.ffn.experts.{eid}.{proj}.scale')
        return expected

    def get_missing_checkpoint_weights(self, include_external: bool = False) -> set[str]:
        """Return expected checkpoint keys that have not yet been loaded."""
        expected = self.expected_checkpoint_weight_names(include_external=include_external)
        loaded = self._loaded_checkpoint_keys
        if include_external:
            loaded = loaded | self._loaded_external_keys
        return expected - loaded

    @staticmethod
    def _has_external_engram_source(model_path: str | None, runai_uri: str | None) -> bool:
        if runai_uri:
            return True
        if not model_path or not os.path.isdir(model_path):
            return False
        if os.path.isfile(os.path.join(model_path, 'model.safetensors.index.json')):
            return True
        if os.path.isfile(os.path.join(model_path, 'model.safetensors')):
            return True
        return any(name.endswith('.safetensors') for name in os.listdir(model_path))

    def _maybe_autoload_engram(self) -> None:
        """Single-rank fallback to auto-load frozen external Engram tables during finalization.

        Multi-rank engines must load external weights at build/wakeup time (outside
        ``process_weights_after_loading``) so no distributed collective can race a peer's
        manifest/finalization failure.
        """
        if self.engram_layout is None or len(self.layers) == 0:
            return
        if not any(layer.engram is not None and not layer.engram.store.is_loaded for layer in self.layers):
            return
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            return
        allow_autoload = (
            envs.env_to_bool('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', True)
            if 'LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT' in os.environ
            else bool(envs.engram_load_on_empty_init)
        )
        if not allow_autoload:
            return
        dev = self.layers[0].hc_attn_fn.device
        if dev.type == 'meta':
            return
        ext_ctx = self._external_weights_ctx or {}
        model_path = ext_ctx.get('model_path') or self._resolve_model_path()
        runai_uri = ext_ctx.get('runai_uri')
        runai_config = ext_ctx.get('runai_config')
        if not model_path or not self._has_external_engram_source(model_path, runai_uri):
            return
        if self.engram_hasher is None and not _has_tokenizer_json(model_path):
            return
        self.load_external_weights(model_path, runai_uri=runai_uri, device=dev, runai_config=runai_config)

    def validate_external_weights_ready(self) -> None:
        """Verify Engram hasher and external embedding stores are loaded before serving."""
        if self.engram_layout is None or len(self.layers) == 0:
            return
        if self.layers[0].hc_attn_fn.device.type == 'meta':
            return
        missing_layers = [
            layer.layer_id
            for layer in self.layers
            if layer.engram is not None and not layer.engram.store.is_loaded
        ]
        if missing_layers:
            raise RuntimeError(
                f'DeepSeek-V4.1 external Engram weights are not loaded for layer(s) {missing_layers}; '
                'ensure load_external_weights() ran before finalizing weights.'
            )
        if self.engram_hasher is None:
            model_path = self._resolve_model_path()
            if _has_tokenizer_json(model_path):
                self._init_engram_hasher(model_path, device=self.layers[0].hc_attn_fn.device)
            else:
                raise RuntimeError(
                    'DeepSeek-V4.1 Engram hasher is not initialized; '
                    'tokenizer.json is required via config._model_path or load_external_weights().'
                )

    def process_weights_after_loading(self) -> None:
        """Verify weight pairing/completeness and prepare shifted mHC + Engram stream."""
        try:
            if self._load_buffers:
                raise RuntimeError(f'Unpaired wo_a weight/scale buffers remaining: {sorted(self._load_buffers)}.')
            validating_initial = not self._has_completed_initial_load and (
                bool(self._loaded_checkpoint_keys) or self._in_online_weight_update
            )
            if validating_initial:
                missing = self.get_missing_checkpoint_weights(include_external=False)
                if missing:
                    sample = sorted(missing)[:10]
                    raise RuntimeError(
                        f'Missing {len(missing)} DeepSeek-V4.1 checkpoint weights (first {len(sample)}: {sample}).'
                    )
            children_updated = bool(self.layers) and all(layer._updated_since_load for layer in self.layers)
            self._refresh_derived_weights(skip_children=children_updated)
            for layer in self.layers:
                layer._updated_since_load = False
            if validating_initial:
                self._maybe_autoload_engram()
                self.validate_external_weights_ready()
                self._has_completed_initial_load = True
                if self._in_online_weight_update:
                    self._initial_load_completed_this_update = True
                self._auto_quantized_scale_keys.clear()
            elif self._in_online_weight_update:
                self.validate_external_weights_ready()
            if len(self.layers) == 0:
                return
            dev = self.layers[0].hc_attn_fn.device
            if dev.type != 'cuda':
                return
            args = self.args
            if (
                not self.enable_deterministic
                and not self._shifted_mhc_warmed
                and can_use_shifted_mhc_5120(1, args.hc_mult, args.dim, args.hc_sinkhorn_iters, self.dtype, dev)
            ):
                warmup_shifted_mhc_5120(dev, rms_norm_eps=args.norm_eps, hc_eps=args.hc_eps)
                self._shifted_mhc_warmed = True
            if self.engram_layout is not None:
                self._ensure_engram_stream(dev)
        finally:
            self._in_online_weight_update = False

    def _maybe_mark_auto_quantized_scale(self, name: str, weight: torch.Tensor, param: nn.Parameter) -> None:
        """Track synthesized ``.scale`` keys for BF16 auto-quant and invalidate them if overwritten by raw FP8."""
        if not self._is_quantized() or not name.endswith('.weight') or weight.device.type == 'meta':
            return
        if param.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            return
        scale_name = name[:-7] + '.scale'
        if weight.dtype in _DENSE_FLOAT_DTYPES:
            self._loaded_checkpoint_keys.add(scale_name)
            self._auto_quantized_scale_keys.add(scale_name)
        elif weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and scale_name in self._auto_quantized_scale_keys:
            self._auto_quantized_scale_keys.discard(scale_name)
            self._loaded_checkpoint_keys.discard(scale_name)

    def _load_wo_a(self, name: str, weight: torch.Tensor, params_dict: dict[str, nn.Parameter]) -> None:
        o_groups = self.args.o_groups
        direct_dense = (
            not self._is_quantized()
            or (
                name.endswith('.weight')
                and weight.dtype in _DENSE_FLOAT_DTYPES
                and weight.device.type != 'meta'
                and weight.ndim == 2
            )
        )
        if direct_dense:
            if not name.endswith('.weight') or name not in params_dict:
                raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
            param = params_dict[name]
            expected_shape = (o_groups * param.size(2), param.size(1))
            if weight.device.type != 'meta' and tuple(weight.shape) != expected_shape:
                raise ValueError(
                    f'Invalid dense wo_a weight shape for {name}: '
                    f'expected {expected_shape}, got {tuple(weight.shape)}.'
                )
            if self._is_quantized():
                scale_name = name[:-7] + '.scale'
                if scale_name in self._load_buffers:
                    raise ValueError(
                        f'Conflicting dense wo_a weight {name} received after pending scale {scale_name}.'
                    )
                self._loaded_checkpoint_keys.add(scale_name)
                self._auto_quantized_scale_keys.add(scale_name)
            grouped = weight.view(o_groups, param.size(2), param.size(1)).transpose(-1, -2)
            load_weight(param, grouped)
            return

        if name.endswith('.weight'):
            if weight.device.type != 'meta' and weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(f'Unsupported quantized wo_a weight dtype {weight.dtype} for {name}.')
            weight_name = name
            scale_name = name[:-7] + '.scale'
            if scale_name in self._auto_quantized_scale_keys:
                self._auto_quantized_scale_keys.discard(scale_name)
                self._loaded_checkpoint_keys.discard(scale_name)
        elif name.endswith('.scale'):
            scale_name = name
            weight_name = name[:-6] + '.weight'
        else:
            raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')

        if weight_name not in params_dict:
            raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')

        partner_name = scale_name if name == weight_name else weight_name
        if partner_name not in self._load_buffers:
            # Clone so a cross-bucket slice never pins an entire FlattenedTensorBucket.
            self._load_buffers[name] = weight.clone()
            return
        partner = self._load_buffers.pop(partner_name)
        w_tensor, s_tensor = (weight, partner) if name == weight_name else (partner, weight)
        world_size, rank = get_tp_world_rank('attn')
        dequantized = _dequantize_wo_a_shard(w_tensor, s_tensor, world_size=world_size, rank=rank)
        local_groups = o_groups // world_size
        grouped = dequantized.view(local_groups, -1, dequantized.size(-1)).transpose(-1, -2)
        if world_size == 1:
            load_weight(params_dict[weight_name], grouped)
        else:
            params_dict[weight_name].data.copy_(grouped)

    def _load_weights_attn(self, name: str, weight: torch.Tensor, params_dict: dict[str, nn.Parameter]) -> None:
        if '.wo_a.' in name:
            self._load_wo_a(name, weight, params_dict)
            return
        target_name = name[:-6] + '.weight_scale_inv' if name.endswith('.scale') else name
        for param_name, shard_name, shard_id in _STACKED_ATTN_MAPPING:
            if shard_name in target_name:
                mapped = target_name.replace(shard_name, param_name)
                if mapped not in params_dict:
                    raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
                param = params_dict[mapped]
                load_weight(param, weight, shard_id=shard_id)
                self._maybe_mark_auto_quantized_scale(name, weight, param)
                return
        if target_name not in params_dict:
            raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
        param = params_dict[target_name]
        load_weight(param, weight)
        self._maybe_mark_auto_quantized_scale(name, weight, param)

    def _load_weights_ffn(self, name: str, weight: torch.Tensor, params_dict: dict[str, nn.Parameter]) -> None:
        if '.shared_experts.' in name:
            target_name = name[:-6] + '.weight_scale_inv' if name.endswith('.scale') else name
            for param_name, shard_name, shard_id in _STACKED_SHARED_EXPERT_MAPPING:
                if shard_name in target_name:
                    mapped = target_name.replace(shard_name, param_name)
                    if mapped not in params_dict:
                        raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
                    param = params_dict[mapped]
                    load_weight(param, weight, shard_id=shard_id)
                    self._maybe_mark_auto_quantized_scale(name, weight, param)
                    return
            if target_name not in params_dict:
                raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
            param = params_dict[target_name]
            load_weight(param, weight)
            self._maybe_mark_auto_quantized_scale(name, weight, param)
            return

        mapped_expert = _map_v41_expert_param_name(name)
        if mapped_expert is not None:
            param_name, expert_id, shard_id = mapped_expert
            if not (0 <= expert_id < self.args.n_routed_experts) or param_name not in params_dict:
                raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
            load_weight(params_dict[param_name], weight, expert_id=expert_id, shard_id=shard_id)
            return

        if name not in params_dict:
            raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
        load_weight(params_dict[name], weight)

    def _load_weights_engram(self, name: str, weight: torch.Tensor, params_dict: dict[str, nn.Parameter]) -> None:
        target_name = name[:-6] + '.weight_scale_inv' if name.endswith('.scale') else name
        if target_name not in params_dict:
            raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
        param = params_dict[target_name]
        load_weight(param, weight)
        self._maybe_mark_auto_quantized_scale(name, weight, param)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Strictly load Pass-1 checkpoint weights (no ``model.`` prefix)."""
        for layer in self.layers:
            layer._updated_since_load = False
        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if name in self._engram_embed_names:
                if not self._in_online_weight_update:
                    continue
                match = _LAYER_PREFIX_RE.match(name)
                if match is None:
                    raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
                layer = self.layers[int(match.group(1))]
                if layer.engram is None:
                    raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
                layer.engram.load_online_embed_tensor(name, loaded_weight)
                self._loaded_external_keys.add(name)
                continue
            if self.is_unused_checkpoint_weight(name):
                continue
            if name.startswith(_VISION_PREFIXES) or name in _IMAGE_EXACT_KEYS:
                if name not in params_dict:
                    raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
                load_weight(params_dict[name], loaded_weight)
            elif '.ffn.' in name:
                self._load_weights_ffn(name, loaded_weight, params_dict)
            elif '.attn.' in name:
                self._load_weights_attn(name, loaded_weight, params_dict)
            elif '.engram.' in name:
                self._load_weights_engram(name, loaded_weight, params_dict)
            else:
                if name not in params_dict:
                    raise ValueError(f'Unexpected DeepSeek-V4.1 checkpoint weight: {name}')
                load_weight(params_dict[name], loaded_weight)
            self._loaded_checkpoint_keys.add(name)
            self._auto_quantized_scale_keys.discard(name)
