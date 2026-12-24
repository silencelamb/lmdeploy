# Copyright (c) OpenMMLab. All rights reserved.
import os

import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.config import ModelConfig, StateCacheSpec
from lmdeploy.pytorch.consts import (
    V4_PACKED_TOKEN_DIM,
    V41_BLOCK_SIZE,
    V41_COMPRESS_STATE_R2_CACHE_NAME,
    V41_ENGRAM_HISTORY_CACHE_NAME,
    V41_WINDOW_KV_CACHE_NAME,
)
from lmdeploy.utils import get_logger

from .builder import AutoModelConfigBuilder

logger = get_logger('lmdeploy')

V41_SUPPORTED_COMPRESS_RATIOS = (0, 1, 2)


def get_v41_compress_ratios(hf_config) -> list[int]:
    """Return validated per-layer compression ratios for the backbone."""
    text_config = getattr(hf_config, 'text_config', hf_config)
    num_layers = text_config.num_hidden_layers
    raw_ratios = list(text_config.compress_ratios)
    if len(raw_ratios) < num_layers:
        raise ValueError(
            f'DeepSeek-V4.1 requires at least {num_layers} compress_ratios entries, got {len(raw_ratios)}.'
        )
    compress_ratios = raw_ratios[:num_layers]
    invalid_ratios = sorted({r for r in compress_ratios if r not in V41_SUPPORTED_COMPRESS_RATIOS})
    if invalid_ratios:
        raise ValueError(
            f'DeepSeek-V4.1 compression only supports ratios {V41_SUPPORTED_COMPRESS_RATIOS}, got {invalid_ratios}.'
        )
    return compress_ratios


def get_v41_kv_source_layer_ids(hf_config) -> list[int]:
    """Return sorted KV-source layer ids within the active backbone."""
    text_config = getattr(hf_config, 'text_config', hf_config)
    num_layers = text_config.num_hidden_layers
    compress_ratios = get_v41_compress_ratios(hf_config)
    source_ids = sorted(lid for lid in text_config.kv_source_layer_ids if lid < num_layers)
    if len(source_ids) != len(set(source_ids)):
        raise ValueError(f'Duplicate DeepSeek-V4.1 kv_source_layer_ids: {source_ids}.')
    for lid in source_ids:
        if lid < 0 or compress_ratios[lid] not in (1, 2):
            raise ValueError(
                f'DeepSeek-V4.1 KV source layer {lid} must have compress_ratio in (1, 2), got {compress_ratios[lid]}.'
            )
    return source_ids


def get_v41_index_source_layer_ids(hf_config) -> list[int]:
    """Return sorted index-source layer ids within the active backbone."""
    text_config = getattr(hf_config, 'text_config', hf_config)
    num_layers = text_config.num_hidden_layers
    compress_ratios = get_v41_compress_ratios(hf_config)
    kv_sources = set(get_v41_kv_source_layer_ids(hf_config))
    index_ids = sorted(lid for lid in text_config.index_source_layer_ids if lid < num_layers)
    if len(index_ids) != len(set(index_ids)):
        raise ValueError(f'Duplicate DeepSeek-V4.1 index_source_layer_ids: {index_ids}.')
    missing_kv = sorted(kv_sources.difference(index_ids))
    if missing_kv:
        raise ValueError(f'DeepSeek-V4.1 kv_source_layer_ids must also be index sources; missing {missing_kv}.')
    for lid in index_ids:
        if lid < 0 or compress_ratios[lid] not in (1, 2):
            raise ValueError(
                f'DeepSeek-V4.1 index source layer {lid} must have compress_ratio in (1, 2), '
                f'got {compress_ratios[lid]}.'
            )
    return index_ids


def _check_env_v41(device: str = 'cuda'):
    """Environment check for DeepSeek-V4.1."""
    if device == 'cuda':
        try:
            import flash_mla  # noqa: F401
        except ImportError as e:
            raise ImportError('DeepSeek-V4.1 requires <flash_mla> to be installed.') from e

        try:
            import deep_gemm  # noqa: F401
        except ImportError as e:
            raise ImportError('DeepSeek-V4.1 requires <deep_gemm> to be installed.') from e

        try:
            import tilelang  # noqa: F401
        except ImportError as e:
            raise ImportError('DeepSeek-V4.1 requires <tilelang> to be installed.') from e

    try:
        import tokenizers  # noqa: F401
    except ImportError as e:
        raise ImportError('DeepSeek-V4.1 requires <tokenizers> to be installed.') from e


def update_cache_config(cache_config):
    """Enforce DeepSeek-V4.1 SM90 block size and internal sliding-window mode."""
    original_block_size = cache_config.block_size
    original_kernel_block_size = cache_config.kernel_block_size
    block_size = V41_BLOCK_SIZE
    if block_size != original_block_size:
        logger.warning(
            f'DeepSeek-V4.1 requires block_size={V41_BLOCK_SIZE}. '
            f'Adjusting block_size from {original_block_size} to {block_size}.'
        )
        cache_config.block_size = block_size
    if cache_config.kernel_block_size != block_size:
        logger.warning(
            'DeepSeek-V4.1 requires kernel_block_size to match block_size. '
            f'Adjusting kernel_block_size from {original_kernel_block_size} to {block_size}.'
        )
        cache_config.kernel_block_size = block_size
    # DeepSeek-V4.1 manages its sliding window via ring-buffer state caches internally.
    cache_config.window_size = -1
    cache_config.prefix_cache_block_aligned = True


class DeepseekV41ModelConfigBuilder(AutoModelConfigBuilder):

    @classmethod
    def condition(cls, hf_config):
        """Match DeepSeek-V4.1 HuggingFace configs."""
        return getattr(hf_config, 'model_type', None) in ('deepseek_v41', 'deepseek_v41_text')

    @classmethod
    def build(cls, hf_config, model_path: str | None = None, tp: int = 1, **kwargs):
        """Build model config with configuration-owned V4.1 state caches."""
        if model_path and not getattr(hf_config, '_model_path', None):
            hf_config._model_path = model_path

        text_config = getattr(hf_config, 'text_config', hf_config)
        num_layers = text_config.num_hidden_layers
        head_dim = getattr(text_config, 'head_dim', 512)
        sliding_window = getattr(text_config, 'sliding_window', 128)
        bos_token_id = getattr(hf_config, 'bos_token_id', getattr(text_config, 'bos_token_id', None))
        eos_token_id = getattr(hf_config, 'eos_token_id', getattr(text_config, 'eos_token_id', None))

        compress_ratios = get_v41_compress_ratios(hf_config)
        kv_source_layer_ids = get_v41_kv_source_layer_ids(hf_config)
        get_v41_index_source_layer_ids(hf_config)
        r2_source_layers = [lid for lid in kv_source_layer_ids if compress_ratios[lid] == 2]

        config = ModelConfig(
            hidden_size=text_config.hidden_size,
            num_layers=num_layers,
            num_attention_heads=text_config.num_attention_heads,
            num_key_value_heads=getattr(text_config, 'num_key_value_heads', 1),
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            head_dim=head_dim,
            sliding_window=sliding_window,
            vocab_size=text_config.vocab_size,
            model_paradigm='ar',
            use_standard_kv_cache=False,
        )

        state_specs = [
            StateCacheSpec(
                V41_WINDOW_KV_CACHE_NAME,
                (sliding_window, V4_PACKED_TOKEN_DIM),
                torch.float8_e4m3fn,
                layer_ids=list(range(num_layers)),
            ),
        ]
        if r2_source_layers:
            state_specs.append(
                StateCacheSpec(
                    V41_COMPRESS_STATE_R2_CACHE_NAME,
                    (2, 2, head_dim),
                    torch.float32,
                    layer_ids=r2_source_layers,
                )
            )
        engram_layers = [lid for lid in getattr(text_config, 'engram_layer_ids', ()) if 0 <= lid < num_layers]
        engram_history_len = int(getattr(text_config, 'engram_max_ngram_size', 4)) - 1
        if engram_layers and engram_history_len > 0:
            state_specs.append(
                StateCacheSpec(
                    V41_ENGRAM_HISTORY_CACHE_NAME,
                    (engram_history_len, ),
                    torch.int32,
                    layer_ids=[0],
                )
            )

        config.state_cache_specs = state_specs
        # Backward-compat bridge to keep scheduler.is_ssm enabled.
        config.states_shapes = [(tuple(spec.shape), spec.dtype) for spec in state_specs]
        config.block_size = V41_BLOCK_SIZE
        fp32_head_env = (
            envs.env_to_bool('LMDEPLOY_V41_FP32_LM_HEAD', False)
            if 'LMDEPLOY_V41_FP32_LM_HEAD' in os.environ
            else envs.v41_fp32_lm_head
        )
        config.fp32_lm_head = bool(
            getattr(hf_config, 'fp32_lm_head', getattr(text_config, 'fp32_lm_head', False)) or fp32_head_env
        )
        config.check_env_func = _check_env_v41
        config.update_cache_config_func = update_cache_config
        config.hf_config = hf_config
        config.llm_config = hf_config
        return config
