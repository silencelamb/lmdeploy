# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

META_DIR = Path('/work/scratch/meta')
if not META_DIR.exists():
    META_DIR = Path('/home/daixu/GLM5.3-flash/ds-v41-flash-work/meta')
META_CONFIG = META_DIR / 'config.json'
META_INDEX = META_DIR / 'model.safetensors.index.json'
META_INFERENCE_DIR = META_DIR / 'inference'

HAS_META = META_CONFIG.is_file() and META_INDEX.is_file()
HAS_CUDA = torch.cuda.is_available()


def _ref_precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    """Exact reference from meta/inference/model.py:369-389."""
    freqs = 1.0 / (base**(torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    freqs = torch.outer(torch.arange(seqlen), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def _ref_apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    y = x.clone()
    xc = torch.view_as_complex(y.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if xc.ndim == 3:
        freqs_cis = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * freqs_cis).flatten(-2).to(x.dtype)


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    return (weight.float() * (xf * torch.rsqrt(var + eps))).to(x.dtype)


def _make_tiny_v41_config(num_layers: int = 6, quantized: bool = False):
    """Build a tiny 6-layer DeepSeek-V4.1 config exercising cr=0, cr=2, cr=1, KV/index sharing, and candidates."""
    from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config

    quant_cfg = None
    if quantized:
        quant_cfg = {
            'quant_method': 'fp8',
            'activation_scheme': 'dynamic',
            'weight_block_size': [32, 32],
            'scale_fmt': 'ue8m0',
            'expert_dtype': 'fp4',
        }
    return DeepseekV41Config(
        architectures=['DeepseekV41ForCausalLM'],
        dtype='bfloat16',
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        image_token_id=129264,
        quantization_config=quant_cfg,
        expert_dtype='fp4',
        text_config={
            'vocab_size': 256,
            'hidden_size': 256,
            'moe_intermediate_size': 128,
            'num_hidden_layers': num_layers,
            'num_attention_heads': 8,
            'num_key_value_heads': 1,
            'head_dim': 512,
            'qk_rope_head_dim': 64,
            'q_lora_rank': 64,
            'o_lora_rank': 64,
            'o_groups': 4,
            'hidden_act': 'silu',
            'swiglu_limit': 10.0,
            'rms_norm_eps': 1e-20,
            'attention_bias': False,
            'tie_word_embeddings': False,
            'max_position_embeddings': 1048576,
            'rope_theta': 10000,
            'rope_scaling': {
                'rope_type': 'yarn',
                'factor': 16,
                'beta_fast': 32,
                'beta_slow': 1,
                'original_max_position_embeddings': 65536,
            },
            'n_routed_experts': 8,
            'n_shared_experts': 1,
            'num_experts_per_tok': 2,
            'scoring_func': 'sqrtsoftplus',
            'topk_method': 'noaux_tc',
            'norm_topk_prob': True,
            'routed_scaling_factor': 1.5,
            'sliding_window': 128,
            # L0: cr=0, L1: cr=2 (kv+idx source), L2: cr=2 (consumer),
            # L3: cr=1 (kv+idx+candidate source), L4: cr=1 (consumer), L5: cr=1 (idx source using candidates)
            'compress_ratios': [0, 2, 2, 1, 1, 1],
            'compress_rope_theta': 160000,
            'kv_source_layer_ids': [1, 3],
            'index_source_layer_ids': [1, 3, 5],
            'index_n_heads': 8,
            'index_head_dim': 128,
            'index_topk': 16,
            'candidate_source_layer_id': 3,
            'candidate_topk_blocks': 4,
            'candidate_block_size': 8,
            'hc_mult': 4,
            'hc_sinkhorn_iters': 5,
            'hc_eps': 1e-6,
            'engram_layer_ids': [],
            'engram_num_embeddings': [],
            'engram_max_ngram_size': 1,
            'engram_vocab_size': 0,
            'engram_n_heads': 0,
            'engram_head_dim': 0,
            'engram_pad_token_id': 2,
            'engram_compressed_vocab_size': 0,
            'num_nextn_predict_layers': 0,
            'dspark_block_size': 0,
            'dspark_noise_token_id': None,
            'dspark_target_layer_ids': [],
        },
        vision_config=None,
    )


def _load_ref_inference_model():
    """Import meta/inference/model.py cleanly without colliding with tests/pytorch/kernel."""
    if not META_INFERENCE_DIR.is_dir():
        return None
    import importlib

    path_str = str(META_INFERENCE_DIR)
    saved = {k: sys.modules.pop(k) for k in ('model', 'kernel', 'engram', 'vision', 'image_processor')
             if k in sys.modules}
    sys.path.insert(0, path_str)
    try:
        return importlib.import_module('model')
    finally:
        if path_str in sys.path:
            sys.path.remove(path_str)
        for k in ('model', 'kernel', 'engram', 'vision', 'image_processor'):
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def _build_ctx_for_config(hf_config, *, enable_return_routed_experts: bool = False):
    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.models.patch import BuildModelContext

    qcfg = QuantizationConfig.from_config(hf_config)
    return BuildModelContext(
        quant_config=qcfg,
        enable_return_routed_experts=enable_return_routed_experts,
        fp32_lm_head=False,
        tie_word_embeddings=False,
    )


class TestDeepseekV41ConfigAndBuilder:

    @pytest.mark.skipif(not HAS_META, reason='meta/config.json not present')
    def test_config_from_pretrained_and_builder(self):
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.hf_configs.configuration_deepseek_v41 import (
            DeepseekV41Config,
            DeepseekV41TextConfig,
            DeepseekV41VisionConfig,
        )
        from lmdeploy.pytorch.config import CacheConfig, ModelConfig, QuantizationConfig
        from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder

        cfg = config_from_pretrained(str(META_CONFIG))
        assert isinstance(cfg, DeepseekV41Config)
        assert isinstance(cfg.text_config, DeepseekV41TextConfig)
        assert isinstance(cfg.vision_config, DeepseekV41VisionConfig)
        assert cfg.model_type == 'deepseek_v41'
        assert cfg.hidden_size == 5120
        assert cfg.num_hidden_layers == 40
        assert cfg.num_attention_heads == 64
        assert cfg.num_key_value_heads == 1
        assert cfg.rms_norm_eps == 1e-20
        assert cfg.expert_dtype == 'fp4'
        assert cfg.quantization_config['weight_block_size'] == [32, 32]
        assert cfg.quantization_config['expert_dtype'] == 'fp4'
        assert cfg._model_path == str(META_DIR.resolve())
        assert cfg.bos_token_id == 0
        assert cfg.eos_token_id == 1
        assert cfg.pad_token_id == 2
        assert cfg.image_token_id == 129264
        assert cfg.rope_scaling['factor'] == 16
        assert cfg.rope_scaling['original_max_position_embeddings'] == 65536
        assert len(cfg.compress_ratios) == 43

        # Also test loading from directory path.
        cfg_dir = config_from_pretrained(str(META_DIR))
        assert cfg_dir._model_path == str(META_DIR)

        qcfg = QuantizationConfig.from_config(cfg)
        assert qcfg.quant_method == 'fp8'
        assert getattr(qcfg, 'expert_dtype', None) == 'fp4'
        assert list(qcfg.weight_block_size) == [32, 32]

        model_cfg = DeepseekV41ModelConfigBuilder.build(cfg, model_path=str(META_DIR), tp=4)
        assert isinstance(model_cfg, ModelConfig)
        assert model_cfg.use_standard_kv_cache is False
        assert model_cfg.block_size == 64
        assert model_cfg.num_layers == 40
        assert model_cfg.head_dim == 512
        assert model_cfg.sliding_window == 128

        specs = {spec.name: spec for spec in model_cfg.state_cache_specs}
        assert set(specs) == {'v41_window_kv_fp8', 'v41_compress_state_r2', 'v41_engram_history'}
        assert specs['v41_window_kv_fp8'].shape == (128, 584)
        assert specs['v41_window_kv_fp8'].dtype == torch.float8_e4m3fn
        assert specs['v41_window_kv_fp8'].layer_ids == list(range(40))
        assert specs['v41_compress_state_r2'].shape == (2, 2, 512)
        assert specs['v41_compress_state_r2'].dtype == torch.float32
        assert specs['v41_compress_state_r2'].layer_ids == [2, 8, 14]
        assert specs['v41_engram_history'].shape == (3, )
        assert specs['v41_engram_history'].dtype == torch.int32
        assert specs['v41_engram_history'].layer_ids == [0]

        cache_cfg = CacheConfig(max_batches=4, block_size=128, num_cpu_blocks=2, num_gpu_blocks=4, window_size=128)
        cache_cfg.kernel_block_size = 128
        model_cfg.update_cache_config_func(cache_cfg)
        assert cache_cfg.block_size == 64
        assert cache_cfg.kernel_block_size == 64
        assert cache_cfg.window_size == -1

        # Verify ModelConfig.from_pretrained resolves DeepseekV41ModelConfigBuilder and dtype=bf16.
        mc_pre = ModelConfig.from_pretrained(str(META_DIR), dtype='auto')
        assert mc_pre.use_standard_kv_cache is False
        assert mc_pre.block_size == 64
        assert mc_pre.dtype == torch.bfloat16

    def test_module_map_registration(self):
        from lmdeploy.pytorch.models.module_map import MODULE_MAP

        assert 'DeepseekV41ForCausalLM' in MODULE_MAP
        assert MODULE_MAP['DeepseekV41ForCausalLM'].endswith('.deepseek_v41.DeepseekV41ForCausalLM')

    def test_check_env_no_tile_kernels_or_hadamard(self):
        import inspect

        from lmdeploy.pytorch.configurations.deepseek_v41 import _check_env_v41

        src = inspect.getsource(_check_env_v41)
        assert 'tile_kernels' not in src
        assert 'fast_hadamard_transform' not in src
        for pkg in ('flash_mla', 'deep_gemm', 'tilelang', 'tokenizers'):
            assert pkg in src
        _check_env_v41(device='cpu')


class TestDeepseekV41CacheCollectionAndManifest:

    @pytest.mark.skipif(not HAS_META, reason='meta/ not present')
    def test_collect_block_cache_requests_4_owners_only(self):
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.pytorch.config import CacheConfig, ModelConfig
        from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
        from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
        from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        hf_config = config_from_pretrained(str(META_CONFIG))
        model_cfg = ModelConfig.from_hf_config(hf_config, model_path=str(META_DIR))
        bm_ctx = _build_ctx_for_config(hf_config)
        ctx_mgr = StepContextManager(bm_ctx)

        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(hf_config, ctx_mgr, dtype=torch.bfloat16, device='meta')

        assert model.routed_experts_shape == (40, 6)
        assert not hasattr(model, 'hc_head_fn')

        geom = BlockCacheGeometry(logical_block_size=64, kernel_block_size=64)
        reqs = collect_block_cache_requests(model, BlockCacheRequestContext(geometry=geom))
        by_name: dict[str, list] = {}
        for req in reqs:
            by_name.setdefault(req.name, []).append(req)

        # Exactly 4 main KV rows (3x r=2 + 1x r=1) and 4 index-K rows (3x r=2 + 1x r=1).
        assert len(by_name['v41_compressed_kv_r2_fp8']) == 3
        assert len(by_name['v41_compressed_kv_r1_fp8']) == 1
        assert len(by_name['v41_index_kv_r2']) == 3
        assert len(by_name['v41_index_kv_r1']) == 1
        assert len(reqs) == 8

        assert by_name['v41_compressed_kv_r2_fp8'][0].shape == (32, 584)
        assert by_name['v41_compressed_kv_r1_fp8'][0].shape == (64, 584)
        assert by_name['v41_index_kv_r2'][0].shape == (32, 1, 132)
        assert by_name['v41_index_kv_r1'][0].shape == (64, 1, 132)

        cache_cfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=2, num_gpu_blocks=4, window_size=-1)
        cache_cfg.kernel_block_size = 64
        plan_no_r3 = build_block_cache_plan(
            model_cfg,
            cache_cfg,
            world_size=1,
            request_collector=lambda ctx: collect_block_cache_requests(model, ctx),
            routed_experts_shape=None,
        )
        plan_r3 = build_block_cache_plan(
            model_cfg,
            cache_cfg,
            world_size=1,
            request_collector=lambda ctx: collect_block_cache_requests(model, ctx),
            routed_experts_shape=model.routed_experts_shape,
        )
        raw_kv = (3 * 32 + 64) * (584 + 132)
        raw_r3 = 64 * 40 * 6 * 2
        assert plan_no_r3.logical_block_nbytes >= raw_kv
        assert plan_r3.logical_block_nbytes >= plan_no_r3.logical_block_nbytes + raw_r3

    @pytest.mark.skipif(not HAS_META, reason='meta/model.safetensors.index.json not present')
    def test_full_96085_key_manifest(self, monkeypatch):
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod
        from lmdeploy.pytorch.models.patch import build_model_context

        with open(META_INDEX, encoding='utf-8') as f:
            weight_map = json.load(f)['weight_map']
        all_keys = set(weight_map.keys())
        assert len(all_keys) == 96085

        hf_config = config_from_pretrained(str(META_CONFIG))
        bm_ctx = _build_ctx_for_config(hf_config)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(hf_config, ctx_mgr, dtype=torch.bfloat16, device='meta')

        unused = {k for k in all_keys if model.is_unused_checkpoint_weight(k)}
        expected_unused = {
            k for k in all_keys
            if k.startswith(('mtp.', 'vision.', 'aligner.'))
            or k in {'image_start', 'image_end', 'image_newline'}
            or k in {
                'layers.1.engram.embed.weight',
                'layers.1.engram.embed.scale',
                'layers.14.engram.embed.weight',
                'layers.14.engram.embed.scale',
            }
        }
        assert unused == expected_unused

        active_keys = all_keys - unused
        assert len(active_keys) == 93414
        assert model.expected_checkpoint_weight_names(include_external=False) == active_keys
        assert model.expected_checkpoint_weight_names(include_external=True) == (
            active_keys
            | {
                'layers.1.engram.embed.weight',
                'layers.1.engram.embed.scale',
                'layers.14.engram.embed.weight',
                'layers.14.engram.embed.scale',
            }
        )

        # Stream all 96,085 keys through load_weights with mocked load_weight & wo_a dequant (0 unhandled, 0 missing).
        monkeypatch.setattr(v41_model_mod, 'load_weight', lambda param, w, **kw: None)
        monkeypatch.setattr(
            v41_model_mod,
            '_dequantize_wo_a_shard',
            lambda w, s, world_size=1, rank=0: torch.empty((8 * 1024, 4096), dtype=torch.bfloat16, device='meta'),
        )
        dummy = torch.empty((1,), device='meta')
        # Reverse order on one layer's wo_a to exercise scale-before-weight buffering.
        ordered_keys = sorted(all_keys, reverse=True)
        model.load_weights((k, dummy) for k in ordered_keys)
        assert not model._load_buffers
        assert model.get_missing_checkpoint_weights(include_external=False) == set()
        model.process_weights_after_loading()

        # Negative test: unexpected key raises.
        with pytest.raises(ValueError, match='Unexpected DeepSeek-V4.1'):
            model.load_weights([('layers.0.attn.nonexistent_weight', dummy)])

        # Negative test: missing key raises on process_weights_after_loading.
        model._loaded_checkpoint_keys.remove('layers.39.ffn.gate.bias_vl')
        with pytest.raises(RuntimeError, match='Missing 1 DeepSeek-V4.1'):
            model.process_weights_after_loading()

    def test_wo_a_dequantize_arbitrary_order_and_block32(self):
        from lmdeploy.pytorch.models.deepseek_v41.model import _dequantize_wo_a_shard

        torch.manual_seed(0)
        w_f32 = torch.randn(256, 128) * 0.5
        w_fp8 = w_f32.to(torch.float8_e4m3fn)
        s_e8m0 = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float32).repeat(8, 1).to(torch.float8_e8m0fnu)
        out = _dequantize_wo_a_shard(w_fp8, s_e8m0, world_size=1, rank=0)
        assert out.shape == (256, 128)
        assert out.dtype == torch.bfloat16
        ref = (w_fp8.float().view(8, 32, 4, 32) * s_e8m0.float().view(8, 1, 4, 1)).view(256, 128).bfloat16()
        torch.testing.assert_close(out, ref)


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA required')
class TestDeepseekV41MathParity:

    def test_dual_rope_and_yarn_parity(self):
        from lmdeploy.pytorch.backends.rotary_embedding import RopeType, YarnParameters
        from lmdeploy.pytorch.nn import ApplyRotaryEmb
        from lmdeploy.pytorch.nn.rotary_embedding import build_rotary_embedding

        dim = 64
        max_pos = 1024
        device = torch.device('cuda')
        positions = torch.tensor([[0, 1, 2, 3, 17, 63, 64, 127, 128, 511, 1023]], device=device, dtype=torch.long)
        ref_in = torch.empty(0, dtype=torch.float32, device=device)

        # Plain RoPE (cr == 0, theta=10000).
        plain = build_rotary_embedding(
            dim=dim, max_position_embeddings=1048576, base=10000.0, emb_type=RopeType.Default, device=device
        )
        cos_p, sin_p = plain(ref_in, positions)
        cos_p = cos_p[0, :, :dim // 2].contiguous()
        sin_p = sin_p[0, :, :dim // 2].contiguous()
        ref_p = _ref_precompute_freqs_cis(dim, max_pos, 0, 10000.0, 1.0, 32, 1)[positions[0].cpu()].to(device)
        torch.testing.assert_close(cos_p, ref_p.real, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sin_p, ref_p.imag, atol=1e-5, rtol=1e-5)

        # YaRN RoPE (cr > 0, theta=160000, factor=16, orig=65536, NO mscale).
        yarn = build_rotary_embedding(
            dim=dim,
            max_position_embeddings=65536,
            base=160000.0,
            scaling_factor=16.0,
            emb_type=RopeType.Yarn,
            yarn_params=YarnParameters(beta_fast=32, beta_slow=1, attention_factor=1.0, truncate=True),
            device=device,
        )
        cos_y, sin_y = yarn(ref_in, positions)
        cos_y = cos_y[0, :, :dim // 2].contiguous()
        sin_y = sin_y[0, :, :dim // 2].contiguous()
        ref_y = _ref_precompute_freqs_cis(dim, max_pos, 65536, 160000.0, 16.0, 32, 1)[positions[0].cpu()].to(device)
        torch.testing.assert_close(cos_y, ref_y.real, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sin_y, ref_y.imag, atol=1e-5, rtol=1e-5)

        # Forward + inverse (conj) complex RoPE parity.
        torch.manual_seed(7)
        x = torch.randn(1, positions.size(1), 4, dim, device=device, dtype=torch.bfloat16)
        apply_rope = ApplyRotaryEmb(enable_fp32_compute=True)
        out = apply_rope.forward_single(x.clone(), cos_y, sin_y, inplace=False, complex_mode=True)
        ref_out = _ref_apply_rotary_emb(x, ref_y, inverse=False)
        torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)

        inv = apply_rope.forward_single(out.clone(), cos_y, -sin_y, inplace=False, complex_mode=True)
        torch.testing.assert_close(inv, x, atol=2e-2, rtol=2e-2)

    def test_rms_norm_1e20_parity(self):
        from lmdeploy.pytorch.nn import RMSNorm

        device = torch.device('cuda')
        dim = 5120
        norm = RMSNorm(dim, eps=1e-20, dtype=torch.bfloat16, device=device)
        torch.manual_seed(3)
        norm.weight.copy_(torch.randn(dim, device=device, dtype=torch.bfloat16))
        x = torch.randn(1, 5, dim, device=device, dtype=torch.bfloat16)
        out = norm(x)
        ref = _ref_rms_norm(x, norm.weight, eps=1e-20)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        # Zero input must stay finite (no NaN from dividing by 0 if eps underflowed to BF16).
        z = torch.zeros(1, 2, dim, device=device, dtype=torch.bfloat16)
        z_out = norm(z)
        assert torch.isfinite(z_out).all()
        assert (z_out == 0).all()

    def test_shifted_mhc_parity(self):
        from lmdeploy.pytorch.nn import HcPrePost

        torch.manual_seed(11)
        device = torch.device('cuda')
        b, s, hc, d = 1, 7, 4, 256
        mix_hc = (2 + hc) * hc
        hc_eps = 1e-6
        norm_eps = 1e-20
        iters = 20

        op = HcPrePost(hc, sinkhorn_iters=iters, eps=hc_eps)
        x = torch.randn(b, s, hc, d, device=device, dtype=torch.bfloat16)
        sub_out = torch.randn(b, s, d, device=device, dtype=torch.bfloat16)
        fn = torch.randn(mix_hc, hc * d, device=device, dtype=torch.float32) * 0.05
        scale = torch.randn(3, device=device, dtype=torch.float32)
        base = torch.randn(mix_hc, device=device, dtype=torch.float32)

        pre_mix = torch.zeros(b, s, hc, device=device, dtype=torch.float32)
        pre_mix[..., 0] = 1.0

        next_pre, post, comb = op.hc_mixes(x, fn, scale, base, norm_eps)
        collapsed = op.pre_reduce(x, pre_mix, x.dtype)
        expanded = op.post_expand(sub_out, x, post, comb)

        # Reference shifted mHC matching meta/inference/model.py:950-968.
        xf = x.flatten(2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
        mixes = F.linear(xf, fn) * rsqrt
        ref_pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + hc_eps
        ref_post = 2.0 * torch.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
        c = (mixes[..., 2 * hc:] * scale[2] + base[2 * hc:]).view(b, s, hc, hc)
        c = c.softmax(dim=-1) + hc_eps
        c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
        for _ in range(iters - 1):
            c = c / (c.sum(dim=-1, keepdim=True) + hc_eps)
            c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
        ref_collapsed = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)
        ref_expanded = (
            ref_post.unsqueeze(-1) * sub_out.float().unsqueeze(-2)
            + torch.einsum('bsij,bsid->bsjd', c, x.float())
        ).to(x.dtype)

        torch.testing.assert_close(next_pre, ref_pre, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(post, ref_post, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(comb, c, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(collapsed, ref_collapsed, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(expanded, ref_expanded, atol=2e-2, rtol=2e-2)

    def test_gate_sqrtsoftplus_and_vl_bias(self):
        from lmdeploy.pytorch.models.deepseek_v41.model import V41Args, V41Gate

        torch.manual_seed(5)
        device = torch.device('cuda')
        cfg = _make_tiny_v41_config()
        args = V41Args.from_config(cfg)
        gate = V41Gate(args, dtype=torch.bfloat16, device=device)
        gate.weight.copy_(torch.randn_like(gate.weight) * 0.2)
        gate.bias.copy_(torch.randn_like(gate.bias) * 0.1)
        gate.bias_vl.copy_(torch.tensor([10.0, 0, 0, 0, 0, 0, 0, 10.0], device=device))

        x = torch.randn(4, args.dim, device=device, dtype=torch.bfloat16)
        w, idx = gate(x)
        raw = F.softplus(F.linear(x.float(), gate.weight.float())).sqrt()
        ref_idx = (raw + gate.bias).topk(args.n_activated_experts, dim=-1).indices
        ref_w = raw.gather(1, ref_idx)
        ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20) * args.route_scale
        assert torch.equal(idx, ref_idx)
        torch.testing.assert_close(w, ref_w, atol=1e-6, rtol=1e-6)

        img_mask = torch.tensor([False, True, False, True], device=device)
        w_vl, idx_vl = gate(x, image_mask=img_mask)
        assert torch.equal(idx_vl[0], idx[0])
        assert set(idx_vl[1].tolist()) == {0, 7}
        # Weights still use unbiased scores.
        ref_w_vl1 = raw[1:2].gather(1, idx_vl[1:2])
        ref_w_vl1 = ref_w_vl1 / (ref_w_vl1.sum(dim=-1, keepdim=True) + 1e-20) * args.route_scale
        torch.testing.assert_close(w_vl[1:2], ref_w_vl1, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA required')
class TestDeepseekV41TinyForward:

    def _init_deterministic_tiny_model(self, cfg, device, *, enable_return_routed_experts: bool = True):
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=enable_return_routed_experts)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device=device)

        torch.manual_seed(42)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith('norm.weight'):
                    p.fill_(1.0)
                elif name.endswith('attn_sink'):
                    p.uniform_(-0.2, 0.2)
                elif 'hc_' in name and name.endswith('_fn'):
                    p.normal_(0.0, 0.02)
                elif 'hc_' in name and (name.endswith('_scale') or name.endswith('_base')):
                    p.uniform_(-0.1, 0.1)
                elif name.endswith(('gate.bias', 'gate.bias_vl')):
                    p.uniform_(-0.05, 0.05)
                elif p.dtype == torch.int8:
                    # Small valid FP4 nibbles (0x01/0x02/0x09 -> +0.5/+1.0/-0.5) packed.
                    vals = torch.tensor([0x11, 0x19, 0x91, 0x00, 0x29], dtype=torch.uint8, device=device)
                    idx = torch.randint(0, vals.numel(), p.shape, device=device)
                    p.view(torch.uint8).copy_(vals[idx])
                elif p.dtype == torch.float8_e8m0fnu:
                    # Scale = 2^-5 = 1/32 (exponent 122) to keep MoE outputs well-scaled.
                    p.view(torch.uint8).fill_(122)
                else:
                    p.normal_(0.0, 0.05)
        process_weights_after_loading(model)
        model.eval()
        return model, ctx_mgr

    def _allocate_caches(self, model, cfg, device, num_blocks: int = 8, num_slots: int = 4):
        from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
        from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheGeometry, BlockCacheRequestContext

        geom = BlockCacheGeometry(logical_block_size=64, kernel_block_size=64)
        collect_block_cache_requests(model, BlockCacheRequestContext(geometry=geom))

        named_state = {
            'v41_window_kv_fp8': torch.zeros(
                (cfg.num_hidden_layers, num_slots, cfg.sliding_window, 584),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            'v41_compress_state_r2': {
                1: torch.zeros((num_slots, 2, 2, cfg.head_dim), dtype=torch.float32, device=device),
            },
            'v41_engram_history': {
                0: torch.full((num_slots, 3), -1, dtype=torch.int32, device=device),
            },
        }

        class _StateView:
            def layer(self, name, lid):
                entry = named_state[name]
                return entry[lid]

        block_caches = {
            'v41_compressed_kv_r2_fp8': torch.zeros((1, num_blocks, 32, 584), dtype=torch.float8_e4m3fn, device=device),
            'v41_index_kv_r2': torch.zeros((1, num_blocks, 32, 1, 132), dtype=torch.uint8, device=device),
            'v41_compressed_kv_r1_fp8': torch.zeros((1, num_blocks, 64, 584), dtype=torch.float8_e4m3fn, device=device),
            'v41_index_kv_r1': torch.zeros((1, num_blocks, 64, 1, 132), dtype=torch.uint8, device=device),
        }
        return _StateView(), block_caches

    def _run_step(
        self,
        model,
        ctx_mgr,
        state_view,
        block_caches,
        token_ids: list[int],
        history_len: int,
        slot_id: int,
        block_offsets: list[int],
        *,
        is_decoding: bool,
        inputs_embeds: torch.Tensor | None = None,
        extra_kwargs: dict | None = None,
    ):
        from lmdeploy.pytorch.backends.attention import AttentionMetadata
        from lmdeploy.pytorch.config import CacheConfig
        from lmdeploy.pytorch.model_inputs import StepContext

        device = torch.device('cuda')
        q_len = len(token_ids)
        kv_len = history_len + q_len
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        position_ids = torch.arange(history_len, kv_len, dtype=torch.long, device=device).unsqueeze(0)
        q_seqlens = torch.tensor([q_len], dtype=torch.long, device=device)
        kv_seqlens = torch.tensor([kv_len], dtype=torch.int32, device=device)
        q_start_loc = torch.tensor([0], dtype=torch.long, device=device)
        bo = torch.tensor([block_offsets], dtype=torch.int32, device=device)
        state_ids = torch.tensor([slot_id], dtype=torch.long, device=device)
        attn_meta = AttentionMetadata(
            is_decoding=is_decoding,
            block_offsets=bo,
            q_start_loc=q_start_loc,
            q_seqlens=q_seqlens,
            kv_seqlens=kv_seqlens,
            fill_seqlens=q_seqlens,
            quant_policy=0,
        )
        cache_cfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=2, num_gpu_blocks=8, window_size=-1)
        cache_cfg.kernel_block_size = 64
        step_ctx = StepContext(
            input_ids=input_ids,
            model_config=None,
            cache_config=cache_cfg,
            block_offsets=bo,
            position_ids=position_ids,
            attention_mask=None,
            q_seqlens=q_seqlens,
            kv_seqlens=kv_seqlens,
            q_start_loc=q_start_loc,
            kv_caches=[],
            is_decoding=is_decoding,
            sum_kv_seqlen=kv_len,
            max_kv_seqlen=kv_len,
            max_q_seqlen=q_len,
            attn_metadata=attn_meta,
            state_offsets=state_ids,
            named_state_caches=state_view,
            block_caches=block_caches,
        )
        kwargs = extra_kwargs or {}
        with ctx_mgr.context(step_ctx), torch.inference_mode():
            out = model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=[],
                attn_metadata=attn_meta,
                inputs_embeds=inputs_embeds,
                state_ids=state_ids,
                **kwargs,
            )
            hidden = out['hidden_states'] if isinstance(out, dict) else out
            logits = model.get_logits(hidden)
        return out, logits

    def test_tiny_6layer_prefill_chunked_decode_and_r3(self):
        device = torch.device('cuda')
        cfg = _make_tiny_v41_config(num_layers=6, quantized=False)
        model, ctx_mgr = self._init_deterministic_tiny_model(cfg, device, enable_return_routed_experts=True)
        # Ensure well-separated per-layer routing biases so tiny FP8-window rounding cannot flip ties
        # across chunk boundaries while still varying top-2 expert order per layer.
        with torch.no_grad():
            for lid, blk in enumerate(model.layers):
                blk.ffn.gate.bias.zero_()
                blk.ffn.gate.bias[lid % cfg.n_routed_experts] = 2.0
                blk.ffn.gate.bias[(lid * 3 + 2) % cfg.n_routed_experts] = 1.0
        tokens = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]

        # Capture exact gate indices via forward hooks to verify R3 records exact pre-EP order.
        hooked_indices: dict[int, torch.Tensor] = {}
        hooks = [
            blk.ffn.gate.register_forward_hook(
                lambda _m, _inp, out, _lid=lid: hooked_indices.__setitem__(_lid, out[1].detach().clone())
            )
            for lid, blk in enumerate(model.layers)
        ]
        try:
            # Full prefill in slot 0.
            st_full, bc_full = self._allocate_caches(model, cfg, device)
            out_full, logits_full = self._run_step(
                model, ctx_mgr, st_full, bc_full, tokens, 0, slot_id=0, block_offsets=[0, 1], is_decoding=False
            )
        finally:
            for h in hooks:
                h.remove()

        assert isinstance(out_full, dict)
        r3_full = out_full['all_routed_experts']
        assert r3_full.shape == (len(tokens), 6, 2)
        assert r3_full.dtype == torch.uint16
        assert int(r3_full.int().max()) < cfg.n_routed_experts
        assert (r3_full.int() != torch.iinfo(torch.uint16).max).all()
        for lid in range(6):
            assert torch.equal(r3_full[:, lid, :].int(), hooked_indices[lid].int())
        assert torch.isfinite(logits_full).all()

        # Odd-boundary chunked prefill (5 + 4 + 2) + 1-token decode in slot 1 (same model, fresh caches).
        st_ch, bc_ch = self._allocate_caches(model, cfg, device)
        chunks = [(tokens[:5], False), (tokens[5:9], False), (tokens[9:11], False), (tokens[11:12], True)]
        pos = 0
        r3_parts = []
        logit_parts = []
        for chunk, is_dec in chunks:
            o, lg = self._run_step(
                model, ctx_mgr, st_ch, bc_ch, chunk, pos, slot_id=1, block_offsets=[2, 3], is_decoding=is_dec
            )
            r3_parts.append(o['all_routed_experts'])
            logit_parts.append(lg)
            pos += len(chunk)

        r3_chunked = torch.cat(r3_parts, dim=0)
        logits_chunked = torch.cat(logit_parts, dim=1)
        assert r3_chunked.shape == r3_full.shape
        assert torch.equal(r3_chunked, r3_full)
        cos_all = F.cosine_similarity(logits_chunked[0].float(), logits_full[0].float(), dim=-1)
        assert float(cos_all.min()) > 0.999
        torch.testing.assert_close(logits_chunked[0, :5], logits_full[0, :5], atol=1e-3, rtol=1e-3)

        # Verify inputs_embeds path matches input_ids on a single-token prefill.
        st_emb, bc_emb = self._allocate_caches(model, cfg, device)
        emb = model.embed(torch.tensor([tokens[:1]], device=device))
        _, lg_emb = self._run_step(
            model,
            ctx_mgr,
            st_emb,
            bc_emb,
            tokens[:1],
            0,
            slot_id=0,
            block_offsets=[0, 1],
            is_decoding=False,
            inputs_embeds=emb,
        )
        torch.testing.assert_close(lg_emb[0, 0], logits_full[0, 0], atol=1e-2, rtol=1e-2)

        # Verify image inputs are rejected cleanly in text-only mode.
        with pytest.raises(NotImplementedError, match='text-only mode'):
            self._run_step(
                model,
                ctx_mgr,
                st_emb,
                bc_emb,
                tokens[:1],
                0,
                slot_id=0,
                block_offsets=[0, 1],
                is_decoding=False,
                extra_kwargs={'pixel_values': torch.zeros(1, 3, 14, 14, device=device)},
            )

    def test_tiny_6layer_vs_reference_inference(self):
        """Compare tiny 6-layer synthetic forward against official meta/inference/model.py."""
        ref_mod = _load_ref_inference_model()
        if ref_mod is None:
            pytest.skip('meta/inference/model.py not present')

        device = torch.device('cuda')
        cfg = _make_tiny_v41_config(num_layers=6, quantized=False)
        model, ctx_mgr = self._init_deterministic_tiny_model(cfg, device, enable_return_routed_experts=True)

        # Build matching official Transformer with identical weights.
        ref_args = ref_mod.ModelArgs(
            max_batch_size=1,
            max_seq_len=256,
            temperature=0.0,
            dtype='bf16',
            expert_dtype='fp4',
            vocab_size=cfg.vocab_size,
            dim=cfg.hidden_size,
            moe_inter_dim=cfg.moe_intermediate_size,
            n_layers=6,
            n_mtp_layers=0,
            n_heads=cfg.num_attention_heads,
            n_routed_experts=cfg.n_routed_experts,
            n_shared_experts=1,
            n_activated_experts=cfg.num_experts_per_tok,
            score_func='sqrtsoftplus',
            norm_topk_prob=True,
            route_scale=1.5,
            swiglu_limit=10.0,
            q_lora_rank=cfg.q_lora_rank,
            head_dim=cfg.head_dim,
            rope_head_dim=cfg.qk_rope_head_dim,
            norm_eps=1e-20,
            o_groups=cfg.o_groups,
            o_lora_rank=cfg.o_lora_rank,
            window_size=cfg.sliding_window,
            compress_ratios=(0, 2, 2, 1, 1, 1),
            kv_source_layers=(1, 3),
            index_source_layers=(1, 3, 5),
            compress_rope_theta=160000.0,
            original_seq_len=65536,
            rope_theta=10000.0,
            rope_factor=16,
            beta_fast=32,
            beta_slow=1,
            index_n_heads=cfg.index_n_heads,
            index_head_dim=cfg.index_head_dim,
            index_topk=cfg.index_topk,
            candidate_source_layer=3,
            candidate_topk_blocks=4,
            candidate_block_size=8,
            hc_mult=4,
            hc_sinkhorn_iters=5,
            hc_eps=1e-6,
            engram_layer_ids=(),
            engram_num_embeddings=(),
            vision_n_layers=0,
            dspark_block_size=0,
            dspark_target_layer_ids=(),
        )
        with ref_mod.set_dtype(torch.bfloat16):
            ref_model = ref_mod.Transformer(ref_args).to(device).eval()

        with torch.no_grad():
            ref_model.embed.weight.copy_(model.embed.weight)
            ref_model.norm.weight.copy_(model.norm.weight)
            ref_model.head.weight.copy_(model.head.weight.float())
            for lid, (blk, rblk) in enumerate(zip(model.layers, ref_model.layers)):
                rblk.attn_norm.weight.copy_(blk.attn_norm.weight)
                rblk.ffn_norm.weight.copy_(blk.ffn_norm.weight)
                for attr in ('hc_attn_fn', 'hc_ffn_fn', 'hc_attn_base', 'hc_ffn_base', 'hc_attn_scale', 'hc_ffn_scale'):
                    getattr(rblk, attr).copy_(getattr(blk, attr))
                rblk.attn.attn_sink.copy_(blk.attn.attn_sink)
                rblk.attn.wq_a.weight.copy_(blk.attn.wq_a.weight)
                rblk.attn.q_norm.weight.copy_(blk.attn.q_norm.weight)
                rblk.attn.wq_b.weight.copy_(blk.attn.wq_b.weight)
                rblk.attn.wkv.weight.copy_(blk.attn.wkv.weight)
                rblk.attn.kv_norm.weight.copy_(blk.attn.kv_norm.weight)
                # DeepseekV4BMM stores [G, group_in, o_lora_rank]; ref stores [G * o_lora_rank, group_in].
                rblk.attn.wo_a.weight.copy_(blk.attn.wo_a.weight.transpose(-1, -2).reshape_as(rblk.attn.wo_a.weight))
                rblk.attn.wo_b.weight.copy_(blk.attn.wo_b.weight)
                if blk.attn.compressor is not None:
                    rblk.attn.compressor.norm.weight.copy_(blk.attn.compressor.norm.weight)
                    rblk.attn.compressor.wkv.weight.copy_(blk.attn.compressor.wkv.weight)
                    if blk.attn.compressor.wgate is not None:
                        rblk.attn.compressor.wgate.weight.copy_(blk.attn.compressor.wgate.weight)
                if blk.attn.indexer is not None:
                    rblk.attn.indexer.wq_b.weight.copy_(blk.attn.indexer.wq_b.weight)
                    rblk.attn.indexer.weights_proj.weight.copy_(blk.attn.indexer.weights_proj.weight)
                    if blk.attn.indexer.owns_k:
                        rblk.attn.indexer.wk.weight.copy_(blk.attn.indexer.wk.weight)
                        rblk.attn.indexer.k_norm.weight.copy_(blk.attn.indexer.k_norm.weight)
                rblk.ffn.gate.weight.copy_(blk.ffn.gate.weight)
                rblk.ffn.gate.bias.copy_(blk.ffn.gate.bias)
                inter = cfg.moe_intermediate_size
                rblk.ffn.shared_experts.w1.weight.copy_(blk.ffn.shared_experts.w13.weight[:inter])
                rblk.ffn.shared_experts.w3.weight.copy_(blk.ffn.shared_experts.w13.weight[inter:])
                rblk.ffn.shared_experts.w2.weight.copy_(blk.ffn.shared_experts.w2.weight)
                for eid in range(cfg.n_routed_experts):
                    rexp = rblk.ffn.experts[eid]
                    gu_w = blk.ffn.experts.gate_up.weight[eid]
                    gu_s = blk.ffn.experts.gate_up.scale[eid]
                    rexp.w1.weight.view(torch.uint8).copy_(gu_w[:inter].view(torch.uint8))
                    rexp.w1.scale.view(torch.uint8).copy_(gu_s[:inter].view(torch.uint8))
                    rexp.w3.weight.view(torch.uint8).copy_(gu_w[inter:].view(torch.uint8))
                    rexp.w3.scale.view(torch.uint8).copy_(gu_s[inter:].view(torch.uint8))
                    rexp.w2.weight.view(torch.uint8).copy_(blk.ffn.experts.down.weight[eid].view(torch.uint8))
                    rexp.w2.scale.view(torch.uint8).copy_(blk.ffn.experts.down.scale[eid].view(torch.uint8))

        tokens = [12, 34, 56, 78, 90, 111, 222]
        x_ids = torch.tensor([tokens[:6]], dtype=torch.long, device=device)
        x_next = torch.tensor([tokens[6:]], dtype=torch.long, device=device)
        ref_mod.get_window_topk_idxs.cache_clear()
        with torch.device(device), ref_mod.set_dtype(torch.bfloat16):
            _, ref_logits_pre, _ = ref_model(x_ids, start_pos=0)
            _, ref_logits_dec, _ = ref_model(x_next, start_pos=6)

        st, bc = self._allocate_caches(model, cfg, device)
        _, lmd_logits_pre = self._run_step(model, ctx_mgr, st, bc, tokens[:6], 0, 0, [0, 1], is_decoding=False)
        _, lmd_logits_dec = self._run_step(model, ctx_mgr, st, bc, tokens[6:], 6, 0, [0, 1], is_decoding=True)

        # Compare prefill last token and decode token logits (allowing FP8-KV vs FP4-KV tolerance).
        cos_pre = F.cosine_similarity(lmd_logits_pre[0, -1].float(), ref_logits_pre[0].float(), dim=-1).item()
        cos_dec = F.cosine_similarity(lmd_logits_dec[0, -1].float(), ref_logits_dec[0].float(), dim=-1).item()
        assert cos_pre > 0.98, f'Prefill cosine similarity too low: {cos_pre}'
        assert cos_dec > 0.98, f'Decode cosine similarity too low: {cos_dec}'

    def test_tiny_quantized_block32_load_and_forward(self):
        """Exercise FP8 [32, 32] UE8M0 linear + wo_a scale-before-weight + strict load_weights + forward."""
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context
        from lmdeploy.pytorch.weight_loader.model_weight_loader import process_weights_after_loading

        device = torch.device('cuda')
        cfg = _make_tiny_v41_config(num_layers=6, quantized=True)
        bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=True)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(cfg, ctx_mgr, dtype=torch.bfloat16, device=device)

        assert model.layers[0].attn.wq_a.block_size == 32
        assert model.layers[0].ffn.shared_experts.w13.block_size == 32
        assert model.layers[1].attn.indexer.wq_b.block_size == 32

        torch.manual_seed(99)
        params = dict(model.named_parameters())
        expected = model.expected_checkpoint_weight_names(include_external=False)
        tensors: dict[str, torch.Tensor] = {}

        def _make_fp8_pair(out_f: int, in_f: int):
            w = (torch.randn(out_f, in_f) * 0.5).to(torch.float8_e4m3fn)
            s = torch.full((out_f // 32, in_f // 32), 122, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            return w, s

        for name in sorted(expected):
            if name.endswith('.wo_a.weight'):
                wo_in = cfg.num_attention_heads * cfg.head_dim // cfg.o_groups
                w, s = _make_fp8_pair(cfg.o_groups * cfg.o_lora_rank, wo_in)
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif name.endswith('.wo_a.scale'):
                continue
            elif '.shared_experts.' in name and name.endswith('.weight'):
                if '.w2.' in name:
                    w, s = _make_fp8_pair(cfg.hidden_size, cfg.moe_intermediate_size)
                else:
                    w, s = _make_fp8_pair(cfg.moe_intermediate_size, cfg.hidden_size)
                tensors[name] = w
                tensors[name[:-7] + '.scale'] = s
            elif '.shared_experts.' in name and name.endswith('.scale'):
                continue
            elif '.ffn.experts.' in name and name.endswith('.weight'):
                in_f, out_f = (
                    (cfg.moe_intermediate_size, cfg.hidden_size)
                    if '.w2.' in name
                    else (cfg.hidden_size, cfg.moe_intermediate_size)
                )
                tensors[name] = torch.full((out_f, in_f // 2), 0x11, dtype=torch.int8)
            elif '.ffn.experts.' in name and name.endswith('.scale'):
                in_f, out_f = (
                    (cfg.moe_intermediate_size, cfg.hidden_size)
                    if '.w2.' in name
                    else (cfg.hidden_size, cfg.moe_intermediate_size)
                )
                tensors[name] = torch.full((out_f, in_f // 32), 122, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            elif name.endswith('.scale'):
                w_param = params[name[:-6] + '.weight']
                tensors[name] = torch.full(
                    (w_param.size(0) // 32, w_param.size(1) // 32), 122, dtype=torch.uint8
                ).view(torch.float8_e8m0fnu)
            else:
                p = params[name]
                if p.dtype == torch.float8_e4m3fn:
                    tensors[name] = (torch.randn(p.shape) * 0.5).to(torch.float8_e4m3fn)
                elif name.endswith('norm.weight'):
                    tensors[name] = torch.ones(p.shape, dtype=torch.bfloat16)
                elif 'compressor.' in name and name.endswith(('.wkv.weight', '.wgate.weight')):
                    # Checkpoint stores compressor weights in BF16; r=2 promotes to FP32 on load.
                    tensors[name] = torch.randn(p.shape, dtype=torch.bfloat16) * 0.05
                else:
                    tensors[name] = torch.randn(p.shape, dtype=p.dtype) * 0.05

        assert set(tensors) == expected
        # Stream in two shards with .scale appearing before .weight for wo_a.
        items = [(k, tensors[k]) for k in sorted(tensors, reverse=True)]
        mid = len(items) // 2
        model.load_weights(items[:mid])
        model.load_weights(items[mid:])
        process_weights_after_loading(model)
        assert not model._load_buffers
        assert model.layers[1].attn.compressor.wkv.weight.dtype == torch.float32
        assert model.layers[3].attn.compressor.wkv.weight.dtype == torch.bfloat16

        st, bc = self._allocate_caches(model, cfg, device)
        out, logits = self._run_step(model, ctx_mgr, st, bc, [1, 2, 3, 4], 0, 0, [0, 1], is_decoding=False)
        assert torch.isfinite(logits).all()
        assert out['all_routed_experts'].shape == (4, 6, 2)

        # Unpaired wo_a buffer must fail on process_weights_after_loading.
        model.load_weights([('layers.0.attn.wo_a.scale', tensors['layers.0.attn.wo_a.scale'])])
        with pytest.raises(RuntimeError, match='Unpaired wo_a'):
            model.process_weights_after_loading()
        model._load_buffers.clear()

    def test_engram_block32_quant_config(self, tmp_path):
        """Verify V41Engram works cleanly with block_size=32 FP8 quant_config."""
        from lmdeploy.pytorch.models.deepseek_v41.engram import EngramLayout, V41Engram
        from lmdeploy.pytorch.models.patch import build_model_context

        cfg = _make_tiny_v41_config(num_layers=6, quantized=True)
        layout = EngramLayout.from_config({
            'engram_layer_ids': [1],
            'engram_num_embeddings': [17],
            'engram_max_ngram_size': 2,
            'engram_vocab_size': 16,
            'engram_n_heads': 1,
            'engram_head_dim': 32,
        })
        bm_ctx = _build_ctx_for_config(cfg)
        device = torch.device('cuda')
        with build_model_context(bm_ctx):
            mod = V41Engram(
                layer_id=1,
                layer_hash_index=0,
                layout=layout,
                hidden_size=64,
                hc_mult=4,
                norm_eps=1e-20,
                quant_config=cfg.quantization_config,
                dtype=torch.bfloat16,
                device=device,
                placement='cpu',
            )
        assert mod.wkv.block_size == 32
        w_u8 = torch.zeros((17, 32), dtype=torch.uint8)
        s_u8 = torch.full((17, 1), 127, dtype=torch.uint8)
        mod.store.set_tables(w_u8, s_u8, 0, 17)
        mod.wkv.weight.copy_(torch.zeros_like(mod.wkv.weight))
        mod.wkv.weight_scale_inv.fill_(1.0)
        mod.wkv.update_weights()
        x = torch.randn(1, 3, 4, 64, device=device, dtype=torch.bfloat16)
        out = mod(x, torch.tensor([[0], [1], [2]], device=device))
        assert out.shape == x.shape
        assert torch.isfinite(out).all()

    def test_engram_placement_and_load_external_weights_dist_group(self, monkeypatch):
        """Verify auto placement uses attn_tp (not global world_size) and load_external_weights accepts DistGroup."""
        from types import SimpleNamespace

        from lmdeploy.pytorch.distributed import DistGroup
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod

        # Auto placement must inspect attn_tp so DP8+EP8 (attn_tp=1, world_size=8) stays on CPU.
        monkeypatch.delenv('LMDEPLOY_ENGRAM_PLACEMENT', raising=False)
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda layer_type='attn': (1, 0))
        assert v41_model_mod._resolve_engram_placement() == 'cpu'
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda layer_type='attn': (4, 0))
        assert v41_model_mod._resolve_engram_placement() == 'cpu'
        monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda layer_type='attn': (8, 0))
        assert v41_model_mod._resolve_engram_placement() == 'gpu'

        # Build a lightweight instance without allocating weights to verify DistGroup handling (no .world_size).
        real_dg_tp1 = DistGroup(rank=0)
        assert not hasattr(real_dg_tp1, 'world_size')
        sentinel_pg = object()
        real_dg_tp4 = DistGroup(rank=2, cpu_group=sentinel_pg, gpu_group=sentinel_pg)
        assert not hasattr(real_dg_tp4, 'world_size')

        for tp_ws, dg, expected_tp_group in ((1, real_dg_tp1, None), (4, real_dg_tp4, real_dg_tp4)):
            captured = {}

            class _FakeStore:
                is_loaded = False

            class _FakeEngram:
                def __init__(self):
                    self.store = _FakeStore()

                def load_embed_from_source(self, **kwargs):
                    captured.update(kwargs)
                    self.store.is_loaded = True

            fake_model = object.__new__(v41_model_mod.DeepseekV41ForCausalLM)
            fake_model.config = SimpleNamespace(_model_path=None, _name_or_path=None)
            fake_model.engram_layout = SimpleNamespace(layer_ids=(1,))
            fake_model.engram_hasher = object()
            fake_model._engram_embed_names = frozenset({
                'layers.1.engram.embed.weight',
                'layers.1.engram.embed.scale',
            })
            fake_model._loaded_external_keys = set()
            fake_model.layers = [
                SimpleNamespace(layer_id=0, engram=None),
                SimpleNamespace(layer_id=1, engram=_FakeEngram()),
            ]
            monkeypatch.setattr(v41_model_mod, 'get_tp_world_rank', lambda layer_type='attn', _ws=tp_ws: (_ws, 0))
            monkeypatch.setattr(
                v41_model_mod,
                'get_dist_manager',
                lambda _dg=dg: SimpleNamespace(current_context=lambda: SimpleNamespace(tp_group=_dg)),
            )
            fake_model.load_external_weights('/tmp/fake_v41', runai_uri='s3://bucket/model', device='cuda:0')
            assert captured['tp_group'] is expected_tp_group
            assert captured['model_path'] == '/tmp/fake_v41'
            assert captured['runai_uri'] == 's3://bucket/model'
            assert captured['tensor_name_prefix'] == 'layers.1.engram.embed'
