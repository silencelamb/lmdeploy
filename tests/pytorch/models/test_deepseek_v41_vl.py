# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from tests.pytorch.models.test_deepseek_v41_model import (
    HAS_CUDA,
    HAS_META,
    META_CONFIG,
    META_DIR,
    META_INDEX,
    _build_ctx_for_config,
    _close_model_engram_tables,
    _make_batch_step,
    _make_engram_v41_config,
    _write_tiny_engram_ckpt,
)
from tests.pytorch.models.test_deepseek_v41_model import TestDeepseekV41TinyForward as _TinyFwd


def _make_tiny_vl_config(*, engram_layer_ids: list[int] | None = None, hidden_size: int = 256):
    cfg = _make_engram_v41_config(
        hidden_size=hidden_size,
        hc_sinkhorn_iters=5,
        engram_layer_ids=[1] if engram_layer_ids is None else engram_layer_ids,
        n_routed_experts=4,
        num_experts_per_tok=2,
    )
    from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41VisionConfig

    cfg.image_token_id = 250
    cfg.vision_config = DeepseekV41VisionConfig(
        num_hidden_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=128,
        patch_size=4,
        rope_theta=10000.0,
        downsample_ratio=3,
        max_image_tokens=64,
        min_pixels=16,
    )
    return cfg


def _solid_img(w: int, h: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode='RGB')


def _make_vl_step_ctx(
    model,
    token_ids: list[int],
    q_seqlens: list[int],
    kv_seqlens: list[int],
    state_ids: list[int],
    block_offsets: list[list[int]],
    named_state_caches: dict,
    block_caches: dict,
    device: torch.device,
    *,
    is_decoding: bool = False,
    input_multimodals: list[dict] | None = None,
):
    ctx, _ = _make_batch_step(
        token_ids,
        q_seqlens,
        kv_seqlens,
        state_ids,
        block_offsets,
        named_state_caches,
        block_caches,
        device,
        is_decoding=is_decoding,
        num_gpu_blocks=max(8, max(max(r) for r in block_offsets) + 1),
        model_config=model.config,
    )
    ctx.input_multimodals = input_multimodals
    ctx.vision_inputs = SimpleNamespace(input_multimodals=input_multimodals, input_embeddings=None)
    return ctx, ctx.input_ids, ctx.position_ids, ctx.attn_metadata, ctx.state_offsets


class TestDeepseekV41VLRegistrationAndManifest:

    def test_check_vl_llm_and_get_task_and_vision_registry(self, monkeypatch):
        from lmdeploy.archs import check_vl_llm, get_task
        from lmdeploy.hf_configs.configuration_deepseek_v41 import DeepseekV41Config
        from lmdeploy.messages import PytorchEngineConfig
        from lmdeploy.serve.core import AsyncEngine, VLAsyncEngine
        from lmdeploy.vl.engine import ImageEncoder
        from lmdeploy.vl.model import builder as _vl_builder  # noqa: F401
        from lmdeploy.vl.model.base import VISION_MODELS
        from lmdeploy.vl.model.deepseek_v41 import DeepSeekV41VisionModel

        cfg_vl = _make_tiny_vl_config()
        cfg_txt = DeepseekV41Config(architectures=['DeepseekV41ForCausalLM'], vision_config=None)
        cfg_zero = _make_tiny_vl_config()
        cfg_zero.vision_config.num_hidden_layers = 0

        assert check_vl_llm('pytorch', cfg_vl.to_dict()) is True
        assert check_vl_llm('turbomind', cfg_vl.to_dict()) is False
        assert check_vl_llm('pytorch', cfg_txt.to_dict()) is False
        assert check_vl_llm('pytorch', cfg_zero.to_dict()) is False

        assert 'DeepSeekV41VisionModel' in VISION_MODELS.module_dict
        assert DeepSeekV41VisionModel.match(cfg_vl) is True
        assert DeepSeekV41VisionModel.match(cfg_txt) is False
        assert DeepSeekV41VisionModel.match(cfg_zero) is False
        assert ImageEncoder._is_new_preprocess_api(DeepSeekV41VisionModel) is True

        import lmdeploy.archs as archs_mod

        monkeypatch.setattr(archs_mod, 'get_model_arch', lambda *a, **k: ('DeepseekV41ForCausalLM', cfg_vl))
        assert get_task('pytorch', '/fake') == ('vlm', VLAsyncEngine)
        assert get_task('turbomind', '/fake') == ('llm', AsyncEngine)
        assert get_task('pytorch', '/fake', backend_config=PytorchEngineConfig(language_model_only=True)) == (
            'llm',
            AsyncEngine,
        )

    @pytest.mark.skipif(not HAS_META, reason='meta/model.safetensors.index.json not present')
    @pytest.mark.parametrize('language_model_only,expected_active,expected_unused', [
        (False, 93680, 2405),
        (True, 93414, 2671),
    ])
    def test_full_96085_key_manifest_vl_and_language_model_only(
        self, monkeypatch, language_model_only: bool, expected_active: int, expected_unused: int
    ):
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.deepseek_v41 import model as v41_model_mod
        from lmdeploy.pytorch.models.patch import build_model_context

        with open(META_INDEX, encoding='utf-8') as f:
            all_keys = set(json.load(f)['weight_map'].keys())
        assert len(all_keys) == 96085

        hf_config = config_from_pretrained(str(META_CONFIG))
        bm_ctx = _build_ctx_for_config(hf_config, language_model_only=language_model_only)
        ctx_mgr = StepContextManager(bm_ctx)
        with build_model_context(bm_ctx):
            model = DeepseekV41ForCausalLM(hf_config, ctx_mgr, dtype=torch.bfloat16, device='meta')

        assert model.has_vision is (not language_model_only)
        assert (model.vision is not None) is (not language_model_only)
        unused = {k for k in all_keys if model.is_unused_checkpoint_weight(k)}
        active = all_keys - unused
        assert len(active) == expected_active
        assert len(unused) == expected_unused
        if not language_model_only:
            engram_ext = {
                'layers.1.engram.embed.weight',
                'layers.1.engram.embed.scale',
                'layers.14.engram.embed.weight',
                'layers.14.engram.embed.scale',
            }
            assert unused - engram_ext == {k for k in all_keys if k.startswith('mtp.')}
            assert 'vision.blocks.0.attn.wqkv.weight' in active
            assert 'aligner.w2.bias' in active
            assert 'image_newline' in active
        assert model.expected_checkpoint_weight_names(include_external=False) == active

        monkeypatch.setattr(v41_model_mod, 'load_weight', lambda param, w, **kw: None)
        monkeypatch.setattr(
            v41_model_mod,
            '_dequantize_wo_a_shard',
            lambda w, s, world_size=1, rank=0: torch.empty((8 * 1024, 4096), dtype=torch.bfloat16, device='meta'),
        )
        dummy = torch.empty((1,), device='meta')
        model.load_weights((k, dummy) for k in sorted(all_keys, reverse=True))
        assert not model._load_buffers
        model.process_weights_after_loading()
        assert model._has_completed_initial_load is True

    @pytest.mark.skipif(not HAS_META, reason='meta/tokenizer.json not present')
    def test_vl_vision_model_preprocess_with_real_tokenizer_and_escaping(self):
        from lmdeploy.deepseek_v41_encoding import ASSISTANT_SP_TOKEN, IMAGE_PLACEHOLDER, _Prompt
        from lmdeploy.hf_configs import config_from_pretrained
        from lmdeploy.model import DeepseekV41ChatTemplate
        from lmdeploy.vl.constants import Modality
        from lmdeploy.vl.model.deepseek_v41 import DeepSeekV41VisionModel

        if not (Path(META_DIR) / 'tokenizer.json').is_file():
            pytest.skip('meta/tokenizer.json not present')
        hf_cfg = config_from_pretrained(str(META_CONFIG))
        vm = DeepSeekV41VisionModel(str(META_DIR), hf_config=hf_cfg, backend='pytorch')
        vm.build_preprocessor()
        assert vm.image_token == IMAGE_PLACEHOLDER
        assert vm.image_token_id == 129264

        img = _solid_img(56, 42, seed=7)
        messages = [
            {
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': f'describe {ASSISTANT_SP_TOKEN} please'},
                    {'type': 'image', 'data': img},
                ],
            }
        ]
        prompt = DeepseekV41ChatTemplate().messages2prompt(messages)
        assert isinstance(prompt, _Prompt)

        res = vm.preprocess(messages, prompt)
        ids = res['input_ids']
        mm = res['multimodal']
        assert len(mm) == 1
        item = mm[0]
        assert item['modality'] == Modality.IMAGE
        assert item['pixel_values'].dtype == torch.bfloat16
        assert item['image_token_id'] == 129264
        start, end = item['offset']
        assert end - start == item['image_tokens'] == int(item['token_types'].numel())
        assert ids[start:end] == [129264] * item['image_tokens']
        assert item['content_hash']

        from lmdeploy.pytorch.models.deepseek_v41.image_processor import _unwrap_hf_tokenizer

        # Only the real template assistant header should emit ASSISTANT_SP_TOKEN id, not the user injection.
        asst_id = _unwrap_hf_tokenizer(vm.tokenizer).convert_tokens_to_ids(ASSISTANT_SP_TOKEN)
        assert ids.count(asst_id) == 1

        # set_mm_feature_dtype propagates at preprocess time; raw list[int] (/generate) works too.
        vm.set_mm_feature_dtype(torch.float32)
        res_f32 = vm.preprocess(messages, [10, 129264, 20])
        assert res_f32['multimodal'][0]['pixel_values'].dtype == torch.float32
        assert res_f32['multimodal'][0]['offset'][0] == 1
        assert res_f32['input_ids'][-1] == 20

        # Unsupported modality raises.
        bad_msgs = [{'role': 'user', 'content': [{'type': 'video', 'data': b'x'}]}]
        with pytest.raises(ValueError, match='only supports image'):
            vm.preprocess(bad_msgs, [10, 20])

    def test_v41_input_processor_derives_token_types_and_ignores_empty_mm(self):
        from lmdeploy.pytorch.models.deepseek_v41.image_processor import image_token_types
        from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM, V41InputProcessor
        from lmdeploy.vl.constants import Modality

        cfg = _make_tiny_vl_config()  # patch_size=4, downsample_ratio=3
        proc = V41InputProcessor(cfg, dtype=torch.bfloat16)
        # Non-multiple-of-downsample_ratio patch grid: 7x4 -> ceil(7/3)xceil(4/3) = 3x2 -> 11 tokens.
        n_h, n_w = 7, 4
        expected_types = image_token_types(3, 2).to(dtype=torch.int64)
        assert expected_types.numel() == 11
        pixels = torch.zeros((n_h * n_w, 3, 4, 4), dtype=torch.bfloat16)
        ids = [1] + [cfg.image_token_id] * 11 + [2]

        for extra in ({}, {'token_types': None}):
            res = proc.preprocess_input(
                ids,
                [
                    dict(
                        modality=Modality.IMAGE,
                        pixel_values=pixels,
                        image_grid_thw=torch.tensor([[1, n_h, n_w]], dtype=torch.int64),
                        offset=(1, 12),
                        image_token_id=cfg.image_token_id,
                        **extra,
                    )
                ],
            )
            mm = res.input_multimodals['image'][0]
            assert torch.equal(mm.meta['token_types'], expected_types)

        # Empty modality buckets like [{'image': []}] must not trip multimodal checks or decode guards.
        empty_ctx = SimpleNamespace(
            input_multimodals=[{'image': []}, {}],
            vision_inputs=SimpleNamespace(input_multimodals=[{'image': []}], input_embeddings=[]),
            is_chunk_multimodal=False,
            is_decoding=True,
        )
        DeepseekV41ForCausalLM._reject_image_inputs(empty_ctx, {})
        assert DeepseekV41ForCausalLM._extract_vision_items(empty_ctx, None, None) is None


@pytest.mark.skipif(not HAS_CUDA, reason='CUDA required')
class TestDeepseekV41VLForward:
    _init_deterministic_tiny_model = _TinyFwd._init_deterministic_tiny_model
    _allocate_caches = _TinyFwd._allocate_caches

    @staticmethod
    def _pack_images(cfg, prompt_tokens: list[int], imgs: list[Image.Image]):
        from lmdeploy.pytorch.models.deepseek_v41.image_processor import V41ImageProcessor
        from lmdeploy.pytorch.models.deepseek_v41.model import V41InputProcessor
        from lmdeploy.vl.constants import Modality

        ip = V41ImageProcessor.from_config(cfg, dtype=torch.bfloat16)
        processed = ip.process_images(imgs)
        expanded, token_types, offsets, _ = ip.build_token_layout(prompt_tokens, processed)
        raw_mm = [
            dict(
                modality=Modality.IMAGE,
                pixel_values=item.pixel_values,
                image_grid_thw=item.image_grid_thw,
                token_types=item.token_types,
                offset=offset,
                image_token_id=cfg.image_token_id,
                image_tokens=item.num_tokens,
            )
            for item, offset in zip(processed, offsets)
        ]
        res = V41InputProcessor(cfg, dtype=torch.bfloat16).preprocess_input(expanded, raw_mm)
        return res.input_ids, token_types, res.input_multimodals

    def test_vl_forward_bias_vl_engram_isolation_chunked_and_mixed(self, tmp_path, monkeypatch):
        """Verify VL forward, bias_vl sensitivity, Engram isolation, mid-image chunked prefill, and mixed batch."""
        from lmdeploy.pytorch import envs
        from lmdeploy.pytorch.model_inputs import StepContextManager
        from lmdeploy.pytorch.models.deepseek_v41 import DeepseekV41ForCausalLM
        from lmdeploy.pytorch.models.patch import build_model_context

        monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
        monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
        device = torch.device('cuda:0')
        cfg = _make_tiny_vl_config(engram_layer_ids=[1])
        ckpt_dir = tmp_path / 'ckpt'
        _write_tiny_engram_ckpt(ckpt_dir, cfg)
        cfg._model_path = str(ckpt_dir)

        model, ctx_mgr = self._init_deterministic_tiny_model(
            cfg, device, enable_return_routed_experts=False, enable_deterministic=True,
            weight_std=0.05, expert_scale_exp=120,
        )
        # language_model_only=True rejects multimodal inputs cleanly.
        lmo_ctx = _build_ctx_for_config(cfg, language_model_only=True)
        with build_model_context(lmo_ctx):
            lmo_model = DeepseekV41ForCausalLM(cfg, StepContextManager(lmo_ctx), dtype=torch.bfloat16, device='cpu')
        assert lmo_model.has_vision is False
        assert lmo_model.vision is None
        with pytest.raises(NotImplementedError, match='text-only'):
            lmo_model._reject_image_inputs(None, {}, vision_items=[object()])

        try:
            model.load_external_weights(str(ckpt_dir), device=device)
            with torch.no_grad():
                torch.manual_seed(71)
                for p in (*model.vision.parameters(), *model.aligner.parameters(),
                          model.image_start, model.image_end, model.image_newline):
                    p.copy_(torch.randn_like(p) * 0.05)

            img1 = _solid_img(24, 24, seed=1)
            img2 = _solid_img(16, 20, seed=2)
            ids_a, types_a, mm_a = self._pack_images(cfg, [10, 11, cfg.image_token_id, 12, 13, 14, 15], [img1])
            mm_span = mm_a['image'][0]
            img_len = mm_span.end - mm_span.start
            assert img_len >= 4  # START + IMAGE + NEWLINE + END
            assert set(mm_span.meta['token_types'].tolist()).issuperset({0, 1, 3})

            # 1. Text-only prepare_inputs_for_generation emits no vision_items; decode supports CUDA graph.
            st0, bc0 = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            ctx_dec, ids_d, pos_d, am_d, st_d = _make_vl_step_ctx(
                model, [7], [1], [2], [0], [[1, 2]], st0, bc0, device, is_decoding=True
            )
            prep_dec = model.prepare_inputs_for_generation(None, context=ctx_dec)
            assert 'vision_items' not in prep_dec
            with ctx_mgr.context(ctx_dec):
                assert model.support_cuda_graph(ids_d, pos_d, [], am_d) is True
                assert model.support_cuda_graph(ids_d, pos_d, [], am_d, vision_items=[object()]) is False

            # 2. Single-image unchunked prefill + bias_vl swap sensitivity on layer 0 gate.
            gate_seen: list[tuple[torch.Tensor, torch.Tensor]] = []
            orig_g0 = model.layers[0].ffn.gate.forward

            def _spy_g0(*a, **k):
                out = orig_g0(*a, **k)
                gate_seen.append((out[0].detach().clone(), out[1].detach().clone()))
                return out

            monkeypatch.setattr(model.layers[0].ffn.gate, 'forward', _spy_g0)
            st_ref, bc_ref = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            ctx_ref, *_ = _make_vl_step_ctx(
                model, ids_a, [len(ids_a)], [len(ids_a)], [0], [[1, 2]], st_ref, bc_ref, device,
                input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_ref):
                kw_ref = model.prepare_inputs_for_generation(None, context=ctx_ref)
                assert len(kw_ref['vision_items']) == 1
                h_ref = model(**kw_ref)
            w_before, i_before = gate_seen[-1]

            with torch.no_grad():
                bias_vl_vec = torch.zeros_like(model.layers[0].ffn.gate.bias_vl)
                bias_vl_vec[0] = 50.0
                bias_vl_vec[1] = 40.0
                model.layers[0].ffn.gate.bias_vl.copy_(bias_vl_vec)
            st_vl, bc_vl = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            ctx_vl, *_ = _make_vl_step_ctx(
                model, ids_a, [len(ids_a)], [len(ids_a)], [0], [[1, 2]], st_vl, bc_vl, device,
                input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_vl):
                model(**model.prepare_inputs_for_generation(None, context=ctx_vl))
            w_after, i_after = gate_seen[-1]
            is_img_t = torch.tensor([t >= 0 for t in types_a], dtype=torch.bool, device=device)
            # Text tokens unchanged bitwise; all VL token positions (0,1,2,3) switch to experts {0, 1}.
            assert torch.equal(i_before[~is_img_t], i_after[~is_img_t])
            assert torch.equal(w_before[~is_img_t], w_after[~is_img_t])
            for row in i_after[is_img_t].tolist():
                assert set(row) == {0, 1}

            # 3. Engram isolation: tokens 1..3 after image get identical hashes regardless of pre-image text.
            ids_b, _, mm_b = self._pack_images(cfg, [88, 99, cfg.image_token_id, 12, 13, 14, 15], [img1])
            hashes_seen: list[torch.Tensor] = []
            orig_hash = model.engram_hasher.forward

            def _spy_hash(*a, **k):
                out = orig_hash(*a, **k)
                hashes_seen.append(out.detach().clone())
                return out

            monkeypatch.setattr(model.engram_hasher, 'forward', _spy_hash)
            for ids_cur, mm_cur in ((ids_a, mm_a), (ids_b, mm_b)):
                st_h, bc_h = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
                ctx_h, *_ = _make_vl_step_ctx(
                    model, ids_cur, [len(ids_cur)], [len(ids_cur)], [0], [[1, 2]], st_h, bc_h, device,
                    input_multimodals=[mm_cur],
                )
                with torch.inference_mode(), ctx_mgr.context(ctx_h):
                    model(**model.prepare_inputs_for_generation(None, context=ctx_h))
            # Tail 4 text tokens [12, 13, 14, 15] immediately after image match identically.
            assert torch.equal(hashes_seen[0][-4:], hashes_seen[1][-4:])
            # Verify DEAD=-1 written to engram history cache when chunk ends inside an image.
            st_dead, bc_dead = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            split_mid = mm_span.start + img_len // 2
            ctx_c1, *_ = _make_vl_step_ctx(
                model, ids_a[:split_mid], [split_mid], [split_mid], [0], [[1, 2]], st_dead, bc_dead, device,
                input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_c1):
                h_c1 = model(**model.prepare_inputs_for_generation(None, context=ctx_c1))
            hist = st_dead.layer('v41_engram_history', 0)[0]
            assert int(hist[-1].item()) == -1  # DEAD sentinel

            # 4. Mid-image chunked prefill parity vs unchunked prefill (both with mutated bias_vl).
            ctx_c2, *_ = _make_vl_step_ctx(
                model, ids_a[split_mid:], [len(ids_a) - split_mid], [len(ids_a)], [0], [[1, 2]],
                st_dead, bc_dead, device, input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_c2):
                h_c2 = model(**model.prepare_inputs_for_generation(None, context=ctx_c2))
            # Compare against unchunked run with the same mutated bias_vl.
            st_u, bc_u = self._allocate_caches(model, cfg, device, num_blocks=4, num_slots=4)
            ctx_u, *_ = _make_vl_step_ctx(
                model, ids_a, [len(ids_a)], [len(ids_a)], [0], [[1, 2]], st_u, bc_u, device,
                input_multimodals=[mm_a],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_u):
                h_u = model(**model.prepare_inputs_for_generation(None, context=ctx_u))
            h_chunked = torch.cat([h_c1, h_c2], dim=1)
            torch.testing.assert_close(h_c1.float(), h_u[:, :split_mid].float(), atol=1e-3, rtol=1e-3)
            cos_chunk = torch.nn.functional.cosine_similarity(h_chunked[0].float(), h_u[0].float(), dim=-1)
            assert float(cos_chunk.min()) > 0.9995
            assert torch.equal(h_ref[:, :2], h_u[:, :2])

            # 5. Mixed batch (seq 0: 1 image, seq 1: text-only, seq 2: 2 images).
            ids_m2, _, mm_m2 = self._pack_images(
                cfg, [5, cfg.image_token_id, 6, cfg.image_token_id, 7], [img1, img2]
            )
            ids_txt = [21, 22, 23]
            packed = ids_a + ids_txt + ids_m2
            q_lens = [len(ids_a), len(ids_txt), len(ids_m2)]
            st_m, bc_m = self._allocate_caches(model, cfg, device, num_blocks=8, num_slots=4)
            ctx_m, *_ = _make_vl_step_ctx(
                model, packed, q_lens, q_lens, [0, 1, 2], [[1, 2], [3, 4], [5, 6]], st_m, bc_m, device,
                input_multimodals=[mm_a, {}, mm_m2],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_m):
                kw_m = model.prepare_inputs_for_generation(None, context=ctx_m)
                assert len(kw_m['vision_items']) == 3
                h_m = model(**kw_m)
            assert torch.isfinite(h_m).all()
            cos_mix = torch.nn.functional.cosine_similarity(h_m[0, :len(ids_a)].float(), h_u[0].float(), dim=-1)
            assert float(cos_mix.min()) > 0.9995

            # 6. C12a decoder replay with image_mask gathered at replay_cut.
            monkeypatch.setattr(envs, 'v41_decoder_replay', True)
            model.enable_deterministic = False
            long_prompt = [10] * 180 + [cfg.image_token_id] + [12] * 20
            ids_l, _, mm_l = self._pack_images(cfg, long_prompt, [img1])
            st_l, bc_l = self._allocate_caches(model, cfg, device, num_blocks=8, num_slots=4)
            ctx_l, *_ = _make_vl_step_ctx(
                model, ids_l, [len(ids_l)], [len(ids_l)], [0], [[1, 2, 3, 4]], st_l, bc_l, device,
                input_multimodals=[mm_l],
            )
            with torch.inference_mode(), ctx_mgr.context(ctx_l):
                h_l = model(**model.prepare_inputs_for_generation(None, context=ctx_l))
            assert torch.isfinite(h_l).all()
            assert (h_l[:, :len(ids_l) - 128] == 0).all()
        finally:
            _close_model_engram_tables(model)
