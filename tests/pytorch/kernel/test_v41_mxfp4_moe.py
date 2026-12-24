# Copyright (c) OpenMMLab. All rights reserved.
"""Unit and CUDA tests for DeepSeek-V4.1 MXFP4 MoE backends (C7)."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.cuda.moe import v41_mxfp4 as v41
from lmdeploy.pytorch.backends.moe import FusedMoEV4FP4BuildSpec
from lmdeploy.pytorch.config import TPMode

_FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

_HAS_SM90 = v41.is_sm90_cuda()
_HAS_FLASHINFER = v41.is_flashinfer_mxfp4_available()
_HAS_HUMMING = v41.is_humming_kernels_available()


def _make_mxfp4(
    num_experts: int,
    rows: int,
    cols: int,
    *,
    device: str | torch.device = 'cuda',
    exp_min: int = -5,
    exp_max: int = -1,
    seed: int = 0,
    need_dense: bool = True,
):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    packed_u8 = torch.randint(0, 256, (num_experts, rows, cols // 2), generator=gen, dtype=torch.uint8).to(device)
    exps = torch.randint(exp_min, exp_max + 1, (num_experts, rows, cols // 32), generator=gen, dtype=torch.int32).to(
        device
    )
    scale_e8 = torch.pow(torch.full((), 2.0, device=device), exps).to(torch.float8_e8m0fnu)
    packed_i8 = packed_u8.view(torch.int8)
    if not need_dense:
        return None, packed_i8, scale_e8
    low = (packed_u8 & 0x0F).long()
    high = ((packed_u8 >> 4) & 0x0F).long()
    codes = torch.stack([low, high], dim=-1).flatten(-2)
    dense = _FP4_TABLE.to(device)[codes] * scale_e8.float().repeat_interleave(32, dim=-1)
    return dense, packed_i8, scale_e8


def _ref_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_dense: torch.Tensor,
    w2_dense: torch.Tensor,
    *,
    swiglu_limit: float = 0.0,
    expert_offset: int = 0,
) -> torch.Tensor:
    num_tokens = x.size(0)
    top_k = topk_ids.size(1)
    num_local = w1_dense.size(0)
    half = w1_dense.size(1) // 2
    out = torch.zeros((num_tokens, w2_dense.size(1)), dtype=torch.float32, device=x.device)
    for t in range(num_tokens):
        for k in range(top_k):
            local_e = int(topk_ids[t, k].item()) - expert_offset
            if 0 <= local_e < num_local:
                gu = x[t].float() @ w1_dense[local_e].T
                gate, up = gu[:half], gu[half:]
                if swiglu_limit > 0:
                    gate = torch.clamp(gate, max=swiglu_limit)
                    up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)
                act = F.silu(gate) * up
                out[t] += topk_weights[t, k].float() * (act @ w2_dense[local_e].T)
    return out


def _cos_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double(), b.double()
    denom = (af.square() + bf.square()).sum()
    if denom.item() == 0.0:
        return 0.0
    return (1.0 - 2.0 * (af * bf).sum() / denom).item()


def _load_layer_weights(layer, w1_i8: torch.Tensor, s1_e8: torch.Tensor, w2_i8: torch.Tensor, s2_e8: torch.Tensor):
    num_local = w1_i8.size(0)
    half = w1_i8.size(1) // 2
    offset = layer.expert_offset
    for le in range(num_local):
        ge = offset + le
        layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[le, :half], expert_id=ge, shard_id='gate')
        layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[le, half:], expert_id=ge, shard_id='up')
        layer.gate_up.scale_loader(layer.gate_up.scale, s1_e8[le, :half], expert_id=ge, shard_id='gate')
        layer.gate_up.scale_loader(layer.gate_up.scale, s1_e8[le, half:], expert_id=ge, shard_id='up')
        layer.down.weight_loader(layer.down.weight, w2_i8[le], expert_id=ge, shard_id='down')
        layer.down.scale_loader(layer.down.scale, s2_e8[le], expert_id=ge, shard_id='down')


def _patch_dist(monkeypatch, *, dp=1, ep=1, ep_rank=0, attn_tp=1, moe_tp=1, moe_tp_rank=0, share_tp_group=False):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4 as be_v4
    from lmdeploy.pytorch.nn.moe import base as nn_base
    from lmdeploy.pytorch.nn.moe import v4_fp4 as nn_v4

    ar_calls = []

    class FakeGroup:

        def __init__(self, has_gpu=True):
            self.gpu_group = object() if has_gpu else None

        def all_reduce_(self, tensor):
            ar_calls.append(tuple(tensor.shape))
            return tensor

    class FakeDistConfig:
        enable_eplb = False

        def __init__(self):
            self.dp = dp
            self.ep = ep
            self.attn_tp = attn_tp
            self.moe_tp = moe_tp

        def get_tp_by_layer(self, layer_type):
            if layer_type == 'moe':
                return moe_tp, TPMode.DEFAULT
            return attn_tp, TPMode.DEFAULT

    dist_config = FakeDistConfig()
    attn_group = FakeGroup(has_gpu=attn_tp > 1)
    moe_group = attn_group if share_tp_group else FakeGroup(has_gpu=moe_tp > 1)
    ctx = SimpleNamespace(
        dist_config=dist_config,
        moe_tp_group=moe_group,
        attn_tp_group=attn_group,
        ep_gpu_group=object() if ep > 1 else None,
    )
    mgr = SimpleNamespace(current_context=lambda: ctx, current_config=lambda: dist_config)
    monkeypatch.setattr(nn_v4, 'get_dist_manager', lambda: mgr)
    monkeypatch.setattr(nn_base, 'get_dist_manager', lambda: mgr)
    monkeypatch.setattr(be_v4, 'get_dist_manager', lambda: mgr)
    monkeypatch.setattr(nn_v4, 'get_ep_world_rank', lambda: (ep, ep_rank))
    monkeypatch.setattr(
        nn_v4,
        'get_tp_world_rank',
        lambda layer='moe': (moe_tp, moe_tp_rank) if layer == 'moe' else (attn_tp, ep_rank),
    )
    return ar_calls


def test_resolve_v41_moe_backend_policy(monkeypatch):
    # Non-CUDA explicit torch.device returns False without probing CUDA.
    assert v41.is_sm90_cuda(torch.device('cpu')) is False
    assert v41.is_sm90_cuda(torch.device('meta')) is False

    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: True)
    monkeypatch.setattr(v41, 'is_flashinfer_mxfp4_available', lambda: True)
    monkeypatch.setattr(v41, 'is_humming_kernels_available', lambda: True)

    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=1, attn_tp=4, moe_tp=1, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == 'flashinfer_humming'
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=1, dp_size=1, attn_tp=4, moe_tp=4, hidden_dim=5120, ffn_dim=512, enable_deterministic=False
    ) == 'flashinfer_humming'
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=4, attn_tp=1, moe_tp=1, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == 'humming'
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=1, attn_tp=4, moe_tp=1, hidden_dim=5120, ffn_dim=192, enable_deterministic=False
    ) == 'triton'

    # enable_deterministic always forces triton.
    for explicit in ('auto', 'flashinfer_humming', 'flashinfer_w4a16', 'humming', 'triton'):
        resolved = v41.resolve_v41_moe_backend(
            explicit, ep_size=4, dp_size=1, attn_tp=4, moe_tp=1,
            hidden_dim=5120, ffn_dim=2304, enable_deterministic=True,
        )
        assert resolved == 'triton'

    # Missing humming falls back to triton on dp > 1 in auto mode.
    monkeypatch.setattr(v41, 'is_humming_kernels_available', lambda: False)
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=4, attn_tp=1, moe_tp=1, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == 'triton'

    # Non-SM90 falls back to triton in auto mode.
    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: False)
    assert v41.resolve_v41_moe_backend(
        'auto', ep_size=4, dp_size=1, attn_tp=4, moe_tp=1, hidden_dim=5120, ffn_dim=2304, enable_deterministic=False
    ) == 'triton'

    # Explicit invalid combinations raise.
    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: True)
    with pytest.raises(ValueError, match='dp==1'):
        v41.resolve_v41_moe_backend(
            'flashinfer_humming', ep_size=4, dp_size=4, attn_tp=1, moe_tp=1,
            hidden_dim=256, ffn_dim=256, enable_deterministic=False,
        )
    with pytest.raises(ValueError, match='divisible by 128'):
        v41.resolve_v41_moe_backend(
            'flashinfer_w4a16', ep_size=1, dp_size=1, attn_tp=1, moe_tp=1,
            hidden_dim=256, ffn_dim=288, enable_deterministic=False,
        )
    with pytest.raises(RuntimeError, match='humming-kernels'):
        v41.resolve_v41_moe_backend(
            'humming', ep_size=4, dp_size=4, attn_tp=1, moe_tp=1,
            hidden_dim=256, ffn_dim=256, enable_deterministic=False,
        )


def test_build_skips_deepep_when_flashinfer_selected(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4 as be_v4

    monkeypatch.setattr(envs, 'v41_moe_backend', 'auto')
    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: True)
    monkeypatch.setattr(v41, 'is_flashinfer_mxfp4_available', lambda: True)
    monkeypatch.setattr(
        be_v4,
        'TritonFusedMoEV4FP4EPImpl',
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError('DeepEP impl must not be constructed')),
    )
    _patch_dist(monkeypatch, dp=1, ep=4, ep_rank=2, attn_tp=4, moe_tp=1)
    monkeypatch.setattr(be_v4, 'get_build_model_context', lambda: SimpleNamespace(enable_deterministic=False))

    spec = FusedMoEV4FP4BuildSpec(
        top_k=6,
        num_experts=384,
        hidden_dim=5120,
        ffn_dim=2304,
        expert_offset=192,
        swiglu_limit=10.0,
        scale_fmt='ue8m0',
        ep_size=4,
        ep_group=object(),
        num_max_dispatch_tokens_per_rank=1024,
        enable_v41_mxfp4=True,
    )
    impl = be_v4._build_fused_moe_v4_fp4(spec)
    assert isinstance(impl, v41.FlashInferV41MXFP4MoEImpl)
    assert impl.mode == 'flashinfer_humming'
    assert impl.ep_size == 4
    assert impl.ep_rank == 2
    assert impl.num_local_experts == 96
    assert impl.requires_ep_all_reduce is True
    assert impl.prefers_int32_topk_ids is True


def test_v4_fp4_isolation_default_enable_v41_false(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4 as be_v4

    monkeypatch.setattr(envs, 'v41_moe_backend', 'auto')
    monkeypatch.setattr(v41, 'is_sm90_cuda', lambda device=None: True)
    monkeypatch.setattr(v41, 'is_flashinfer_mxfp4_available', lambda: True)
    monkeypatch.setattr(v41, 'is_humming_kernels_available', lambda: True)
    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=4, moe_tp=4)
    monkeypatch.setattr(be_v4, 'get_build_model_context', lambda: SimpleNamespace(enable_deterministic=False))

    spec_default = FusedMoEV4FP4BuildSpec(
        top_k=6,
        num_experts=16,
        hidden_dim=5120,
        ffn_dim=512,
        expert_offset=0,
        swiglu_limit=10.0,
        scale_fmt='ue8m0',
        ep_size=1,
        ep_group=None,
        num_max_dispatch_tokens_per_rank=128,
    )
    assert spec_default.enable_v41_mxfp4 is False
    impl_default = be_v4._build_fused_moe_v4_fp4(spec_default)
    assert isinstance(impl_default, be_v4.TritonFusedMoEV4FP4TPImpl)
    assert impl_default.prefers_int32_topk_ids is False

    # Even with explicit env override, non-V4.1 models stay isolated on Triton when enable_v41_mxfp4=False.
    monkeypatch.setattr(envs, 'v41_moe_backend', 'flashinfer_humming')
    impl_still_triton = be_v4._build_fused_moe_v4_fp4(spec_default)
    assert isinstance(impl_still_triton, be_v4.TritonFusedMoEV4FP4TPImpl)


def test_triton_ep_forward_passes_mask_padding(monkeypatch):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.backends.cuda.moe import ep_utils
    from lmdeploy.pytorch.backends.cuda.moe import v4_fp4 as be_v4

    recorded = []
    for is_decode in (True, False):
        recorded.clear()

        class FakeStepCtx:
            def global_is_decoding(self, _d=is_decode):
                return _d

        class FakeMoE:
            def forward(self, hidden, *args, **kwargs):
                return hidden

        def fake_split(h, w, ids, mask_padding=False):
            recorded.append(mask_padding)
            return h, w, ids, None

        monkeypatch.setattr(model_inputs, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=FakeStepCtx))
        monkeypatch.setattr(ep_utils, 'split_inputs_by_attn_tp', fake_split)
        monkeypatch.setattr(ep_utils, 'gather_outputs_by_attn_tp', lambda out, sz: out)

        impl = be_v4.TritonFusedMoEV4FP4EPImpl.__new__(be_v4.TritonFusedMoEV4FP4EPImpl)
        impl.fusedmoe_build = lambda low_latency_mode=False: FakeMoE()
        x = torch.empty(2, 4)
        out = impl.forward(x, torch.empty(2, 1), torch.zeros(2, 1, dtype=torch.long), None, None, None, None)
        assert out is x
        assert recorded == [is_decode]


def test_autotune_cache_load_and_save_hooks(monkeypatch, tmp_path):
    cache_file = tmp_path / 'fi_cache.json'
    events = []

    class FakeTuner:
        def load_configs(self, path):
            events.append(('load', path))
            return True

        def save_configs(self, path):
            events.append(('save', path))
            with open(path, 'w') as f:
                f.write('{}')

    @contextmanager
    def fake_autotune(tune_mode=True):
        events.append(('ctx', tune_mode))
        yield

    monkeypatch.setattr(v41, '_AUTOTUNE_LOADED_PATHS', set())
    monkeypatch.setattr(v41, '_AUTOTUNED_SHAPES', set())
    monkeypatch.setattr(v41, '_AUTOTUNE_BUCKETS', (1, 4))
    monkeypatch.setattr(v41, '_get_autotuner', lambda: (fake_autotune, FakeTuner()))
    monkeypatch.setattr(envs, 'v41_moe_autotune', True)
    monkeypatch.setattr(envs, 'v41_moe_autotune_cache', str(cache_file))

    v41._maybe_load_autotune_cache()
    assert events == []  # file does not exist yet

    cache_file.write_text('{}')
    v41._maybe_load_autotune_cache()
    v41._maybe_load_autotune_cache()  # idempotent per path
    assert events == [('load', str(cache_file))]

    # Switching to a second distinct cache path in the same process loads it too.
    cache_file_2 = tmp_path / 'fi_cache_2.json'
    cache_file_2.write_text('{}')
    monkeypatch.setattr(envs, 'v41_moe_autotune_cache', str(cache_file_2))
    v41._maybe_load_autotune_cache()
    v41._maybe_load_autotune_cache()
    assert events == [('load', str(cache_file)), ('load', str(cache_file_2))]
    monkeypatch.setattr(envs, 'v41_moe_autotune_cache', str(cache_file))

    if torch.cuda.is_available():
        impl = v41.FlashInferV41MXFP4MoEImpl(
            mode='flashinfer_humming', top_k=2, num_experts=8, num_local_experts=2,
            hidden_dim=128, ffn_dim=128, expert_offset=2, ep_size=4, ep_rank=0, swiglu_limit=10.0,
        )
        fwd_tokens = []
        monkeypatch.setattr(
            impl,
            'forward',
            lambda x, w, ids, *a: fwd_tokens.append((x.size(0), ids.min().item(), ids.max().item())),
        )
        dummy = torch.empty(1, device='cuda')
        impl._maybe_run_autotune(dummy, dummy, dummy, dummy)
        impl._maybe_run_autotune(dummy, dummy, dummy, dummy)  # cached per shape
        assert [t[0] for t in fwd_tokens] == [1, 4]
        assert ('ctx', True) in events
        assert any(e[0] == 'save' for e in events)
        assert (cache_file.stat().st_mode & 0o777) == 0o644


def test_cuda_comm_policy_allows_replicated_tp_ep(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.comm import policy as comm_policy
    from lmdeploy.pytorch.config import DistConfig

    for name in ('enable_flashinfer_allreduce', 'enable_symm_mem_allreduce', 'enable_symm_mem_lmhead'):
        monkeypatch.setattr(comm_policy.envs, name, False)

    for tp in (4, 8):
        cfg_default = DistConfig(tp=tp, dp=1, ep=tp)
        assert cfg_default.communication_backend == 'nccl'
        assert comm_policy.get_cuda_communication_policy(cfg_default, 'tp') == (False, False, False)
        assert comm_policy.requires_cuda_peer_visibility(cfg_default, 'default') is False

        # Replicated TP=EP with auto backend does NOT auto-enable SymmetricMemoryAllGather
        # (which regresses non-LM-head TP collectives); FlashInfer/symm flags stay opt-in.
        cfg_auto = DistConfig(tp=tp, dp=1, ep=tp, communication_backend='auto')
        assert comm_policy.get_cuda_communication_policy(cfg_auto, 'tp') == (False, False, False)
        assert comm_policy.requires_cuda_peer_visibility(cfg_auto, 'default') is False

        # Pure TP (ep=1) keeps existing auto SymmetricMemoryAllGather behavior.
        cfg_pure_tp_auto = DistConfig(tp=tp, dp=1, ep=1, communication_backend='auto')
        assert comm_policy.get_cuda_communication_policy(cfg_pure_tp_auto, 'tp') == (False, False, True)
        assert comm_policy.requires_cuda_peer_visibility(cfg_pure_tp_auto, 'default') is True

        monkeypatch.setattr(comm_policy.envs, 'enable_flashinfer_allreduce', True)
        assert comm_policy.get_cuda_communication_policy(cfg_default, 'tp') == (True, False, False)
        assert comm_policy.requires_cuda_peer_visibility(cfg_default, 'default') is True
        # enable_deterministic disables non-NCCL CUDA communication providers.
        cfg_det = SimpleNamespace(
            attn_tp=tp, moe_tp=1, dcp=1, dp=1, ep=tp,
            enable_microbatch=False, communication_backend='auto', enable_deterministic=True,
        )
        assert comm_policy.get_cuda_communication_policy(cfg_det, 'tp') is None
        assert comm_policy.requires_cuda_peer_visibility(cfg_det, 'default') is False
        monkeypatch.setattr(comm_policy.envs, 'enable_flashinfer_allreduce', False)

        monkeypatch.setattr(comm_policy.envs, 'enable_symm_mem_allreduce', True)
        assert comm_policy.get_cuda_communication_policy(cfg_default, 'tp') == (False, True, False)
        assert comm_policy.requires_cuda_peer_visibility(cfg_default, 'default') is True
        monkeypatch.setattr(comm_policy.envs, 'enable_symm_mem_allreduce', False)

        monkeypatch.setattr(comm_policy.envs, 'enable_symm_mem_lmhead', True)
        assert comm_policy.get_cuda_communication_policy(cfg_default, 'tp') == (False, False, True)
        monkeypatch.setattr(comm_policy.envs, 'enable_symm_mem_lmhead', False)

        cfg_mb = DistConfig(tp=tp, dp=1, ep=tp, enable_microbatch=True, communication_backend='auto')
        assert comm_policy.get_cuda_communication_policy(cfg_mb, 'tp') is None

    for cfg in (
        DistConfig(tp=1, dp=4, ep=4, communication_backend='auto'),
        DistConfig(tp=2, dp=4, ep=8, communication_backend='auto'),
        DistConfig(tp=4, dp=2, ep=8, communication_backend='auto'),
        SimpleNamespace(attn_tp=2, dcp=1, dp=1, ep=2, enable_microbatch=False, communication_backend='auto'),
    ):
        assert comm_policy.get_cuda_communication_policy(cfg, 'tp') is None
        assert comm_policy.requires_cuda_peer_visibility(cfg, 'default') is False


def test_fused_moe_shared_out_and_all_reduce_override(monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4 as nn_v4

    for ep, attn_tp, moe_tp, req_ep_ar, share_tp_group, expected_needs in (
        (4, 4, 1, True, False, True),    # TP4+EP4 FlashInfer
        (4, 4, 1, False, False, False),  # TP4+EP4 Triton/DeepEP
        (1, 4, 4, False, False, True),   # TP4+EP1 distinct moe_tp_group -> moe_reduce
        (1, 4, 4, False, True, True),    # TP4+EP1 shared attn_tp_group -> attn_tp_group.all_reduce_
        (4, 1, 1, False, False, False),  # DP4+EP4
        (1, 1, 1, False, False, False),  # TP1
    ):
        dp_val = 1 if ep == attn_tp or ep == 1 else 4
        ar_calls = _patch_dist(
            monkeypatch, dp=dp_val, ep=ep, attn_tp=attn_tp, moe_tp=moe_tp, share_tp_group=share_tp_group,
        )
        moe_red_calls = []

        def fake_moe_reduce(ret, rank, tp_mode, group, _calls=moe_red_calls):
            _calls.append(ret.clone())
            return ret

        monkeypatch.setattr(nn_v4, 'moe_reduce', fake_moe_reduce)

        class FakeImpl:
            requires_ep_all_reduce = req_ep_ar

            def forward(self, x, *a, **kw):
                return torch.full_like(x, 2.0)

        monkeypatch.setattr(nn_v4, 'get_backend', lambda: SimpleNamespace(build_op=lambda spec, **kw: FakeImpl()))
        layer = nn_v4.FusedMoEV4FP4(128, 512, 8, 2, device='cpu')
        assert layer.needs_post_all_reduce is expected_needs

        x = torch.zeros(3, 128, dtype=torch.bfloat16)
        shared = torch.full((3, 128), 5.0, dtype=torch.bfloat16)
        w = torch.ones(3, 2)
        ids = torch.zeros(3, 2, dtype=torch.long)

        out = layer(x, w, ids, shared_out=shared, all_reduce=True)
        assert torch.all(out == 7.0)
        if ep > 1:
            assert len(ar_calls) == (1 if req_ep_ar else 0)
            assert len(moe_red_calls) == 0
        elif share_tp_group and moe_tp > 1:
            assert len(ar_calls) == 1
            assert len(moe_red_calls) == 0
        else:
            assert len(ar_calls) == 0
            assert len(moe_red_calls) == 1
            assert torch.all(moe_red_calls[0] == 7.0)

        ar_calls.clear()
        moe_red_calls.clear()
        out_no_ar = layer(x, w, ids, shared_out=shared, all_reduce=False)
        assert torch.all(out_no_ar == 7.0)
        assert ar_calls == [] and moe_red_calls == []


def test_engram_uses_lmdeploy_dist_and_clears_cuda_last_error(monkeypatch):
    import mmap
    import tempfile

    import lmdeploy.pytorch.distributed as lmd_dist
    from lmdeploy.pytorch.models.deepseek_v41 import engram, engram_loader

    assert engram.dist is lmd_dist

    last_err_calls = []

    class FakeCudart:

        def __init__(self, reg_rc=0, dp_rc=0):
            self.reg_rc = reg_rc
            self.dp_rc = dp_rc
            self.unreg = 0

        def cudaHostRegister(self, ptr, nbytes, flags):
            return self.reg_rc

        def cudaHostGetDevicePointer(self, out_ptr, ptr, flags):
            return self.dp_rc

        def cudaHostUnregister(self, ptr):
            self.unreg += 1
            return 0

        def cudaGetErrorString(self, rc):
            return b'fake error'

        def cudaGetLastError(self):
            last_err_calls.append(1)
            return 0

    if not torch.cuda.is_available():
        pytest.skip('Requires CUDA')

    for reg_rc, dp_rc, expect_unreg in ((2, 0, 0), (0, 11, 1)):
        last_err_calls.clear()
        fake = FakeCudart(reg_rc=reg_rc, dp_rc=dp_rc)
        monkeypatch.setattr(engram_loader, '_load_cudart', lambda _f=fake: _f)
        with tempfile.TemporaryFile() as tf:
            tf.write(b'\x00' * 4096)
            tf.flush()
            mm = mmap.mmap(tf.fileno(), 4096)
            handle = engram_loader.ShmTableHandle(mm, '/fake', unlinked=True)
            ok, _ = handle.register_uva((16, 256), (16, 8), 0, 4096, device='cuda:0')
            assert ok is False
            assert fake.unreg == expect_unreg
            assert len(last_err_calls) == 1
            handle.close()


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@pytest.mark.parametrize('swiglu_limit', [0.0, 10.0])
@torch.inference_mode()
def test_flashinfer_parity_vs_ref_and_triton(mode, swiglu_limit):
    from lmdeploy.pytorch.backends.cuda.moe.v4_fp4 import TritonFusedMoEV4FP4TPImpl

    num_experts, num_tokens, hidden_dim, ffn_dim, top_k = 4, 16, 256, 256, 2
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    topk_w, topk_ids = torch.softmax(torch.randn(num_tokens, num_experts, device='cuda'), dim=-1).topk(top_k, dim=-1)
    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=1)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_experts, hidden_dim, ffn_dim, seed=2)

    ref = _ref_moe(x, topk_ids, topk_w, w1_d, w2_d, swiglu_limit=swiglu_limit)
    tri_impl = TritonFusedMoEV4FP4TPImpl(top_k, num_experts, hidden_dim, ffn_dim, 0, swiglu_limit=swiglu_limit)
    tri_out = tri_impl.forward(x, topk_w, topk_ids, w1_i8, s1_e8, w2_i8, s2_e8)

    impl = v41.FlashInferV41MXFP4MoEImpl(
        mode=mode, top_k=top_k, num_experts=num_experts, num_local_experts=num_experts,
        hidden_dim=hidden_dim, ffn_dim=ffn_dim, expert_offset=0, swiglu_limit=swiglu_limit,
    )
    gw, gs, dw, ds = w1_i8.clone(), s1_e8.clone(), w2_i8.clone(), s2_e8.clone()
    gw, gs, dw, ds = impl.update_weights(gw, gs, dw, ds)
    out = impl.forward(x, topk_w, topk_ids, gw, gs, dw, ds)

    tol = 5e-3 if mode == 'flashinfer_humming' else 5e-5
    assert _cos_diff(out, ref) < tol
    assert _cos_diff(out, tri_out) < 5e-3


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@pytest.mark.parametrize('limit', [1.5, 10.0])
@torch.inference_mode()
def test_flashinfer_asymmetric_swiglu_limit(mode, limit):
    hidden_dim, ffn_dim = 128, 128
    codes1 = torch.zeros((1, 2 * ffn_dim, hidden_dim), dtype=torch.uint8, device='cuda')
    s1 = torch.full((1, 2 * ffn_dim, hidden_dim // 32), 127, dtype=torch.uint8, device='cuda')
    s1[0, :4, 0] = 129  # 4.0
    s1[0, ffn_dim:ffn_dim + 4, 0] = 129
    # gate: [-24, +24, +24, -2], up: [+4, +24, -24, -24]
    codes1[0, 0, 0], codes1[0, 1, 0], codes1[0, 2, 0], codes1[0, 3, 0] = 15, 7, 7, 9
    codes1[0, ffn_dim:ffn_dim + 4, 0] = torch.tensor([2, 7, 15, 15], dtype=torch.uint8, device='cuda')
    w1_i8 = (codes1[..., 0::2] | (codes1[..., 1::2] << 4)).view(torch.int8).contiguous()
    s1_e8 = s1.view(torch.float8_e8m0fnu).contiguous()

    codes2 = torch.zeros((1, hidden_dim, ffn_dim), dtype=torch.uint8, device='cuda')
    s2 = torch.full((1, hidden_dim, ffn_dim // 32), 127, dtype=torch.uint8, device='cuda')
    for r in range(4):
        codes2[0, r, r] = 2  # 1.0
    w2_i8 = (codes2[..., 0::2] | (codes2[..., 1::2] << 4)).view(torch.int8).contiguous()
    s2_e8 = s2.view(torch.float8_e8m0fnu).contiguous()

    w1_d = _FP4_TABLE.cuda()[codes1.long()] * s1_e8.float().repeat_interleave(32, -1)
    w2_d = _FP4_TABLE.cuda()[codes2.long()] * s2_e8.float().repeat_interleave(32, -1)
    x = torch.zeros((1, hidden_dim), dtype=torch.bfloat16, device='cuda')
    x[0, 0] = 1.0
    ids = torch.zeros((1, 1), dtype=torch.long, device='cuda')
    ws = torch.ones((1, 1), dtype=torch.float32, device='cuda')
    ref = _ref_moe(x, ids, ws, w1_d, w2_d, swiglu_limit=limit)[0, :4]

    impl = v41.FlashInferV41MXFP4MoEImpl(
        mode=mode, top_k=1, num_experts=1, num_local_experts=1,
        hidden_dim=hidden_dim, ffn_dim=ffn_dim, expert_offset=0, swiglu_limit=limit,
    )
    gw, gs, dw, ds = impl.update_weights(w1_i8.clone(), s1_e8.clone(), w2_i8.clone(), s2_e8.clone())
    out = impl.forward(x, ws, ids, gw, gs, dw, ds)[0, :4].float()
    assert torch.allclose(out, ref, rtol=0.05 if mode == 'flashinfer_humming' else 0.02, atol=0.1)


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@torch.inference_mode()
def test_flashinfer_ep_slicing_and_padding(mode, monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', mode)
    ar_calls = _patch_dist(monkeypatch, dp=1, ep=4, ep_rank=1, attn_tp=4, moe_tp=1)

    num_experts, ep_rank = 16, 1
    num_local, hidden_dim, ffn_dim, top_k, num_tokens = 4, 256, 256, 2, 12
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    assert isinstance(layer.impl, v41.FlashInferV41MXFP4MoEImpl)

    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, seed=11)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_local, hidden_dim, ffn_dim, seed=12)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()

    torch.manual_seed(7)
    x = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.randn(num_tokens, num_experts, device='cuda').topk(top_k, dim=-1).indices
    ids[0, :] = -1  # padded route
    ws = torch.rand(num_tokens, top_k, dtype=torch.float32, device='cuda')
    ref = _ref_moe(x, ids, ws, w1_d, w2_d, swiglu_limit=10.0, expert_offset=ep_rank * num_local)

    out = layer(x, ws, ids)
    assert ar_calls == [(num_tokens, hidden_dim)]
    assert torch.isfinite(out).all()
    assert out[0].abs().max().item() == 0.0
    tol = 5e-3 if mode == 'flashinfer_humming' else 5e-5
    assert _cos_diff(out, ref) < tol

    # All-miss routing (unique expert IDs strictly outside [4, 8)) must return exact zeros.
    miss_ids = torch.arange(top_k, dtype=torch.long, device='cuda').unsqueeze(0).expand(num_tokens, -1).contiguous()
    miss_out = layer(x, ws, miss_ids)
    assert miss_out.abs().max().item() == 0.0

    # Zero-token forward.
    empty = layer(x[:0], ws[:0], ids[:0])
    assert empty.shape == (0, hidden_dim)


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('ffn_dim,tp,tp_rank,expected_local', [(2048, 4, 2, 512), (2304, 8, 0, 384), (2304, 8, 7, 256)])
@torch.inference_mode()
def test_flashinfer_tp_ep1_shapes(ffn_dim, tp, tp_rank, expected_local, monkeypatch):
    from lmdeploy.pytorch.nn.moe import v4_fp4 as nn_v4
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', 'flashinfer_w4a16')
    _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=tp, moe_tp=tp, moe_tp_rank=tp_rank)
    monkeypatch.setattr(nn_v4, 'moe_reduce', lambda ret, **kw: ret)

    num_experts, hidden_dim, top_k = 2, 256, 1
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    assert layer.impl.ffn_dim == expected_local
    assert layer.impl.ep_size == 1

    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=21)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_experts, hidden_dim, ffn_dim, seed=22)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()

    splits = layer.gate_up.ffn_split_sizes
    start = sum(splits[:tp_rank])
    end = start + splits[tp_rank]
    w1_local_d = torch.cat([w1_d[:, start:end], w1_d[:, ffn_dim + start:ffn_dim + end]], dim=1)
    w2_local_d = w2_d[:, :, start:end]

    x = torch.randn(4, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.zeros((4, 1), dtype=torch.long, device='cuda')
    ws = torch.ones((4, 1), dtype=torch.float32, device='cuda')
    out = layer(x, ws, ids)
    ref = _ref_moe(x, ids, ws, w1_local_d, w2_local_d, swiglu_limit=10.0)
    assert _cos_diff(out, ref) < 1e-4


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@torch.inference_mode()
def test_flashinfer_update_idempotent_reload_sleep_and_vram(mode, monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', mode)
    _patch_dist(monkeypatch, dp=1, ep=1, attn_tp=1, moe_tp=1)

    num_experts, hidden_dim, ffn_dim, top_k = 4, 256, 256, 2
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=31)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_experts, hidden_dim, ffn_dim, seed=32)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)

    ptr_w1 = layer.gate_up.weight.data_ptr()
    ptr_s1 = layer.gate_up.scale.data_ptr()
    layer.update_weights()
    assert layer.gate_up.weight.data_ptr() == ptr_w1
    assert layer.gate_up.scale.data_ptr() == ptr_s1

    x = torch.randn(8, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.randn(8, num_experts, device='cuda').topk(top_k, dim=-1).indices
    ws = torch.ones((8, top_k), dtype=torch.float32, device='cuda') * 0.5
    out1 = layer(x, ws, ids)

    # Calling update_weights() again without reload must be a safe no-op.
    layer.update_weights()
    out2 = layer(x, ws, ids)
    assert torch.equal(out1, out2)

    # sleep(1) offloads to CPU and releases transient GPU buffers; wakeup restores exact output.
    layer.to('cpu')
    assert layer.impl._swiglu_limit_buf is None
    assert layer.impl._reserved_one is None
    if mode == 'flashinfer_humming':
        assert layer.impl._r1_scaled.device.type == 'cpu'
        assert layer.impl._r2_scaled.device.type == 'cpu'
    layer.to('cuda')
    assert layer.impl._swiglu_limit_buf is not None and layer.impl._swiglu_limit_buf.is_cuda
    assert torch.equal(out1, layer(x, ws, ids))

    # RL reload: update gate_up only and verify down is preserved while gate_up is re-repacked.
    nw1_d, nw1_i8, ns1_e8 = _make_mxfp4(num_experts, 2 * ffn_dim, hidden_dim, seed=33)
    half = ffn_dim
    for e in range(num_experts):
        layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[e, :half], expert_id=e, shard_id='gate')
        layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[e, half:], expert_id=e, shard_id='up')
        layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[e, :half], expert_id=e, shard_id='gate')
        layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[e, half:], expert_id=e, shard_id='up')
    layer.update_weights()
    out_new = layer(x, ws, ids)
    ref_new = _ref_moe(x, ids, ws, nw1_d, w2_d, swiglu_limit=10.0)
    assert not torch.equal(out_new, out1)
    assert _cos_diff(out_new, ref_new) < (5e-3 if mode == 'flashinfer_humming' else 5e-5)

    # sleep(2) -> meta drops residuals and resets repacked flags.
    layer.to('meta')
    assert layer.impl._r1_scaled is None and layer.impl._r2_scaled is None
    assert layer.impl._gate_up_repacked is False and layer.impl._down_repacked is False
    assert layer.gate_up._repacked is False and layer.down._repacked is False

    # Deferred update_weights() on CPU then .to('cuda').
    cpu_layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cpu', enable_v41_mxfp4=True,
    )
    _load_layer_weights(cpu_layer, w1_i8.cpu(), s1_e8.cpu(), w2_i8.cpu(), s2_e8.cpu())
    cpu_layer.update_weights()
    assert cpu_layer.impl._needs_repack is True
    cpu_layer.to('cuda')
    assert cpu_layer.impl._repacked is True
    assert torch.equal(out1, cpu_layer(x, ws, ids))


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@torch.inference_mode()
def test_flashinfer_repack_does_not_double_vram(mode, monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', mode)
    _patch_dist(monkeypatch, dp=1, ep=4, ep_rank=0, attn_tp=4, moe_tp=1)

    # 64 local experts, H=2048, I=1024 -> ~200 MiB gate_up + 100 MiB down = ~318 MiB total.
    num_local, hidden_dim, ffn_dim = 64, 2048, 1024
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_local * 4, 2, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    layer.gate_up.weight.data.zero_()
    layer.gate_up.scale.data.view(torch.uint8).fill_(127)
    layer.down.weight.data.zero_()
    layer.down.scale.data.view(torch.uint8).fill_(127)
    weight_bytes = (
        layer.gate_up.weight.nbytes + layer.gate_up.scale.nbytes + layer.down.weight.nbytes + layer.down.scale.nbytes
    )

    # Warmup module import/JIT before measuring memory.
    layer.impl._ensure_runtime()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    layer.update_weights()
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()

    assert after - before <= 4 * 1024 * 1024, f'Permanent VRAM grew by {(after - before) / 1e6:.2f} MB'
    assert peak - before < 0.75 * weight_bytes, (
        f'Transient peak {(peak - before) / 1e6:.1f} MB exceeded 0.75x weight_bytes ({weight_bytes / 1e6:.1f} MB)'
    )


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@torch.inference_mode()
def test_flashinfer_cuda_graph_zero_sync(mode):
    num_local, hidden_dim, ffn_dim, top_k, num_tokens = 4, 256, 256, 2, 8
    _, w1_i8, s1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, seed=41, need_dense=False)
    _, w2_i8, s2_e8 = _make_mxfp4(num_local, hidden_dim, ffn_dim, seed=42, need_dense=False)
    impl = v41.FlashInferV41MXFP4MoEImpl(
        mode=mode, top_k=top_k, num_experts=16, num_local_experts=num_local,
        hidden_dim=hidden_dim, ffn_dim=ffn_dim, expert_offset=4, ep_size=4, ep_rank=1, swiglu_limit=10.0,
    )
    gw, gs, dw, ds = impl.update_weights(w1_i8, s1_e8, w2_i8, s2_e8)

    x = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.randn(num_tokens, 16, device='cuda').topk(top_k, dim=-1).indices.to(torch.int32)
    ids[0, 0] = -1
    ws = torch.rand(num_tokens, top_k, dtype=torch.float32, device='cuda')

    eager = impl.forward(x, ws, ids, gw, gs, dw, ds)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        impl.forward(x, ws, ids, gw, gs, dw, ds)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            torch.cuda.set_sync_debug_mode('error')
            captured = impl.forward(x, ws, ids, gw, gs, dw, ds)
            torch.cuda.set_sync_debug_mode(0)
        captured.zero_()
        torch.cuda.set_sync_debug_mode('error')
        graph.replay()
        torch.cuda.set_sync_debug_mode(0)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_HUMMING), reason='Requires SM90 CUDA + humming-kernels')
@torch.inference_mode()
def test_humming_standalone_ep_contiguous_masked_and_lifecycle(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe.v4_fp4 import TritonFusedMoEV4FP4EPImpl
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import quant_fp8
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    num_local, hidden_dim, ffn_dim, limit = 4, 256, 256, 10.0
    # Wide E8M0 range [-16, -1] exercises auto channel weight_scale_2.
    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, exp_min=-16, exp_max=-1, seed=51)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_local, hidden_dim, ffn_dim, exp_min=-16, exp_max=-1, seed=52)

    state = v41.HummingV41EPGemmState(num_local, hidden_dim, ffn_dim, act_group_size=128)
    _patch_dist(monkeypatch, dp=4, ep=4, ep_rank=0, attn_tp=1, moe_tp=1)
    impl = TritonFusedMoEV4FP4EPImpl.__new__(TritonFusedMoEV4FP4EPImpl)
    impl._humming = state
    impl.act_group_size = 128

    monkeypatch.setattr(
        'lmdeploy.pytorch.nn.moe.v4_fp4.get_backend',
        lambda: SimpleNamespace(build_op=lambda spec, **kw: impl),
    )
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_local * 4, 2, swiglu_limit=limit, device='cuda', enable_v41_mxfp4=True,
    )
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()
    assert state._repacked is True

    # Contiguous (includes 0-token expert 1; accepts both Tensor and list[int] counts).
    counts = torch.tensor([5, 0, 7, 3], dtype=torch.int64, device='cuda')
    total = int(counts.sum().item())
    rx = torch.randn(total, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    out_c = state.forward_contiguous(
        rx, counts, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
        swiglu_limit=limit, group_size=128,
    )
    out_c_list = state.forward_contiguous(
        rx, [5, 0, 7, 3], layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
        swiglu_limit=limit, group_size=128,
    )
    assert torch.equal(out_c, out_c_list)
    ref_c = torch.empty((total, hidden_dim), dtype=torch.float32, device='cuda')
    pos = 0
    for e in range(num_local):
        c = int(counts[e].item())
        if c > 0:
            gu = rx[pos:pos + c].float() @ w1_d[e].T
            g, u = gu.chunk(2, dim=-1)
            ref_c[pos:pos + c] = (F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)) @ w2_d[e].T
            pos += c
    assert _cos_diff(out_c, ref_c) < 5e-3

    # End-to-end V4FP4FusedMoENormal with HummingV41EPGemmState (unpermuted dispatch + list[int] counts + multi-local).
    from lmdeploy.pytorch.backends.cuda.moe.v4_fp4 import V4FP4FusedMoENormal

    rx_n = torch.randn(6, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    recv_ids = torch.tensor(
        [[0, 2], [-1, 3], [0, -1], [-1, -1], [2, 3], [0, 3]],
        dtype=torch.int64,
        device='cuda',
    )
    recv_w = torch.tensor(
        [[0.6, 0.4], [0.0, 0.8], [0.5, 0.0], [0.0, 0.0], [0.3, 0.7], [0.45, 0.55]],
        dtype=torch.float32,
        device='cuda',
    )
    list_counts = [3, 0, 2, 3]  # expert 1 empty

    class FakeDispatcherNormal:
        def dispatch(self, x, ids, ws, expert_list=None):
            return rx_n, recv_ids, recv_w, list_counts

        def combine(self, out):
            return out

    moe_normal = V4FP4FusedMoENormal.__new__(V4FP4FusedMoENormal)
    moe_normal.num_experts = num_local * 4
    moe_normal.num_local_experts = num_local
    moe_normal.top_k = 2
    moe_normal.swiglu_limit = limit
    moe_normal.scale_fmt = 'ue8m0'
    moe_normal.hidden_dim = hidden_dim
    moe_normal.ffn_dim = ffn_dim
    moe_normal.out_dtype = torch.bfloat16
    moe_normal.act_group_size = 128
    moe_normal.humming_state = state
    moe_normal.token_dispatcher = FakeDispatcherNormal()

    out_normal = moe_normal.forward(
        rx_n, recv_w, recv_ids, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
    )
    ref_normal = _ref_moe(rx_n, recv_ids, recv_w, w1_d, w2_d, swiglu_limit=limit)
    assert out_normal[3].abs().max().item() == 0.0
    assert _cos_diff(out_normal, ref_normal) < 5e-3

    # Idempotent second update_weights().
    layer.update_weights()
    assert torch.equal(
        out_c,
        state.forward_contiguous(
            rx, counts, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
            swiglu_limit=limit, group_size=128,
        ),
    )

    # Zero-token contiguous.
    assert state.forward_contiguous(
        rx[:0], torch.zeros_like(counts), layer.gate_up.weight, layer.gate_up.scale,
        layer.down.weight, layer.down.scale,
    ).shape == (0, hidden_dim)

    # Masked (includes 0-token expert 1).
    max_m = 12
    rx_m = torch.randn(num_local, max_m, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    masked_m = counts.to(torch.int32)
    aq, a_s = quant_fp8(rx_m.view(-1, hidden_dim), 128, dtype=torch.float8_e4m3fn, scale_fmt='ue8m0')
    out_m = state.forward_masked(
        (aq.view(num_local, max_m, hidden_dim), a_s.view(num_local, max_m, hidden_dim // 128)),
        masked_m, 4, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
        swiglu_limit=limit, group_size=128,
    )
    ref_parts, out_parts = [], []
    for e in range(num_local):
        c = int(counts[e].item())
        if c > 0:
            gu = rx_m[e, :c].float() @ w1_d[e].T
            g, u = gu.chunk(2, dim=-1)
            ref_parts.append((F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)) @ w2_d[e].T)
            out_parts.append(out_m[e, :c])
    assert _cos_diff(torch.cat(out_parts), torch.cat(ref_parts)) < 5e-3

    # sleep(1) -> wakeup.
    layer.to('cpu')
    assert state._locks is None
    layer.to('cuda')
    assert state._locks is not None and state._locks.is_cuda

    # Partial single-expert reload on standalone Humming (which reshapes the whole tensor) must fail loudly.
    half = ffn_dim
    layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[0, :half], expert_id=0, shard_id='gate')
    layer.gate_up.weight_loader(layer.gate_up.weight, w1_i8[0, half:], expert_id=0, shard_id='up')
    layer.gate_up.scale_loader(layer.gate_up.scale, s1_e8[0, :half], expert_id=0, shard_id='gate')
    layer.gate_up.scale_loader(layer.gate_up.scale, s1_e8[0, half:], expert_id=0, shard_id='up')
    with pytest.raises(RuntimeError, match='reload all local experts'):
        layer.update_weights()

    # Full RL reload restores canonical shape cleanly after humming layout transform.
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    assert tuple(layer.gate_up.weight.shape) == (num_local, 2 * ffn_dim, hidden_dim // 2)
    assert tuple(layer.gate_up.scale.shape) == (num_local, 2 * ffn_dim, hidden_dim // 32)
    layer.update_weights()
    assert state._repacked is True

    # R04: sleep(1) -> CPU single-pair reload (gate_up only, down stays packed) -> wakeup to CUDA.
    nw1_d, nw1_i8, ns1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, exp_min=-16, exp_max=-1, seed=53)
    layer.to('cpu')
    down_shape_before = tuple(layer.down.weight.shape)
    for le in range(num_local):
        layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[le, :half].cpu(), expert_id=le, shard_id='gate')
        layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[le, half:].cpu(), expert_id=le, shard_id='up')
        layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[le, :half].cpu(), expert_id=le, shard_id='gate')
        layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[le, half:].cpu(), expert_id=le, shard_id='up')
    layer.update_weights()
    assert state._needs_repack is True
    assert state._gate_up_repacked is False and layer.gate_up._repacked is False
    assert state._down_repacked is True and layer.down._repacked is True
    assert tuple(layer.down.weight.shape) == down_shape_before
    layer.to('cuda')
    assert state._repacked is True and state._needs_repack is False
    out_c_after = state.forward_contiguous(
        rx, counts, layer.gate_up.weight, layer.gate_up.scale, layer.down.weight, layer.down.scale,
        swiglu_limit=limit, group_size=128,
    )
    ref_c_after = torch.empty((total, hidden_dim), dtype=torch.float32, device='cuda')
    pos = 0
    for e in range(num_local):
        c = int(counts[e].item())
        if c > 0:
            gu = rx[pos:pos + c].float() @ nw1_d[e].T
            g, u = gu.chunk(2, dim=-1)
            ref_c_after[pos:pos + c] = (F.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)) @ w2_d[e].T
            pos += c
    assert not torch.equal(out_c_after, out_c)
    assert _cos_diff(out_c_after, ref_c_after) < 5e-3


def test_humming_cpu_deferred_single_pair_reload_preserves_other_pair(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe.v4_fp4 import TritonFusedMoEV4FP4EPImpl
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    num_local, hidden_dim, ffn_dim = 2, 128, 128
    state = v41.HummingV41EPGemmState(num_local, hidden_dim, ffn_dim, act_group_size=128)
    _patch_dist(monkeypatch, dp=2, ep=2, ep_rank=0, attn_tp=1, moe_tp=1)
    impl = TritonFusedMoEV4FP4EPImpl.__new__(TritonFusedMoEV4FP4EPImpl)
    impl._humming = state
    impl.act_group_size = 128

    monkeypatch.setattr(
        'lmdeploy.pytorch.nn.moe.v4_fp4.get_backend',
        lambda: SimpleNamespace(build_op=lambda spec, **kw: impl),
    )
    layer = FusedMoEV4FP4(hidden_dim, ffn_dim, num_local * 2, 2, device='cpu', enable_v41_mxfp4=True)

    # Simulate already-transformed Humming weights on both gate_up and down, now offloaded to CPU.
    packed_gu_w = torch.zeros((num_local, 32, 32), dtype=torch.int32)
    packed_gu_s = torch.zeros((num_local, 32, 4), dtype=torch.int32)
    packed_d_w = torch.full((num_local, 16, 32), 42, dtype=torch.int32)
    packed_d_s = torch.full((num_local, 16, 4), 17, dtype=torch.int32)
    state._gate_up_repacked = True
    state._down_repacked = True
    layer.gate_up.update(packed_gu_w, packed_gu_s, repacked=True)
    layer.down.update(packed_d_w, packed_d_s, repacked=True)

    # Reload ALL local experts of gate_up ONLY while on CPU (down remains packed).
    w1 = torch.zeros((num_local, 2 * ffn_dim, hidden_dim // 2), dtype=torch.int8)
    s1 = torch.full((num_local, 2 * ffn_dim, hidden_dim // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    for le in range(num_local):
        layer.gate_up.weight_loader(layer.gate_up.weight, w1[le, :ffn_dim], expert_id=le, shard_id='gate')
        layer.gate_up.weight_loader(layer.gate_up.weight, w1[le, ffn_dim:], expert_id=le, shard_id='up')
        layer.gate_up.scale_loader(layer.gate_up.scale, s1[le, :ffn_dim], expert_id=le, shard_id='gate')
        layer.gate_up.scale_loader(layer.gate_up.scale, s1[le, ffn_dim:], expert_id=le, shard_id='up')

    layer.update_weights()
    assert state._needs_repack is True
    assert impl._gate_up_repacked is False and layer.gate_up._repacked is False
    assert impl._down_repacked is True and layer.down._repacked is True
    assert tuple(layer.down.weight.shape) == (num_local, 16, 32)

    # Simulate wakeup on CUDA: only gate_up is transformed; already-packed down must NOT be re-transformed.
    transformed_pairs = []

    def fake_transform_pair(w, s, rows, cols):
        transformed_pairs.append((rows, cols))
        return (
            'cfg',
            torch.zeros((num_local, 32, 32), dtype=torch.int32),
            torch.zeros((num_local, 32, 4), dtype=torch.int32),
            None,
        )

    def fake_cuda_update(gw, gs, dw, ds):
        if not state._gate_up_repacked:
            _, gw, gs, _ = fake_transform_pair(gw, gs, 2 * ffn_dim, hidden_dim)
            state._gate_up_repacked = True
        if not state._down_repacked:
            _, dw, ds, _ = fake_transform_pair(dw, ds, hidden_dim, ffn_dim)
            state._down_repacked = True
        state._needs_repack = False
        return gw, gs, dw, ds

    monkeypatch.setattr(state, 'update_weights', fake_cuda_update)
    assert layer.gate_up.weight.shape == (num_local, 2 * ffn_dim, hidden_dim // 2)
    layer.update_weights()
    assert transformed_pairs == [(2 * ffn_dim, hidden_dim)]
    assert state._repacked is True and state._needs_repack is False
    assert layer.gate_up._repacked is True and layer.down._repacked is True
    assert torch.equal(layer.down.weight, packed_d_w)
    assert torch.equal(layer.down.scale, packed_d_s)


def test_cu13_nvrtc_cdll_preload_suppresses_warning(monkeypatch, tmp_path, caplog):
    import ctypes
    import importlib
    import logging

    lib_dir = tmp_path / 'lib'
    inc_dir = tmp_path / 'include'
    lib_dir.mkdir()
    inc_dir.mkdir()
    builtins_so = lib_dir / 'libnvrtc-builtins.so.13.0'
    builtins_alt = lib_dir / 'libnvrtc-builtins.alt.so.13.0'
    nvrtc_so = lib_dir / 'libnvrtc.so.13'
    builtins_so.write_bytes(b'')
    builtins_alt.write_bytes(b'')
    nvrtc_so.write_bytes(b'')

    fake_cu13 = SimpleNamespace(__path__=[str(tmp_path)])
    loaded = []

    def fake_cdll(path, mode=0):
        loaded.append((path, mode))
        return object()

    orig_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        'import_module',
        lambda name, *a, **kw: fake_cu13 if name == 'nvidia.cu13' else orig_import(name, *a, **kw),
    )
    monkeypatch.setattr(v41, '_CU13_ENV_CONFIGURED', False)
    monkeypatch.setattr(v41, '_PRELOADED_LIBS', [])
    monkeypatch.setattr(v41, '_has_linker_libnvrtc', lambda: True)
    monkeypatch.setattr(ctypes, 'CDLL', fake_cdll)
    monkeypatch.delenv('LD_LIBRARY_PATH', raising=False)

    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        v41._ensure_cu13_jit_env()

    assert loaded == [(str(builtins_so), ctypes.RTLD_GLOBAL), (str(nvrtc_so), ctypes.RTLD_GLOBAL)]
    assert not any('LD_LIBRARY_PATH' in rec.getMessage() for rec in caplog.records)

    # When CDLL preload fails and LD_LIBRARY_PATH lacks lib_dir, emit the warning.
    def fail_cdll(path, mode=0):
        raise OSError('cannot open')

    caplog.clear()
    monkeypatch.setattr(v41, '_CU13_ENV_CONFIGURED', False)
    monkeypatch.setattr(v41, '_PRELOADED_LIBS', [])
    monkeypatch.setattr(ctypes, 'CDLL', fail_cdll)
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        v41._ensure_cu13_jit_env()
    assert any('LD_LIBRARY_PATH' in rec.getMessage() for rec in caplog.records)


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
def test_cu13_nvrtc_zero_config_subprocess():
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env.pop('LD_LIBRARY_PATH', None)
    code = (
        'import torch\n'
        'from lmdeploy.pytorch.backends.cuda.moe import v41_mxfp4 as v41\n'
        'assert v41.is_flashinfer_mxfp4_available(), "flashinfer not available"\n'
        'impl = v41.FlashInferV41MXFP4MoEImpl(\n'
        '    mode="flashinfer_w4a16", top_k=1, num_experts=2, num_local_experts=2,\n'
        '    hidden_dim=128, ffn_dim=128, expert_offset=0, swiglu_limit=10.0,\n'
        ')\n'
        'w1 = torch.zeros((2, 256, 64), dtype=torch.int8, device="cuda")\n'
        's1 = torch.full((2, 256, 4), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)\n'
        'w2 = torch.zeros((2, 128, 64), dtype=torch.int8, device="cuda")\n'
        's2 = torch.full((2, 128, 4), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)\n'
        'gw, gs, dw, ds = impl.update_weights(w1, s1, w2, s2)\n'
        'x = torch.zeros((2, 128), dtype=torch.bfloat16, device="cuda")\n'
        'ids = torch.zeros((2, 1), dtype=torch.int32, device="cuda")\n'
        'ws = torch.ones((2, 1), dtype=torch.float32, device="cuda")\n'
        'out = impl.forward(x, ws, ids, gw, gs, dw, ds)\n'
        'assert out.shape == (2, 128) and torch.isfinite(out).all()\n'
        'print("ZERO_CONFIG_NVRTC_OK")\n'
    )
    proc = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f'stdout={proc.stdout}\nstderr={proc.stderr}'
    assert 'ZERO_CONFIG_NVRTC_OK' in proc.stdout
    assert 'not in LD_LIBRARY_PATH' not in proc.stderr


@pytest.mark.skipif(not (_HAS_SM90 and _HAS_FLASHINFER), reason='Requires SM90 CUDA + FlashInfer MXFP4')
@pytest.mark.parametrize('mode', ['flashinfer_humming', 'flashinfer_w4a16'])
@pytest.mark.parametrize('ep_mode', [False, True])
@torch.inference_mode()
def test_flashinfer_partial_expert_reload_and_incomplete_guards(mode, ep_mode, monkeypatch):
    from lmdeploy.pytorch.nn.moe.v4_fp4 import FusedMoEV4FP4

    monkeypatch.setattr(envs, 'v41_moe_backend', mode)
    if ep_mode:
        ep_size, ep_rank, num_experts, num_local = 4, 1, 16, 4
        _patch_dist(monkeypatch, dp=1, ep=ep_size, ep_rank=ep_rank, attn_tp=ep_size, moe_tp=1)
    else:
        ep_size, ep_rank, num_experts, num_local = 1, 0, 4, 4
        _patch_dist(monkeypatch, dp=1, ep=1, ep_rank=0, attn_tp=1, moe_tp=1)

    hidden_dim, ffn_dim, top_k = 256, 256, 2
    layer = FusedMoEV4FP4(
        hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit=10.0, device='cuda', enable_v41_mxfp4=True,
    )
    assert isinstance(layer.impl, v41.FlashInferV41MXFP4MoEImpl)

    w1_d, w1_i8, s1_e8 = _make_mxfp4(num_local, 2 * ffn_dim, hidden_dim, seed=61)
    w2_d, w2_i8, s2_e8 = _make_mxfp4(num_local, hidden_dim, ffn_dim, seed=62)
    _load_layer_weights(layer, w1_i8, s1_e8, w2_i8, s2_e8)
    layer.update_weights()

    offset = layer.expert_offset
    torch.manual_seed(63)
    x = torch.randn(10, hidden_dim, dtype=torch.bfloat16, device='cuda') * 0.5
    ids = torch.tensor(
        [[offset + (t % num_local), offset + ((t + 1) % num_local)] for t in range(10)],
        dtype=torch.long,
        device='cuda',
    )
    ws = torch.full((10, top_k), 0.5, dtype=torch.float32, device='cuda')
    tol = 5e-3 if mode == 'flashinfer_humming' else 5e-5

    out0 = layer(x, ws, ids)
    ref0 = _ref_moe(x, ids, ws, w1_d, w2_d, swiglu_limit=10.0, expert_offset=offset)
    assert _cos_diff(out0, ref0) < tol

    # Snapshot repacked weights/scales before single-expert gate_up reload.
    gu_w_snap = layer.gate_up.weight.detach().clone()
    gu_s_snap = layer.gate_up.scale.detach().view(torch.uint8).clone()
    d_w_snap = layer.down.weight.detach().clone()
    d_s_snap = layer.down.scale.detach().view(torch.uint8).clone()

    # Reload ONLY local expert 1 in gate_up (complete: gate+up weights & scales).
    nw1_d, nw1_i8, ns1_e8 = _make_mxfp4(1, 2 * ffn_dim, hidden_dim, seed=64)
    half = ffn_dim
    ge1 = offset + 1
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, half:], expert_id=ge1, shard_id='up')
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, half:], expert_id=ge1, shard_id='up')

    # Calling forward() before update_weights() must raise loudly.
    with pytest.raises(RuntimeError, match='update_weights'):
        layer(x, ws, ids)

    layer.update_weights()
    for untouched in (0, 2, 3):
        assert torch.equal(layer.gate_up.weight[untouched], gu_w_snap[untouched])
        assert torch.equal(layer.gate_up.scale.view(torch.uint8)[untouched], gu_s_snap[untouched])
    assert torch.equal(layer.down.weight, d_w_snap)
    assert torch.equal(layer.down.scale.view(torch.uint8), d_s_snap)

    w1_d_updated = w1_d.clone()
    w1_d_updated[1] = nw1_d[0]
    out1 = layer(x, ws, ids)
    ref1 = _ref_moe(x, ids, ws, w1_d_updated, w2_d, swiglu_limit=10.0, expert_offset=offset)
    assert not torch.equal(out1, out0)
    assert _cos_diff(out1, ref1) < tol

    # Reload ONLY local expert 2 in down (complete: weight & scale).
    d_w_snap2 = layer.down.weight.detach().clone()
    d_s_snap2 = layer.down.scale.detach().view(torch.uint8).clone()
    nw2_d, nw2_i8, ns2_e8 = _make_mxfp4(1, hidden_dim, ffn_dim, seed=65)
    ge2 = offset + 2
    layer.down.weight_loader(layer.down.weight, nw2_i8[0], expert_id=ge2, shard_id='down')
    layer.down.scale_loader(layer.down.scale, ns2_e8[0], expert_id=ge2, shard_id='down')
    with pytest.raises(RuntimeError, match='update_weights'):
        layer(x, ws, ids)
    layer.update_weights()
    for untouched in (0, 1, 3):
        assert torch.equal(layer.down.weight[untouched], d_w_snap2[untouched])
        assert torch.equal(layer.down.scale.view(torch.uint8)[untouched], d_s_snap2[untouched])

    w2_d_updated = w2_d.clone()
    w2_d_updated[2] = nw2_d[0]
    out2 = layer(x, ws, ids)
    ref2 = _ref_moe(x, ids, ws, w1_d_updated, w2_d_updated, swiglu_limit=10.0, expert_offset=offset)
    assert not torch.equal(out2, out1)
    assert _cos_diff(out2, ref2) < tol

    # Incomplete reload guards:
    # 1) gate_up weight-only (missing scale).
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, half:], expert_id=ge1, shard_id='up')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.gate_up.clear_dirty()

    # 2) gate_up scale-only (missing weight).
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, half:], expert_id=ge1, shard_id='up')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.gate_up.clear_dirty()

    # 3) gate_up gate-only (missing up).
    layer.gate_up.weight_loader(layer.gate_up.weight, nw1_i8[0, :half], expert_id=ge1, shard_id='gate')
    layer.gate_up.scale_loader(layer.gate_up.scale, ns1_e8[0, :half], expert_id=ge1, shard_id='gate')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.gate_up.clear_dirty()

    # 4) down weight-only (missing scale).
    layer.down.weight_loader(layer.down.weight, nw2_i8[0], expert_id=ge2, shard_id='down')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.down.clear_dirty()

    # 5) down scale-only (missing weight).
    layer.down.scale_loader(layer.down.scale, ns2_e8[0], expert_id=ge2, shard_id='down')
    with pytest.raises(RuntimeError, match='Incomplete'):
        layer.update_weights()
    layer.down.clear_dirty()
