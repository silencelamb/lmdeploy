# Copyright (c) OpenMMLab. All rights reserved.
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_META_DIR = next(
    (
        p
        for p in (
            Path('/work/scratch/meta'),
            Path('/home/daixu/GLM5.3-flash/ds-v41-flash-work/meta'),
        )
        if p.is_dir()
    ),
    None,
)


def _div_up(a: int, b: int) -> int:
    return (a + b - 1) // b


def _has_sm90_plus() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9


def _make_block_fp8_weight(out_features: int, in_features: int, block_size: int = 32, device='cuda', seed: int = 0):
    g = torch.Generator(device='cpu').manual_seed(seed)
    sr = _div_up(out_features, block_size)
    sc = _div_up(in_features, block_size)
    raw = (torch.rand((out_features, in_features), generator=g) * 2 - 1) * 400.0
    w_q = raw.to(device).to(torch.float8_e4m3fn)
    # Distinct power-of-2 scales per block spanning wide dynamic range to catch block-index bugs.
    exps = torch.randint(-10, -2, (sr, sc), generator=g)
    s_e8 = torch.pow(2.0, exps.float()).to(torch.float8_e8m0fnu).to(device)
    s_f32 = s_e8.float()

    w_pad = torch.zeros((sr * block_size, sc * block_size), dtype=torch.float32, device=device)
    w_pad[:out_features, :in_features] = w_q.float()
    dense = (w_pad.view(sr, block_size, sc, block_size) * s_f32[:, None, :, None]).view(
        sr * block_size, sc * block_size
    )[:out_features, :in_features]
    return dense, w_q, s_e8, s_f32


def test_quantization_config_parses_expert_dtype():
    from lmdeploy.pytorch.config import QuantizationConfig

    hf_cfg = SimpleNamespace(
        quantization_config={
            'quant_method': 'fp8',
            'activation_scheme': 'dynamic',
            'weight_block_size': [32, 32],
            'scale_fmt': 'ue8m0',
            'expert_dtype': 'fp4',
        }
    )
    qc = QuantizationConfig.from_config(hf_cfg)
    assert qc.quant_method == 'fp8'
    assert qc.quant_dtype == torch.float8_e4m3fn
    assert qc.weight_block_size == [32, 32]
    assert qc.scale_fmt == 'ue8m0'
    assert qc.expert_dtype == 'fp4'

    # Default when omitted.
    qc_default = QuantizationConfig.from_config(SimpleNamespace(quantization_config={'quant_method': 'fp8'}))
    assert qc_default.expert_dtype is None
    assert QuantizationConfig().expert_dtype is None

    if _META_DIR is not None and (_META_DIR / 'config.json').is_file():
        raw = json.loads((_META_DIR / 'config.json').read_text())
        qc_real = QuantizationConfig.from_config(SimpleNamespace(**raw))
        assert qc_real.quant_method == 'fp8'
        assert qc_real.weight_block_size == [32, 32]
        assert qc_real.scale_fmt == 'ue8m0'
        assert qc_real.expert_dtype == 'fp4'


@pytest.mark.parametrize(
    'weight_block_size, expected',
    [([32, 32], 32), ((32, 32), 32), ([128, 128], 128), (None, 128)],
)
def test_linear_builders_propagate_block_size(weight_block_size, expected):
    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.nn.linear import (
        build_colwise_linear,
        build_gateup_linear,
        build_linear,
        build_merged_colwise_linear,
        build_o_proj,
        build_qkv_proj,
        build_rowwise_linear,
    )

    qc = QuantizationConfig(
        quant_method='fp8',
        quant_dtype=torch.float8_e4m3fn,
        weight_block_size=weight_block_size,
        scale_fmt='ue8m0',
    )
    with build_model_context(BuildModelContext(quant_config=qc)):
        layers = [
            build_linear(256, 256, bias=False, dtype=torch.bfloat16, quant_config=qc),
            build_colwise_linear(256, 256, bias=False, dtype=torch.bfloat16, quant_config=qc),
            build_rowwise_linear(256, 256, bias=False, dtype=torch.bfloat16, quant_config=qc),
            build_merged_colwise_linear(256, [128, 128], bias=False, dtype=torch.bfloat16, quant_config=qc),
            build_gateup_linear(256, [128, 128], bias=False, dtype=torch.bfloat16, quant_config=qc),
            build_o_proj(256, 256, bias=False, dtype=torch.bfloat16, quant_config=qc),
            build_qkv_proj(256, 2, 1, 128, bias=False, dtype=torch.bfloat16, quant_config=qc),
        ]
        for layer in layers:
            assert layer.block_size == expected
            assert layer.weight_scale_inv.shape == (
                _div_up(layer.out_features, expected),
                _div_up(layer.in_features, expected),
            )
            assert layer.weight_scale_inv.dtype == torch.float32


def test_linear_builder_rejects_non_square_block_size():
    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.model_inputs import BuildModelContext
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.nn.linear import build_linear

    qc = QuantizationConfig(quant_method='fp8', quant_dtype=torch.float8_e4m3fn, weight_block_size=[32, 128])
    with build_model_context(BuildModelContext(quant_config=qc)):
        with pytest.raises(ValueError, match='Unsupported weight_block_size'):
            build_linear(256, 256, bias=False, dtype=torch.bfloat16, quant_config=qc)


def test_blocked_fp8_b32_e8m0_loader_and_tp_sharding(monkeypatch):
    from lmdeploy.pytorch.nn.linear import base as linear_base
    from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear, MergedBlockedF8Linear

    # All 255 finite E8M0 powers of 2 preserve exact float32 values (incl. 1-element scale).
    finite_bytes = torch.arange(255, dtype=torch.uint8)
    s_e8_all = finite_bytes.view(torch.float8_e8m0fnu).reshape(15, 17)
    lin_all = BlockedF8Linear(17 * 32, 15 * 32, bias=False, dtype=torch.bfloat16, block_size=32)
    lin_all.weight_scale_inv.weight_loader(lin_all.weight_scale_inv, s_e8_all)
    assert torch.equal(lin_all.weight_scale_inv.data, s_e8_all.float())

    # Single-element scale (32x32) with float8_e8m0fnu.
    lin_1 = BlockedF8Linear(32, 32, bias=False, dtype=torch.bfloat16, block_size=32)
    s1 = torch.tensor([[120]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    lin_1.weight_scale_inv.weight_loader(lin_1.weight_scale_inv, s1)
    assert torch.equal(lin_1.weight_scale_inv.data, s1.float())

    # Unaligned shape (48x128) and TP8 shared expert dim (288).
    lin_unaligned = BlockedF8Linear(128, 48, bias=False, dtype=torch.bfloat16, block_size=32)
    assert lin_unaligned.weight_scale_inv.shape == (2, 4)

    # TP=4 colwise, rowwise, and merged colwise sharding.
    _, w_col, s_col_e8, s_col_f32 = _make_block_fp8_weight(256, 128, 32, device='cpu', seed=1)
    _, w_row, s_row_e8, s_row_f32 = _make_block_fp8_weight(128, 256, 32, device='cpu', seed=2)
    _, w_g, s_g_e8, s_g_f32 = _make_block_fp8_weight(128, 256, 32, device='cpu', seed=3)
    _, w_u, s_u_e8, s_u_f32 = _make_block_fp8_weight(128, 256, 32, device='cpu', seed=4)

    fake_cfg = SimpleNamespace(get_tp_by_layer=lambda lt: (4, linear_base.TPMode.DEFAULT))
    fake_group = SimpleNamespace(gpu_group=object(), gpu_gather_group=None)
    monkeypatch.setattr(linear_base, 'update_tp_args', lambda is_tp, ar, cw, layer_type: (is_tp, ar))
    monkeypatch.setattr(linear_base, 'get_dist_manager', lambda: SimpleNamespace(current_config=lambda: fake_cfg))
    monkeypatch.setattr(linear_base, 'get_dist_group', lambda layer_type: fake_group)

    for rank in range(4):
        monkeypatch.setattr(linear_base, 'get_tp_world_rank', lambda lt, r=rank: (4, r))

        col = BlockedF8Linear(128, 256, bias=False, dtype=torch.bfloat16, colwise=True, is_tp=True, block_size=32)
        col.weight.weight_loader(col.weight, w_col)
        col.weight_scale_inv.weight_loader(col.weight_scale_inv, s_col_e8)
        assert col.weight_scale_inv.shape == (2, 4)
        assert torch.equal(col.weight.data.view(torch.uint8), w_col[rank * 64:(rank + 1) * 64].view(torch.uint8))
        assert torch.equal(col.weight_scale_inv.data, s_col_f32[rank * 2:(rank + 1) * 2])

        row = BlockedF8Linear(256, 128, bias=False, dtype=torch.bfloat16, colwise=False, is_tp=True, block_size=32)
        row.weight.weight_loader(row.weight, w_row)
        row.weight_scale_inv.weight_loader(row.weight_scale_inv, s_row_e8)
        assert row.weight_scale_inv.shape == (4, 2)
        assert torch.equal(row.weight.data.view(torch.uint8), w_row[:, rank * 64:(rank + 1) * 64].view(torch.uint8))
        assert torch.equal(row.weight_scale_inv.data, s_row_f32[:, rank * 2:(rank + 1) * 2])

        merged = MergedBlockedF8Linear(
            256, [128, 128], bias=False, dtype=torch.bfloat16, is_tp=True, out_names=['gate', 'up'], block_size=32
        )
        merged.weight.weight_loader(merged.weight, w_g, 'gate')
        merged.weight_scale_inv.weight_loader(merged.weight_scale_inv, s_g_e8, 'gate')
        merged.weight.weight_loader(merged.weight, w_u, 'up')
        merged.weight_scale_inv.weight_loader(merged.weight_scale_inv, s_u_e8, 'up')
        assert merged.weight_scale_inv.shape == (2, 8)
        assert torch.equal(merged.weight_scale_inv.data[0:1], s_g_f32[rank:rank + 1])
        assert torch.equal(merged.weight_scale_inv.data[1:2], s_u_f32[rank:rank + 1])


def test_block32_backend_selection(monkeypatch):
    from lmdeploy.pytorch.backends.blockedf8_modules import LinearBlockedF8BuildSpec
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules as mod

    spec32 = LinearBlockedF8BuildSpec(256, 256, 32, False, torch.bfloat16, torch.float8_e4m3fn, 'ue8m0')
    monkeypatch.setattr(mod, '_has_deep_gemm', lambda: True)
    monkeypatch.setattr(mod, '_has_gluon', lambda: True)
    monkeypatch.setattr(mod, '_is_sm90', lambda: True)
    monkeypatch.setattr(mod, 'blocked_fp8_gemm_backend', 'auto')

    impl_auto = mod._build_linear_blocked_f8(spec32)
    assert isinstance(impl_auto, mod.Block32BF16DequantLinearBlockedF8Impl)
    assert impl_auto.enable_deterministic is False

    impl_det = mod._build_linear_blocked_f8(spec32, enable_deterministic=True)
    assert isinstance(impl_det, mod.Block32BF16DequantLinearBlockedF8Impl)
    assert impl_det.enable_deterministic is True

    # Deterministic Block-32 must skip the M<=4 CUDA GEMV fast path (uniform BF16 GEMM across all M).
    class FailGemvMod:
        DEFAULT_MAX_M = 4

        @staticmethod
        def warmup_fp8_b32_gemv(*a, **kw):
            raise AssertionError('warmup_fp8_b32_gemv must not run under enable_deterministic=True')

        @staticmethod
        def try_fp8_b32_gemv(*a, **kw):
            raise AssertionError('try_fp8_b32_gemv must not run under enable_deterministic=True')

    impl_det._gemv_mod = FailGemvMod()
    w_d, w_q, _, w_sf32 = _make_block_fp8_weight(64, 64, 32, device='cpu', seed=9)
    impl_det.update_weights(w_q, w_sf32)
    x_m1 = torch.randn(1, 64, dtype=torch.bfloat16)
    x_m8 = torch.randn(8, 64, dtype=torch.bfloat16)
    y_m1 = impl_det._gemm(x_m1, w_q, w_sf32)
    y_m8 = impl_det._gemm(x_m8, w_q, w_sf32)
    assert y_m1.shape == (1, 64) and y_m8.shape == (8, 64)

    monkeypatch.setattr(mod, 'blocked_fp8_gemm_backend', 'triton')
    assert isinstance(mod._build_linear_blocked_f8(spec32), mod.TritonLinearBlockedF8Impl)

    monkeypatch.setattr(mod, 'blocked_fp8_gemm_backend', 'deepgemm')
    with pytest.raises(RuntimeError, match='DeepGEMM'):
        mod._build_linear_blocked_f8(spec32)

    monkeypatch.setattr(mod, 'blocked_fp8_gemm_backend', 'gluon')
    with pytest.raises(RuntimeError, match='Gluon'):
        mod._build_linear_blocked_f8(spec32)

    # Non-SM90 (e.g. SM80/SM100) falls back to Triton rather than SM90 BF16 dequant.
    monkeypatch.setattr(mod, 'blocked_fp8_gemm_backend', 'auto')
    monkeypatch.setattr(mod, '_is_sm90', lambda: False)
    assert isinstance(mod._build_linear_blocked_f8(spec32), mod.TritonLinearBlockedF8Impl)

    # FP16 output with block_size=32 falls back to Triton.
    monkeypatch.setattr(mod, '_is_sm90', lambda: True)
    spec32_fp16 = LinearBlockedF8BuildSpec(256, 256, 32, False, torch.float16, torch.float8_e4m3fn, 'ue8m0')
    assert isinstance(mod._build_linear_blocked_f8(spec32_fp16), mod.TritonLinearBlockedF8Impl)


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@pytest.mark.parametrize('use_tma', [True, False])
@pytest.mark.parametrize(
    'M, N, K',
    [
        (0, 128, 128),
        (1, 32, 32),
        (7, 48, 128),
        (19, 96, 256),
        (64, 128, 256),
        (129, 256, 512),
        (32, 288, 288),
    ],
)
@torch.inference_mode()
def test_triton_blocked_gemm_fp8_block32(monkeypatch, use_tma, M, N, K):
    from lmdeploy.pytorch.kernels.cuda import utils as cuda_utils
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import blocked_gemm_fp8, quant_fp8

    monkeypatch.setattr(cuda_utils, 'supports_tma', lambda dev=None: use_tma)
    torch.manual_seed(M + N + K)
    x = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    w_dense, w_q, _, w_s = _make_block_fp8_weight(N, K, block_size=32, device='cuda', seed=42)

    xq, xs = quant_fp8(x, 32, dtype=torch.float8_e4m3fn, trans_scale=True, scale_fmt='ue8m0')
    out = blocked_gemm_fp8(xq, xs, w_q.t(), w_s.t(), out_dtype=torch.bfloat16)
    assert out.shape == (M, N)
    assert out.dtype == torch.bfloat16
    if M == 0:
        return

    x_dq = xq.float() * xs.repeat_interleave(32, dim=-1)
    ref = x_dq @ w_dense.T
    scale = ref.abs().max()
    torch.testing.assert_close(out.float() / scale, ref / scale, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@torch.inference_mode()
def test_triton_blocked_gemm_fp8_block128_unaligned():
    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import blocked_gemm_fp8, quant_fp8

    for N in (160, 1088):
        M, K = 32, 256
        x = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
        w_dense, w_q, _, w_s = _make_block_fp8_weight(N, K, block_size=128, device='cuda', seed=N)
        xq, xs = quant_fp8(x, 128, dtype=torch.float8_e4m3fn, trans_scale=True, scale_fmt='ue8m0')
        out = blocked_gemm_fp8(xq, xs, w_q.t(), w_s.t(), out_dtype=torch.bfloat16)
        ref = (xq.float() * xs.repeat_interleave(128, dim=-1)) @ w_dense.T
        scale = ref.abs().max()
        torch.testing.assert_close(out.float() / scale, ref / scale, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@torch.inference_mode()
def test_triton_block32_matches_meta_fp8_gemm():
    if _META_DIR is None or not (_META_DIR / 'inference' / 'kernel.py').is_file():
        pytest.skip('meta/inference/kernel.py not mounted')
    spec = importlib.util.spec_from_file_location('_meta_kernel_fp8', _META_DIR / 'inference' / 'kernel.py')
    kernel_mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(kernel_mod)
    except Exception as exc:
        pytest.skip(f'Cannot import meta kernel.py: {exc}')

    from lmdeploy.pytorch.kernels.cuda.blocked_gemm_fp8 import blocked_gemm_fp8, quant_fp8

    M, N, K = 32, 128, 256
    x = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    _, w_q, _, w_s = _make_block_fp8_weight(N, K, block_size=32, device='cuda', seed=17)
    xq, xs = quant_fp8(x, 32, dtype=torch.float8_e4m3fn, trans_scale=True, scale_fmt='ue8m0')

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        ref = kernel_mod.fp8_gemm(xq, xs.contiguous(), w_q, w_s, scale_dtype=torch.float32, block_size=32)
    except Exception as exc:
        pytest.skip(f'meta fp8_gemm unavailable: {exc}')
    finally:
        torch.set_default_dtype(prev_dtype)

    out = blocked_gemm_fp8(xq, xs, w_q.t(), w_s.t(), out_dtype=torch.bfloat16)
    scale = ref.abs().max()
    torch.testing.assert_close(out.float() / scale, ref.float() / scale, atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@torch.inference_mode()
def test_block32_bf16_dequant_lifecycle_refresh_sleep_and_cudagraph():
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import Block32BF16DequantLinearBlockedF8Impl
    from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear, MergedBlockedF8Linear

    M, K, N = 16, 256, 288
    lin = BlockedF8Linear(K, N, bias=True, dtype=torch.bfloat16, device='cuda', scale_fmt='ue8m0', block_size=32)
    if torch.cuda.get_device_capability()[0] == 9:
        assert isinstance(lin.impl, Block32BF16DequantLinearBlockedF8Impl)

    w1_dense, w1_q, w1_se8, _ = _make_block_fp8_weight(N, K, block_size=32, device='cuda', seed=10)
    b1 = torch.randn(N, dtype=torch.bfloat16, device='cuda') * 0.1
    lin.weight.weight_loader(lin.weight, w1_q)
    lin.weight_scale_inv.weight_loader(lin.weight_scale_inv, w1_se8)
    lin.bias.weight_loader(lin.bias, b1)
    lin.update_weights()

    # Canonical FP8 + float32 preserved; derived BF16 cache is non-persistent.
    assert lin.weight.dtype == torch.float8_e4m3fn
    assert lin.weight_scale_inv.dtype == torch.float32
    assert set(lin.state_dict().keys()) == {'weight', 'weight_scale_inv', 'bias'}
    assert lin.impl._bf16_weight is not None
    assert lin.impl._bf16_weight.dtype == torch.bfloat16

    x = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
    out1 = lin(x)
    ref1 = x.float() @ w1_dense.T + b1.float()
    scale1 = ref1.abs().max()
    torch.testing.assert_close(out1.float() / scale1, ref1 / scale1, atol=1e-2, rtol=1e-2)

    # Zero-row forward.
    assert lin(x[:0]).shape == (0, N)

    # Sleep(1) -> to('cpu') releases cached BF16 weight; wakeup -> to('cuda') restores it.
    lin.to('cpu')
    assert lin.impl._bf16_weight is None
    assert lin.impl._needs_refresh is True
    lin.to('cuda')
    assert lin.impl._bf16_weight is not None
    assert lin.impl._bf16_weight.is_cuda
    torch.testing.assert_close(lin(x), out1, atol=0.0, rtol=0.0)

    # Online weight update refreshes _bf16_weight.
    w2_dense, w2_q, w2_se8, _ = _make_block_fp8_weight(N, K, block_size=32, device='cuda', seed=20)
    b2 = torch.randn(N, dtype=torch.bfloat16, device='cuda') * 0.1
    lin.weight.weight_loader(lin.weight, w2_q)
    lin.weight_scale_inv.weight_loader(lin.weight_scale_inv, w2_se8)
    lin.bias.weight_loader(lin.bias, b2)
    lin.update_weights()

    out2 = lin(x)
    ref2 = x.float() @ w2_dense.T + b2.float()
    scale2 = ref2.abs().max()
    torch.testing.assert_close(out2.float() / scale2, ref2 / scale2, atol=1e-2, rtol=1e-2)
    assert not torch.allclose(out1, out2)

    # CUDA graph capture and replay.
    static_x = x.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = lin(static_x)
    g.replay()
    torch.testing.assert_close(static_out, out2, atol=0.0, rtol=0.0)

    # Sleep(2) -> to('meta') releases cached BF16 weight.
    lin.to('meta')
    assert lin.impl._bf16_weight is None

    # Direct impl.forward without update_weights() must not serve stale weights.
    impl = Block32BF16DequantLinearBlockedF8Impl(K, N, 32, torch.bfloat16, torch.float8_e4m3fn)
    d_out1 = impl.forward(x, w1_q, w1_se8.float())
    d_out2 = impl.forward(x, w2_q, w2_se8.float())
    assert impl._bf16_weight is None
    assert not torch.allclose(d_out1, d_out2)

    # Unaligned output dim (48) + MergedBlockedF8Linear end-to-end.
    lin_u = BlockedF8Linear(128, 48, bias=False, dtype=torch.bfloat16, device='cuda', scale_fmt='ue8m0', block_size=32)
    wu_dense, wu_q, wu_se8, _ = _make_block_fp8_weight(48, 128, block_size=32, device='cuda', seed=30)
    lin_u.weight.weight_loader(lin_u.weight, wu_q)
    lin_u.weight_scale_inv.weight_loader(lin_u.weight_scale_inv, wu_se8)
    lin_u.update_weights()
    xu = torch.randn(5, 128, dtype=torch.bfloat16, device='cuda')
    ref_u = xu.float() @ wu_dense.T
    torch.testing.assert_close(lin_u(xu).float() / ref_u.abs().max(), ref_u / ref_u.abs().max(), atol=1e-2, rtol=1e-2)

    merged = MergedBlockedF8Linear(
        128, [64, 96], bias=False, dtype=torch.bfloat16, device='cuda', is_tp=False, scale_fmt='ue8m0', block_size=32
    )
    wm0, wm0_q, wm0_s, _ = _make_block_fp8_weight(64, 128, 32, device='cuda', seed=31)
    wm1, wm1_q, wm1_s, _ = _make_block_fp8_weight(96, 128, 32, device='cuda', seed=32)
    merged.weight.weight_loader(merged.weight, wm0_q, 0)
    merged.weight_scale_inv.weight_loader(merged.weight_scale_inv, wm0_s, 0)
    merged.weight.weight_loader(merged.weight, wm1_q, 1)
    merged.weight_scale_inv.weight_loader(merged.weight_scale_inv, wm1_s, 1)
    merged.update_weights()
    ref_m = xu.float() @ torch.cat([wm0, wm1], dim=0).T
    torch.testing.assert_close(
        merged(xu).float() / ref_m.abs().max(), ref_m / ref_m.abs().max(), atol=1e-2, rtol=1e-2
    )


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@torch.inference_mode()
def test_blocked_fp8_b32_triton_and_bf16_agree(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules as mod
    from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear

    M, K, N = 24, 256, 256
    w_dense, w_q, w_se8, _ = _make_block_fp8_weight(N, K, block_size=32, device='cuda', seed=55)
    x = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')

    monkeypatch.setattr(mod, 'blocked_fp8_gemm_backend', 'triton')
    lin_triton = BlockedF8Linear(
        K, N, bias=False, dtype=torch.bfloat16, device='cuda', scale_fmt='ue8m0', block_size=32
    )
    assert isinstance(lin_triton.impl, mod.TritonLinearBlockedF8Impl)
    lin_triton.weight.weight_loader(lin_triton.weight, w_q)
    lin_triton.weight_scale_inv.weight_loader(lin_triton.weight_scale_inv, w_se8)
    lin_triton.update_weights()

    monkeypatch.setattr(mod, 'blocked_fp8_gemm_backend', 'auto')
    lin_bf16 = BlockedF8Linear(K, N, bias=False, dtype=torch.bfloat16, device='cuda', scale_fmt='ue8m0', block_size=32)
    lin_bf16.weight.weight_loader(lin_bf16.weight, w_q)
    lin_bf16.weight_scale_inv.weight_loader(lin_bf16.weight_scale_inv, w_se8)
    lin_bf16.update_weights()

    ref = x.float() @ w_dense.T
    scale = ref.abs().max()
    torch.testing.assert_close(lin_triton(x).float() / scale, ref / scale, atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(lin_bf16(x).float() / scale, ref / scale, atol=1e-2, rtol=1e-2)


def _cos_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double(), b.double()
    denom = (af.square() + bf.square()).sum().item()
    if denom == 0.0:
        return 0.0
    return 1.0 - 2.0 * (af * bf).sum().item() / denom


def _has_sm89_plus() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


_V41_DENSE_SHAPES = [
    (1280, 5120),
    (512, 5120),
    (1792, 5120),
    (8192, 1280),
    (4096, 1280),
    (5120, 2048),
    (5120, 1024),
    (1152, 5120),
    (576, 5120),
    (5120, 576),
    (5120, 288),
    (25600, 6144),
    (32, 32),
]


@pytest.mark.skipif(not _has_sm89_plus(), reason='Requires CUDA SM89+')
@torch.inference_mode()
def test_fp8_b32_gemv_parity_all_v41_shapes():
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import Block32BF16DequantLinearBlockedF8Impl
    from lmdeploy.pytorch.kernels.cuda.blocked_gemv_fp8 import DEFAULT_MAX_M, fp8_b32_gemv, warmup_fp8_b32_gemv

    assert DEFAULT_MAX_M == 4
    assert warmup_fp8_b32_gemv('cuda'), 'CUDA FP8 b32 GEMV warmup failed unexpectedly on SM89+'

    for idx, (n, k) in enumerate(_V41_DENSE_SHAPES):
        w_dense, w_q, _, w_s = _make_block_fp8_weight(n, k, block_size=32, device='cuda', seed=100 + idx)
        w_bf16 = w_dense.to(torch.bfloat16)
        impl = Block32BF16DequantLinearBlockedF8Impl(k, n, 32, torch.bfloat16, torch.float8_e4m3fn)
        impl._bf16_weight = w_bf16

        for m in (0, 1, 2, 3, 4, 8):
            x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
            out = impl.forward(x, w_q, w_s)
            assert out.shape == (m, n)
            assert out.dtype == torch.bfloat16
            if m == 0:
                continue
            ref_f32 = (x.float() @ w_dense.T).to(torch.bfloat16)
            ref_bf16 = torch.nn.functional.linear(x, w_bf16)
            assert _cos_diff(out, ref_f32) < 5e-5, f'impl vs fp32 failed for ({m}, {n}, {k})'
            assert _cos_diff(out, ref_bf16) < 5e-5, f'impl vs bf16 failed for ({m}, {n}, {k})'
            if 1 <= m <= DEFAULT_MAX_M:
                direct = fp8_b32_gemv(x, w_q, w_s)
                assert torch.equal(out, direct)
        del w_dense, w_q, w_s, w_bf16, impl


@pytest.mark.skipif(not _has_sm89_plus(), reason='Requires CUDA SM89+')
@torch.inference_mode()
def test_fp8_b32_gemv_dispatch_merged_bias_nd_and_fallbacks(monkeypatch, caplog):
    from lmdeploy.pytorch.backends.cuda import blockedf8_modules as mod
    from lmdeploy.pytorch.kernels.cuda import blocked_gemv_fp8 as gemv_mod
    from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear, MergedBlockedF8Linear

    assert gemv_mod.warmup_fp8_b32_gemv('cuda')

    # Verify MergedBlockedF8Linear (wq_a_wkv and shared_w13 shapes) routes through Block32BF16Dequant + GEMV.
    if torch.cuda.get_device_capability()[0] == 9:
        for k, splits in ((5120, [1280, 512]), (5120, [576, 576])):
            merged = MergedBlockedF8Linear(
                k, splits, bias=False, dtype=torch.bfloat16, device='cuda',
                is_tp=False, scale_fmt='ue8m0', block_size=32,
            )
            assert isinstance(merged.impl, mod.Block32BF16DequantLinearBlockedF8Impl)
            w_parts = []
            for sid, out_s in enumerate(splits):
                wd, wq, ws, _ = _make_block_fp8_weight(out_s, k, 32, device='cuda', seed=200 + sid)
                merged.weight.weight_loader(merged.weight, wq, sid)
                merged.weight_scale_inv.weight_loader(merged.weight_scale_inv, ws, sid)
                w_parts.append(wd)
            merged.update_weights()
            w_cat = torch.cat(w_parts, dim=0)

            calls = []
            orig_try = gemv_mod.try_fp8_b32_gemv

            def spy(x, w, s, *args, _orig=orig_try, _calls=calls, **kwargs):
                res = _orig(x, w, s, *args, **kwargs)
                _calls.append((x.size(0), res is not None))
                return res

            monkeypatch.setattr(gemv_mod, 'try_fp8_b32_gemv', spy)
            for m in (1, 2, 4, 8):
                x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
                out = merged(x)
                ref = (x.float() @ w_cat.T).to(torch.bfloat16)
                assert _cos_diff(out, ref) < 5e-5
            assert calls == [(1, True), (2, True), (4, True)]
            monkeypatch.undo()

    # 3D input + bias on BlockedF8Linear.
    lin = BlockedF8Linear(128, 64, bias=True, dtype=torch.bfloat16, device='cuda', scale_fmt='ue8m0', block_size=32)
    wd, wq, ws, _ = _make_block_fp8_weight(64, 128, 32, device='cuda', seed=301)
    bias = torch.randn(64, dtype=torch.bfloat16, device='cuda') * 0.2
    lin.weight.weight_loader(lin.weight, wq)
    lin.weight_scale_inv.weight_loader(lin.weight_scale_inv, ws)
    lin.bias.weight_loader(lin.bias, bias)
    lin.update_weights()
    x3d = torch.randn(2, 2, 128, dtype=torch.bfloat16, device='cuda')
    out3d = lin(x3d)
    ref3d = (x3d.float() @ wd.T + bias.float()).to(torch.bfloat16)
    assert out3d.shape == (2, 2, 64)
    assert _cos_diff(out3d, ref3d) < 5e-5

    # Unaligned N=48 falls back cleanly to cuBLAS BF16.
    wu_d, wu_q, wu_s_e8, _ = _make_block_fp8_weight(48, 128, 32, device='cuda', seed=302)
    wu_s = wu_s_e8.float()
    assert not gemv_mod.can_use_fp8_b32_gemv(torch.randn(1, 128, dtype=torch.bfloat16, device='cuda'), wu_q, wu_s)
    lin_u = BlockedF8Linear(128, 48, bias=False, dtype=torch.bfloat16, device='cuda', scale_fmt='ue8m0', block_size=32)
    lin_u.weight.weight_loader(lin_u.weight, wu_q)
    lin_u.weight_scale_inv.weight_loader(lin_u.weight_scale_inv, wu_s_e8)
    lin_u.update_weights()
    for m in (1, 2, 4):
        xu = torch.randn(m, 128, dtype=torch.bfloat16, device='cuda')
        assert _cos_diff(lin_u(xu), (xu.float() @ wu_d.T).to(torch.bfloat16)) < 5e-5

    # Non-contiguous x and FP16 x fall back cleanly.
    x_nc = torch.randn(128, 4, dtype=torch.bfloat16, device='cuda').t()
    assert not x_nc.is_contiguous()
    assert gemv_mod.try_fp8_b32_gemv(x_nc, wq, ws.float()) is None
    assert _cos_diff(lin(x_nc), (x_nc.float() @ wd.T + bias.float()).to(torch.bfloat16)) < 5e-5

    x_fp16 = torch.randn(2, 128, dtype=torch.float16, device='cuda')
    assert gemv_mod.try_fp8_b32_gemv(x_fp16, wq, ws.float()) is None

    # Env opt-out disables GEMV and matches reference via BF16 cuBLAS.
    x2 = torch.randn(2, 128, dtype=torch.bfloat16, device='cuda')
    monkeypatch.setenv('LMDEPLOY_V41_FP8_B32_GEMV', '0')
    assert not gemv_mod.is_fp8_b32_gemv_enabled()
    assert gemv_mod.try_fp8_b32_gemv(x2, wq, ws.float()) is None
    assert _cos_diff(lin(x2), (x2.float() @ wd.T + bias.float()).to(torch.bfloat16)) < 5e-5

    # Graceful single-warning fallback when load_inline fails (e.g. missing nvcc).
    monkeypatch.setenv('LMDEPLOY_V41_FP8_B32_GEMV', '1')
    arch = torch.cuda.get_device_capability()
    monkeypatch.setattr(gemv_mod, '_EXT_CACHE', {})
    monkeypatch.setattr(gemv_mod, '_EXT_FAILED', set())
    monkeypatch.setattr(gemv_mod, '_try_load_ready', lambda build_dir, ext_name: None)
    import torch.utils.cpp_extension as cpp_ext

    monkeypatch.setattr(cpp_ext, 'load_inline', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('nvcc missing')))
    with caplog.at_level('WARNING', logger='lmdeploy'):
        assert gemv_mod.warmup_fp8_b32_gemv('cuda') is False
        assert gemv_mod.warmup_fp8_b32_gemv('cuda') is False
        assert arch in gemv_mod._EXT_FAILED
        assert gemv_mod.try_fp8_b32_gemv(x2, wq, ws.float()) is None
        assert _cos_diff(lin(x2), (x2.float() @ wd.T + bias.float()).to(torch.bfloat16)) < 5e-5
    warn_msgs = [r.message for r in caplog.records if 'block-32 FP8 CUDA GEMV' in r.message]
    assert len(warn_msgs) == 1


@pytest.mark.skipif(not _has_sm89_plus(), reason='Requires CUDA SM89+')
@torch.inference_mode()
def test_fp8_b32_gemv_cudagraph_and_reload(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.blockedf8_modules import Block32BF16DequantLinearBlockedF8Impl
    from lmdeploy.pytorch.kernels.cuda import blocked_gemv_fp8 as gemv_mod
    from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear

    k, n = 512, 256
    lin = BlockedF8Linear(k, n, bias=False, dtype=torch.bfloat16, device='cuda', scale_fmt='ue8m0', block_size=32)
    if torch.cuda.get_device_capability()[0] == 9:
        assert isinstance(lin.impl, Block32BF16DequantLinearBlockedF8Impl)

    w1_d, w1_q, w1_s, _ = _make_block_fp8_weight(n, k, 32, device='cuda', seed=401)
    lin.weight.weight_loader(lin.weight, w1_q)
    lin.weight_scale_inv.weight_loader(lin.weight_scale_inv, w1_s)
    lin.update_weights()  # warms up GEMV before CUDA graph capture

    for m in (1, 2, 4):
        x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
        eager = lin(x)
        static_x = x.clone()
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            torch.cuda.set_sync_debug_mode('error')
            try:
                static_out = lin(static_x)
            finally:
                torch.cuda.set_sync_debug_mode('default')
        torch.cuda.set_sync_debug_mode('error')
        try:
            g.replay()
        finally:
            torch.cuda.set_sync_debug_mode('default')
        torch.cuda.synchronize()
        assert torch.equal(static_out, eager)

    # Online weight update reflects new canonical FP8 tensor at M=1 and M=4.
    w2_d, w2_q, w2_s, _ = _make_block_fp8_weight(n, k, 32, device='cuda', seed=402)
    lin.weight.weight_loader(lin.weight, w2_q)
    lin.weight_scale_inv.weight_loader(lin.weight_scale_inv, w2_s)
    lin.update_weights()
    for m in (1, 4):
        x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
        out = lin(x)
        assert _cos_diff(out, (x.float() @ w2_d.T).to(torch.bfloat16)) < 5e-5
        assert _cos_diff(out, (x.float() @ w1_d.T).to(torch.bfloat16)) > 1e-2

    # Unwarmed extension must never trigger load_inline during CUDA graph capture.
    monkeypatch.setattr(gemv_mod, '_EXT_CACHE', {})
    monkeypatch.setattr(gemv_mod, '_EXT_FAILED', set())
    import torch.utils.cpp_extension as cpp_ext

    def _fail_in_graph(*args, **kwargs):
        raise AssertionError('built in graph')

    monkeypatch.setattr(cpp_ext, 'load_inline', _fail_in_graph)
    x1 = torch.randn(1, k, dtype=torch.bfloat16, device='cuda')
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        assert gemv_mod.try_fp8_b32_gemv(x1, w2_q, w2_s.float()) is None
        out_fb = lin(x1)
    g2.replay()
    assert _cos_diff(out_fb, (x1.float() @ w2_d.T).to(torch.bfloat16)) < 5e-5


@pytest.mark.skipif(not _has_sm89_plus(), reason='Requires CUDA SM89+')
def test_fp8_b32_gemv_concurrent_multirank_lock(tmp_path):
    """Two concurrent processes share one cache dir; only one compiles via load_inline."""
    worker_code = r"""
import json, os, sys, time
import torch
import torch.utils.cpp_extension as cpp_ext
from lmdeploy.pytorch.kernels.cuda import blocked_gemv_fp8 as gemv_mod

barrier_dir = sys.argv[1]
rank = int(sys.argv[2])
out_file = sys.argv[3]

builds = 0
orig_load_inline = cpp_ext.load_inline

def counted_load_inline(*args, **kwargs):
    global builds
    builds += 1
    return orig_load_inline(*args, **kwargs)

cpp_ext.load_inline = counted_load_inline

# Synchronize both processes before warmup.
open(os.path.join(barrier_dir, f'ready_{rank}'), 'w').close()
while not (os.path.exists(os.path.join(barrier_dir, 'ready_0'))
           and os.path.exists(os.path.join(barrier_dir, 'ready_1'))):
    time.sleep(0.01)

ok = gemv_mod.warmup_fp8_b32_gemv('cuda')
torch.manual_seed(7)
x = torch.randn(2, 64, dtype=torch.bfloat16, device='cuda')
w = (torch.randn(32, 64, device='cuda') * 0.5).to(torch.float8_e4m3fn)
s = torch.ones((1, 2), dtype=torch.float32, device='cuda') * 0.25
y = gemv_mod.fp8_b32_gemv(x, w, s)
torch.cuda.synchronize()
with open(out_file, 'w') as f:
    json.dump({'ok': ok, 'builds': builds, 'sum': y.float().sum().item()}, f)
"""
    cache_dir = tmp_path / 'cache'
    barrier_dir = tmp_path / 'barrier'
    cache_dir.mkdir()
    barrier_dir.mkdir()
    env = os.environ.copy()
    env.pop('TORCH_EXTENSIONS_DIR', None)
    env.pop('XDG_CACHE_HOME', None)
    env['TMPDIR'] = str(cache_dir)
    env['LMDEPLOY_V41_FP8_B32_GEMV'] = '1'

    procs = []
    out_files = []
    for rank in (0, 1):
        out_f = tmp_path / f'rank_{rank}.json'
        out_files.append(out_f)
        procs.append(subprocess.Popen(
            [sys.executable, '-c', worker_code, str(barrier_dir), str(rank), str(out_f)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ))

    for rank, proc in enumerate(procs):
        stdout, stderr = proc.communicate(timeout=180)
        assert proc.returncode == 0, f'rank {rank} failed:\nstdout={stdout}\nstderr={stderr}'

    res = [json.loads(p.read_text()) for p in out_files]
    assert all(r['ok'] for r in res)
    assert sum(r['builds'] for r in res) == 1, f'Expected exactly 1 load_inline compile, got {res}'
    assert res[0]['sum'] == res[1]['sum']

    # Verify per-user private cache permissions (0o700 dir, owned by current uid).
    uid = os.getuid()
    user_root = cache_dir / f'lmdeploy_{uid}'
    assert user_root.is_dir()
    assert (user_root.stat().st_mode & 0o777) == 0o700
    build_dirs = list(user_root.glob('lmdeploy_fp8_b32_gemv_sm*'))
    assert len(build_dirs) == 1
    assert (build_dirs[0].stat().st_mode & 0o777) == 0o700


def test_fp8_b32_gemv_cache_root_and_security_checks(monkeypatch, tmp_path):
    import tempfile

    from lmdeploy.pytorch.kernels.cuda import blocked_gemv_fp8 as gemv_mod

    monkeypatch.delenv('TORCH_EXTENSIONS_DIR', raising=False)
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)
    monkeypatch.setattr(tempfile, 'tempdir', None)
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    assert gemv_mod._get_cache_root() == str(tmp_path / f'lmdeploy_{os.getuid()}')

    xdg = tmp_path / 'xdg'
    monkeypatch.setenv('XDG_CACHE_HOME', str(xdg))
    assert gemv_mod._get_cache_root() == str(xdg / 'lmdeploy')

    ext = tmp_path / 'torch_ext'
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(ext))
    assert gemv_mod._get_cache_root() == str(ext / f'lmdeploy_{os.getuid()}')

    # Reject symlinks, group/world-writable files & dirs, and wrong-uid entries before dlopen or chmod.
    real_f = tmp_path / 'a.so'
    real_f.write_bytes(b'fake')
    os.chmod(real_f, 0o700)
    gemv_mod._verify_owned_file(str(real_f))

    link_f = tmp_path / 'link.so'
    link_f.symlink_to(real_f)
    with pytest.raises(PermissionError, match='regular file'):
        gemv_mod._verify_owned_file(str(link_f))

    for bad_mode in (0o770, 0o777):
        os.chmod(real_f, bad_mode)
        with pytest.raises(PermissionError, match='group/world-writable'):
            gemv_mod._verify_owned_file(str(real_f))
    os.chmod(real_f, 0o700)

    # Pre-existing group-writable directory must fail verification BEFORE any chmod or _import_so.
    gw_dir = tmp_path / 'gw_root'
    gw_dir.mkdir()
    os.chmod(gw_dir, 0o770)
    with pytest.raises(PermissionError, match='group/world-writable'):
        gemv_mod._ensure_private_dir(str(gw_dir))
    assert (gw_dir.stat().st_mode & 0o777) == 0o770

    # Symlink cache root fails inside _try_load_ready BEFORE reading .ready or importing .so.
    target_dir = tmp_path / 'real_root'
    target_dir.mkdir(mode=0o700)
    bdir = target_dir / 'build'
    bdir.mkdir(mode=0o700)
    (bdir / '.ready').write_text('evil.so')
    (bdir / 'evil.so').write_bytes(b'')
    os.chmod(bdir / 'evil.so', 0o700)
    sym_root = tmp_path / 'sym_root'
    sym_root.symlink_to(target_dir)
    monkeypatch.setattr(
        gemv_mod,
        '_import_so',
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError('_import_so must not run for symlink root')),
    )
    with pytest.raises(PermissionError, match='regular directory'):
        gemv_mod._try_load_ready(str(sym_root), str(sym_root / 'build'), '_fake')

    # Group-writable cache root also fails inside _load_extension BEFORE load_inline or chmod.
    ext_gw = tmp_path / 'ext_gw'
    ext_gw.mkdir(mode=0o700)
    user_root = ext_gw / f'lmdeploy_{os.getuid()}'
    user_root.mkdir()
    os.chmod(user_root, 0o770)
    monkeypatch.setenv('TORCH_EXTENSIONS_DIR', str(ext_gw))
    monkeypatch.setattr(gemv_mod, '_resolve_arch', lambda dev=None: (9, 0))
    monkeypatch.setattr(gemv_mod, '_EXT_CACHE', {})
    monkeypatch.setattr(gemv_mod, '_EXT_FAILED', set())
    chmod_calls = []
    orig_chmod = os.chmod
    monkeypatch.setattr(os, 'chmod', lambda p, m: (chmod_calls.append((p, m)), orig_chmod(p, m)))
    assert gemv_mod._load_extension('cuda') is None
    assert chmod_calls == []
    assert (user_root.stat().st_mode & 0o777) == 0o770

    monkeypatch.setattr(os, 'getuid', lambda: real_f.stat().st_uid + 1)
    with pytest.raises(PermissionError, match='owned by uid'):
        gemv_mod._verify_owned_file(str(real_f))


@pytest.mark.skipif(not _has_sm90_plus(), reason='Requires CUDA SM90+')
@pytest.mark.skipif(
    os.environ.get('LMDEPLOY_RUN_PERF_ASSERTS', '0') != '1',
    reason='Set LMDEPLOY_RUN_PERF_ASSERTS=1 to run hardware latency assertions',
)
@torch.inference_mode()
def test_fp8_b32_gemv_faster_than_bf16_cold_l2():
    from lmdeploy.pytorch.kernels.cuda.blocked_gemv_fp8 import fp8_b32_gemv, warmup_fp8_b32_gemv

    assert warmup_fp8_b32_gemv('cuda')
    n, k, r = 25600, 6144, 4  # 4 x 150 MB FP8 = 600 MB >> 60 MB H200 L2
    w_dense, w_q, _, w_s = _make_block_fp8_weight(n, k, 32, device='cuda', seed=500)
    w_bf16 = w_dense.to(torch.bfloat16).contiguous()
    wqs = [w_q.clone() for _ in range(r)]
    wss = [w_s.clone() for _ in range(r)]
    wbs = [w_bf16.clone() for _ in range(r)]
    del w_dense, w_q, w_s, w_bf16

    def bench_us(fn):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
        for i in range(15):
            starts[i].record()
            g.replay()
            ends[i].record()
        torch.cuda.synchronize()
        return sorted(s.elapsed_time(e) * 1000.0 / r for s, e in zip(starts, ends))[7]

    for m, thresh in ((1, 0.8), (2, 0.8), (4, 0.95)):
        x = torch.randn(m, k, dtype=torch.bfloat16, device='cuda')
        ys = [torch.empty((m, n), dtype=torch.bfloat16, device='cuda') for _ in range(r)]
        t_bf16 = bench_us(lambda: [torch.nn.functional.linear(x, wbs[i]) for i in range(r)])
        t_gemv = bench_us(lambda: [fp8_b32_gemv(x, wqs[i], wss[i], out=ys[i]) for i in range(r)])
        assert t_gemv < t_bf16 * thresh, f'M={m}: expected gemv ({t_gemv:.1f} us) < {thresh} * bf16 ({t_bf16:.1f} us)'
