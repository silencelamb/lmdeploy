# DeepSeek-V4.1-Flash SM90 (H200) 2-Layer Stacked PR Design Review

**Read-only audit. No files were created, edited, or modified.**

**Path prefixes**
- `LMD` = `/home/daixu/GLM5.3-flash/lmdeploy-ds-v41-flash`
- `DG` = `/home/daixu/GLM5.3-flash/monokernel/DeepGEMM`
- `VL` = `/home/daixu/GLM5.3-flash/vllm`
- `SG` = `/home/daixu/GLM5.3-flash/monokernel/sglang`

---

## Executive Summary: Top 8 Actionable Architectural Decisions & Go/No-Go Pitfalls

1. **NO-GO: Do not plan SM90 block-32 UE8M0 dense GEMM on stock `deep_gemm 2.5.0`.** SM90 `fp8_fp4_gemm_nt` accepts only FP32 `sfa` and dispatches to `sm90_fp8_gemm_1d1d/1d2d`; the SF layout transform accepts only FP32 `(1,128)` and `(128,128)`. Packed INT UE8M0 `[32,32]` is SM100/SM120-only (`DG/csrc/apis/gemm.hpp:129-146`, `DG/csrc/apis/layout.hpp:14-60`, `DG/csrc/utils/layout.hpp:86-100`). Any plan that calls `deep_gemm.fp8_gemm_nt` with block-32 UE8M0 on H200 will fail at runtime. **Decision:** either build a custom SM90 block-32 kernel or keep the BF16-dequant fallback for the M range not covered by a custom GEMV.

2. **GO with a custom small-M kernel: eliminate `_bf16_weight` only below a measured M threshold, not for full M.** LMDeploy currently caches a BF16 weight in `Block32BF16DequantLinearBlockedF8Impl` and uses a custom CUDA GEMV only for `M <= 4` (`LMD/lmdeploy/pytorch/backends/cuda/blockedf8_modules.py:96-159`, `LMD/lmdeploy/pytorch/kernels/cuda/blocked_gemv_fp8.py:31-32,59-62,250`). vLLM’s SM80/SM90 CuTe DSL `Mxfp8Gemv` reads FP8 weights and UE8M0 scales directly, supports `M <= 48`, is deterministic via split-K ticket counters, and is CUDA-graph safe (`VL/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/gemv.py:1-60,585-640`). Its `MAX_SCALE_CODE = 134` is a hard BF16-exponent limit, not a tuning knob (`gemv.py:24-25,105-107`). **Decision:** port/adapt this design to SM90, use `M <= 24` for dense linear based on vLLM’s H100 data (`VL/vllm/models/deepseek_v41/nvidia/quantization.py:47-53`), and add a grouped small-M kernel for `wo_a` BMM. Keep the BF16 fallback for larger M until a block-32 FP8 MMA kernel is validated.

3. **GO for SM90 FP8xFP4 MegaMoE, but only for EP topologies and only with exact shape/scale contracts.** Stock `deep_gemm 2.5.0` has an SM90 `fp8_fp4_mega_moe` path (`DG/csrc/apis/mega_moe.hpp:306-487,457-478`). SM90 recipe is `(1,1,128)`, routed FP4 weights use packed int8 plus int32 SF `[E,N,K/128]` containing four UE8M0 bytes per word, `gran_k=32`, and `routed_fp8=false` (`mega_moe.hpp:366-375`). L1 must be interleaved gate/up with `gran=8`; FP4 weights require exponent-span clamp (`<= 11`), nibble relayout, and SF transform (`DG/deep_gemm/mega/__init__.py:186-297`). SM90 supports `swiglu` and `swiglustep`, not `situ`, and `activation_clamp=10.0` gives the V4.1 clamp semantics for `swiglu` (`mega_moe.hpp:333,458`; `DG/deep_gemm/include/deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh:1184-1217`). **Decision:** use MegaMoE for `DP8+EP8` and `TP8+EP8` where `dp * attn_tp == ep == world_size`; do **not** use it for `TP8 (EP=1)` because that topology has full experts on each rank with FFN sharded by TP, not expert sharding. The existing `LMD/lmdeploy/pytorch/backends/cuda/moe/mega_moe.py:232-262` is GLM-5.3-specific (`(4096,2048,288,8)`, block-FP8, `n_shared_experts==1`) and cannot be reused unchanged.

4. **NO-GO: Do not call stock DeepGEMM `m_grouped_fp8_fp4_gemm_nt_masked` with FP4 weights on SM90.** SM90 dispatch only accepts FP32 `sfa` and calls `sm90_m_grouped_fp8_gemm_masked_1d2d`; `check_grouped_ab_fp8_fp4` rejects packed FP4 unless `arch_major` is 10 or 12 (`DG/csrc/apis/gemm.hpp:331-346`, `DG/csrc/utils/layout.hpp:66-79`). LMDeploy’s `m_grouped_fp8_fp4_gemm_nt_masked` in `LMD/lmdeploy/pytorch/kernels/cuda/moe/v4_fp4_grouped_gemm.py:70-130` is a Triton compatibility layer, not DeepGEMM; its API differs (`grouped_layout` is per-row, `is_gate_up` is extra). The DeepGEMM V4 TP path is explicitly SM100-only (`LMD/lmdeploy/pytorch/backends/cuda/moe/v4_fp4.py:111-116`). **Decision:** for non-MegaMoE EP use Humming masked or LMDeploy Triton; do not switch the backend to `deepgemm` on H200.

5. **GO with a new DP8 NVLink peer Engram; the current LMDeploy Engram cannot meet the 23.6 GiB/GPU and 0 GiB `/dev/shm` target under `DP8+EP8`.** Current GPU Engram shards only by `attn_tp`, and `lookup` does an `all_reduce` over `tp_group`; CPU placement uses one shared `/dev/shm` mmap (`LMD/lmdeploy/pytorch/models/deepseek_v41/engram_loader.py:1192-1232`, `LMD/lmdeploy/pytorch/models/deepseek_v41/engram.py:667-801`). Auto-placement selects CPU when `attn_tp < 8` (`LMD/lmdeploy/pytorch/models/deepseek_v41/model.py:179-187`), so `DP8+EP8` (`attn_tp=1`) falls back to `/dev/shm`. vLLM’s `EngramPeerExchange` is the right architecture: symmetric-memory `ids`/`rows`, static pointer tables, a Triton peer lookup kernel, and barriers (`VL/vllm/models/deepseek_v41/nvidia/ops/engram_peer.py:68-165`), but its `create()` is gated to SM100 family (`engram_peer.py:119-139`). **Decision:** implement an SM90-valid peer exchange over the node-local DP group using `torch.distributed._symmetric_memory` or CUDA IPC P2P; shard each layer across 8 DP ranks to ~23.6 GiB/GPU; keep the `/dev/shm` path only as a non-NVLink fallback. Probe the SM90 symmetric-memory path on `rjob-dev-2` before committing.

6. **GO with guardrails: DP-aware `cut=20` decoder replay and 128-token SWA prefix-hit rebuild are currently blocked by explicit guards.** LMDeploy’s `_build_decoder_replay_plan` returns `None` for `dp_meta`, microbatch, prefix caching, target aux hidden states, R3, deterministic, and CUDA graph capture (`LMD/lmdeploy/pytorch/models/deepseek_v41/model.py:1979-2049`). vLLM already has the DP agreement pattern: all-reduce `[needs_replay_batch, num_tokens]` on the DP CPU group, pad to `dp_max_tokens`, build `DPMetadata` with padded counts, and keep R3/prompt-logprob rows (`VL/vllm/models/deepseek_v41/nvidia/model_state.py:558-702,827-840`). For SWA state, LMDeploy only hits published state checkpoints; restore uses `copy_slots(checkpoint_only=True)` (`LMD/lmdeploy/pytorch/engine/model_agent/agent.py:273-295`, `LMD/lmdeploy/pytorch/paging/block_trie/trie.py:445-480`). `zero_slots` has no caller (`LMD/lmdeploy/pytorch/engine/cache_engine/state.py:198-211`). **Decision:** add cross-DP replay agreement, late aux capture for `[37,38,39]`, and a mandatory snapshot of ring state before `pack_window_tokens_fp8` at every checkpoint boundary. Do not rely on `prefix_cache_state_budget=0`; it provides no checkpoint slots.

7. **GO for an unpadded SM90 sparse MLA kernel for `h_q in {8,16,32}` and `s_q=1..6`; keep native FlashMLA for `DP8 h_q=64`.** LMDeploy pads every `h_q < 64` to 64 and `h_q < 128` to 128 in `_pad_query_heads` (`LMD/lmdeploy/pytorch/backends/cuda/attention/v41.py:456-466`), and its decode path hardcodes `s_q=1` (`v41.py:583,110-113`). vLLM’s SM90 Hopper attention instead calls the CuTe DSL `ampere/sparse_mla.py` with `v4_records=True`, supporting `head_rows` 8 or 16 and no head padding (`VL/vllm/models/deepseek_v41/nvidia/specialized_decode/hopper/attention.py:79-122`; `VL/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/sparse_mla.py:86-96,153-172,1039-1063`). **Decision:** dispatch `h_q <= 32` to a specialized unpadded kernel for both decode and multi-token verify; dispatch `h_q=64` to native FlashMLA decode and `flash_mla_sparse_fwd` verify. Verify `s_q` tokens by flattening each query token with its own key list; the kernel must not assume one query row per request.

8. **Stack-2 must be built on a V4.1-capable Stack-1 DSpark, not directly on PR #5455 or #5330.** PR #5455 implements bundled **V4** DSpark (`checkpoint_bundles_dspark` accepts only `model_type == 'deepseek_v4'`) and an FP4 MegaMoE wrapper hardcoded to `(4096,2048,256,6,10)` (`/nvme1/home/daixu/daixu_v41_work/reviews/pr_5330_5455_patches.md:925-1018,1409-1427`). PR #5330 implements AV only for DFlash2/GLM5 (`packed_verification.py`, `validate_adaptive_verification_config`, `validate_packed_dflash2_target`, patches `:294-362`). LMDeploy currently has no bundled V4.1 DSpark and explicitly rejects it (`LMD/lmdeploy/pytorch/spec_decode/dspark_utils.py:36-40`, `LMD/lmdeploy/pytorch/spec_decode/config.py:1035-1038`). **Decision:** Stack-1 owns V4.1 DSpark model, draft state transaction, 128+6 draft ring, context KV materialization, and MegaMoE. Stack-2 owns AV/confidence estimation, packed verification, and packed reject sampling in new files, with thin optional hooks in existing `spec_decode/` files. Keep Stack-2 additions in `spec_decode/` below 120 LOC by moving logic into new modules.

---

## Section 1: Full-M SM90 Block-32 UE8M0 FP8 Dense Linear and `wo_a` BMM

### (A) Verified Ground Truth from Code

**DeepGEMM 2.5.0 SM90 dense support**
- `fp8_fp4_gemm_nt` on SM90 requires `sfa.scalar_type() == Float`; dispatch is `sm90_fp8_gemm_1d1d` when `gran_n == 1`, else `sm90_fp8_gemm_1d2d`. INT SF is SM100-only (`DG/csrc/apis/gemm.hpp:129-146`).
- `transform_sf_into_required_layout` accepts only FP32 `(1,128)` and `(128,128)` on SM90. Packed INT UE8M0 `(gran_k=32 or 128)` is SM100/SM120-only (`DG/csrc/apis/layout.hpp:14-60`, `DG/csrc/utils/layout.hpp:86-100`).
- Default SM90 recipe is `(1,128,128)`, requiring Float SF (`DG/csrc/utils/layout.hpp:86-90`).
- Therefore **SM90 `deep_gemm.fp8_gemm_nt` cannot execute block-32 UE8M0 `[32,32]`**. There is no hidden fallback in the Python wrapper.

**LMDeploy current dense block-32 path**
- `_build_linear_blocked_f8` selects `Block32BF16DequantLinearBlockedF8Impl` for SM90 when block size is 32, dtype BF16, FP8 E4M3 (`LMD/lmdeploy/pytorch/backends/cuda/blockedf8_modules.py:...`; class at `:96-159`).
- That class caches `_bf16_weight` via `_dequantize`, refreshes it in `update_weights()`, and drops it in `release_weights()` (`blockedf8_modules.py:96-159`).
- `_gemm` tries `blocked_gemv_fp8.try_fp8_b32_gemv` only when `x.size(0) <= DEFAULT_MAX_M` and not deterministic; otherwise it runs `F.linear(x, bf16_weight)` (`blockedf8_modules.py:...`).
- The CUDA GEMV is `fp8_b32_gemv_u4_kernel`, with `DEFAULT_MAX_M = 4`, `MAX_M = 4`, `_MIN_CAPABILITY = (8,9)`, `N % 32 == 0`, `K % 32 == 0`, 16-byte alignment, and a single deterministic kernel with no atomics (`LMD/lmdeploy/pytorch/kernels/cuda/blocked_gemv_fp8.py:31-32,59-62,250`).
- It reads a **float32** block scale `[N/32, K/32]`, not a UE8M0 byte; the CUDA source multiplies `dot` by `s` after the block dot (`blocked_gemv_fp8.py:110-160`). It does not implement vLLM’s packed weight layout or the `MAX_SCALE_CODE=134` BF16-factor constraint.

**UE8M0 quant semantics in LMDeploy**
- `quant_fp8` with `scale_fmt='ue8m0'` uses `fast_round_scale`: `fast_pow2(fast_log2_ceil(amax * (1/fp8_max)))`, with `a_max = max(a_max, 1e-6)`, then clamps output to `[fp8_min, fp8_max]` (`LMD/lmdeploy/pytorch/kernels/cuda/blocked_gemm_fp8.py:22-35,72-102,114-120`).
- There is no NaN/Inf guard on `a_max`. A NaN input makes the exponent bits `255`, `fast_log2_ceil` returns `128`, and `fast_pow2(128)` produces `inf`; the subsequent multiply can turn the row into NaN/0. A huge finite `a_max` can also produce a scale above the BF16-representable range.
- The Triton kernel writes scale as float32, not as an E8M0 byte. DeepGEMM SM90 FP8 paths expect FP32 scales; the vLLM GEMV expects uint8 E8M0 codes. Do not mix the two representations.

**vLLM SM80/SM90 small-M design that is directly relevant**
- `Mxfp8Gemv` docstring: weights are `[N,K]` E4M3 with one UE8M0 scale per `32x32` block; before SM100 they run as BF16 cuBLAS on dequantized weights, and this kernel reads FP8 weights for `M=1..48` (`VL/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/gemv.py:1-58`).
- `pack_weight` reorders weights into `[N/16, K/32, 512]` uint8 blocks and converts scales to int32 words containing the BF16 factor `2^(s-7)` in both halves. It asserts `N % 32 == 0`, `K % 32 == 0`, and `blocks.max() <= MAX_SCALE_CODE` (`gemv.py:585-640`).
- `MAX_SCALE_CODE = 134` because the combined BF16 factor is `2^(s-7)`; code 134 gives exponent field `254` (max normal BF16), code 135 gives exponent field `255` (inf/NaN) (`gemv.py:24-25,105-107`; explanation at `gemv.py:35-39`).
- `pack_weight` accepts row-expanded scales `[N, K/32]` and checks all 32 rows agree; otherwise returns failure (`gemv.py:605-620`).
- The kernel uses BF16 tensor cores (`mma.sync` m16n8k16, FP32 accumulation), exact E4M3 subnormal decoding via bit placement, and deterministic split-K ticket counters that reset themselves (CUDA-graph safe) (`gemv.py:15-60`).
- vLLM dispatch: `GEMV_MAX_ROWS = 24`; comments report H100 TP8 dense GEMMs take 0.65x cuBLAS at 6 rows, 0.71x at 12, 0.77x at 24, and about the same at 48; packed copy costs ~29 MB/layer, ~1.2 GB/GPU at TP8 (`VL/vllm/models/deepseek_v41/nvidia/quantization.py:47-53`).
- vLLM skips packing for `wo_a` BMM because `bmm_batch_size is not None` (`quantization.py:105-110`). On A100, `wo_a` stays BF16; the fused `wo_a` kernel is SM100-only (`VL/vllm/models/deepseek_v41/nvidia/ops/o_proj.py:36-66`, `VL/vllm/models/deepseek_v41/nvidia/ops/fused_wo_a.py:1-60`).

**LMDeploy `wo_a` BMM**
- `wo_a` is `DeepseekV4BMM(n_groups, n_heads*head_dim/n_groups, o_lora_rank)` and `forward` is `torch.bmm(x.transpose(0,1), weight, out=output.transpose(0,1))` (`LMD/lmdeploy/pytorch/models/deepseek_v4.py:302-339`, `LMD/lmdeploy/pytorch/models/deepseek_v41/model.py:681-689`).
- The checkpoint `wo_a` is block-FP8. At load, `_load_wo_a` pairs weight and scale, calls `_dequantize_wo_a_shard`, chunks along dim 0 across `attn_tp`, and stores BF16 into the BMM parameter (`LMD/lmdeploy/pytorch/models/deepseek_v41/model.py:158-176,2922-2987`).
- The canonical FP8 weight/scale is not retained after load, so `update_weights()` cannot refresh an FP8 `wo_a` kernel from the checkpoint representation; it only sees the BF16 parameter (`model.py:2051-2078`). This is the key obstacle to eliminating `_bf16_weight` for `wo_a`.

**`wo_a` dispatch boundary**
- `wo_a` input is `proj_in [T, n_local_groups, K]`, output `[T, n_local_groups, R]`; for TP8, `n_local_groups = 1`, so `wo_a` degenerates to a single GEMM per layer. For DP8, `attn_tp=1`, `n_local_groups=8`, so it is a true grouped BMM with 8 groups.
- The inverse RoPE is applied on the output tail 64 dims immediately before `wo_a` (`model.py:856-861`). Any fused `wo_a` kernel must preserve this order.

### (B) Concrete Recommended Design

**1. Treat the dense path as three regimes, not one “full-M” kernel.**

| Regime | Recommended kernel | Why |
|---|---|---|
| `M <= 24` (dense) and `T <= 24` per group (`wo_a`) | Custom SM90 CuTe DSL/CUDA kernel reading FP8 weights + UE8M0 scales directly. Port vLLM `Mxfp8Gemv` or extend LMDeploy `blocked_gemv_fp8`. | Avoids BF16 weight traffic; BF16 MMA is memory-bound at small M; vLLM has measured this on H100. |
| `24 < M <= 48` | Same kernel if register/shared-memory budget allows, or a tile-based on-the-fly dequant BF16 GEMM. | vLLM reports ~1.0x cuBLAS at 48; the benefit is mainly memory savings, not latency. |
| `M > 48` | Keep `Block32BF16DequantLinearBlockedF8Impl` BF16 fallback until a custom block-32 FP8 MMA kernel exists. | Stock DeepGEMM cannot do block-32 on SM90; an unvalidated FP8 MMA kernel is a P0 correctness risk. |

**2. Do not try to call DeepGEMM for block-32 on SM90.**
- Add an explicit capability check in `_build_linear_blocked_f8`: if `block_size == 32` and SM90, never select `DeepGemmLinearBlockedF8Impl`; keep `Block32BF16DequantLinearBlockedF8Impl` or the new custom implementation.
- If the plan insists on “full-M FP8 dense” on SM90, the only correct kernel is a custom one. Two viable implementations:
  - **BF16 MMA with on-the-fly FP8 dequant:** load 16x32 or 32x32 FP8 weight tiles, apply UE8M0 scale to BF16 in registers/SMEM, run `mma.sync` BF16. This is the vLLM ampere design generalized beyond M=48.
  - **FP8 MMA with per-32-K group scaling:** run `wgmma` FP8 for each 32-K group, then apply the per-(N-block, K-group) scale to the FP32 accumulator before adding to the output accumulator. This is faster but requires careful accumulator management and is a larger kernel project. Do not make it the first milestone.

**3. Extend the small-M kernel to block-32 UE8M0 correctly.**
- Canonical parameters stay FP8 E4M3 weight and float32 block scale `[N/32, K/32]` (or the checkpoint’s UE8M0 byte if that is the source of truth). Do not keep a persistent BF16 copy as the canonical parameter.
- Add a `pack_for_gemv` equivalent only if the packed layout is needed. If the kernel can read the canonical `[N,K]` FP8 weight directly, prefer zero repack to avoid the ~1.2 GB/GPU packed copy at TP8. The existing LMDeploy kernel already reads canonical weights directly; extend its M loop and use BF16 MMA or FP8 dot instead of `fmaf` scalar accumulation.
- If using the vLLM packed layout, reproduce `pack_weight` exactly: `[N/16, K/32, 512]` uint8, int32 factors `(code + 120) * 0x00800080`, and `MAX_SCALE_CODE = 134`. The packed copy must be pointer-stable for CUDA graphs; on RL update, `copy_` into the existing packed buffers rather than replacing the tensor (`VL/vllm/models/deepseek_v41/nvidia/quantization.py:105-139`).
- **Scale code semantics to implement and test:**
  - `amax = max(abs(block))` over the 32-element group.
  - `amax = max(amax, 1e-6)` for quantization (matches LMDeploy `_quant_fp8_kernel`).
  - `code = ceil_log2(amax / 448.0) + 127`, clamped to `[0, 254]` for UE8M0.
  - `scale = 2^(code - 127)`.
  - For the BF16-factor GEMV path, require `code <= 134`; if any weight block exceeds 134, fall back to BF16 dequant for that weight, or reject the packed path at load/update. Do not silently clamp to 134 because that changes numerics.
  - `code == 0` is a valid UE8M0 scale `2^-127`; `code == 255` is NaN and must never be produced. LMDeploy’s current `fast_round_scale` can produce `inf` on NaN/overflow; sanitize `amax` or fall back.
  - E4M3 subnormals must be decoded exactly (vLLM `codecs.py:1-25`); do not use FTZ in the GEMV kernel.
- **Quantization guardrail:** in `_quant_fp8_kernel`, add a finite check before `fast_log2_ceil`. If `a_max` is NaN/Inf, either set scale to 1.0 and let NaN propagate through the output (debuggable) or route to a safe path. Never write an Inf scale, because `inf * 0` produces NaN and poisons the whole tile.

**4. `wo_a` BMM design**
- Change `wo_a` from a BF16 `DeepseekV4BMM` parameter to a canonical block-FP8 parameter plus scale, sharded along dim 0 across `attn_tp` exactly as today. Keep `_dequantize_wo_a_shard` only as a load-time fallback for checkpoints that arrive as BF16 or for the `M > threshold` path.
- Dispatch:
  - `T <= 24` (or 32): grouped small-M kernel over `n_local_groups`; for TP8 `n_local_groups=1` this is a normal GEMV; for DP8 `n_local_groups=8` it is 8 independent GEMVs or one grouped kernel. Read FP8 weight and UE8M0 scale directly.
  - `T > 24`: keep BF16 BMM fallback or a tile-based on-the-fly dequant BMM. Do not use `torch.bmm` on a persistent BF16 weight unless memory budget explicitly allows it.
- Preserve inverse RoPE before `wo_a` and the `wo_b` input layout. Do not fuse inverse RoPE into a kernel unless the kernel exactly matches `_apply_rotary_single_inplace` with `neg_sin` on the last 64 dims (`LMD/lmdeploy/pytorch/models/deepseek_v41/model.py:856-861`).
- Preserve RL lifecycle:
  - `update_weights()` receives the canonical FP8/scale (or BF16 update). If BF16 update arrives, quantize to block-32 UE8M0 in a deterministic kernel and update canonical buffers in place.
  - `on_sleep(level)` drops derived packed buffers and any transient BF16 cache; `on_wakeup()` rebuilds them.
  - CUDA graphs must see stable pointers: update packed/derived buffers with `copy_`, never reallocate.
- Do not assume vLLM’s `fused_wo_a` is portable: `_can_fuse_wo_a` requires capability family 100 and `tcgen05` (`VL/vllm/models/deepseek_v41/nvidia/ops/o_proj.py:36-66`, `VL/vllm/models/deepseek_v41/nvidia/ops/fused_wo_a.py:...`). Its SM90 Hopper path does **not** fuse `wo_a`; it uses the generic `wo_a` path.

### (C) P0/P1 Pitfalls & Mandatory Guardrails

- **P0: Calling `deep_gemm.fp8_fp4_gemm_nt` with UE8M0 int SF on SM90.** It will assert or dispatch to an unsupported path. Add an explicit unit test that asserts failure on H200 before wiring.
- **P0: Mixing FP32 block scale and UE8M0 byte representations.** LMDeploy `quant_fp8` returns float32 scales; vLLM `pack_weight` expects uint8 E8M0 codes. Define one canonical representation per module and convert at boundaries only.
- **P0: `MAX_SCALE_CODE=134` violation.** A weight block with code >134 makes the BF16 factor `2^(s-7)` overflow to Inf/NaN. Check at load and on every online weight update; fall back or fail closed.
- **P0: NaN/Inf in activation quantization.** `fast_round_scale` has no finite guard. Add one; never produce scale 255.
- **P0: Losing canonical FP8 `wo_a` at load.** If `_load_wo_a` still dequantizes to BF16 and discards FP8, `update_weights()` cannot refresh an FP8 kernel. Store FP8+scale as canonical and keep BF16 only as a derived fallback.
- **P0: CUDA graph pointer instability on RL update.** If the packed copy is replaced with a new tensor, captured graphs still read the old address. Use `copy_` in place or reset graphs after update.
- **P1: Padded/uneven N.** `Block32BF16DequantLinearBlockedF8Impl._dequantize` handles `out_features`/`in_features` not aligned to block size by zero-padding (`blockedf8_modules.py:...`). Any custom kernel must support `N % 32 != 0` or be gated to shapes where `N % 32 == 0`; otherwise `wo_a`/`wo_b` shapes at some TP topologies will fail.
- **P1: Determinism.** LMDeploy’s CUDA GEMV is deterministic by single-kernel reduction; vLLM’s split-K uses ticket counters and fixed split order. If the custom kernel uses atomics or unordered split reductions, `enable_deterministic` tests will fail. Keep a deterministic path.
- **P1: `wo_a` group layout.** `_dequantize_wo_a_shard` currently infers block size from scale shape and chunks along dim 0 (`model.py:158-176`). When switching to canonical FP8, verify the shard dimension and group ordering match `DeepseekV4BMM` (`[n_local_groups, K, R]` after transpose) for TP8, TP4, and DP8.

---

## Section 2: SM90 MoE Optimization Across TP8, TP8+EP8, DP8+EP8

### (A) Verified Ground Truth from Code

**DeepGEMM 2.5.0 SM90 MegaMoE**
- `fp8_fp4_mega_moe` supports SM90 and SM100, not SM120; SM90 calls `sm90_fp8_fp4_mega_moe` (`DG/csrc/apis/mega_moe.hpp:306-487,457-478`).
- SM90 asserts `activation != "situ"`; `swiglu` and `swiglustep` are supported. `swiglustep` forbids shared experts (`mega_moe.hpp:333,341-343,458`).
- Recipe must be `(1,1,128)` on SM90 (`mega_moe.hpp:333`; Python default at `DG/deep_gemm/mega/__init__.py:310`).
- Routed weights may be E4M3 or packed FP4 (`kPackedFP4`). Shared weights must be FP8 E4M3 (`mega_moe.hpp:357-393`).
- For SM90 FP4 routed weights: `routed_fp8=false`, `gran_k=32`, `sf_mn_div=1`, `sf_dtype=Int`; weight SF is int32 `[E,N,K/128]` containing four UE8M0 bytes per word (`mega_moe.hpp:366-375`).
- `transform_weights_for_mega_moe` for SM90 FP4 performs: exponent-span clamp (`max span <= 11`), nibble relayout, SF transform, L1 `_interleave_weights(gran=8)`, L1 SF `_transpose_sf_for_utccp(_interleave_weights(sf))`, L2 SF transpose (`DG/deep_gemm/mega/__init__.py:186-297`).
- Nibble layout after relayout: per 64-byte K block, 16-byte chunk `q` holds one word per 32-element group; K `32g+4q+i` magnitude in bits `4i`, sign in `8i+7`; K `32g+16+4q+i` in bits `16+4i`, sign `8i+3` (`mega/__init__.py:186-199`).
- SM90 activation SF is FP32 per 128 K, not packed UE8M0; SM100 uses packed words (`DG/csrc/apis/mega_moe.hpp`; `slice_symm_buffer_from_layout`).
- `get_symm_buffer_for_mega_moe` aligns capacity to `kLCMCandidateBlockM = 1920`, asserts hidden/intermediate `% 128 == 0`, shared intermediate `% 128 == 0`, and `num_sf_ring_tokens % 4 == 0` (`DG/csrc/apis/mega_moe.hpp:33-35,165-176`; `DG/deep_gemm/include/deep_gemm/layout/mega_moe.cuh:14-21`).
- `num_tokens_for_block_m` must be identical on all ranks on SM90; it chooses `BLOCK_M` (`mega/__init__.py:307`; `mega_moe.hpp:429,465`).
- `SymmBuffer` uses `torch.distributed._symmetric_memory` for group size >1, zeroes and barriers at allocation, exposes `x/x_sf/topk_idx/topk_weights/shared_*`, and `destroy()` nulls handles (`DG/deep_gemm/mega/__init__.py:26-90`). CUDA graph capture/replay is tested bit-identically (`DG/tests/test_mega_moe.py:662-669,808-823`).
- SM90 kernel block sizes: `BLOCK_K=128`, `BLOCK_M <= 128`, `BLOCK_N=128`; SMEM <= 232448 bytes; cluster `(2,1,1)` (`DG/deep_gemm/include/deep_gemm/impls/sm90_fp8_fp4_mega_moe.cuh:190-209,280`; `DG/csrc/jit_kernels/impls/sm90_fp8_fp4_mega_moe.hpp:196-201`).

**DeepGEMM masked grouped GEMM on SM90**
- `m_grouped_fp8_fp4_gemm_nt_masked` supports SM90 only with FP32 `sfa` and calls `sm90_m_grouped_fp8_gemm_masked_1d2d` (`DG/csrc/apis/gemm.hpp:331-346`).
- `check_grouped_ab_fp8_fp4` rejects packed FP4 unless `arch_major == 10 or 12` (`DG/csrc/utils/layout.hpp:66-79`).
- SM90 default recipe is `(1,128,128)` with FP32 scales (`DG/csrc/utils/layout.hpp:88-90`).
- Therefore **stock DeepGEMM masked grouped GEMM cannot run MXFP4 weights on SM90**. It can run FP8 weights with 128x128 FP32 block scales only.

**LMDeploy current V4.1 MoE**
- Routed weights are checkpoint-native packed FP4 int8 `[E,N,K/2]` plus UE8M0 `float8_e8m0fnu` scales `[E,N,K/32]` (`LMD/lmdeploy/pytorch/nn/moe/v4_fp4.py:85-100,256-266`).
- `resolve_v41_moe_backend`: deterministic or explicit `triton` -> Triton; explicit `flashinfer_humming`/`flashinfer_w4a16` require SM90, FlashInfer SM90 MXFP4 `fused_moe`, hidden/ffn `% 128 == 0`, and `dp == 1 and (ep == 1 or (attn_tp == ep and moe_tp == 1))`; explicit `humming` requires SM90, `humming` package, `ep_size > 1`, shape divisibility; auto chooses FlashInfer Humming for replicated EP, Humming for `dp > 1 and ep > 1`, else Triton (`LMD/lmdeploy/pytorch/backends/cuda/moe/v41_mxfp4.py:186-249`).
- `FlashInferV41MXFP4MoEImpl` uses FlashInfer `cutlass_fused_moe` with either Humming W4A8 (`use_wfp4afp8_humming`) or W4A16 (`use_w4_group_scaling`); `swiglu_limit` is a per-expert FP32 buffer (`v41_mxfp4.py:400-694`).
- Humming standalone `HummingV41EPGemmState` uses DeepEP contiguous (prefill) and masked (decode) grouped GEMMs; `supports_partial_expert_repack = False` (`v41_mxfp4.py:696-994`).
- LMDeploy Triton FP8xFP4 grouped GEMM supports FP4 weights, `group_bk == 32`, and the checkpoint nibble order low nibble = even K, high nibble = odd K (`LMD/lmdeploy/pytorch/kernels/cuda/moe/v4_fp4.py:16-191,277-288`). The compatibility wrapper `m_grouped_fp8_fp4_gemm_nt_masked` is a Triton path (`v4_fp4_grouped_gemm.py:70-130`).
- `DeepGemmFusedMoEV4TPImpl` is intentionally SM100-only and not selected for V4.1 (`v41_mxfp4.py` selection; `v4_fp4.py:111-116`).
- V4.1 `swiglu_limit=10.0` semantics: gate clamped to `min(gate, limit)`, up clamped to `[-limit, limit]`, then SiLU/mul (`LMD/lmdeploy/pytorch/kernels/cuda/v41_router.py:238-294`, `v4_swiglu_quant.py:57-63,70-97`). This matches DeepGEMM `activation="swiglu"` with `activation_clamp=10.0` (`sm90_fp8_fp4_mega_moe.cuh:1184-1217`).
- V4.1 intermediate size is 2304 (`LMD/lmdeploy/hf_configs/configuration_deepseek_v41.py:126`). `_split_size(ffn_dim, tp, 128)` at TP4 yields `[640,640,512,512]`, at TP8 yields `[384,384,256,256,256,256,256,256]`; there is no uniform 576->640 padding in LMDeploy (`LMD/lmdeploy/pytorch/nn/moe/base.py:49-55`). vLLM’s specialized decode pads `SLICE=576` to `PADDED=640` for its 384-expert checkpoint (`VL/vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm.py:1-47,505-549`), but that is a different expert count and checkpoint layout.

**Existing LMDeploy `mega_moe.py`**
- It is explicitly “DeepGEMM SM90 block-FP8 MegaMoE for the GLM-5.3 expert layout” (`LMD/lmdeploy/pytorch/backends/cuda/moe/mega_moe.py:2`).
- It requires `(hidden, moe_intermediate, n_routed_experts, num_experts_per_tok) == (4096, 2048, 288, 8)`, `n_shared_experts == 1`, 128x128 block-FP8 weights with FP32 scales, and topology DP4+EP4 or DP8+EP8 with `moe_tp_size == 1` (`mega_moe.py:232-262`; `LMD/lmdeploy/messages.py:481-488`).
- It imports `deep_gemm_mega`, not stock `deep_gemm`, and uses `provider.fp8_fp4_mega_moe`, `provider.get_symm_buffer_for_mega_moe(..., mma_type='fp8xfp8')`, and `provider.transform_weights_for_mega_moe` (`mega_moe.py:70-95,226-228`).
- Its `_stage_mega_moe` writes FP8 per-128-K FP32 scales and the 128-row UTCCP-permuted shared SF (`mega_moe.py:34-64`).
- It has `release_workspaces()` and `restore_workspaces()` with a group barrier before `destroy()` (`mega_moe.py:98-112`).
- It is **not reusable for V4.1** without changing shape validation, weight dtype (FP4), activation clamp, shared expert handling, and possibly the provider.

**PR #5455 `mega_moe_fp4.py`**
- Adds `Sm90FP4MegaMoE` for bundled V4 DSpark; requires `ep > 1`, `group.size() == ep`, `dp * attn_tp == ep == world_size`, `256 % ep == 0`, SM90, `deep_gemm_mega` provider; capacity is `max(max_prefill_token_num, max_batch_size*(1+num_spec_tokens), 512)`; validates `(hidden,ffn,experts,top_k,limit) == (4096,2048,256,6,10)` (`pr_5330_5455_patches.md:925-1018`).
- `update_weights` is idempotent when SF is already int32, otherwise converts e8m0 bytes to int32 words transposed K-major and calls `transform_weights_for_mega_moe` (`patches:925-1018`).
- Its `_token_hint` comment says peers must pick the same `BLOCK_M` and DP ranks can replay graphs of different sizes; the excerpt is truncated (`patches:1018`).

### (B) Concrete Recommended Design

**1. Topology-specific backend matrix**

| Topology | Recommended backend | Rationale |
|---|---|---|
| `TP8 (EP=1)` | Keep `FlashInferV41MXFP4MoEImpl` (Humming W4A8/W4A16) with replicated experts and TP all-reduce. Optimize `N128` padding, `swiglu_limit=10.0`, partial RL repack. | MegaMoE requires EP expert sharding; TP8 EP=1 has full experts with FFN sharded by TP, so MegaMoE cannot replace it without replicating full intermediate. |
| `TP8+EP8` | SM90 FP4 MegaMoE (`Sm90FP4MegaMoE` generalized for V4.1), with Humming masked/Triton fallback. | `dp=1, attn_tp=8, ep=8` satisfies `dp*attn_tp == ep == world_size`; each rank owns 32 experts; attention-TP row split feeds the EP group. |
| `DP8+EP8` | SM90 FP4 MegaMoE, with Humming masked/Triton fallback. | `dp=8, attn_tp=1, ep=8` satisfies the same contract; DP ranks own different requests and variable token counts. |
| `TP4+EP4` | Preserve existing Humming/Triton path; MegaMoE optional if `dp*attn_tp == ep` and capacity fits. | Do not regress the required TP4+EP4 topology. |

**2. Generalize MegaMoE for V4.1 without breaking GLM-5.3.**
- Do not modify the GLM shape checks in `build_sm90_mega_moe` in place. Add a separate `build_v41_mega_moe` or parameterize a shared builder with a validated `MegaMoEConfig` dataclass:
  - `hidden=5120`, `intermediate=2304`, `num_experts=256`, `top_k=6`, `swiglu_limit=10.0`, `activation="swiglu"`, `routed_dtype="fp4"`, `recipe=(1,1,128)`.
  - `num_shared_experts`: set to 0 if shared-expert weights are not FP8 E4M3 with FP32 128x128 block scales; otherwise 1. V4.1 shared expert must be checked before enabling fused shared path. DeepGEMM `fp8_fp4_mega_moe` requires shared weights to be FP8 E4M3 (`mega_moe.hpp:390-393`). If the V4.1 shared expert is MXFP8/block-32 or MXFP4, run it separately and add its output outside MegaMoE.
- Use stock `deep_gemm.fp8_fp4_mega_moe` if the installed provider exposes it; if using `deep_gemm_mega`, pin the exact commit and document why. Do not mix symbols from `deep_gemm` and `deep_gemm_mega` in one process without checking duplicate extension symbols.
- Weight transform:
  - Start from checkpoint packed FP4 int8 `[E,N,K/2]` and UE8M0 scales `[E,N,K/32]` (uint8/e8m0fnu).
  - Convert each row’s 4 per-32 scale bytes for each 128-K group into one int32 word, K-major and TMA-aligned, producing `[E,N,K/128]` int32.
  - Call `transform_weights_for_mega_moe` once per full weight tensor. It performs exponent-span clamp, nibble relayout, SF transform, L1 gran-8 interleave, and UTCCP transpose.
  - Do not double-transform. Add an explicit `weights_transformed` flag per parameter, and assert SF dtype/shape after transform.
- For RL dirty-expert reload:
  - If a partial expert subset changes, slice the canonical FP4 weight/scale for those experts, run the same transform on the slice, and copy into the already-transformed L1/L2 buffers at the correct expert indices. Do not run the full-tensor transform again and do not copy transformed slices into untransformed storage.
  - If partial transform is not implemented, force a full repack on any dirty expert. Never silently skip a dirty expert.
  - Update `_gate_up_repacked`/`_down_repacked` flags and invalidate CUDA graphs only if buffer addresses change. Prefer in-place `copy_` to keep graph pointers stable.
- Sleep/wakeup:
  - On sleep(2), `release_workspaces()` after a group barrier and after resetting graphs; `SymmBuffer.destroy()` leaves views, so null all runner workspace references.
  - On wakeup, `restore_workspaces()` before graph capture/warmup. Recreate symmetric buffers in the same order (decode runner first, prefill runner second) as existing `mega_moe.py:98-112`.

**3. `num_tokens_for_block_m` and DP/TP agreement (P0).**
- On SM90, every EP rank must pass the same `num_tokens_for_block_m` to `fp8_fp4_mega_moe` (`mega/__init__.py:307`; `mega_moe.hpp:429,465`).
- In `TP8+EP8`, `split_inputs_by_attn_tp` splits rows across attention-TP ranks before MoE. The token hint must be computed after the split and must be identical across the EP group. If each rank computes `cdiv(local_rows, ...)`, ranks can disagree when row counts are uneven.
- In `DP8+EP8`, DP ranks can have different local batch sizes and can replay CUDA graphs of different sizes. The token hint must not depend on local shape. Use the DP metadata/global token counts (e.g., max or mean agreed across DP ranks) and pass the same value to all ranks. PR #5455’s `_token_hint` comment acknowledges this, but the excerpt is truncated; implement and test the all-rank agreement explicitly.
- `capacity` must be at least the maximum rows any rank can send in one call, including prefill. `SymmBuffer` capacity is aligned to 1920; if the required capacity exceeds `_MAX_WORKSPACE_TOKENS` or memory budget, fall back to Humming/Triton for that step instead of truncating.

**4. Routing fusion and dual layout.**
- Fuse router (`sqrtsoftplus` + bias + top-k + optional norm/scale) with input FP8 quantization and route staging into one Triton kernel, similar to PR #5455 `_stage` (`patches:925-1018`) or SGLang `moe_route_quant_fused` (`SG/python/sglang/kernels/ops/moe/moe_route_quant_fused.py:1-130`).
- For MegaMoE, write directly into `sym_buffer.x`, `x_sf`, `topk_idx`, `topk_weights` to avoid an extra HBM staging copy. Activation scales must be FP32 per 128 K for SM90 MegaMoE, not UE8M0 bytes (`mega_moe.hpp` SM90 SF layout).
- For non-MegaMoE backends (FlashInfer/Humming/Triton), keep the canonical router output and topk ids in the format each backend expects. Do not reuse MegaMoE’s transformed layout for Humming.
- Routing correctness:
  - Match reference `sqrt(softplus(logits))`, bias addition, top-k tie-breaking, optional normalization, and `routed_scaling_factor=1.5` (`LMD/lmdeploy/pytorch/kernels/cuda/v41_router.py:16-125`).
  - Preserve `enable_deterministic`; avoid atomics or non-deterministic top-k ties.
  - For image/VL tokens, preserve `bias_vl` handling (#5336) and `image_mask` in `V41MoE`.

**5. `N128` padding and `W13`/`W2` layout.**
- The 2304 intermediate at TP4 gives 576 per rank, which is not a multiple of 128. For any kernel requiring `BLOCK_N=128` (including SM90 MegaMoE if per-rank intermediate is used, and DeepGEMM block-N paths), pad to 640 and zero-pad weights/scales. Keep the logical valid width 576 for SwiGLU and quantization so padded columns do not contribute.
- LMDeploy’s current `_split_size(..., 128)` produces uneven rank widths `[640,640,512,512]` at TP4 and `[384,384,256,...]` at TP8. This avoids per-rank padding but creates load imbalance and different kernel shapes across ranks. For TP8 EP=1, prefer uniform padded width `ceil(2304/8/128)*128 = 384` (zero-padded) so every rank runs the same GEMM shape and CUDA graph; verify memory cost. For TP4+EP4, prefer uniform 640 with zero padding if all ranks must use the same kernel shape.
- Gate/up layout:
  - Canonical checkpoint layout is `[gate | up]` halves; Humming/FlashInfer swaps to `[up; gate]` as needed (`v41_mxfp4.py:359-361`).
  - MegaMoE requires L1 gate/up interleave with `gran=8` and the corresponding SF interleave (`mega/__init__.py:120-135,284-289`).
  - Do not feed canonical `[gate | up]` weights to MegaMoE without the gran-8 interleave; the kernel assumes interleaved gate/up rows (`sm90_fp8_fp4_mega_moe.cuh:889-890,1022-1023`).
  - `swiglu_limit=10.0`: use `activation="swiglu"`, `activation_clamp=10.0`; do not use `swiglustep` (clamp after SiLU) because V4.1 clamps gate/up before SiLU (`v4_swiglu_quant.py:57-63`; `sm90_fp8_fp4_mega_moe.cuh:1184-1217`).

**6. DeepEP low-latency + masked grouped GEMM fallback.**
- For `DP8+EP8` and `TP8+EP8`, keep the existing Humming masked path as the correctness baseline. It uses DeepEP low-latency dispatch/combine plus Humming masked grouped GEMM (`v41_mxfp4.py:696-994`).
- Do not replace Humming masked with stock DeepGEMM `m_grouped_fp8_fp4_gemm_nt_masked` on SM90; it rejects FP4 (`DG/csrc/utils/layout.hpp:66-79`).
- The LMDeploy Triton `m_grouped_fp8_fp4_gemm_nt_masked` is a valid fallback but its API is not DeepGEMM-compatible (`v4_fp4_grouped_gemm.py:70-130`). Keep the wrapper boundary explicit; do not pass DeepGEMM kwargs (`recipe`, `disable_ue8m0_cast`) into a kernel that ignores them without validation.
- Compare MegaMoE against Humming masked on the target workloads:
  - Static `8K->512`, `32K->512` with `C=1,8,32,64`.
  - Dynamic 8-turn `16K->1K + 7*(4K->1K)`.
  - AgentX 256K with `C=32,64`.
  MegaMoE’s advantage is fusing dispatch/GEMM/combine and avoiding DeepEP round trips; its risk is SymmBuffer capacity/memory and uniform `BLOCK_M` constraints.

### (C) P0/P1 Pitfalls & Mandatory Guardrails

- **P0: Using stock DeepGEMM masked FP4 on SM90.** It is unsupported. Add a capability assertion; keep Humming/Triton.
- **P0: Reusing GLM `mega_moe.py` shape checks for V4.1.** It hardcodes `(4096,2048,288,8)` and `n_shared_experts==1`. Generalize or add a separate V4.1 builder; otherwise V4.1 will fail at startup.
- **P0: `num_tokens_for_block_m` mismatch across ranks.** It causes wrong `BLOCK_M`/deadlock/corruption. Compute one value from agreed global metadata and pass it to every rank, including ranks with zero rows. Test DP ranks with different batch sizes and replay graph sizes.
- **P0: Double-transforming weights on RL reload.** `transform_weights_for_mega_moe` is not idempotent: it interleaves and transposes SF. Guard with an explicit transformed flag and test repeated `update_weights()`.
- **P0: Partial expert reload without transforming the slice.** If only dirty experts are updated, transform the canonical slice and copy into transformed buffers at the right expert indices. Otherwise the new weights remain in checkpoint layout and produce wrong outputs.
- **P0: Passing FP8 activation SF as UE8M0 bytes to SM90 MegaMoE.** SM90 expects FP32 per-128-K scales; SM100 uses packed words. Mixed SF format produces silently wrong scales.
- **P0: Shared expert incompatibility.** MegaMoE shared weights must be FP8 E4M3 with FP32 128x128 scales. If V4.1 shared expert is MXFP8/block-32 or FP4, run it separately and add the result; do not pass it as `shared_l1_weights`.
- **P0: `swiglu_limit` order.** Use `activation="swiglu"` with `activation_clamp=10.0`; `swiglustep` clamps after SiLU and is numerically different. Test against `v4_swiglu_and_quant_fp8` reference at limit boundary.
- **P0: SymmBuffer capacity/memory.** Capacity is aligned to 1920 and scales with hidden/intermediate. V4.1 hidden 5120 and intermediate 2304 use more memory than GLM’s 4096/2048. Compute per-rank workspace size and reserve it before KV cache memory calibration; fall back to Humming if the prefill capacity exceeds budget.
- **P0: CUDA graph capture with workspace destroy/restore.** Captured graphs hold pointers to SymmBuffer. Destroying the buffer without resetting graphs leaves dangling pointers. Barrier, reset graphs, then destroy; restore before recapture.
- **P0: DP replay graph size mismatch feeding EP all-to-all.** DP ranks may replay different graph sizes; MoE token counts and MegaMoE token hint must still agree. Use padded counts or a uniform hint; test with heterogeneous DP batches.
- **P1: Uneven TP shard widths.** `_split_size` produces different N per rank at TP4/TP8. For uniform graph capture and load balance, prefer uniform padded widths; verify memory and accuracy with zero-padded columns.
- **P1: `N % 64` / `N % 128` alignment.** FlashInfer Humming requires `rows % 64 == 0` and `K % 128 == 0` for repack (`v41_mxfp4.py:312-395`); DeepGEMM MegaMoE requires intermediate `% 128 == 0`. Ensure padded widths satisfy the selected backend; do not pass 576 to a block-128 kernel.
- **P1: EPLB not supported for V4 FP4 EP.** `FusedMoEV4FP4` raises if `enable_eplb` with EP (`LMD/lmdeploy/pytorch/nn/moe/v4_fp4.py:471-472`). Keep this fail-closed or implement expert movement including transformed SF.

---

## Section 3: `DP8+EP8` NVLink HBM-Sharded Engram, DP-Aware Replay, SWA Prefix-Hit Rebuild, CUDA Graph Buckets

### (A) Verified Ground Truth from Code

**Engram current state**
- Engram layers are `[1, 14]`; tables are `layers.{id}.engram.embed.{weight,scale}` with per-layer ~91.55 GiB + 2.86 GiB (`LMD/lmdeploy/pytorch/models/deepseek_v41/engram_loader.py:1-16`; `LMD/lmdeploy/hf_configs/configuration_deepseek_v41.py:91`).
- GPU placement row-shards by `attn_tp` (`part = ceil(num_embeddings/world_size)`, `vocab_start = rank*part`) (`engram_loader.py:1192-1232`). `lookup` does `dist.all_reduce(out, group=tp_group)` in GPU mode (`engram.py:789-801`).
- CPU placement creates one shared `/dev/shm` file across the intra-node host CPU group, mmaps it, and optionally registers UVA (`engram_loader.py:1234-1404`; `engram.py:667-754`).
- Auto placement returns `cpu` when `attn_tp < 8` (`LMD/lmdeploy/pytorch/models/deepseek_v41/model.py:179-187`). Therefore `DP8+EP8` (`attn_tp=1`) uses `/dev/shm`, not HBM.
- There is no DP group or NVLink peer exchange in `LMD/lmdeploy/pytorch/distributed.py`.
- vLLM `EngramPeerExchange`: symmetric-memory `ids` `(max_tokens, num_layers, heads)` and `rows` `(max_tokens*dp_size, num_layers, heads//dp_size, dim+dim//32)` uint8 packed FP8+scale; static `id_ptrs`/`row_ptrs` int64 device tensors; Triton `_peer_lookup_kernel`; `id_handle.barrier()` and `row_handle.barrier()` (`VL/vllm/models/deepseek_v41/nvidia/ops/engram_peer.py:68-165`).
- vLLM `create()` requires SM100 family, group size 2/4/8, heads % world == 0, fully connected physical IDs; otherwise returns `None` (`engram_peer.py:119-139`).
- vLLM `_engram_dp_shard_size` limits sharding to node-local aligned DP groups; DP group is `_ENGRAM_DP` (`VL/vllm/distributed/parallel_state.py:2151-2172,2304-2350`).
- SGLang peer kernel uses pre-biased peer pointers and binary search over shard starts; world must be power of two; no NCCL (`SG/python/sglang/kernels/ops/communication/engram_gather_peer.py:18-66,148-192`).

**Decoder replay current state**
- `cut = max(args.kv_source_layer_ids)`; defaults `[2,8,14,20]`, so `cut=20` (`LMD/lmdeploy/pytorch/models/deepseek_v41/model.py:1447`; `configuration_deepseek_v41.py:90`).
- `_can_use_decoder_replay` requires `cut>0`, `n_layers > cut+1`, `window_size>0`, no Engram at/after cut, and all layers `cut..n-1` have `compress_ratio==1` and no Engram (`model.py:1965-1977`).
- `_build_decoder_replay_plan` returns `None` for decoding, `batch_dim != 1`, CUDA graph capture, R3, deterministic, target aux hidden states, `require_all_logits`/`has_logits_indices`, non-last chunk, prefix caching, MooncakeStoreConnector, `dp_meta`, microbatch, DCP>1, and low dropped-token counts (`model.py:1979-2049`).
- It keeps the last `window_size=128` rows per sequence, builds `kv_floor`, calls `V41AttentionMetadata.build_replay`, and at layer `cut` runs full `forward_kv` then trims (`model.py:2471-2507`). It scatters back with `index_copy_` (`model.py:2619-2622`).
- It has no DP agreement collective and no replay CUDA graph.
- vLLM DP replay: `_prepare_replay_batch` keeps tail `window`, includes `prompt_logprobs` and `enable_return_routed_experts` in `_keeps_rows_np`, keeps 1 row for dummy idle DP batches, and `_agree_across_dp` all-reduces `[needs_replay_batch, num_tokens]` on the DP CPU group; `dp_max_tokens` selects the largest graph; `DPMetadata.make` uses padded token counts (`VL/vllm/models/deepseek_v41/nvidia/model_state.py:558-702,827-840`).
- vLLM `DecoderReplayLayers` writes batch KV before the graph break, index-selects kept rows, runs replay layers, scatters back, and asserts no deferred MoE finalize for replay batches > window (`VL/vllm/models/deepseek_v41/nvidia/decoder_replay_layers.py:41-146`).
- vLLM replay CUDA graphs capture sizes bounded by `max_cudagraph_capture_size` and `max_num_seqs*window`, with static input buffers (`VL/vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py:29-121`).

**SWA/state prefix cache current state**
- State specs:
  - `v41_window_kv_fp8`: `(sliding_window=128, V4_PACKED_TOKEN_DIM=584)`, FP8 E4M3, all 40 layers.
  - `v41_compress_state_r2`: `(2,2,head_dim)` FP32, ratio-2 source layers.
  - `v41_engram_history`: `(engram_max_ngram_size-1=3,)` int32, layer 0.
  (`LMD/lmdeploy/pytorch/configurations/deepseek_v41.py:163-188`; `LMD/lmdeploy/pytorch/consts.py:59-66`).
- `StateCacheSpec` defaults `store_cacheable=True`, `prefix_checkpoint=True` (`LMD/lmdeploy/pytorch/config.py:623-626`).
- `prefix_cache_block_aligned=True`, `block_size=64`, `prefill_save_alignment=1024`, `prefix_cache_state_budget=0` by default (`configurations/deepseek_v41.py:103-122`; `LMD/lmdeploy/pytorch/config.py:195`).
- State cache copy: `copy_slots(src, dst, checkpoint_only=...)` coalesces ranges; `checkpoint_only=True` selects only `prefix_checkpoint` pools (`LMD/lmdeploy/pytorch/engine/cache_engine/state.py:86-105,259-292`).
- Agent restore/save calls `state_cache_engine.copy_slots(*state_restore_plan, checkpoint_only=True)` (`LMD/lmdeploy/pytorch/engine/model_agent/agent.py:273-295`).
- Prefix hits for SSM models only match published state checkpoints (`LMD/lmdeploy/pytorch/paging/block_trie/trie.py:445-480`); otherwise recompute from step 0.
- `zero_slots` exists but has no caller (`state.py:198-211`). Cold/excluded state is left untouched; the model must not read stale state at a prefix boundary (`state.py:261-264`).
- Ratio-2 prefill kernel reads `state[sid,:,0]` only when `start_pos` is odd (`LMD/lmdeploy/pytorch/kernels/cuda/v41_compressor.py:130-160`). Block-64 aligned checkpoints have even `start_pos`, so the stale read is avoided at aligned restores; any odd-boundary restore would read stale data.
- Engram history is overwritten by `EngramHasher._update_history_cache` and only read from `start_pos` history (`engram.py:242-259,451-495`).
- `flatten_v4_kv` runs before `pack_window_tokens_fp8` so chunked prefill sees prior ring contents (`LMD/lmdeploy/pytorch/backends/cuda/attention/v41.py:691-713`).
- `pack_window_tokens_fp8` writes per token by `(slot, pos)` into a ring of `window_size=128` (`LMD/lmdeploy/pytorch/kernels/cuda/v4_pack_window.py:23-90,92-150`).
- There is no `snapshot_window_slots_fp8` function in the current tree.
- vLLM with `swa_bounded_replay` does not prefix-cache the SWA window; on prefix hit it sets `replay_start = hit - window` and recomputes the last window tokens; compressor state is a circular buffer and is not prefix-cacheable; Engram hash state is stateless (`VL/vllm/v1/core/sched/scheduler.py:4133-4148`; `VL/vllm/v1/core/single_type_kv_cache_manager.py:1100-1140`; `VL/vllm/models/deepseek_v41/compressor.py:252-297`).

**CUDA graph buckets**
- Decode full graph key is a power-of-two block-table width bucket, minimum 256 blocks (16K tokens at block size 64), doubling (`LMD/lmdeploy/pytorch/models/deepseek_v41/model.py:1781-1829`).
- Under DP, `cur_blocks` uses `dp_meta.max_kv_seqlen` so all ranks pick the same key (`model.py:1808-1817`).
- Warmup variants pre-capture from 256 blocks doubling to `target_cap = min(cap, ceil(warmup_max_len/block_size))`; `warmup_max_len` defaults to 32768 via `LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN` (`model.py:1831-1861`; `LMD/lmdeploy/pytorch/envs.py:315`).
- With block size 64, default covers 16K and 32K; 64K/128K/256K buckets require raising the env to 262144, producing buckets 256, 512, 1024, 2048, 4096.
- Graph key includes `(block_bucket,)`; `make_buffers_cudagraph` caps `graph_meta.num_blocks` to the bucket; `fill_buffers_cudagraph` raises if block offsets exceed bucket capacity (`model.py:1893-1963`).
- Indexer score buffer is capped at `V41_INDEX_MAX_SCORE_BYTES = 256 MiB` only for schedule metadata in the eager/chunked path (`LMD/lmdeploy/pytorch/kernels/cuda/v41_indexer.py:54`; `v41.py:229-249`).
- `extra_k_cache` page block size is `window_size=128`, fixed by the ring shape, not the block bucket (`v41.py:593`; FlashMLA interface).

### (B) Concrete Recommended Design

**1. DP8 NVLink HBM-sharded Engram**
- Use a node-local DP group (size 8) as the Engram shard group, not `attn_tp`. In `DP8+EP8`, `attn_tp=1`, so the DP group is the only group spanning all 8 ranks.
- Per layer, shard the embedding table rows evenly across 8 ranks: `part = ceil(num_embeddings / 8)`, `vocab_start = rank * part`, `vocab_end = min(vocab_start + part, num_embeddings)`. Each rank holds its shard in HBM, packed FP8 weight bytes and E8M0 scale bytes. At 2 layers, total ~188.8 GiB / 8 = ~23.6 GiB/GPU.
- Allocate symmetric buffers:
  - `ids`: `(max_tokens, num_layers, heads)` int64/int32, one slot per DP rank.
  - `rows`: `(max_tokens * dp_size, num_layers, heads // dp_size, dim + dim // 32)` uint8, one row block per DP rank, packed FP8+E8M0.
  - `metadata`: static per-rank/per-layer `(weight_ptr, scale_ptr, vocab_start, vocab_end)`.
- At init, use `torch.distributed._symmetric_memory.rendezvous` for `ids` and `rows`, extract `buffer_ptrs`, and build static int64 pointer tensors. If `torch.distributed._symmetric_memory` is unavailable on SM90/H200 in the runtime, fall back to CUDA IPC (`cudaIpcGetMemHandle`/`cudaIpcOpenMemHandle`) with the same static pointer table. Do not use `/dev/shm` when NVLink P2P is available.
- Kernel:
  - Each rank writes its local token hash IDs into its own `ids` slice and fills unused slots with `-1`.
  - Barrier on `ids`.
  - Launch a Triton peer lookup kernel: each rank reads every peer’s `ids` slice via `id_ptrs[peer]`, checks whether each global ID falls in its local `[vocab_start, vocab_end)`, gathers the packed FP8+scale row from local HBM, and writes it into the peer’s `rows` buffer at the peer’s row offset.
  - Barrier on `rows`.
  - Downstream dequantizes the local `rows` buffer to BF16 and adds to the hidden stream.
- This matches vLLM’s architecture (`engram_peer.py:68-165`) but must be validated on SM90. The vLLM `create()` SM100 gate is likely an implementation restriction, not a hardware requirement of the Triton kernel; still, test `torch.distributed._symmetric_memory` on H200 with 8 ranks and NVLink.
- Topology guards:
  - World size power of two (2/4/8), `heads % world == 0`, all ranks in one NVLink domain. If not, fall back to the current TP-sharded/CPU path.
  - For multi-node, do not shard across nodes; use node-local DP groups or full copy/`/dev/shm` fallback.
- CUDA graph: the symmetric buffer addresses and pointer tables are static, so capture is safe. Allocate buffers before capture; do not reallocate on wakeup without recapturing graphs.
- Sleep/wakeup:
  - On sleep(2), after all ranks finish Engram lookups, barrier and destroy/unmap symmetric buffers and pointer tensors. On wakeup, recreate and re-exchange metadata before graph capture.
  - Do not leave stale peer pointers in captured graphs.
- Online update:
  - Engram is frozen by default (`_engram_frozen_enabled`). If online updates are enabled, update all shards consistently, barrier, and publish new metadata. Reject updates during sleep(1) as current code does (`LMD/lmdeploy/pytorch/models/deepseek_v41/engram.py:1019-1136`).
  - The current `load_online_embed_tensor` uses a shared-memory group and consensus; extend it to the DP shard group and ensure every rank sees the same update or fails closed.

**2. DP-aware `cut=20` decoder replay**
- Enable replay under DP only with a cross-DP agreement step each prefill step:
  - Each rank computes local `kept_rows` (last 128 per sequence) and `total_kept`.
  - All-reduce a small int32 tensor `[needs_replay, max_kept_tokens]` on the DP CPU group, similar to vLLM `_agree_across_dp` (`model_state.py:827-840`).
  - If any rank needs replay, all ranks enter replay or all skip; never let some ranks run replay while others run full prefill, because MoE EP all-to-all and MegaMoE `BLOCK_M` require agreement.
  - Pad all ranks’ replay token counts to the agreed `num_padded` (e.g., max across ranks) for EP dispatch. For MegaMoE, pass the agreed `num_tokens_for_block_m`; for DeepEP, pass padded token counts in `DPMetadata`.
- Keep the `cut=20` static check: layers `cut..n-1` must be ratio 1 and have no Engram. Engram layers `[1,14]` are below cut, so they are unaffected.
- **Aux hidden states `[37,38,39]` (Stack-2 critical):**
  - Current LMDeploy disables replay when target aux hidden states are requested (`model.py:1995`). For DSpark, aux hidden at layers 37/38/39 is required for `main_proj`.
  - Layers 37/38/39 are after `cut=20`, so replay computes them only for the kept last-128 rows. That is sufficient for DSpark’s 128-token draft window if draft context KV only needs the last 128 target hidden states. However, the draft context materialization and `main_proj` must use the same kept-row mapping and scatter/compact semantics as replay, not the full prefill batch.
  - If draft context KV is built for all prefill tokens and later trimmed to the window, replay would drop earlier tokens and produce a different draft window. Either:
    - capture late aux hidden from replay kept rows and build draft context only for those rows, or
    - disable replay when DSpark is active if the draft context path requires full-batch aux hidden.
  - Recommended: implement vLLM-style late aux capture from replay layers and align DSpark context materialization to the kept rows. Add a test comparing prefix-hit/prefill draft context with and without replay.
- Replay CUDA graph:
  - LMDeploy currently rejects capture during replay. vLLM has a replay graph manager with static input buffers and capture sizes up to `max_num_seqs * window`. For SM90, implement only if profiling shows replay overhead matters; otherwise eager replay of 128-row layers is already bounded. If implemented, graph key must include kept token bucket and DP padded token count.
  - Replay batch must not use deferred MoE finalize; vLLM asserts this (`decoder_replay_layers.py:113-116`). LMDeploy’s `pending_post` deferred mHC must be flushed at the replay cut boundary before trimming; the current code does flush `pending_post` at `lid == replay_cut` (`model.py:2471-2507`). Keep that.
- R3 (`enable_return_routed_experts`) must force all rows kept, as vLLM does (`model_state.py:346-356`). Current LMDeploy disables replay for R3; keep disabled or implement all-rows-kept mode.
- Prefix caching and replay: current LMDeploy disables replay when prefix caching is enabled. With prefix checkpoints, replay of the last 128 tokens may be redundant if the ring is restored; choose one mechanism to avoid double work and inconsistent state. Recommended: if a valid prefix state checkpoint restores the window ring and compressor state, skip replay; if not, replay the last 128 tokens. Document the decision per request.

**3. 128-token SWA prefix-hit rebuild and snapshot ordering**
- Decide between two mechanisms:
  - **State-checkpoint restore:** store the 128-row window ring (`v41_window_kv_fp8`), `v41_compress_state_r2`, and `v41_engram_history` at block-aligned checkpoints. On a hit at the exact checkpoint step, restore via `copy_slots(checkpoint_only=True)`. This is cheap but requires `prefix_cache_state_budget > 0`, valid checkpoints, and all state pools to be checkpointed.
  - **Replay rebuild:** like vLLM, do not prefix-cache the SWA ring; on a prefix hit, rewind `replay_start = hit - 128`, recompute the last 128 tokens through the target model, and rebuild the ring/compressor state. This avoids storing large state but costs a 128-token prefill and requires target KV at `hit-128`.
- For LMDeploy V4.1, the state-cache path already exists and is block-aligned. Recommended hybrid:
  - If a published state checkpoint exists at the hit step and all state pools are valid, restore it.
  - Otherwise, replay the last 128 tokens from the previous valid checkpoint/KV boundary and rebuild the ring, ratio-2 state, and Engram history.
  - Never use a checkpoint whose `prefix_cache_state_budget` is 0; allocate checkpoint slots explicitly for V4.1.
- **Snapshot before pack (P0):**
  - `pack_window_tokens_fp8` writes the new chunk’s tokens into the 128-row ring. For a prefill chunk longer than 128 tokens, the final ring contains only the last 128 tokens of the chunk. Any checkpoint boundary inside the chunk would need a ring state that is overwritten by later tokens.
  - Add `snapshot_window_slots_fp8` that, before `pack_window_tokens_fp8`, copies the ring rows that correspond to each checkpoint boundary (or the rows that will be overwritten) into the checkpoint state buffer. Alternatively, split the pack at checkpoint boundaries and snapshot after each sub-pack.
  - Ordering must be: `flatten_v4_kv` (reads prior ring) -> `snapshot_window_slots_fp8` (captures boundary state) -> `pack_window_tokens_fp8` (writes new tokens) -> compressor state update -> publish checkpoint.
  - Also snapshot `v41_compress_state_r2` and `v41_engram_history` at the same boundary; these are small but must be consistent with the ring.
- Cold state slots:
  - `zero_slots` has no caller. If a restored checkpoint does not include a state pool (e.g., `prefix_checkpoint=False`), the model must not read stale contents. For V4.1, all three state specs should be `prefix_checkpoint=True` and saved/restored together.
  - Ratio-2 prefill reads `state[sid,:,0]` only at odd `start_pos`. Block-64 checkpoints are even, so aligned restores are safe. Add an assertion that any restored ratio-2 state boundary is even; if an odd boundary is ever allowed, zero or rebuild the r2 state.
- `prefix_cache_state_budget`: default 0 means no checkpoint slots, so `_match_state_checkpoint_prefix` will never find a published checkpoint. Set a nonzero budget sized for the number of concurrent checkpoints; otherwise prefix hits fall back to full recompute.
- Engram history: `v41_engram_history` is only 3 int32 per request, but it is required for exact hash computation at the prefix boundary. Save/restore it with the checkpoint; do not leave it stale.

**4. `{16K..256K}` CUDA graph buckets**
- Use block-table width buckets `{256, 512, 1024, 2048, 4096}` blocks at block size 64, corresponding to 16K, 32K, 64K, 128K, 256K tokens. Keep the existing power-of-two rule and minimum 256.
- Set `LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN=262144` on `rjob-dev-2` for 256K workloads; otherwise only 16K/32K graphs are captured and 64K+ falls back to eager.
- Do not capture every `(batch_size_bucket, block_bucket)` combination blindly. Capture only combinations required by the workload matrix:
  - `C=1,8,32,64` at 8K/32K.
  - `C=32,64` at 256K.
  - Dynamic 8-turn workload uses decode batches up to `C` and block widths up to the maximum context.
- Graph key must include `(block_bucket, batch_bucket)` and, for Stack-2, packed verification shape. DP ranks must select the same block bucket for a step; current code uses `dp_meta.max_kv_seqlen` (`model.py:1808-1817`). Preserve that.
- Memory/capture cost:
  - `make_buffers_cudagraph` allocates buffers sized to the bucket’s `num_blocks`; a 4096-block bucket is much larger than a 256-block bucket. Measure aggregate capture memory and capture time.
  - Indexer score buffers `(n_rows, max_k_seqlen)` FP32 scale with bucket width. `V41_INDEX_MAX_SCORE_BYTES=256 MiB` only gates schedule metadata in the eager/chunked path; inside a graph the shape is fixed. Compute worst-case `max_batch_rows * max_k_seqlen * 4` per indexer layer and ensure it fits.
  - Candidate blocks `candidate_topk_blocks=2048`, `candidate_block_size=8` -> up to 16384 candidates; score buffers are `(rows, 16384)` FP32. Check with `C=64`.
- Prefill piecewise graphs are token buckets, separate from decode block buckets. Keep them separate; do not mix block-width keys into piecewise token buckets.
- If 256K capture is too expensive, use a two-tier strategy: capture decode graphs up to 128K, and use eager or a smaller batch-size graph for 256K. Do not silently capture a 256K graph for all batch sizes.

### (C) P0/P1 Pitfalls & Mandatory Guardrails

- **P0: DP8 Engram still using `attn_tp` sharding or `/dev/shm`.** Current auto placement picks CPU for `attn_tp < 8` (`model.py:179-187`). Add an explicit DP shard group and assert `placement == 'gpu'` and `/dev/shm` usage == 0 for the target topology.
- **P0: Peer buffer lifetime vs CUDA graphs.** Symmetric buffers and pointer tables must be allocated before graph capture and must not be destroyed while graphs hold pointers. Barrier and reset graphs before destroy/restore.
- **P0: Engram lookup correctness with `-1` padding.** The peer kernel must skip `-1` IDs and never write to peer row slots for padded tokens. Test `max_tokens` padding and variable DP batch sizes.
- **P0: DP replay deadlock.** If one DP rank runs replay and another does not, MoE EP all-to-all token counts and MegaMoE `BLOCK_M` diverge. Add a cross-DP agreement collective and pad all ranks to the same token count. Test heterogeneous DP batches, dummy idle ranks, and mixed prefill/decode.
- **P0: Replay and aux hidden `[37,38,39]`.** Current replay is disabled when aux hidden is requested (`model.py:1995`). Stack-2 DSpark needs aux hidden; either implement late aux capture from replay layers and align DSpark context rows, or disable replay when DSpark is active. Do not silently drop aux hidden for kept rows.
- **P0: `snapshot_window_slots_fp8` after `pack_window_tokens_fp8`.** If pack runs first, intermediate checkpoint ring states contain future tokens. Snapshot must run before pack and before any ring overwrite. Test a 1024-token prefill with a checkpoint at 512.
- **P0: `prefix_cache_state_budget=0`.** No checkpoint slots are available, so state prefix hits cannot occur. Set a nonzero budget or implement replay rebuild; do not assume the current default supports prefix hits.
- **P0: Cold/stale state on restore.** `zero_slots` is unused. If a state pool is not checkpointed, the model can read stale state at a prefix boundary. Mark all V4.1 state specs `prefix_checkpoint=True` and restore them together; assert even ratio-2 boundaries.
- **P0: Draft context KV on prefix hit.** The draft SWA cache is not part of the target prefix checkpoint. If a prefix hit restores the target window but leaves the draft window cold, draft acceptance drops or proposals are wrong. Store draft context KV in the checkpoint or rebuild it from target aux hidden of the last 128 prefix tokens. SGLang explicitly treats a ring as holding no prefix and sets `swa_valid_from=prefix_lens` (`SG/python/sglang/srt/speculative/dspark_worker_v2.py:810-814,1094-1111`); do not copy that behavior if the product requires prefix-hit acceptance parity.
- **P1: 256K graph bucket capture memory.** Raising `LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN` captures all buckets up to 4096 blocks for every batch size. Budget capture memory and time; avoid capturing unused `(batch, block)` pairs.
- **P1: DP bucket key agreement.** If one rank’s `dp_meta.max_kv_seqlen` is unset during warmup or differs, ranks can select different graph keys. Preserve the current DP-aware `cur_blocks` and add an assertion.
- **P1: Engram online update during sleep.** Current code rejects offloaded updates during sleep(1). With DP sharding, add a consensus check across the DP group; do not let one rank update its shard while others sleep.

---

## Section 4: Unpadded `h_q in {8,16,32,64}` SM90 Sparse MLA Decode & Multi-Token Verify

### (A) Verified Ground Truth from Code

**LMDeploy current path**
- `_pad_query_heads` pads `h_q < 64` to 64 and `h_q < 128` to 128; only 64 and 128 are accepted unchanged (`LMD/lmdeploy/pytorch/backends/cuda/attention/v41.py:456-466`). It also zero-pads `attn_sink` to the padded head count (`v41.py:479-503`).
- TP8 `h_q=8` -> 64 (8x padding), TP4 `h_q=16` -> 64 (4x), DP8 `h_q=64` -> 64 (no pad).
- Decode path reshapes query to `(bsz, 1, num_heads, head_dim)` and hardcodes `max_q_seqlen=1` for decoding (`v41.py:110-113,583`). It does **not** support `s_q=1..6` on the decode path.
- Multi-token queries use the prefill path `flash_mla_sparse_fwd(q_flat, flat_kv, topk_indices, sm_scale, attn_sink, topk_length)` (`v41.py:733-741`). `q_flat` is still head-padded to 64/128.
- Decode call: `flash_mla_with_kvcache(padded_q, k_cache=..., block_table=None, cache_seqlens=None, head_dim_v=512, tile_scheduler_metadata=sched_meta, softmax_scale=scale, causal=False, is_fp8_kvcache=True, indices=..., attn_sink=padded_sink, extra_k_cache=window_state_fp8.unsqueeze(2), extra_indices_in_kvcache=decode_window.indices, topk_length=..., extra_topk_length=decode_window.topk_length)` (`v41.py:639-655`).
- `extra_k_cache` is the ring state `[num_slots, 128, 1, 584]`; FlashMLA derives `extra_k_page_block_size = extra_k_cache.shape[1] = 128` (`v41.py:593`).
- `decode_window.indices` are pre-offset to index the global ring directly: `delta = (slot_safe - batch_idx) * window_size`, `window_indices = where(indices >= 0, indices + delta, indices)` (`v41.py:271-277`). Padded rows (`slot < 0`) get `topk_length=1` and `disabled_indices=-1`/`disabled_topk_length=1` (`LMD/lmdeploy/pytorch/kernels/cuda/v4_sparse_indices.py:38-49,54-101`).
- For ratio 0 layers, `k_cache = extra_k_cache`, `indices_in_kvcache = decode_window.disabled_indices`, `topk_length = decode_window.disabled_topk_length` (0 for active rows, 1 for padded) (`v41.py:627-630`).
- For ratio 1/2, `entries_per_block = block_size // ratio` = 64/32; `build_decode_compressed_sparse_indices` maps logical top-k to physical indices and pads invalid with `-1` (`v4_sparse_indices.py:104-154`). `topk_length = where(is_padded, 1, index_out.topk_length)` (`v41.py:608-614`).
- 584-byte layout: `V4_FLASHMLA_D_NOPE=448`, `V4_FLASHMLA_D_ROPE=64`, `V4_FLASHMLA_TILE_SIZE=64`, `V4_FLASHMLA_NUM_TILES=7`, `V4_PACKED_TOKEN_DIM=448+2*64+7+1=584` (`LMD/lmdeploy/pytorch/consts.py:8-14`). Per slot: `window_size*576` data bytes (`448 E4M3 + 64 BF16 RoPE`) followed by `window_size*8` scale bytes (`7 E8M0 + 1 pad`) (`LMD/lmdeploy/pytorch/kernels/cuda/v4_pack_window.py:3-7,122-141`).
- Inverse RoPE: after attention, `_apply_rotary_single_inplace(..., out[..., -64:], cos, neg_sin)` before `wo_a` (`model.py:856-861`).
- `attn_sink` is FP32, forced contiguous (`v41.py:755-758`). FlashMLA semantics: output scaled by `exp(lse)/(exp(lse)+exp(sink))`; `+inf` sink yields 0.

**vLLM SM90/Hopper design**
- `VL/vllm/models/deepseek_v41/nvidia/specialized_decode/hopper/attention.py:79-122` calls `sparse_mla(q[:, :heads], swa_cache, swa_indices, swa_lens, kv_cache, compressed_indices, compressed_lens, attn_sink[:heads], scale, None, None, output[:, :heads], v4_records=True)`.
- `ampere/sparse_mla.py` supports unpadded heads: `HEADS=16`, `head_rows in (8,16)`, `head_rows = 8 if heads <= 8 else 16`, `head_groups = ceil(heads/head_rows)`. h_q=8 uses 8-head CTAs; 16/32/64 use 16-head CTAs with 1/2/4 groups (`ampere/sparse_mla.py:86-96,153-172,1039-1063`).
- `v4_records=True`: reads 584-byte V4 records from both SWA and compressed caches: 576 value bytes (448 E4M3 dims + 64 BF16 RoPE dims) then 8 scale bytes (7 used); output keeps dims 448-511 rotated because the caller applies inverse RoPE in the output projection (`ampere/sparse_mla.py:35-41,91-95,1017-1030`).
- Sink semantics: `softmax([q.k*scale] + [sink])`, sink adds `exp(sink)` to denominator only (`ampere/sparse_mla.py:5-12`).
- Multi-token support: kernel processes a `tokens` dimension; each query token has its own key list (`swa_indices`, `swa_lens`, `compressed_indices`, `compressed_lens`). There is no `s_q=1` restriction. It supports any token count and per-token variable lengths (`ampere/sparse_mla.py:977-1076`).
- vLLM specialized decode overall is GB300 SM103/TP4-only (`VL/vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py:82-140`), but its Hopper attention path uses the SM80 CuTe DSL sparse MLA kernel on SM90; the SM100-only parts are the swap-AB/sparse MLA cute kernels, not this Hopper path.
- vLLM swap-AB (SM100) supports heads in (16,32), one token per cluster row, `_SWAPAB_MAX_TOKENS=16`; it is not SM90 (`VL/vllm/models/deepseek_v41/nvidia/ops/swapab_decode_attn.py:53-61,482-492,1249-1262`).
- vLLM `sparse_mla_cute.py` (SM100 TRTLLM-gen) requires `query.shape[1:] == (16,512)` and `0 < tokens <= max_tokens` (`VL/vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py:100-104,1457-1459,1499`). Not SM90.

**Boundary fusions**
- `shifted_mhc_post_proj_norm` fuses post update, projection, norm, sinkhorn; `can_use_shifted_mhc_5120` requires `1 <= tokens <= 128`, hc=4, dim=5120, sinkhorn=20, BF16, SM90+ (`LMD/lmdeploy/pytorch/kernels/cuda/hc_shifted_5120.py:8-59`).
- LMDeploy defers mHC post as `pending_post` and flushes it at Engram layers, replay cut, or end (`model.py:2447-2464,2471-2477,2539-2554,2613-2614`).
- Aux hidden layers `[37,38,39]` are defined in `LMD/lmdeploy/hf_configs/configuration_deepseek_v41.py:93`. Replay is disabled when aux hidden is requested (`model.py:1446,1995`).
- Engram layers `[1,14]`; injection occurs after flushing `pending_post` and before the block (`model.py:2450-2465`). vLLM has the same ordering (`VL/vllm/models/deepseek_v41/nvidia/model.py:678-699`).
- `flatten_v4_kv` must run before `pack_window_tokens_fp8` (`v41.py:691-713`).
- There is no `snapshot_window_slots_fp8` in the current tree. For multi-token verify, writing verify KV into the ring before acceptance would corrupt state; a snapshot/rollback is required.

### (B) Concrete Recommended Design

**1. Dispatch split by topology and head count**

| Topology | `h_q` | Decode (`s_q=1`) | Verify (`s_q=1..6`) |
|---|---|---|---|
| `DP8+EP8` | 64 | Native FlashMLA `flash_mla_with_kvcache` with `h_q=64`, no padding. | `flash_mla_sparse_fwd` with `h_q=64`, per-token top-k; or specialized kernel if it benchmarks faster. |
| `TP4+EP4` | 16 | Specialized unpadded SM90 sparse MLA kernel (`head_rows=16`). | Same kernel, flatten verify tokens with per-token causal key lists. |
| `TP8 (EP=1)` | 8 | Specialized kernel (`head_rows=8`). | Same kernel, flatten verify tokens. |
| `TP8+EP8` | 8 (attention TP) | Specialized kernel (`head_rows=8`). | Same kernel. |
| `TP2` | 32 | Specialized kernel (`head_rows=16`, 2 head groups). | Same kernel. |
| `TP1` | 64 | Native FlashMLA or specialized (4 head groups). | Native sparse fwd or specialized. |

- Keep native FlashMLA for `h_q=64` because it uses FP8 tensor cores and is already tuned; use the specialized CuTe DSL kernel for `h_q <= 32` where padding to 64 wastes 2x-8x work and memory bandwidth.
- For `h_q=8/16/32`, the specialized kernel must not pad query heads, must not allocate padded `attn_sink`, and must not run FlashMLA’s padded-head scheduler. Use `head_rows=8` for `h_q<=8`, `head_rows=16` for `h_q=16/32/64` with `head_groups=ceil(h_q/head_rows)`.

**2. Multi-token verify semantics**
- Flatten all verify query tokens into a `tokens` dimension. Each token row has:
  - Its own query `q[token, head, 512]` (RoPE applied).
  - Its own SWA key list: ring window indices + verify-block KV indices up to the causal position.
  - Its own compressed key list: indexer top-k for that token, mapped to compressed cache slots.
  - Its own `swa_len`, `compressed_len`, and `attn_sink[head]`.
- Target verify is causal: query token `i` attends to verify tokens `0..i` (plus prefix window and compressed keys). Draft verify is bidirectional: every draft query attends to all `block_size` draft rows. Do not use one shared key list for all verify tokens if the target is causal; either pass per-token lists or add a causal mask flag to the kernel.
- For padded query rows (fewer drafts than graph width), set `swa_len=0`, `compressed_len=0`, and make the kernel output zeros for that token. Do not use FlashMLA’s `topk_length=1` dummy convention unless the specialized kernel explicitly supports it; a length-0 row is cleaner and avoids reading a dummy slot.
- `-1` indices: the kernel must treat any index `< 0` as invalid and stop at the per-token length. Do not rely on `topk_length` alone if indices can be `-1` within the active range.
- `attn_sink`: pass FP32 per head; if a head is padded (not needed in specialized kernel), zero sink. Sink `+inf` must produce zero output, matching FlashMLA.
- Inverse RoPE: either keep the kernel’s output RoPE dims rotated and apply inverse RoPE before `wo_a` as current LMDeploy does, or fuse inverse RoPE into the kernel exactly like `ampere/sparse_mla.py:38-41`. Do not apply inverse RoPE twice. For the specialized kernel, recommend `inverse_rope=False` and keep the existing `_apply_rotary_single_inplace` before `wo_a` to minimize behavioral changes.

**3. 584-byte record handling**
- The specialized kernel must read both SWA and compressed caches in the same 584-byte layout:
  - Per token/page: 576 value bytes = 448 E4M3 NoPE dims + 64 BF16 RoPE dims (128 bytes), then 8 scale bytes = 7 E8M0 scales + 1 pad.
  - The scale bytes are at `value_base + page_size * 576`, not interleaved per token. The kernel must compute the page/slot offset correctly for both the ring cache (`window_size=128`) and compressed block cache (`entries_per_block=64/32`).
- The current `v4_pack_window.py` packs per slot as `[window_size*576 data | window_size*8 scales]` (`v4_pack_window.py:3-7`). The specialized kernel must match this exactly; do not assume a per-row 584-byte contiguous record. vLLM’s `V4_RECORD=584`, `V4_VALUES=576`, `V4_SCALES=8`, `V4_FP8_DIMS=448` constants are the contract (`ampere/sparse_mla.py:91-95`).
- For compressed cache, the block cache shape is `(entries_per_block, 584)` per block; the kernel must use the same 576+8 split within each block.

**4. Indexer/compressor and verify rollback**
- For multi-token verify, the target model computes KV for all verify tokens before rejection. This includes:
  - Window ring writes via `pack_window_tokens_fp8`.
  - Compressed KV writes via compressor for ratio 1/2.
  - Ratio-2 ring state updates (`v41_compress_state_r2`).
  - Indexer key writes (`write_k`).
  - Engram history updates from input IDs.
- All of these must be rolled back for rejected tokens. Add a transaction:
  - Snapshot the ring rows that will be overwritten by the verify block (all layers), the ratio-2 state, and Engram history before forward.
  - Run verify forward.
  - After rejection sampling determines accepted length, restore rejected suffix rows and state; commit accepted rows.
  - For ring wrap-around, snapshot by absolute position mapping, not just contiguous slots.
- Do not write verify KV directly into the persistent ring without a snapshot. The existing decode path writes one token per request and has no rejection; multi-token verify introduces the first need for rollback.
- For draft verify, the draft model’s own SWA cache must also be rolled back or use a separate scratch region. See Section 5.

**5. Boundary fusions ordering**
- `aux_hidden_states [37,38,39]`:
  - Reference DSpark captures `h.mean(dim=2)` (mean over 4 hC copies) **before** layer `i` (`meta/inference/model.py:1262-1269`).
  - LMDeploy’s `pending_post` defers the previous FFN post-expand. Before reading `h` for aux at layer 37/38/39, flush `pending_post` via `post_expand` so `h` includes the previous layer’s FFN output. If you capture aux from the unflushed `h`, you capture the residual before the previous FFN, which is wrong.
  - If using `shifted_mhc_post_proj_norm` with a side stream or fused boundary, aux hidden must be an explicit output of the boundary kernel at layer entry, or computed after the flush. Do not read `h` in the middle of a fused boundary.
  - Preserve target layer order `[37,38,39]` and concatenate along the feature dimension to `[T, 15360]` for `main_proj`.
- Engram L1/L14:
  - Flush `pending_post` before Engram injection, as current code does (`model.py:2450-2464`).
  - Inject Engram output into the full hC stream before the block’s pre-mix; do not move injection after the block’s attention or compressor.
  - Engram layer 14 is also a `kv_source` layer with ratio 2 (`_DEFAULT_KV_SOURCE_LAYER_IDS=[2,8,14,20]`). The compressor must see the post-Engram hidden, not the pre-Engram hidden.
- `snapshot_window_slots_fp8` before `pack_window_tokens_fp8`:
  - Prefill checkpoint: snapshot ring state at every checkpoint boundary inside a chunk before pack overwrites it.
  - Verify: snapshot ring rows that verify tokens will overwrite before pack, and restore rejected suffix after sampling.
  - Ordering: `flatten_v4_kv` (reads prior ring) -> `snapshot_window_slots_fp8` -> `pack_window_tokens_fp8` -> attention. Do not reorder `pack` before `flatten`; current code correctly flattens first (`v41.py:691-713`).
- Compressor/indexer ordering:
  - For ratio >0, compressor writes compressed KV and indexer `write_k` writes index keys before attention. For verify, these writes must be inside the transaction snapshot.
  - `shared_state.candidate_blocks` is shared across layers; candidate source layer produces blocks for later layers. In a verify step with multiple tokens, candidate blocks must be computed for the verify batch and rolled back if rejected. Do not let a rejected verify step mutate shared candidate state for the next step.

### (C) P0/P1 Pitfalls & Mandatory Guardrails

- **P0: Padding `h_q` to 64 for TP8/TP4.** It wastes 4x-8x query/sink/FlashMLA work and can change scheduler plans. Add an explicit dispatch that uses the unpadded kernel for `h_q <= 32`.
- **P0: `s_q=1` assumption on decode path.** `flash_mla_with_kvcache` decode path reshapes to `(bsz,1,H,D)` and sets `max_q_seqlen=1`. Multi-token verify must use a separate path; do not pass `s_q>1` into the decode wrapper.
- **P0: Causal mask mismatch on verify.** Target verify is causal; draft verify is bidirectional. A single shared key list or a missing causal mask silently changes acceptance. Encode causality in per-token key lists or an explicit flag.
- **P0: `-1`/zero-length handling.** Padded rows must not read `-1` slots or divide by zero. Output zeros for `len==0`; stop at length; do not rely on FlashMLA’s dummy-index convention.
- **P0: 584-byte layout misinterpretation.** The layout is per page `[values | scales]`, not per-row `[value | scale]`. A kernel that reads 584 bytes contiguously per token will read scales as data. Test both ring and compressed caches.
- **P0: Verify KV mutating persistent ring/compressor state before acceptance.** Snapshot and rollback window ring, ratio-2 state, indexer keys, and Engram history. Without rollback, rejected tokens corrupt future decode.
- **P0: Aux hidden capture before flushing `pending_post`.** It captures the wrong residual. Flush at layer 37/38/39 entry or make aux an explicit boundary output.
- **P0: Snapshot after `pack_window_tokens_fp8`.** Intermediate prefix checkpoints contain future tokens. Snapshot before pack.
- **P0: Inverse RoPE twice or not at all.** The specialized kernel may leave RoPE dims rotated; if so, apply inverse RoPE once before `wo_a`. Do not fuse inverse RoPE and also call `_apply_rotary_single_inplace`.
- **P1: `attn_sink` dtype/layout.** Must be FP32 contiguous; `+inf` semantics must match FlashMLA. Zero-padding sink only if heads are padded; unpadded kernel should use exact `h_q`.
- **P1: FlashMLA scheduler metadata consistency.** `get_mla_metadata` plans depend on `b/s_q/h_q/page_block_size`. If `h_q` changes between padded and unpadded paths, do not reuse a cached scheduler metadata built for another `h_q`. Cache per `(ratio, h_q, s_q, page_block_size)`.
- **P1: Candidate/indexer buffer width for verify.** `index_out.indices_in_kvcache` is `[T, topk]`; decode builder currently expects `[B,1,topk]`. Extend the builder or use the prefill builder for `s_q>1`; do not reshape incorrectly.
- **P1: DP8 native FlashMLA vs TP8 specialized output layout.** Both must return the same `[tokens, h_q, 512]` layout and inverse-RoPE state before `wo_a`. Add a numerical parity test between padded FlashMLA and the specialized kernel on identical inputs.

---

## Section 5: Stack-2 Bundled V4.1 DSpark, Confidence-Gated AV, Compact 128+6 Draft Ring, Prefix Cache

### (A) Verified Ground Truth from Code

**DSpark reference**
- `main_x = main_norm(main_proj(concat(aux_hidden[37,38,39])))`; `main_proj` is `15360 -> 5120` (`meta/inference/model.py:1103-1117,1244-1275`; `VL/vllm/models/deepseek_v41/nvidia/dspark.py:190-195`).
- Draft context KV: `context_wkv_proj(main_x)` produces `head_dim` per draft layer; each layer applies `kv_norm`, RoPE, FP8 quant, and inserts into that draft layer’s SWA cache (`VL/vllm/models/deepseek_v41/nvidia/dspark.py:197-229,289-312`).
- Draft query width: `draft_query_len = num_speculative_tokens if sample_from_anchor else verify_block_len`; `verify_block_len = num_spec + 1` (`LMD/lmdeploy/pytorch/spec_decode/dspark_utils.py:159-168`; `VL/vllm/models/deepseek_v41/nvidia/dspark.py` config).
- Draft attention indices: `[0..min(win, start_pos+1))` plus `window_size + [0..block_size-1]`; every draft query sees the window and all draft block rows (bidirectional) (`meta/inference/model.py:1022-1031`).
- Draft attention uses `sparse_attn(q, kv, attn_sink, topk_idxs, scale)`, inverse RoPE, grouped `wo_a`, `wo_b` (`meta/inference/model.py:1034-1077`).
- `confidence_head` is `Linear(dim + markov_rank, 1, dtype=float32)`, input `[hidden, markov_embed]`, returns raw logit; sigmoid is applied by the consumer (`meta/inference/model.py:1092-1100,1140-1159`; `VL/vllm/models/deepseek_v41/nvidia/dspark.py:517-522`). For V4.1, `dim + markov_rank = 5120 + 256 = 5376`, matching `[1,5376]`.
- `forward_head`: `x = hc_pre(x, pre_mix)`; base logits `head(norm(x))`; sequential Markov loop `logits_bias, markov_embed = markov_head(output_ids[:,i])`; sample next token; `confidence = confidence_head(x, stacked_markov_embed)` (`meta/inference/model.py:1140-1159`). Confidence input is the pre-norm hidden after hc collapse, not `norm(x)`.
- Draft `mtp.0..2`: stage 0 has `main_proj` and `main_norm`; last stage has `norm`, `markov_head`, `confidence_head`; draft layers are full decoder blocks with `compress_ratio=0` (`meta/inference/model.py:1103-1121`; `VL/vllm/models/deepseek_v41/nvidia/dspark.py:141-185`).
- Draft expert config is separate from target: `dspark_n_routed_experts`, `dspark_n_activated_experts` (PLAN config: 128 experts, top-3; target 256, top-6) (`/home/daixu/GLM5.3-flash/ds-v41-flash-work/PLAN_C11_DSPARK.md:15-26`; `VL/vllm/models/deepseek_v41/nvidia/dspark.py:537-551`).

**LMDeploy current spec_decode**
- Bundled DSpark is unsupported: `SpecDecodeConfig.from_config` raises for `method=='dspark' and not model` (`LMD/lmdeploy/pytorch/spec_decode/config.py:1035-1038`); `_reject_v4` rejects DeepSeek-V4 (`dspark_utils.py:36-40`).
- `DSparkConfig` has `target_layer_ids`, `mask_token_id`, `sample_from_anchor`, `draft_query_len`, `verify_block_len`, `checkpoint_block_capacity`, `draft_vocab_size`, `markov_rank`, `markov_head_type`, `enable_confidence_head`, `confidence_head_with_markov`, `dynamic_verify_policy='fixed'` (`LMD/lmdeploy/pytorch/config.py:990-1006`).
- `proposers/dspark.py` supports external drafts only: `draft_query_len` property, `_build_query_inputs` fills mask tokens with first = next token, `propose_block` returns `sampled[:local_batch].clone()` (`LMD/lmdeploy/pytorch/spec_decode/proposers/dspark.py:55-154`).
- `_materialize_context` in `proposers/dflash.py` calls `precompute_and_store_context_kv` but does not set `context.block_caches`/`named_state_caches` in the current tree (`LMD/lmdeploy/pytorch/spec_decode/proposers/dflash.py:217-247`); PR #5455 fixes this (`patches:1516-1535`).
- `spec_agent.py` builds a `CacheEngine` for the draft but no `StateCacheEngine` unless `cache_config.states_shapes` is handled (PR #5455 adds it; current `spec_agent.py:233-242`).
- There is no generic V4.1 speculative state rollback; only ReplaySSM commit in `agent.py:1199-1211`.
- `validate_dspark_prefix_config` only allows `qwen3_5/qwen3_5_moe/glm5_next` targets, not V4/V4.1 (`dspark_utils.py:274-297`).

**PR #5330 AV**
- `SpecDecodeConfig.enable_adaptive_verification` flag; config validation rejects AV unless DFlash2 (`pr_5330_5455_patches.md:265-293`); `validate_adaptive_verification_config` requires CUDA + hybrid, no microbatch/routed-experts/ReplaySSM/KV-transfer, `moe_tp==1` when distributed, etc. (`patches:294-362`).
- `packed_verification.py`: `packed_request_sizes`, `packed_token_sizes` (width 8, capacities 4/6/8/12/16), `capture_sizes`, `padded_tokens`, `packed_graph_shape`; `AcceptanceEstimator` logistic fit with shared slope, per-position bias, `L2=1e-3`, `DAMPING=50`, `MAX_LOG_ODDS=40`, `MAX_LOGIT_STEP=2`, `REFIT_INTERVAL=100` (`patches:363-472`).
- `reject_sampler.py` packed path: `layout.restore`, `layout.verified`, `layout.offsets`, `anchors_only`; greedy masks `steps >= layout.verified`; sampling uses `random_offsets + layout.verified` and `index_select(layout.restore[:, :-1])` (`patches:545-634`).
- `mega_moe.py` #5330: splits rows across attention-TP via `split_inputs_by_attn_tp(..., mask_padding=True)` and gathers via `gather_outputs_by_attn_tp`; `_token_hint` converts DP counts by `attn_tp` (`patches:76-124`).
- #5330 AV is DFlash2/GLM-specific; not wired to DSpark.

**PR #5455 bundled DSpark + FP4 MegaMoE**
- Adds `mega_moe_fp4.py`, `deepseek_v4_dspark.py`, `hc_head.py`, `swa_query_meta.py`, modifies `attention/v4.py`, `state.py`, `agent.py`, `config.py`, `configurations/deepseek_v4.py`, `v4_compressor.py`, `v4_sparse_indices.py`, `v4_flatten_kv.py`, `spec_decode/*`.
- `begin_v4_speculative_transaction` snapshots `v4_window_kv_fp8`, `v4_compress_state_r4`, `v4_compress_state_r4_idx`, `v4_compress_state_r128`; `finish_v4_speculative_transaction` restores rejected rows; raises if `max_q_seqlen > capacity`; slot `<0` safe clamping (`patches:1090-1169`).
- `proposers/dspark.py` wraps `_forward` in a transaction and restores in `finally` (`patches:1536-1609`).
- `spec_agent.py` creates `StateCacheEngine` when `cache_config.states_shapes` (`patches:1610-end`).
- `checkpoint_bundles_dspark` only accepts `model_type == 'deepseek_v4'`; `prepare_dspark_hf_config` maps nested `dspark_config` fields and sets architecture `DeepseekV4ForCausalLMDSpark` (`patches:1409-1489`).
- `Sm90FP4MegaMoE` hardcodes `(4096,2048,256,6,10)`, hidden 4096 in `_stage`, capacity formula, `dp*attn_tp == ep == world_size`, `256 % ep == 0` (`patches:925-1018`).
- PR #5455 patches are truncated to 4000 chars per file; full `agent.py`, `state.py` tail, and `spec_decode` diffs are not visible in the excerpt (`patches:73,860,1018`).

**vLLM AV and DSpark**
- `get_num_tokens` computes per-request survival `cumprod(confidences)`, sorts scores, caps `max_draft_budget`, builds expected accepted tokens, picks `draft_budget = argmax(tokens/ms)`, and broadcasts `(draft_budget, draft_stop_threshold)` from TP rank 0 (`VL/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:586-652`).
- `_assign_draft_token_budget_kernel` computes survival products, binary-searches the threshold admitting `draft_budget` slots, admits ties in request order, and writes per-request capacities (`adaptive_verification.py:65-166`).
- Stale confidence D2H ring, `UndraftedConfidence`, draft early exit, `refill_draft_budget`, `compact_batch` are implemented (`adaptive_verification.py:255-442,654-795`).
- DSpark integration: `use_confidence_head = enable_adaptive_verification and model.confidence_head is not None`; disables generic acceptance estimator; `_confidence` calls `model.compute_confidence` -> `sigmoid(confidence_head(hidden, markov_embed))`; writes `draft_token_confidence_probs`; `adaptive_verification_uses_draft_logits = False` (`VL/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py:168-176,302-380,483-504`; `VL/vllm/v1/worker/gpu/spec_decode/dspark/config.py:39`).

### (B) Concrete Recommended Design

**1. Stack-1: bundled V4.1 DSpark model and draft runtime**
- Extend `checkpoint_bundles_dspark` and `prepare_dspark_hf_config` to accept `deepseek_v41` and nested `text_config`; set architecture `DeepseekV41ForCausalLMDSpark` (or a V4.1-specific name). Do not rely on PR #5455’s V4-only gate.
- Parse separate draft expert config:
  - `dspark_n_routed_experts` and `dspark_n_activated_experts` for draft layers; fall back to target counts only if the checkpoint has no separate draft MoE weights.
  - `dspark_target_layer_ids` defaults `[37,38,39]`; order matters for `main_proj` input concatenation.
  - `dspark_block_size` / `num_speculative_tokens`, `sample_from_anchor`, `draft_query_len`, `verify_block_len`, `draft_vocab_size`, `markov_rank`, `enable_confidence_head`, `confidence_head_with_markov`.
- Build draft layers:
  - 3 stages `mtp.0..2`; stage 0 `main_proj` `15360 -> 5120` and `main_norm`; last stage `norm`, `markov_head`, `confidence_head`.
  - Draft decoder layers are full V4.1 decoder blocks with `compress_ratios=(0,0,0)`, `window_size=128`, draft MoE config, and `n_layers=3`.
  - `context_wkv_proj` fuses all 3 draft layers’ `wkv` into one `MergedColumnParallelLinear` `5120 -> [512]*3`, as vLLM does (`dspark.py:152-163`).
  - `markov_head`: `embed` `vocab -> markov_rank`, `head` `markov_rank -> draft_vocab` (or target vocab shard), matching checkpoint names.
  - `confidence_head`: `Linear(5120 + markov_rank, 1)` with FP32 parameter; load BF16 checkpoint weights into FP32 (`meta/inference/model.py:1092-1100`; `VL/vllm/models/deepseek_v41/nvidia/dspark.py:180-185`). If `confidence_head_with_markov` is false, input dim is 5120; if the checkpoint lacks the head, disable AV and fall back to fixed verification.
- Draft context KV materialization:
  - Compute `main_x = main_norm(main_proj(concat(aux_hidden[37,38,39])))` from target aux hidden states.
  - `all_kv = context_wkv_proj(main_x).view(T, 3, 512)`.
  - For each draft layer, `kv_norm`, RoPE, FP8 quant, and insert into that layer’s draft SWA cache/ring.
  - Set `context.block_caches` and `context.named_state_caches` for the draft state engine; PR #5455 does this (`patches:1516-1535`). Without it, draft attention reads stale/zero caches.
  - For prefix hits, draft context KV is not in the target prefix checkpoint. Either store draft context KV in the checkpoint or rebuild it from target aux hidden of the last 128 prefix tokens. Do not leave the draft window cold if acceptance parity matters.
- Draft attention:
  - Use the same sparse MLA kernel as target, with `h_q = draft n_heads` (likely 64? verify config) and `s_q = draft_query_len`.
  - Draft indices are window `[0..min(128,start+1))` plus draft block rows; bidirectional.
  - `attn_sink` per draft head; inverse RoPE; `wo_a` grouped BMM; `wo_b`.
- Draft proposal:
  - `draft_query_len = num_spec if sample_from_anchor else num_spec + 1`.
  - `_build_query_inputs` fills mask token, first = next token ID, positions = start + arange(query_len).
  - Return `sampled[:local_batch].clone()` for CUDA graph pool safety (current DSpark proposer does this).
- Weight loading:
  - Remap `mtp.{stage}.*` to draft layer; `main_proj`, `main_norm`, `norm`, `markov_head`, `confidence_head` to model-level; `markov_head.embed`/`head` names per checkpoint.
  - `split_updated_weights` must route `mtp.` for bundled DSpark; PR #5455 does this (`patches:1385-1408`).
  - Do not treat `confidence_head.proj.weight` as unused; load it if present. If it is BF16, cast to FP32.

**2. Draft 128+6 SWA ring design**
- Use a **two-region ring** or a guarded ring:
  - Region A: 128 window rows, addressed by `position % 128`.
  - Region B: 6 draft scratch rows (or `draft_query_len` rows), addressed by draft block index. They are never part of the persistent window until committed.
  - Attention indices: window indices from Region A plus draft indices from Region B. This matches the reference `[ring, draft_kv]` concatenation (`meta/inference/model.py:1022-1031,1068-1069`) and avoids overwriting the oldest live window row.
- If a unified ring is required, allocate at least `window_size + 1 + block_size + 1` rows. SGLang’s formula for DCP=1 is `span = window_left + 1 + block_size`, plus one guard row: `128 + 1 + 6 + 1 = 136` (`SG/python/sglang/srt/speculative/dflash_draft_ring.py:190-196`). A 134-row ring is insufficient if the window includes the anchor position (`start_pos`) plus 6 block rows; a 135-row ring is the minimum, 136 with guard.
- On acceptance:
  - Commit only accepted draft tokens (and the bonus token) into Region A at their absolute positions.
  - Discard rejected draft rows. Do not leave them in Region A.
- On rejection:
  - Restore any Region A rows overwritten by speculative commit; Region B can simply be reused.
- Prefix hit:
  - A ring holds no prefix. On prefix hit, either restore draft context KV from checkpoint or set `swa_valid_from = prefix_len` and accept a cold draft window. SGLang chooses cold window (`dspark_worker_v2.py:810-814,1094-1111`); if Stack-2 requires quality parity, store/rebuild draft context KV.
- CUDA graph:
  - Region A and B addresses must be stable per request slot. Do not reallocate ring buffers between capture and replay.
  - The ring row count must be included in draft cache layout and state cache spec (`ring_storage_capacity = 136`, not 128). PR #5455 defaults `ring_storage_capacity` to `sliding_window` if config absent (`patches:1260-1356`); that is wrong for a 128+6 ring. Set it explicitly to the two-region or guarded capacity.

**3. Speculative state transaction for V4.1**
- Generalize PR #5455’s transaction to V4.1 state:
  - Snapshot `v41_window_kv_fp8` rows for all target layers that the verify query will overwrite.
  - Snapshot `v41_compress_state_r2` for ratio-2 source layers.
  - Snapshot `v41_engram_history` for layer 0.
  - Snapshot draft ring Region A rows and draft ratio-0 state if any.
- Transaction lifecycle:
  - `begin` before target verify forward; capture `state_offsets`, `start_positions`, `q_seqlens`, `max_q_seqlen`; validate `max_q_seqlen <= capacity`; handle `slot < 0` safely.
  - `finish(transaction, num_rejected_tokens)` after rejection sampling; restore rejected suffix and update accepted rows. Ensure accepted length includes bonus token if applicable.
  - If verify forward raises, restore in `finally`.
- Rollback edge cases:
  - Ring wrap-around: rows for verify positions may wrap and alias earlier window rows. Snapshot by absolute position mapping; restore all rows that were overwritten, not just contiguous tail.
  - `sample_from_anchor`: draft query width may be `num_spec` while verify width is `num_spec+1`; map rejected counts correctly. Do not use one width for both.
  - Rejected draft rows in Region B can be discarded; only Region A and compressor state need restore.
  - Multi-token verify with causal target: rejected suffix includes all tokens after accepted position; restore those positions.
- Do not call `finish` before rejection sampling determines accepted count; do not restore after committing accepted rows.

**4. Confidence head and AV integration (Stack-2)**
- Confidence computation:
  - Use the pre-norm hc-collapsed hidden `x` (after `hc_pre`, before final `norm`) concatenated with `markov_embed` for each position. Cast both to FP32, multiply by FP32 `confidence_head.proj.weight` and add bias, then `sigmoid`.
  - Do not use normalized hidden (`norm(x)`) for confidence; reference uses pre-norm `x` (`meta/inference/model.py:1140-1159`).
  - Markov embed order: for position `i`, use the embedding of the input token at position `i` (anchor for `i=0`, sampled draft token `i` for `i>0`), matching the loop in `forward_head`. Verify against vLLM `_confidence` and reference; an off-by-one shifts all confidence scores.
  - If `confidence_head_with_markov` is false, concatenate only hidden (5120). If the checkpoint stores `confidence_head.proj.weight` as BF16, cast to FP32 at load and keep FP32 for the matmul; BF16 matmul changes sigmoid calibration.
- AV estimator:
  - For DSpark, use the confidence head, not draft logits. Set `adaptive_verification_uses_draft_logits = False` (vLLM `dspark/config.py:39`).
  - Follow vLLM’s survival-product budget selection and threshold assignment, but keep all AV logic in new Stack-2 modules. Do not port PR #5330’s DFlash2-specific validation into shared V4.1 config paths.
  - Online estimator cold start `slope=0.5`, `bias=-0.2`, damping 50, logit clamp 40, per-position bias clamp 2 (PR #5330 `AcceptanceEstimator`; vLLM `acceptance_estimator.py`). These are tuning constants; keep them configurable and log calibration.
  - Stale confidence D2H ring: use pinned host buffers and async copy; do not synchronize in the steady-state decode path. The budget for step `t` uses the oldest published confidence ring slot (`adaptive_verification.py:396-415,539-584`).
- Variable verify width under CUDA graphs:
  - Pack requests into graph capacities `{4,6,8,12,16}` or the exact `packed_request_sizes`; pad token rows to `packed_token_sizes`.
  - Graph key must include the packed shape and `max_q_len`/`sum(q_lens)`; a graph captured for capacity 8 cannot be replayed with 12 live tokens.
  - `packed_graph_shape` must match the actual `T = sum(q_lens)` used by FlashMLA/MoE buffers; if it pads to capacity, the rejection sampler must know which rows are padding.
  - TP broadcast `(draft_budget, draft_stop_threshold)` from rank 0 before any rank chooses graph shape; otherwise ranks capture/replay different shapes and collectives hang (`adaptive_verification.py:648-650`).
  - Rejection sampler packed path must mask `steps >= layout.verified` to `-1` for greedy and use `layout.verified` offsets for bonus sampling; `layout.restore` maps packed rows back to requests. Test requests with different accepted lengths, including zero accepted drafts.
  - `refill_draft_budget` and `compact_batch` must preserve request order and prefix ranking; do not reorder requests without updating `layout.restore`/`offsets`.
  - `num_ignore_eos` and `random_offsets` must be adjusted by `layout.columns` as PR #5330 does (`patches:635-724`); otherwise EOS handling or sampling offsets are wrong for packed rows.
- Prefix cache co-enablement:
  - Do not enable V4.1 prefix cache with DSpark until draft context KV rebuild/checkpoint is implemented. Current `validate_dspark_prefix_config` rejects V4 (`dspark_utils.py:274-297`); extend it only after the draft window path is validated.
  - Target prefix checkpoint restores target window/r2/engram state; draft ring is per-request runtime state and must be rebuilt or checkpointed separately.
  - If `prefix_cache_state_budget=0`, no state checkpoints exist; prefix hits will recompute from scratch. Set a budget for the prefix-cache workload.

**5. Stack-1 vs Stack-2 interface contract**
- Stack-1 must expose:
  - Target aux hidden `[37,38,39]` in the format `[T, 15360]` for `main_proj`, with correct replay/late-aux semantics.
  - Draft model forward returning `hidden` (pre-norm, hc-collapsed) and `markov_embeds` per position, so Stack-2 can compute confidence without touching draft internals.
  - Draft `draft_token_confidence_probs` tensor (per request, per position) when confidence head is present; shape and layout documented.
  - A transaction object from `begin_v4_speculative_transaction` and a `finish(transaction, accepted_lengths)` API that accepts per-request accepted counts, not a single global count.
  - Draft ring capacity/config (`ring_storage_capacity`) and state cache specs.
- Stack-2 must expose:
  - `verification_layout` object with `restore`, `verified`, `offsets`, `columns`, `anchors_only`, and packed token/request sizes.
  - `draft_features` and `draft_confidence` arrays to feed the acceptance estimator.
  - A single `num_tokens_for_block_m` / packed token hint agreed across ranks, passed to Stack-1 MoE.
  - Optional hooks in `reject_sampler` that delegate to a packed backend when `layout` is present; keep the existing `forward(...)` signature compatible for non-AV paths.
- Keep Stack-2 changes in existing `spec_decode/` files minimal:
  - `spec_decode/packed_verification.py` (new, all AV estimator/budget/packing logic).
  - `spec_decode/acceptance_estimator.py` (new, if split from packed verification).
  - `spec_decode/config.py`: parse `enable_adaptive_verification` and validate via a Stack-2 helper (do not add DFlash2-specific checks to shared config).
  - `spec_decode/base.py`: add `packed_verification = None`.
  - `spec_decode/spec_agent.py`: construct/pass `PackedVerification` only if enabled; no AV math inline.
  - `spec_decode/reject_sampler.py`: delegate packed path to new module.
  - `spec_decode/proposers/dspark.py`: pass confidence/features and `verification_layout`; no estimator logic.
- Keep total Stack-2 additions in existing `spec_decode/` files under 120 LOC by putting all logic in the new files. If a shared file needs more than a thin adapter, move the logic out.

**6. Audit of Stack-2 proposals for hidden bugs**
- **Confidence head input:** pre-norm hidden vs post-norm; hc-collapsed 5120 vs 4x5120. Must be pre-norm, collapsed, concatenated with markov_embed. P0.
- **Confidence head dtype:** checkpoint BF16, reference FP32. Cast weight and activations to FP32. P0.
- **Markov embed alignment:** confidence at position `i` uses embedding of input token `i` (anchor/sampled previous), not the token predicted at `i`. Off-by-one shifts calibration. P0.
- **`confidence_head_with_markov=false`:** input dim 5120, not 5376; config parse and checkpoint shape check. P0.
- **Missing confidence head:** disable AV, fall back to fixed verification; do not crash at startup. P0.
- **Packed verify width:** graph shape must include packed request/token capacity; do not reuse a graph captured for a different `sum(q_lens)`. P0.
- **TP rank budget agreement:** broadcast budget/threshold from rank 0; otherwise graph shapes and collectives diverge. P0.
- **Rejected draft masking:** `steps >= layout.verified` must be `-1`; bonus sampling offset must use `layout.verified`. P0.
- **Ring overwrite:** 128+6 unified ring can overwrite live window rows; use two-region or 136-row guarded ring. P0.
- **Rejected ring rows:** must not persist in Region A; rollback before next step. P0.
- **Prefix-hit draft window:** cold draft window reduces acceptance; store/rebuild draft context KV if parity required. P0/P1.
- **Aux hidden with replay:** `[37,38,39]` are after cut 20; replay must capture late aux or be disabled. P0.
- **Transaction scope:** V4.1 needs `v41_window_kv_fp8`, `v41_compress_state_r2`, `v41_engram_history`; PR #5455 snapshots V4 `r4/r128` names, not V4.1 r2. P0.
- **Draft expert counts:** draft uses `dspark_n_routed_experts`/`dspark_n_activated_experts` (128/3), not target 256/6; using target counts causes weight shape mismatch. P0.
- **MegaMoE shape:** PR #5455 hardcodes 4096/2048; V4.1 needs 5120/2304. P0.
- **`ring_storage_capacity` default:** PR #5455 defaults to `sliding_window=128`; 128+6 ring needs 136. P0.
- **PR #5330/#5455 conflict:** both touch `agent.py`, `spec_agent.py`, `spec_decode/base.py`, `config.py`, `model_inputs.py`, `proposers/dflash.py`, `mega_moe.py`. Land Stack-1 first; rebase Stack-2 on Stack-1; unify `_token_hint` and transaction finish hooks.

### (C) P0/P1 Pitfalls & Mandatory Guardrails

- **P0: Bundled DSpark accepted for V4 only.** Extend to `deepseek_v41` and nested `text_config`; otherwise V4.1 checkpoints are rejected or loaded as V4 with wrong shapes.
- **P0: Draft expert count mismatch.** Parse `dspark_n_routed_experts`/`dspark_n_activated_experts` separately from target counts; test weight loading for 128/3 draft vs 256/6 target.
- **P0: `confidence_head` input/dtype/order.** Use pre-norm hc-collapsed hidden + markov_embed in FP32; verify against vLLM/reference on a fixed checkpoint. Do not use normalized hidden or BF16 matmul.
- **P0: `confidence_head` missing or `confidence_head_with_markov=false`.** Disable AV/fallback fixed verification; input dim 5120 vs 5376 must match checkpoint.
- **P0: 128+6 ring aliasing.** Do not use a 128-row or 134-row unified ring; use two regions or at least 136 rows. Test position wrap-around and `start_pos` anchor inclusion.
- **P0: Rejected draft rows persisting in ring.** Commit only accepted tokens; rollback Region A/compressor/history for rejected suffix. Test zero-accepted, partial-accepted, and full-accepted cases.
- **P0: Transaction snapshot wrong V4.1 state.** PR #5455 snapshots V4 `v4_compress_state_r4/r128`; V4.1 needs `v41_compress_state_r2` and `v41_engram_history`. Missing these corrupts ratio-2/Engram state after rejection.
- **P0: Verify KV written before acceptance without snapshot.** Window ring and indexer keys are mutated by verify forward; snapshot/rollback all of them.
- **P0: Packed verification graph shape mismatch.** Include packed request/token capacity in graph key; broadcast budget/threshold across TP ranks; mask `steps >= layout.verified`.
- **P0: AV using draft logits for DSpark.** Use confidence head, set `adaptive_verification_uses_draft_logits=False`; do not mix estimators.
- **P0: Prefix cache with cold draft window.** Do not enable V4.1 prefix cache + DSpark until draft context KV rebuild/checkpoint is implemented; otherwise prefix-hit acceptance degrades or draft proposals are wrong.
- **P0: PR #5330 DFlash2 validation leaking into V4.1.** Gate AV by capability, not by target architecture name; keep V4.1 config free of DFlash2-only checks.
- **P0: `mega_moe.py` `_token_hint` conflict.** Unify the attn-TP split and uniform EP token hint; AV packed rows must not make ranks disagree on `num_tokens_for_block_m`.
- **P1: Draft `context_wkv_proj` fused weight update.** If RL updates draft `wkv`, refresh the fused projection and mark it dirty; do not leave stale fused weights.
- **P1: Draft `markov_head` vocabulary sharding.** Ensure `markov_head.head` maps draft vocab IDs to target vocab correctly; do not assume identity for all checkpoints.
- **P1: Draft `main_proj` input order.** Preserve `[37,38,39]` order; test a shuffled target layer ID config to confirm weights are concatenated in the same order.
- **P1: Draft warmup cases.** Warmup must cover prefill context materialization and decode query widths for both `sample_from_anchor` values; current `get_warmup_plan` uses `draft_query_len` and `max_q_seqlen` (`proposers/dspark.py:64-87`). Add packed AV shapes if enabled.
- **P1: `StateCacheEngine` creation for draft.** PR #5455 creates it when `states_shapes` exists; verify it is attached to the draft cache engine and used by `_materialize_context` and `_forward_query`. Without it, draft state is not restored/rolled back.

---

## Clean Stack-1 vs Stack-2 File & Interface Contract Table

| Area / File | Stack-1 (V4.1 target, bundled DSpark, MoE, attention, state) | Stack-2 (AV, packed verification, confidence gating) | Interface / Contract | Conflict Risk |
|---|---|---|---|---|
| `LMD/lmdeploy/pytorch/models/deepseek_v41/model.py` | Own. Add aux hidden `[37,38,39]`, late-aux/replay hooks, V4.1 DSpark draft model or separate `deepseek_v41_dspark.py`, unpadded attention dispatch, MoE backend selection, state transaction calls. | No model math edits. Read aux hidden/confidence outputs via public methods. | Target forward returns `hidden_states`, optional `aux_hidden_states` (or draft context materialized by Stack-1), and draft hidden/markov embeddings for confidence. | #5330/#5455 both touch model/agent hooks; keep Stack-2 out of model files. |
| `LMD/lmdeploy/pytorch/backends/cuda/attention/v41.py` | Own. Add unpadded specialized sparse MLA dispatch, `s_q=1..6` verify path, transaction snapshot hooks, `h_q`-keyed scheduler metadata. | Pass `packed_q_lengths`/`verification_layout` only; no kernel edits. | `V41AttentionMetadata` carries per-token `q_lens`, `topk_length`, `attn_sink`, `extra_k_cache`; packed verify supplies `T=sum(q_lens)` and causal mask. | #5330 `model_inputs` packed fields must not alter `s_q` semantics; coordinate key names. |
| `LMD/lmdeploy/pytorch/kernels/cuda/v4_sparse_indices.py` / `v4_pack_window.py` | Own. Add `snapshot_window_slots_fp8`; extend decode builder for `s_q>1`/causal verify; transaction snapshots. | No edits. | `snapshot` runs before `pack`; verify pack must be rollback-safe. | Shared with Stack-2 only via `verification_layout`; keep Stack-2 out. |
| `LMD/lmdeploy/pytorch/backends/cuda/moe/mega_moe.py` + new `mega_moe_fp4.py` | Own. Generalize V4.1 shape `(5120,2304,256,6,10)`, FP4 transform, uniform `_token_hint`, `release/restore`, partial dirty reload, shared-expert compatibility. | May pass packed token hint/layout; no weight/dispatch logic. | `num_tokens_for_block_m` must be identical on all EP ranks; packed AV token counts feed the hint, not local shape. | #5330 and #5455 both edit `_token_hint`/`__call__`; unify into one Stack-1 helper before Stack-2 rebase. |
| `LMD/lmdeploy/pytorch/engine/cache_engine/state.py` | Own. Add V4.1 transaction snapshots for `v41_window_kv_fp8`, `v41_compress_state_r2`, `v41_engram_history`, draft ring; checkpoint snapshot ordering. | No edits. | `begin_v4_speculative_transaction`/`finish(transaction, accepted_lengths)`; Stack-2 supplies accepted lengths. | #5455 state.py is V4-specific (`r4/r128`); V4.1 must use r2 names. |
| `LMD/lmdeploy/pytorch/spec_decode/config.py` / `dspark_utils.py` | Own. Parse bundled V4.1 DSpark, draft expert counts, confidence head fields, prefix-cache validation, `ring_storage_capacity`. | Add `enable_adaptive_verification` parse and delegate validation to new Stack-2 helper. | `DSparkConfig` exposes `enable_confidence_head`, `confidence_head_with_markov`, `bundled_draft`, `ring_storage_capacity`; AV flag is optional and default false. | #5330 and #5455 both edit config/dspark_utils; keep validation split by capability. |
| `LMD/lmdeploy/pytorch/spec_decode/proposers/dspark.py` | Own. Bundled model build, context KV materialization, draft ring 128+6, transaction wrapper, warmup, proposal. | Optional hooks: read confidence/features, accept `verification_layout`, request packed width. | Proposer returns `draft_token_ids` and optional `draft_token_confidence_probs`/`draft_features`; no AV math inside proposer. | #5330 edits `proposers/dflash.py`; #5455 edits `proposers/dspark.py`/`dflash.py`; keep AV hooks in DSpark only. |
| `LMD/lmdeploy/pytorch/spec_decode/spec_agent.py` | Own. Create draft `StateCacheEngine`, call transaction begin/finish, build draft model, handle bundled weights. | Thin adapter: construct `PackedVerification` if enabled; pass `verification_layout`; call Stack-2 budget/reject helpers. | Stack-1 calls `finish(transaction, accepted_lengths)` after Stack-2 rejection returns per-request accepted counts. | Both PRs edit `spec_agent.py`; keep Stack-2 additions <120 LOC and in helper calls. |
| `LMD/lmdeploy/pytorch/spec_decode/reject_sampler.py` | Keep base `forward` signature stable; no AV logic. | Own packed rejection path in new module; `reject_sampler.py` only delegates when `layout is not None`. | `forward(target_logits, draft_token_ids, expanded_sampling_inputs, layout=None, request_inputs=None)`; base path unchanged when `layout=None`. | #5330 rewrites reject_sampler; Stack-1 must not depend on AV fields. |
| New `LMD/lmdeploy/pytorch/spec_decode/packed_verification.py` + `acceptance_estimator.py` | None. | Own all AV estimator, survival budget, packed sizes, graph shapes, confidence calibration, stale confidence ring. | Exposes `PackedVerification`, `verification_layout`, `packed_graph_shape`, `num_tokens_for_block_m` hint. | Pure new files; no conflict if Stack-2 keeps logic here. |
| `LMD/lmdeploy/pytorch/model_inputs.py` | Add `mega_moe`/state fields needed by Stack-1. | Add `packed_q_lengths`, `packed_graph_shape`, `verification_layout` fields. | One shared `ModelInputs`/`StepContext` dataclass; coordinate field order and defaults. | Both PRs add fields; merge order matters for serialization/graph keys. |
| `LMD/lmdeploy/pytorch/engine/model_agent/agent.py` | Add transaction finish/reset, draft state cache, MegaMoE workspace lifecycle, DP replay agreement. | Add `verified_lengths`/AV warmup/metrics; call Stack-1 transaction finish with accepted lengths. | `finish` must be called after rejection sampling; AV must expose per-request accepted counts; DP agreement must include AV packed sizes. | Both PRs heavily edit `agent.py`; land Stack-1 first, rebase Stack-2 with helper functions. |
| `LMD/lmdeploy/pytorch/backends/cuda/graph_runner/*` / `models/utils/cudagraph.py` | Add block-bucket and replay graph keys; MegaMoE workspace pointers. | Add packed graph shapes/capacities; AV warmup variants. | Graph key includes `(block_bucket, batch_bucket, packed_shape)`; Stack-2 packed shape must not break DP bucket agreement. | #5330 edits runner/cudagraph; coordinate key composition. |
| `LMD/lmdeploy/messages.py`, `config.py`, `configurations/deepseek_v41.py` | Add V4.1 state specs, `ring_storage_capacity`, DSpark bundled config, `prefix_cache_state_budget`. | Add AV config validation/metrics; no V4.1 state changes. | Stack-1 owns V4.1 state/cache config; Stack-2 owns AV flags/metrics. | #5330 edits messages/config; keep V4.1 state specs in Stack-1. |
| Tests | Add V4.1 DSpark/MoE/attention/state/replay tests. | Add AV estimator/packed rejection/graph shape tests. | Shared test fixtures for a tiny V4.1 config; no cross-imports of private Stack-2 helpers. | Avoid both PRs adding conflicting test utility files. |

---

## Priority Execution Sequence (Verify on `rjob-dev-2` First)

1. **Toolchain and capability probes (before writing kernels)**
   - Confirm installed `deep_gemm 2.5.0` exports `fp8_fp4_mega_moe`, `get_symm_buffer_for_mega_moe`, `transform_weights_for_mega_moe`, and `get_block_m_for_mega_moe`.
   - Negative tests on H200: `fp8_fp4_gemm_nt` with UE8M0 int SF `[32,32]` must fail; `m_grouped_fp8_fp4_gemm_nt_masked` with packed FP4 must fail; `fp8_fp4_mega_moe` with recipe `(1,1,128)` and `activation="swiglu"`, `activation_clamp=10.0` must run.
   - Probe `torch.distributed._symmetric_memory` on 8×H200 NVLink; probe CUDA IPC P2P fallback; confirm `/dev/shm` usage is zero for the Engram path.
   - Confirm FlashInfer Humming SM90 `cutlass_fused_moe` and `humming-kernels` availability; confirm DeepEP low-latency; confirm FlashMLA `flash_mla_sparse_fwd` with `h_q=64`.
   - Confirm `torch.cuda.get_device_capability() == (9,0)` and `LMDEPLOY_V41_MOE_BACKEND` resolution on all ranks.

2. **Dense linear and `wo_a` microbench**
   - Implement/prototype the small-M block-32 UE8M0 GEMV on SM90 (port vLLM `Mxfp8Gemv` or extend LMDeploy `blocked_gemv_fp8`).
   - Test M = 1, 2, 4, 8, 16, 24, 32, 48 against BF16-dequant reference; check max abs error and bitwise determinism.
   - Test scale codes 0, 1, 127, 134, 135, NaN/Inf, zero block, subnormal E4M3 values; verify `MAX_SCALE_CODE=134` fallback behavior.
   - Benchmark vs cuBLAS BF16 at M=1,4,8,16,24,32,48 for all V4.1 dense shapes; choose the M threshold per shape, not one global threshold.
   - Test `wo_a` grouped BMM for `n_local_groups=1` (TP8) and `n_local_groups=8` (DP8), with inverse RoPE before `wo_a`.
   - Test RL `update_weights` with BF16 and FP8/scale inputs, `sleep(1|2)`, `wakeup`, and CUDA graph capture/replay; assert pointer stability.

3. **SM90 FP4 MegaMoE**
   - Generalize V4.1 MegaMoE shape `(5120,2304,256,6,10)` and FP4 weight transform; test transform idempotence and partial dirty-expert reload.
   - Verify nibble relayout, exponent-span clamp (`<=11`), L1 gran-8 interleave, SF UTCCP transpose, and activation FP32 per-128-K scales against a reference dequant/SwiGLU.
   - Test `swiglu_limit=10.0` clamp order vs `v4_swiglu_and_quant_fp8`.
   - Test `DP8+EP8` and `TP8+EP8` with variable token counts; assert `num_tokens_for_block_m` is identical across all EP ranks for every step, including zero-row ranks and DP replay graph sizes.
   - Measure SymmBuffer capacity/memory at prefill and decode capacities; verify `release_workspaces`/`restore_workspaces` and CUDA graph capture/replay.
   - Benchmark MegaMoE vs Humming masked/Triton on `8K->512`, `32K->512`, `C=1,8,32,64`; choose the topology/step switch.

4. **Engram DP8 peer exchange**
   - Implement DP-group row sharding and symmetric-memory/peer-pointer lookup; test 2-layer table loading at ~23.6 GiB/GPU and zero `/dev/shm`.
   - Test lookup correctness with `-1` padding, variable batch sizes, duplicate IDs, out-of-vocab IDs, and all 8 peers.
   - Test CUDA graph capture/replay, sleep(2)/wakeup, and online update consensus; test fallback when NVLink is incomplete.
   - Benchmark lookup latency and bandwidth against the current `/dev/shm`/TP path.

5. **Replay, SWA prefix-hit rebuild, and state checkpoints**
   - Test `cut=20` replay with DP8: cross-DP agreement, padded token counts, dummy idle ranks, mixed prefill/decode, and R3 all-rows-kept.
   - Test late aux capture `[37,38,39]` with replay and compare DSpark `main_proj` output with/without replay.
   - Test `snapshot_window_slots_fp8` before `pack_window_tokens_fp8` on a 1024-token prefill with checkpoints at 512 and 1024; verify ring/ratio-2/Engram state at each boundary.
   - Test prefix-hit restore with `prefix_cache_state_budget>0`, even/odd ratio-2 boundary assertion, cold-slot behavior, and `zero_slots` gap.
   - Test 128-token SWA rebuild on prefix hit and compare with full prefill; test draft context KV rebuild/cold-window behavior.

6. **Sparse MLA decode and multi-token verify**
   - Implement/port unpadded specialized kernel for `h_q=8/16/32`, `s_q=1..6`; test `attn_sink`, `+inf` sink, `extra_k_cache` 584-byte layout, compressed ratio 0/1/2, `-1`/zero-length rows, causal target verify, bidirectional draft verify.
   - Compare numerically against padded FlashMLA on identical inputs; test inverse RoPE exactly once.
   - Verify dispatch: `DP8 h_q=64` native FlashMLA, `TP8 h_q=8` and `TP4 h_q=16` specialized; test `TP2 h_q=32`.
   - Test verify transaction rollback for window ring, ratio-2 state, indexer keys, and Engram history under zero/partial/full acceptance.

7. **Bundled V4.1 DSpark and Stack-2 AV**
   - Load bundled `mtp.0..2`; verify `main_proj`, `main_norm`, `context_wkv_proj`, draft MoE counts (128/3 vs 256/6), `markov_head`, `confidence_head` shapes and FP32 conversion.
   - Verify draft attention 128+6 ring (two-region or 136-row guarded), `sample_from_anchor` both values, `draft_query_len` vs `verify_block_len`, context KV insertion, prefix-hit draft window.
   - Verify confidence output against vLLM/reference: pre-norm hidden + markov_embed, FP32, Markov order; test `confidence_head_with_markov=false` and missing head.
   - Implement/verify AV packed shapes, TP budget broadcast, stale confidence ring, draft early exit, `refill_draft_budget`, `compact_batch`, packed rejection masking/offsets, and CUDA graph capture for all capacities.
   - Test Stack-1/Stack-2 conflict cases: `mega_moe._token_hint` under AV packed rows, transaction finish with per-request accepted lengths, `agent.py` hook order, `reject_sampler` base path when `layout=None`.

8. **Full workload and topology matrix**
   - Static `8K->512` and `32K->512` with `C=1,8,32,64`.
   - Dynamic 8-turn `16K->1K + 7*(4K->1K)`.
   - AgentX 256K with `C=32,64`; verify CUDA graph buckets `{16K,32K,64K,128K,256K}` and `LMDEPLOY_V41_CUDAGRAPH_WARMUP_MAX_LEN=262144`.
   - Topologies: `TP8 (EP=1)`, `TP8+EP8`, `DP8+EP8`; preserve `TP4+EP4`.
   - RL: `update_weights()`, `sleep(1)`, `sleep(2)`, `wakeup()`, `#5331` R3, `#5336` VL image mask; verify no stale weights, no stale Engram state, no graph pointer corruption.

# Topic 1 Verification Addendum — Corrections to Executive Summary #1–#2 and Section 1

The following supersedes the less precise statements in the prior Section 1 and Executive Summary items 1–2. No files were modified.

## A. Version and DeepGEMM SM90 truth (corrected)

- **Local DeepGEMM checkout is `2.8.1`, not `2.5.0`**: `DG/deep_gemm/__init__.py:135` reports `__version__ = '2.8.1'`. Other copies on disk are `2.6.1`; no `v2.5.0` tag exists in this clone. **Action:** print `deep_gemm.__version__` and `deep_gemm.__file__` on `rjob-dev-2` before relying on any symbol. The SM90 arch gate is identical in every copy inspected.
- SM90 `fp8_gemm_nt` / `fp8_fp4_gemm_nt` dispatch remains:
  - `arch_major == 12` → SM120.
  - `arch_major == 9 and sfa.scalar_type() == Float` → SM90 `sm90_fp8_gemm_1d1d` (`gran_n == 1`) or `1d2d` (`gran_n == 128`).
  - `arch_major == 10 and sfa.scalar_type() == Int` → SM100.
  - Else `DG_HOST_UNREACHABLE("Unsupported architecture or scaling factor types")` (`DG/csrc/apis/gemm.hpp:108-148`).
- SM90 SF transform only handles FP32 `(1,128)` and `(128,128)`; `gran_k == 32` branches require `arch_major == 10 or 12` and fall through to `DG_HOST_UNREACHABLE` on SM90 (`DG/csrc/apis/layout.hpp:43-62`). Docs state: “Supported `gran_k`: `32` or `128` on SM100; `128` only on SM90” (`DG/docs/scaling-factor-format.md:37`). **The “no SM90 block-32 UE8M0 dense GEMM” verdict stands.**
- SM90 additional constraints:
  - A and B must be K-major; SM90 is NT-only (`DG/csrc/utils/layout.hpp:49-53`; `DG/csrc/apis/gemm.hpp:99-102`; `DG/README.md:63`).
  - SM90 `1d1d` requires `c` present and FP32 `d`; `1d2d` asserts no `c` and BF16 `d` (`DG/csrc/jit_kernels/impls/sm90_fp8_gemm_1d1d.hpp:89-90`, `sm90_fp8_gemm_1d2d.hpp:88-90`).
  - No `alpha` or custom epilogue on SM90 (`gemm.hpp:134-135`).
  - `block_k = 128` for FP8 (`DG/csrc/jit_kernels/impls/sm90.hpp:60`); k-grouped requires `gran_k == 128` and `k_alignment == 128` (`layout.hpp:105`).
  - `early_return` handles `m==0`, `n==0`, `k==0` (`gemm.hpp:24-60`); `d` must be row-major (`utils/layout.hpp:39-43`).
  - FP8 base pointers must be 16-byte aligned.
- **UE8M0 packing format (SM100/120 only):** packed `int32` = four UE8M0 exponent bytes, one per SF element (`gran_k` K-block), little-endian by K index (`DG/docs/scaling-factor-format.md:426-435`). For `gran_k=32`, one int32 covers 4×32 = 128 K; tensor shape is `[mn, ceil_div(k, gran_k*4)]` (`DG/csrc/jit_kernels/impls/smxx_layout.hpp:179-186`). Do **not** describe it as “four bytes per 32 K”; it is four bytes per 128 K for `gran_k=32`.
- SM90 SF layout/alignment: `check_sf_layout` requires `stride(-1) >= align(mn, 16/elem_size)` and `stride(-1) % 4 == 0`; SM90 SFB must be contiguous or contiguous after transposing last two dims (`DG/csrc/utils/layout.hpp:116-140`). `get_mn_major_tma_aligned_packed_ue8m0_tensor` output strides are `{packed_sf_k * align(mn,4), 1, align(mn,4)}` (`smxx_layout.hpp:179-185`).

## B. SGLang cross-check reveals a version/fork trap (P0)

- SGLang `fp8_utils.py:838-895` selects `deepgemm_w8a8_block_fp8_linear_with_fallback` for `weight_block_size == [32,32]` on SM90 when `ENABLE_JIT_DEEPGEMM` and `backend.is_auto() or is_deep_gemm()`. Its `deep_gemm_fp8_fp8_bf16_nt` sends `recipe=(1,32,32)` to `deep_gemm.fp8_gemm_nt` (`SG/python/sglang/srt/kernels/ops/gemm/fp8_kernel.py:26-37`).
- **This conflicts with local DeepGEMM 2.8.1**, which rejects `gran_k=32` on SM90. SGLang is either using a patched DeepGEMM fork or that route fails at the SF transform. Do not copy SGLang’s `recipe=(1,32,32)` call into LMDeploy and assume stock `deep_gemm` supports it. Add a runtime capability probe and fail closed.
- SGLang’s `MXFP8_DENSE_PTPC_DECODE_MAX_M = 128` and `[32,32]` support checks (`n % 8 == 0 and k % 32 == 0`) are also not evidence for stock SM90 DeepGEMM. Treat them as fork-specific.

## C. vLLM GEMV exact contract (corrected details)

- Kernel supports **M = 1..48**, not 1..32: `MAX_ROWS = 48`, `TILE_ROWS = 16`, `GROUP = 32`, `X_TILE = 8` (`VL/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/gemv.py:83-88`). Caller threshold is `GEMV_MAX_ROWS = 24` (`VL/vllm/models/deepseek_v41/nvidia/quantization.py:54`).
- `MAX_SCALE_CODE = 134` because the packed BF16 factor is `2^(s-7)`; `factors = (blocks.to(int32) + 120) * 0x00800080`; code 134 → exponent field 254, code 135 → 255 (Inf/NaN) (`gemv.py:89-90,601-603`). `pack_weight` asserts `blocks.max() <= 134` and rejects codes above (`gemv.py:591`); `pack_for_gemv` returns `None` instead of clamping (`quantization.py:57-75`).
- **Code 0 is valid** (factor `2^-7`, combined `2^-127`). For normal E4M3 values the BF16 product is exact; tiny subnormal E4M3 values at code 0 can underflow BF16 subnormal range (`gemv.py:20-24,601-602`).
- **E4M3 NaN codes are not special-cased**; bit placement yields a finite BF16, and there is no runtime saturation/clamp in the kernel. Do not rely on this path to propagate NaN as NaN.
- Packed layout is `[N/16, K/32, 512]` uint8; scales are `[N/32, K/32]` int32 with the BF16 factor in both halves (`gemv.py:568-603`). `pack_weight` requires `n % 32 == 0` and `k % 32 == 0` (not just `n % 16`), and rejects row-expanded scales that differ within a 32-row block (`gemv.py:581-590`).
- Determinism: split-K ticket counters (`COUNTERS = 4096`, `atom.acq_rel.gpu.global.add.u32`) reset to 0; fixed split order (`gemv.py:528-565`; `codecs.py:114-129`). CUDA-graph safe.
- `mxfp8_gemv` runtime asserts: weight shape `(n//16, k//32, 512)`, scales `(n//32, k//32)` int32, `1 <= rows <= 48`, x BF16 with `stride(1)==1`, `stride(0)%8==0`, `x.data_ptr()%16==0`, out `stride(0)%4==0`, `out.data_ptr()%8==0` (`gemv.py:704-715`).
- vLLM does **not** build GEMV for `wo_a` BMM (`bmm_batch_size` set); `wo_a` stays BF16 BMM on SM80/SM90 (`quantization.py:109`; `ampere/attention.py:139-161`). So there is no vLLM SM90 grouped-BMM FP8 kernel to port directly; the grouped small-M kernel is new work.

## D. LMDeploy canonical representation and dispatch (corrected)

- `BlockedF8Linear` stores weight as `torch.float8_e4m3fn` and `weight_scale_inv` as **float32**, shape `(div_up(out, block), div_up(in, block))` (`LMD/lmdeploy/pytorch/nn/linear/blocked_fp8.py:146-156`). If the checkpoint scale is `float8_e8m0fnu`, the loader casts it to float32 (`blocked_fp8.py:118-119`). **Canonical representation in LMDeploy is FP32 scales, not UE8M0 bytes.**
- `quant_fp8(..., trans_scale=True)` returns scales with physical K-block pitch padded to 16 bytes: `scale_alignment = 16 // 4 = 4`, `aligned_m = cdiv(M,4)*4`, `empty_strided((M, num_groups), (1, aligned_m))` (`LMD/lmdeploy/pytorch/kernels/cuda/blocked_gemm_fp8.py:174-194`). `quant_fp8_tma` pads M to `get_m_alignment_for_contiguous_layout()` and allocates column-major scales (`blocked_gemm_fp8.py:219-234`). Any custom kernel expecting contiguous `[M, K/32]` scales must not consume the TMA-padded layout.
- `Block32BF16DequantLinearBlockedF8Impl` is the only block-32 path on SM90; `blocked_gemv_fp8` is block-32 only, reads canonical FP8 weight + float32 scale directly, has zero repack, and is limited to `DEFAULT_MAX_M = 4` (`LMD/lmdeploy/pytorch/kernels/cuda/blocked_gemv_fp8.py:27-32,250`). It uses scalar FP32 FMA, not tensor cores; **raising `MAX_M` alone will not reach M=24 efficiently**—a BF16 MMA or FP8 MMA kernel is required.
- `blocked_gemv_fp8` is built via `load_inline` into a private cache; `try_fp8_b32_gemv` disables build during CUDA graph capture (`allow_build = not is_current_stream_capturing()`) and falls back to BF16 (`blocked_gemv_fp8.py:594-614`). **Warm the extension before capture.**
- `_build_linear_blocked_f8` selection: DeepGEMM first if `_supports_deep_gemm` (block 128); if not deterministic, `scale_fmt is None`, and `gluon_ok`, picks `HopperHybridSmallMLinearBlockedF8Impl`; special legacy case for `in_features==4096/out_features==24576` picks `HopperSmallMLinearBlockedF8Impl`; elif Gluon; elif block-32 dequant; else Triton (`LMD/lmdeploy/pytorch/backends/cuda/blockedf8_modules.py:471-526`). Deterministic disables hybrid/gemv and fast paths.
- `HopperSmallM` uses Gluon only for `0 < M <= 32` and `scale_fmt is None` (`blockedf8_modules.py:283-310`); `HopperHybridSmallM` uses SwapAB only during warmup/capture and for `M <= 16` (`blockedf8_modules.py:313-415`). These are block-128/Gluon paths; they do not solve block-32.
- `Block32BF16DequantLinearBlockedF8Impl.update_weights` refreshes `_bf16_weight` and warms GEMV only when not deterministic; on meta device clears cache; `release_weights` drops `_bf16_weight` and sets `_needs_refresh=True` (`blockedf8_modules.py:93-170`).

## E. RL lifecycle corrections

- There is **no `finalize_weight_update`** in `model.py`. Finalization is `process_weights_after_loading` (`LMD/lmdeploy/pytorch/models/deepseek_v41/model.py:2862-2906`), called by the agent after `begin_weight_update` (`agent.py:2241-2246`). `abort_weight_update` resets state on failure (`model.py:1626-1645`; `agent.py:2180-2192`).
- Dense-to-FP8 online update path:
  - `_maybe_mark_auto_quantized_scale` adds `name[:-7] + '.scale'` to `_loaded_checkpoint_keys` and `_auto_quantized_scale_keys` when a dense weight arrives for a quantized parameter (`model.py:2908-2920`).
  - Actual scale synthesis is `BlockedF8Linear.weight_loader_with_quant` → `quant_blocked_fp8(..., block_size, scale_fmt=self.scale_fmt)` (`blocked_fp8.py:133-144`).
  - If a real FP8 weight arrives later, the synthetic scale key is discarded (`model.py:2960-2962`).
  - `process_weights_after_loading` clears `_auto_quantized_scale_keys` after a validating initial load (`model.py:2881-2887`).
- `_refresh_derived_weights` refreshes L0 hc presum, each layer, gate, and explicitly `wq_a_wkv, wq_b, wo_b, shared_experts.w13/w2`, indexer `wq_b`, Engram `wkv`; it skips children when `skip_children` (`model.py:2051-2077`). **It does not refresh `wo_a`**, which is why `wo_a` remains BF16. To eliminate the BF16 `wo_a`, add canonical FP8+scale storage and a `wo_a.update_weights()` hook; do not rely on the existing refresh path.
- `model.update_weights` only handles `tie_word_embeddings` and L0 presum (`model.py:2079-2085`). Do not add `wo_a` refresh there without checking `skip_children` and online-update flags.

## F. `wo_a` load/shape corrections

- `DeepseekV4BMM._update_batch` divides the group count by attn TP world size; weight shape is `[o_groups/tp, K, R]`; `weight_loader` chunks dim 0 (`LMD/lmdeploy/pytorch/models/deepseek_v4.py:320-334`). `forward` is `torch.bmm(x.transpose(0,1), weight, out=output.transpose(0,1))` (`deepseek_v4.py:336-338`).
- `_load_wo_a` dense path expects checkpoint shape `[o_groups*R, K]`, views to `[o_groups, R, K]`, transposes to `[o_groups, K, R]`, and loads (`model.py:2924-2952`). Quantized path pairs `.weight`/`.scale` through `_load_buffers`, calls `_dequantize_wo_a_shard`, then views `[local_groups, K, R]` (`model.py:2955-2986`).
- `_dequantize_wo_a_shard` infers `block_m = weight.size(0)//scale.size(0)` and `block_n = weight.size(1)//scale.size(1)`, chunks dim 0 by TP rank, dequantizes `weight.unflatten(...).float() * scale[:,None,:,None].float()`, and casts to BF16 (`model.py:158-176`). Any canonical-FP8 replacement must preserve this dim-0 group sharding and group order.
- Attention applies inverse RoPE on `out[..., -rd:]` before `proj_in = out.view(total_tokens, n_local_groups, -1)` and `wo_a` (`model.py:856-862`). Keep this order.

## G. vLLM `fused_wo_a` / `o_proj` corrections

- `_can_fuse_wo_a` requires `is_device_capability_family(100)`, einsum recipe `(1,1,32)`, MXFP8 dynamic `wo_b`, `n_local_heads // n_local_groups <= 8`, `(nope, rope) == (448,64)`, `o_lora_rank % 128 == 0` (`VL/vllm/models/deepseek_v41/nvidia/ops/o_proj.py:32-52`). It is **not** an SM90 kernel.
- `_fused_wo_a_max_tokens` is `96` if `n_local_heads * (o_lora_rank // 128) <= 128`, else `32` (`o_proj.py:22-29`). Above the threshold, vLLM falls back to `wo_a.grouped_forward(..., einsum_recipe=...)` then `wo_b_proj` (`o_proj.py:86-126`).
- vLLM’s SM90 non-fused `wo_a` path uses DeepGEMM `fp8_einsum` with recipe `(1,128,128)` per `VL/vllm/models/deepseek_v4/nvidia/ops/o_proj.py:26-36`, while `_o_proj_block_size` is 32 when `weight_block_size == [1,32]` (`VL/vllm/models/deepseek_v41/attention.py:498-500`). **This is a discrepancy to verify on the actual vLLM SM90 path**; do not assume a block-32 DeepGEMM `wo_a` exists on SM90.
- `fused_wo_a.py` quantization reference (SM100 only, useful for UE8M0 semantics): per-32 UE8M0 with `cvt.rp.satfinite.ue8m0x2.f32`; `inv = recast((254 - exponent) << 23, Float32)`; **`if exponent == 0: inv = 0`**; `amax` clamp `1e-10`; output scales in FlashInfer F8_128x4 layout (`VL/vllm/models/deepseek_v41/nvidia/ops/fused_wo_a.py:41-82,319-326,454-463`). Do not port the tcgen05 MMA or F8_128x4 output scale layout to SM90.

## H. Revised Section 1 decisions (supersedes earlier text)

| Regime | Revised decision |
|---|---|
| `M <= 24` dense, `T <= 24` per `wo_a` group | New SM90 BF16-MMA kernel reading canonical FP8 weight + FP32 block scale (or packed UE8M0). Do not just raise `blocked_gemv_fp8.MAX_M`; its scalar FMA path will not scale. Use vLLM `Mxfp8Gemv` as the design reference, with the exact `MAX_SCALE_CODE=134`, `[N/16,K/32,512]` layout, and deterministic ticket counters if packing. |
| `24 < M <= 48` | Same kernel only if register/SMEM budget allows; otherwise keep BF16 dequant fallback. vLLM supports 48 but dispatches only up to 24. |
| `M > 48` | Keep `Block32BF16DequantLinearBlockedF8Impl` BF16 fallback. Stock SM90 DeepGEMM cannot do block-32; a custom block-32 FP8 MMA kernel is a separate project. |
| `wo_a` | Keep canonical FP8 weight + FP32 scale; add a grouped small-M kernel for `n_local_groups=1` (TP8) and `n_local_groups=8` (DP8). Keep BF16 BMM fallback for larger T. Add `wo_a.update_weights()` and include it in `_refresh_derived_weights`. |
| `wo_a` fused path | Do not port vLLM `fused_wo_a`; it is SM100-only and uses tcgen05/F8_128x4. On SM90, apply inverse RoPE separately before `wo_a` and `wo_b`. |
| DeepGEMM dense | Never select `DeepGemmLinearBlockedF8Impl` for block 32 on SM90; add an explicit capability assertion. Do not call `fp8_gemm_nt` with `recipe=(1,32,32)` or UE8M0 int SF. |

## I. Additional P0/P1 guardrails from this verification

- **P0:** `deep_gemm` version drift. Print `__version__` and `__file__` on `rjob-dev-2`; the local checkout is 2.8.1, not 2.5.0. Do not infer SM90 block-32 support from SGLang code that may target a patched fork.
- **P0:** SGLang `recipe=(1,32,32)` on SM90. Local DeepGEMM rejects it. Probe the actual installed extension; do not copy the call.
- **P0:** Canonical scale representation. LMDeploy stores float32 scales and casts `float8_e8m0fnu` to float32 at load (`blocked_fp8.py:118-119`). Do not assume UE8M0 bytes are canonical; define conversion at the kernel boundary.
- **P0:** `quant_fp8(trans_scale=True)` scale pitch is padded to 16 bytes and `quant_fp8_tma` is column-major. A custom kernel expecting contiguous `[M, K/32]` scales will read wrong data.
- **P0:** `blocked_gemv_fp8` extension build is disabled during CUDA graph capture. Warm up before capture or the first captured call falls back to BF16.
- **P0:** E4M3 NaN is not special-cased in vLLM GEMV; bit placement yields a finite BF16. If NaN propagation matters, add an explicit guard or rely on a path that propagates NaN.
- **P0:** `MAX_SCALE_CODE=134` is a BF16 exponent limit, not a clamp target. Check at pack/load/update time; fall back to BF16 or fail closed.
- **P1:** `blocked_gemv_fp8` uses scalar FP32 FMA. Extending M to 24 without a tensor-core kernel will not deliver the expected speedup.
- **P1:** `wo_a` dense path expects `[o_groups*R, K]` and transposes to `[o_groups, K, R]`; quantized path chunks dim 0 by TP rank. Preserve this ordering when switching to canonical FP8.
- **P1:** vLLM `wo_a` SM90 recipe discrepancy (`(1,128,128)` in `o_proj.py` vs block-32 weight config). Verify before reusing any vLLM `wo_a` assumptions.
