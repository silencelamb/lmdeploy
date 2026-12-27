# Phase 5 Final Cold-Eye Review: DeepSeek-V4.1-Flash Engine, Scheduler, Spec-Decode & Prefix-Cache Integration

- **Reviewer:** `rev-neon` (`Gemini Neon XHigh`, independent read-only cold-eye review)
- **Date:** 2026-12-27
- **Stack 1 (`feat/deepseek-v4.1-flash`):** `/home/daixu/GLM5.3-flash/lmdeploy-ds-v41-flash` (`00cfa72b..3e31c86b`, 39 commits, 86 files)
- **Stack 2 (`feat/deepseek-v4.1-flash-dspark`):** `/nvme1/home/daixu/daixu_v41_work/worktrees/wt_stack2` (`3e31c86b..486d072b`, 7 commits, 21 files; 19 in `lmdeploy/`)
- **Overall Verdict:**
  - **Stack 1:** **APPROVE WITH MINOR CHANGES** (`0 P0`, `2 P1`, `1 P2`)
  - **Stack 2:** **REQUEST CHANGES** (`3 P0`, `3 P1`, `4 P2`, `4 P3` — all surgical, <20-line fixes)

---

## Executive Summary

Across the combined Wave-3c Stack-1 + Stack-2 diff, the core architecture is remarkably well-isolated:

- **`lmdeploy/pytorch/spec_decode/` footprint** stays slim at **`+119 / -48` lines** across 8 files, cleanly isolating all Adaptive Verification (AV) state, survival-probability budget selection, and packed rejection sampling inside `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py`.
- **Single-forward internal prefill checkpointing** is thoughtfully engineered end-to-end: pre-seeding internal destination slots from live slots after prefix-cache restore (`agent.py:310-316`) guarantees `< start` state inheritance even when `save_off < 128` (SWA) or `save_off == 1` (R2 parity / Engram history); `DFlash._prepare_context_materialization` preserves `state_save_dst_slots`/`state_save_offsets` via `model_inputs.clone(...)` into `DSpark.materialize_context_direct`; Decoder Replay tail CUDA graphs key on `internal_win_save is not None` and update static save buffers on replay (`model.py:3950-4120`); and Mooncake Store / compact-state boundaries remain cleanly separated (`inputs_maker.py:461-472`, `agent.py:1357-1365`).
- **Zero debug leftovers / stray prints / TODOs** exist in the `lmdeploy/` diffs.
- **V4.1 ragged decode verify + rollback (`DP=1`):** `pack_verify_inputs` aligns `budget_step=batch_size` and `max_q_seqlen=(1 if anchors_only else K+1)` cleanly with `ARSpecCudagraphStrategy.get_max_tokens`, `fill_graph_common_inputs`, `StepContext._get_q_start_loc`, `V41AttentionMetadata`, and GPU-safe padded rollback in `v41_spec_rollback.py`.

However, cold-eye end-to-end tracing uncovered **3 P0 correctness/crash bugs** and **4 P1 high-severity defects** that must be fixed before upstream PR merge:

| ID | Severity | Stack | File & Line | Summary |
|---|---|---|---|---|
| **P0-1** | **P0** | Stack 2 | `dspark.py:2809-2818`, `strategies/ar_spec/step_inputs.py:155-159`, `strategies/ar_spec/model_agent.py:84-99` | **Consecutive-prefill `_draft_probs_scratch` in-place overwrite** silently corrupts probabilistic `p(x)/q(x)` rejection sampling during ramp-up / burst prefills. |
| **P0-2** | **P0** | Stack 2 | `spec_decode/spec_agent.py:330-346, 397, 472`, `dspark_av.py:1004` | **AV + `logprobs` (`max_num_logprobs > 0`) crashes** with `RuntimeError` (`raw_logprobs` has `[T_packed, V]` while `output_token_ids` has `[B*(K+1)]`). |
| **P0-3** | **P0** | Stack 2 | `dspark_av.py:614, 678-681`, `engine/model_agent/agent.py:1456, 1500-1511` | **AV + `DP > 1` crashes / deadlocks** from (a) `dist.broadcast_object_list(..., src=0, group=cpu_tp_group)` passing global rank `0` to non-zero DP replicas, and (b) `pack_verify_inputs` shrinking token counts *after* `_prepare_dp_v1` froze `dp_meta`. |
| **P1-1** | **P1** | Stack 2 | `strategies/ar_spec/model_agent.py:304-317` | **Duplicate `handle.wait()`** in `broadcast_next_token` (once guarded in `finally:`, then unconditionally again at line 317). |
| **P1-2** | **P1** | Stack 2 | `dspark_av.py:1076-1091` | **Pure-greedy `stop_words` `scatter_` duplicate-index race** when token ID `0` is a stop word alongside `-1` padding and `num_ignore_eos > 0`, silently defeating `ignore_eos`. |
| **P1-3** | **P1** | Stack 1+2 | `dspark.py:30, 43`, `hc_shifted_5120.py:29-33`, `config.py:845, 1062`, `dspark_utils.py:37, 55, 138, 297` | **CPU-only / no-TileLang import failure:** pure-config paths (`config.py`, `dspark_utils.py`) import `dspark.py`, which unconditionally top-level-imports `tilelang` & `triton` via `hc_shifted_5120` and `attention/v41.py`. |
| **P1-4** | **P1** | Stack 1 | `engine/inputs_maker.py:1749-1771` | **`do_prefill_default` SSM prefix-cache throttle is unscoped** to all `is_ssm` models (GLM-5.3, Qwen3.5, Mamba), changing batch ramp-up (`min(16, 0.5*B)`) and burst draining for non-V4.1 models. |
| **P2-1** | **P2** | Stack 2 | `model_inputs.py:307-308, 351-352, 469-470, 552-553`, `dspark_av.py:892-893` | Dead write-only fields `packed_q_lengths` & `packed_graph_shape` on core `ModelInputs` / `StepContext`. |
| **P2-2** | **P2** | Stack 2 | `dspark_av.py:497-505, 653-654`, `agent.py:1689-1697` | `DSparkAdaptiveVerification.reset_slots()` has zero callers; recycled state slots leak prior-request stale confidences on the first decode step. |
| **P2-3** | **P2** | Stack 1 | `inputs_maker.py:1382-1385`, `long_context.py:215, 285` | Silent mis-labeling fallback if `len(end_offsets_list) != len(state_save_plan[0])` while `has_internal=True`, plus hardcoded `< 128` V4.1 window literal in model-agnostic `long_context.py`. |
| **P2-4** | **P2** | Stack 2 | `spec_decode/spec_agent.py:386-391, 508` | Unguarded `_guided_spec_logits_process` reshape crash (`scores.view(B, K+1, -1)`) if `SpecModelAgent` is called directly with `layout is not None` and `guided_processors` (currently masked by `engine.py:485`). |
| **P2-5** | **P2** | Stack 1+2 | `tests/pytorch/spec_decode/test_dspark_v41_av_prefix.py`, `tests/pytorch/engine/test_inputs_maker.py` | Unit-test coverage gaps corresponding directly to P0-1..P1-3. |
| **P3-1..4** | **P3** | Stack 2 | `messages.py:1030-1044`, `proposers/dspark.py:89`, `spec_agent.py:758`, `dspark_av.py:1138`, `strategies/ar_spec/model_agent.py:100-105` | Python-API `SpeculativeConfig` method guard parity with CLI, `# noqa: E701/E704` one-liners, `attn_tp=8` fallback default, in-place mutation in `ARSpecExtraInputs.merge`. |

---

## Detailed Findings

### P0 — Merge-Blocking Bugs

#### [P0-1] Consecutive-prefill `_draft_probs_scratch` in-place overwrite corrupts probabilistic rejection sampling (`p(x)/q(x)`)

- **Locations:**
  - `lmdeploy/pytorch/models/deepseek_v41/dspark.py:2809-2818`
  - `lmdeploy/pytorch/strategies/ar_spec/step_inputs.py:155-163`
  - `lmdeploy/pytorch/strategies/ar_spec/model_agent.py:84-99`
  - Trigger path: `lmdeploy/pytorch/engine/inputs_maker.py:1750-1765`
- **Root Cause:**
  `sample_dspark_from_inputs` (`dspark.py:2809-2818`) shares a single pre-allocated `draft_probs` scratch buffer `[max_batches, K, V]` across decode and prefill steps using a head/tail partition:
  - Decode (`is_decoding_step=True`) writes into the head `scratch[:local_batch]`.
  - Prefill (`is_decoding_step=False`) writes into the **tail** `scratch[max_batches - local_batch : max_batches]`, assuming any existing decode requests are already compacted in the head `scratch[:n_decode]`.

  That invariant is violated on the **very first prefill**:
  1. **Prefill 1** (`n1` requests, when `self.step_inputs.model_inputs is None`): `sample_dspark_from_inputs(..., is_decoding_step=False)` writes Prefill 1's `q(x)` into **`scratch[max_batches - n1 : max_batches]`**.
  2. `ARSpecStepInputs.merge_prefill` (`step_inputs.py:155-159`) enters `if self.model_inputs is None:` and executes `self.extra_inputs = extra_inputs` directly — **leaving `self.extra_inputs.draft_probs` pointing into the tail `scratch[max_batches - n1 : max_batches]`** instead of relocating it to `scratch[:n1]`.
  3. **Prefill 2** (`n2` requests, scheduled immediately during ramp-up because `do_prefill_default` returns `True` while `num_active < min(16, max_batches * 0.5)` or during burst drain): BEFORE `merge_prefill` runs, Prefill 2 executes `sample_dspark_from_inputs(..., is_decoding_step=False)` and writes Prefill 2's `q(x)` into **`scratch[max_batches - n2 : max_batches]`**, **overwriting Prefill 1's live `self.extra_inputs.draft_probs` in-place** (for all overlapping tail rows `min(n1, n2)`).
  4. `ARSpecExtraInputs.merge` (`strategies/ar_spec/model_agent.py:84-94`) then copies the corrupted `self.draft_probs` to `base[:n1]` and `other.draft_probs` to `base[n1:n1+n2]`. On the subsequent decode verify step, Prefill 1's requests are verified against **Prefill 2's draft distribution**, silently breaking exact speculative sampling (`p(x)/q(x)`).

  Secondary aliasing hazard in `ARSpecExtraInputs.merge` (`model_agent.py:89-90`): even without a second prefill, if `self.draft_probs` was not at `base.data_ptr()` and overlapped `base[:n_self]` (e.g., `n_self > max_batches // 2`), `base[:n_self].copy_(self.draft_probs)` performs an overlapping in-place copy without cloning `self.draft_probs` first.
- **Concrete Fix:**
  1. In `ARSpecStepInputs.merge_prefill` (`step_inputs.py:155-159`), when `self.model_inputs is None`, relocate `extra_inputs.draft_probs` to `base[:n]` whenever it aliases a tail slice of `_draft_probs_base`:
     ```python
     base = extra_inputs._draft_probs_base
     probs = extra_inputs.draft_probs
     if probs is not None and base is not None and probs.data_ptr() != base.data_ptr():
         n = probs.size(0)
         if n <= base.size(0) and base.device == probs.device:
             tmp = probs.clone()
             base[:n].copy_(tmp)
             extra_inputs.draft_probs = base[:n]
     ```
  2. In `ARSpecExtraInputs.merge` (`model_agent.py:89-90`), also clone `self.draft_probs` before `base[:n_self].copy_(self_tmp)` whenever `self.draft_probs.data_ptr() != base.data_ptr()`.
  3. Add a unit test in `test_dspark_v41_av_prefix.py` exercising **Prefill 1 -> `merge_prefill` -> Prefill 2 -> `merge_prefill` -> Decode verify** with distinct probabilistic distributions and asserting exact per-row `draft_probs` preservation.

---

#### [P0-2] Adaptive Verification crashes with `RuntimeError` when `logprobs` (`max_num_logprobs > 0`) is requested

- **Locations:**
  - `lmdeploy/pytorch/spec_decode/spec_agent.py:330-346, 397, 472`
  - `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:1004`
- **Root Cause:**
  1. When AV trims at least one draft token (`layout is not None`), `target_logits` has packed shape `[T_packed, V]` where `T_packed = layout.rows.numel() < batch_size * (K + 1)`.
  2. `try_pure_greedy_rejection_sample` explicitly returns `None` when `sampling_inputs.max_num_logprobs > 0` (`dspark_av.py:1004`), routing all `logprobs=True` requests through `FusedLogitsProcessor(expanded_sampling_inputs)` (`spec_agent.py:397`), which outputs `raw_logprobs` of shape **`[T_packed, V]`**.
  3. `packed_rejection_sample` returns dense `output_token_ids` of shape **`[batch_size, K + 1]`** (padded with `PLACEHOLDER_TOKEN_ID = -1` beyond each row's accepted prefix).
  4. At `spec_agent.py:472`, `__compute_logprobs(raw_logprobs, output_token_ids, sampling_inputs.max_num_logprobs)` executes (`spec_agent.py:338-341`):
     ```python
     indices = token_ids.flatten().unsqueeze(-1)     # [batch_size * (K + 1), 1]
     clamped_indices = indices.clamp_min(0)
     logprobs = raw_logprobs.gather(-1, clamped_indices)  # raw_logprobs is [T_packed, V]!
     ```
     Because `T_packed < batch_size * (K + 1)`, PyTorch raises **`RuntimeError: Size does not match at dimension 0`**.
- **Concrete Fix:**
  Before calling `__compute_logprobs` at `spec_agent.py:472`, remap `raw_logprobs` through `layout.restore` when `layout is not None and raw_logprobs is not None and sampling_inputs.max_num_logprobs > 0`:
  ```python
  if layout is not None and raw_logprobs is not None and sampling_inputs.max_num_logprobs > 0:
      raw_logprobs = raw_logprobs.index_select(0, layout.restore.flatten())
  ```
  Every accepted token position `0..verified[b]` maps 1:1 to its exact packed row in `raw_logprobs`, while unverified columns carry `PLACEHOLDER_TOKEN_ID` and are discarded downstream via `num_rejected_tokens`. (Alternatively, compute top-k on the smaller `[T_packed, V]` tensor first and `index_select` only the `[T_packed, 1 + max_num_logprobs]` result through `layout.restore.flatten()` to avoid materializing a `[B*(K+1), V]` tensor.)

---

#### [P0-3] Adaptive Verification + `DP > 1` crashes / deadlocks from two compound DP bugs

- **Locations:**
  - `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:614, 678-681`
  - `lmdeploy/pytorch/engine/model_agent/agent.py:1456, 1500-1511`
- **Root Cause:**
  1. **Global rank `0` passed to TP subgroup collective (`dspark_av.py:614, 680`):**
     Both `set_cost_curves` (`L614`) and `select_budget` (`L680`) invoke:
     ```python
     dist.broadcast_object_list(payload, src=0, group=cpu_tp_group)
     ```
     In PyTorch `torch.distributed.broadcast_object_list`, `src` is a **global rank** (whereas `build_layout` in the same file at `dspark_av.py:759` correctly converts via `src_global = dist.get_global_rank(dev_tp_group, 0)`). Under any `DP > 1` + `TP > 1` topology (e.g., `DP2+TP4` where DP replica 1 owns global ranks `[4, 5, 6, 7]`), global rank `0` is not in DP replica 1's `cpu_tp_group`, raising **`ValueError: Invalid source rank 0 for group`** on the first decode step.
  2. **AV packing runs *after* `_prepare_dp_v1` freezes `dp_meta` (`agent.py:1456` vs `1500-1511`):**
     At `agent.py:1456`, `await self._prepare_dp_v1(inputs)` gathers unpacked `num_tokens = inputs.input_ids.numel()` (`batch_size * (K + 1)`) across all DP ranks and freezes `inputs.dp_meta` (`tp_sizes`, `moe_tp_sizes`, `padding_batch_size`, `runtime_size_per_rank`).
     Forty-four lines later (`agent.py:1509`), `av.pack_verify_inputs(...)` shrinks `inputs.input_ids` to `batch_size * q_avg` **independently per DP replica without updating `inputs.dp_meta`**. Downstream MoE AllGather/DeepEP dispatch and `CUDAGraphRunner` (`runner.py:183-188, 337-338`) then see contradictory local token counts vs `dp_meta.tp_sizes` (and divergent `query_len` across DP ranks during full-graph decode), causing tensor-shape crashes or NCCL hangs.
- **Concrete Fix:**
  1. Replace `src=0` with `src=dist.get_global_rank(cpu_tp_group, 0)` at `dspark_av.py:614` and `dspark_av.py:680`.
  2. Either:
     - **(Recommended minimal PR-safe fix):** Explicitly reject `enable_adaptive_verification=True` when `dist_config.dp > 1` during config validation (`dspark.py:validate_v41_dspark_prefix_config` / `dspark_utils.py`) until DP-synchronized AV packing is implemented; **or**
     - **(Full DP AV support):** Move `av.pack_verify_inputs` **before** `_prepare_dp_v1` and synchronize DP-wide `q_avg` / `padding_batch_size` so `dp_meta.tp_sizes` and `CUDAGraphRunner`'s `query_len` match across all DP ranks.

---

### P1 — High-Severity Correctness, Portability & Regression Issues

#### [P1-1] Duplicate `handle.wait()` in `ARSpecModelAgentStrategy.broadcast_next_token`

- **Location:** `lmdeploy/pytorch/strategies/ar_spec/model_agent.py:284-318`
- **Root Cause:**
  ```python
  handle = dist.broadcast(packed, src=src_rank, group=tp_gpu_group, async_op=True)
  try:
      yield handle
  finally:
      if handle is not None:
          handle.wait()
      if not is_src:
          ...
  handle.wait()  # <-- line 317: duplicate unconditional wait!
  ```
  Line `317` waits on `handle` a second time unconditionally after `finally:` already waited on it. If `handle` is `None` (e.g., mocked or synchronous test stub) this raises `AttributeError`; on live distributed backends, double-waiting a completed `Work` handle is fragile across PyTorch/NCCL versions.
- **Concrete Fix:** Remove line `317`.

---

#### [P1-2] Pure-greedy `stop_words` `scatter_` duplicate-index race defeats `ignore_eos` for token ID `0`

- **Location:** `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:1076-1091`
- **Root Cause:**
  In `try_pure_greedy_rejection_sample`:
  ```python
  eff_mask = ((nie.unsqueeze(1) - offs) > 0).unsqueeze(-1) & sm.unsqueeze(1)
  valid_sw = sw.where(sm, 0).unsqueeze(1).expand(batch_size, num_expand, -1)
  logits_3d.scatter_(2, valid_sw, logits_3d.gather(2, valid_sw).masked_fill(eff_mask, -float('inf')))
  ```
  When a batch contains mixed stop-word lengths so `sw` is right-padded with `-1` (`sm == False`), `sw.where(sm, 0)` maps padded slots to index `0`. If any row has legitimate stop word `0` alongside `-1` padding (`sw = [0, -1]`, `sm = [True, False]`) and `nie > 0`:
  - `valid_sw` becomes `[0, 0]`,
  - the scattered values become `[-inf, logit_0]`.
  `scatter_` with duplicate indices is a **non-deterministic write race on CUDA** and deterministically overwrites `-inf` with `logit_0` on CPU, silently breaking `ignore_eos` for token ID `0`. Both the `layout is None` (`L1081-1082`) and `layout is not None` (`L1084-1091`) branches have the identical issue.
- **Concrete Fix:** Replace the gather+`scatter_` with deterministic `scatter_reduce_(..., reduce='amin', include_self=True)` using `src = torch.where(eff_mask, -float('inf'), float('inf'))` (with `dtype=target_logits.dtype`), so `-inf` always dominates duplicate index `0` with zero extra syncs and without even needing a `gather`:
  ```python
  mask_vals = torch.where(eff_mask, target_logits.new_full((), -float('inf')),
                          target_logits.new_full((), float('inf')))
  logits_3d.scatter_reduce_(2, valid_sw, mask_vals, reduce='amin', include_self=True)
  ```

---

#### [P1-3] CPU-only / non-TileLang import breakage reached from core config & validation paths

- **Locations:**
  - `lmdeploy/pytorch/models/deepseek_v41/dspark.py:30, 43`
  - `lmdeploy/pytorch/kernels/cuda/dsv4/hc_shifted_5120.py:29-33` (`import tilelang`, `import triton`)
  - `lmdeploy/pytorch/backends/cuda/attention/v41.py:32-33` (`import triton`)
  - `lmdeploy/pytorch/config.py:845, 1062`
  - `lmdeploy/pytorch/spec_decode/dspark_utils.py:37, 55, 138, 297`
- **Root Cause:**
  While `dspark_av.py:27-31` guards `import triton` with `try/except ImportError`, `deepseek_v41/dspark.py` unconditionally imports `hc_shifted_5120` (line 43, which unconditionally executes `import tilelang`, `import tilelang.language as T`, `import triton` at import time) and `backends/cuda/attention/v41.py` (line 30, which unconditionally executes `import triton`).
  Because `config.py:845, 1062` and `dspark_utils.py:37, 55, 138, 297` import `lmdeploy.pytorch.models.deepseek_v41.dspark` just to call pure-Python config helpers (`has_bundled_v41_dspark_config`, `is_deepseek_v41_bundled_dspark`, `build_v41_dspark_model_config`, `prepare_v41_dspark_hf_config`, `validate_v41_dspark_prefix_config`), **any CPU-only CI runner, Ascend/MACA host, or CUDA environment without `tilelang` installed crashes with `ModuleNotFoundError` simply when validating `SpeculativeConfig(method='dspark')`** — even for Qwen3 / GLM-5.3 DSpark drafts (`dspark_utils._reject_v4` executes unconditionally on every DSpark config!).
  (Note: `deepseek_v41/model.py:45-58` has the same unguarded top-level `hc_shifted_5120` import, though it is only loaded when instantiating `DeepseekV41ForCausalLM`.)
- **Concrete Fix:**
  1. Move the 5 pure-Python V4.1 DSpark config/validation helpers into `lmdeploy/pytorch/configurations/deepseek_v41.py` (or a zero-CUDA `models/deepseek_v41/dspark_config.py`) and point `config.py` and `dspark_utils.py` there.
  2. Guard `hc_shifted_5120` in `dspark.py` and `model.py` with `try/except ImportError` (setting `can_use_shifted_mhc_5120 = lambda *a, **kw: False`) so CPU-only / no-TileLang environments import cleanly.

---

#### [P1-4] `do_prefill_default` SSM prefix-cache throttle applies globally to all SSM models (non-V4.1 regression risk)

- **Location:** `lmdeploy/pytorch/engine/inputs_maker.py:1749-1771`
- **Root Cause:**
  ```python
  ssm_prefix_cache = (
      getattr(self.config, 'is_ssm', False)
      and getattr(self.config, 'enable_prefix_caching', False)
  )
  ```
  This branch activates for **every** SSM / hybrid-SSM model in LMDeploy with `enable_prefix_caching=True` (GLM-5.3-Flash, Qwen3.5, Qwen3-Next, Mamba) — not just DeepSeek-V4.1:
  1. It bypasses the upstream `token_count >= max_prefill_token_num` admission check.
  2. It caps aggressive ramp-up at `num_active < min(16, max_batches * 0.5)` instead of upstream's `max_batches * 0.5`. On high-batch serving (`max_batches = 64..256`), once 16 sequences are active, newly arriving non-cached prompts wait up to `prefill_interval` decode rounds (16 rounds for non-spec SSM models) before admission, increasing TTFT and slowing batch ramp from 16 to 32/64.
  3. Conversely, when `num_waiting >= max(8, int(max_batches * 0.25))`, it returns `True` on every tick until the waiting queue drains below 25%, which can cause back-to-back prefill bursts (and is also the exact trigger for **P0-1**).
- **Concrete Fix:**
  Scope this heuristic to models that opt in (e.g., via `internal_prefill_checkpoint_stride > 0` or a dedicated `CacheConfig` knob defaulting to off for existing SSM models) unless benchmarked for TTFT/TPOT neutrality across GLM-5.3 and Qwen3.5.

---

### P2 — Medium-Severity Integration, Hygiene & Coverage Gaps

#### [P2-1] Dead write-only fields `packed_q_lengths` and `packed_graph_shape` on core `ModelInputs` and `StepContext`
- **Locations:** `lmdeploy/pytorch/model_inputs.py:307-308, 351-352, 469-470, 552-553`; `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:892-893`
- **Root Cause:** Both fields are populated by `pack_verify_inputs` and forwarded into `StepContext`, but have **zero readers anywhere in `lmdeploy/`** (`CUDAGraphRunner` uses `input_ids.size(1) // batch_size` and `V41AttentionMetadata` reads `context.q_seqlens` directly).
- **Fix:** Delete both fields from `ModelInputs`, `StepContext`, and `pack_verify_inputs` to slim core engine diffs.

#### [P2-2] `DSparkAdaptiveVerification.reset_slots()` is never called, leaking stale confidences across recycled state slots
- **Locations:** `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:497-505, 653-654`; `lmdeploy/pytorch/engine/model_agent/agent.py:1689-1697`
- **Root Cause:** `reset_slots` (and `_StaleConfidenceRing._pending_resets`) has zero callers outside tests. Because `_StaleConfidenceRing` is double-buffered (1-step host lag), when Request B reuses state slot `s` freed by a low-confidence Request A, Request B's prefill `record_confidences` copies into `_cpu_slots[write_idx]` while Request B's first decode `select_budget` reads `_cpu_slots[_read_idx][s]` — inheriting Request A's stale confidence and potentially over-pruning Request B's first decode verify step.
- **Fix:** Call `av.reset_slots(_av_prefill_slots_cpu)` on prefill admission (before `av.record_confidences` or on slot release) so recycled slots start at conservative confidence `1.0`.

#### [P2-3] Silent mis-labeling fallback in `_prepare_prefill_cache_inputs` + hardcoded `< 128` window literal in `long_context.py`
- **Locations:** `lmdeploy/pytorch/engine/inputs_maker.py:1382-1385`; `lmdeploy/pytorch/long_context.py:215, 285`
- **Root Cause:**
  1. At `inputs_maker.py:1382`, `if has_internal and len(end_offsets_list) == len(state_save_plan[0]):` silently falls through with `state_save_end_offsets = None` and `model_inputs.state_save_dst_slots = None` if a future bug causes `end_offsets_list` and `state_save_plan[0]` lengths to mismatch. That would cause `_save_cache_checkpoint` to copy **end-of-chunk** state into a slot keyed at the **earlier internal `save_step`**. Raise `ValueError` loudly if `has_internal` and lengths disagree.
  2. `long_context.py:215, 285` hardcode `(seq.input_end_pos - step) < 128` and `(end - save_end) < 128`, coupling model-agnostic `long_context.py` to V4.1's `window_size = 128`. Parameterize via `seq._seq_meta` (e.g., `internal_prefill_checkpoint_max_tail: int = 128`) or document the exact invariant on `CacheConfig.internal_prefill_checkpoint_stride`.

#### [P2-4] Defense-in-depth: `_guided_spec_logits_process` crashes on packed AV logits if invoked directly
- **Location:** `lmdeploy/pytorch/spec_decode/spec_agent.py:386-391, 508`
- **Root Cause:** `Engine._on_add_message` (`engine.py:485`) currently rejects non-`'text'` `response_format` for `dflash`/`dspark`, so normal serving cannot hit this path. However, `SpecModelAgent._rejection_sampling` itself passes `[T_packed, V]` `target_logits` into `_guided_spec_logits_process`, which unconditionally calls `scores.view(batch_size, num_expand, -1)` (`L508`).
- **Fix:** Add an explicit `if layout is not None: raise NotImplementedError('Adaptive verification does not support guided decoding.')` before calling `_guided_spec_logits_process` at `spec_agent.py:386`.

#### [P2-5] Targeted test coverage gaps
- **Locations:** `tests/pytorch/spec_decode/test_dspark_v41_av_prefix.py`, `tests/pytorch/engine/test_inputs_maker.py`
- **Missing high-value unit tests (all runnable on CPU or mock-dist without H200 GPUs):**
  1. Two consecutive probabilistic prefills -> `merge_prefill` -> decode verify asserting zero `_draft_probs_scratch` tail overwrite (**P0-1**).
  2. `SpecModelAgent._rejection_sampling` with `layout is not None` (`anchors_only=False` and `anchors_only=True`) and `max_num_logprobs > 0` (**P0-2**).
  3. `DSparkAdaptiveVerification.select_budget` / `set_cost_curves` on a mock subgroup whose rank 0 has non-zero global rank (e.g., `DP2+TP4` replica 1) (**P0-3**).
  4. `ARSpecModelAgentStrategy.broadcast_next_token` asserting `handle.wait()` is called exactly once (**P1-1**).
  5. `try_pure_greedy_rejection_sample` with `stop_words = [[0, -1], [2, 3]]` and `num_ignore_eos = [2, 0]` verifying token `0` is suppressed (**P1-2**).
  6. Subprocess import test with `CUDA_VISIBLE_DEVICES=""` and `sys.modules['tilelang'] = None` verifying `SpeculativeConfig`, `dspark_utils`, and `ModelConfig` import cleanly (**P1-3**).

---

### P3 — Minor Cleanliness & API Consistency Notes

1. **[P3-1] `SpeculativeConfig.__post_init__` Python-API validation parity (`lmdeploy/messages.py:1030-1044`):** `cli/utils.py:111-112` rejects `enable_adaptive_verification`, `draft_sample_method`, and `confidence_threshold` unless `method == 'dspark'`, whereas `SpeculativeConfig.__post_init__` allows setting them on `method='eagle'`/`'dflash'` (unlike `dflash_block_size`, which IS guarded in `__post_init__`). Add the matching `if self.method != 'dspark': raise ValueError(...)` check.
2. **[P3-2] `# noqa: E704` / `# noqa: E701` one-liners (`proposers/dspark.py:89`, `spec_agent.py:758`):** Expand both to standard multi-line Python for upstream style cleanliness (costs +2 lines; still compact and avoids lint suppressions).
3. **[P3-3] `attn_tp` fallback default (`dspark_av.py:1138`):** `maybe_build_dspark_av` defaults `attn_tp` to `8` when `dist_ctx` is absent; defaulting to `1` avoids silently assuming 8-way TP in single-GPU/test setups.
4. **[P3-4] In-place mutation in `ARSpecExtraInputs.merge` (`strategies/ar_spec/model_agent.py:100-105`):** Mutates `self.output_draft_token_ids` and `self.num_rejected_tokens` before constructing a new `ARSpecExtraInputs`; assigning local variables keeps `merge()` side-effect free.

---

## Verification Checklist Summary

| Focus Area | Status | Notes |
|---|---|---|
| Single-forward internal prefill checkpoint lifecycle (`inputs_maker`, `cache_inputs`, `long_context`, `agent`, `model`, `dspark`) | **PASS (minor P2-3)** | Pre-seed copy in `_restore_cache_checkpoint` preserves `< start` SWA/R2/Engram state; `DFlash._prepare_context_materialization` preserves save tensors; Decoder Replay tail CG properly keys & updates `internal_win_save`. |
| `do_prefill_default` burst / ramp-up / spec-interval & non-V4.1 safety | **WARN (P1-4)** | Unscoped to all `is_ssm` models; verify or gate for GLM-5.3 / Qwen3.5. |
| Mooncake Store & non-compact guardrails | **PASS** | `compact_state_manager is None` gate, connector `state_copies` zero-tail padding (`inputs_maker.py:461-472`), and non-compact decode save guard (`agent.py:1357-1365`) are solid. |
| Slim `spec_decode/` diff (`<120` lines) | **PASS** | Exact Stack-2 numstat across `lmdeploy/pytorch/spec_decode/`: **`+119 / -48`** (8 files). |
| Pure-greedy fast-path edge cases (`stop_words`, `num_ignore_eos`, `bad_words`, `logprobs`, `guided`, `penalties`) | **FAIL (P0-2, P1-2, P2-4)** | `bad_words`, `penalties`, `logits_processors`, `guided`, `max_top_k` (`sampling.py:162` sets `0` if any row `<= 0`) are correctly gated; `stop_words` `0`+`-1` scatter race (**P1-2**), AV+`logprobs` fallback crash (**P0-2**), and unguarded direct `_guided_spec_logits_process` (**P2-4**) need fixes. |
| Packed `int64` `broadcast_next_token` | **FAIL (P1-1)** | Shapes/dtypes align across prefill/decode/chunk/dummy, but duplicate `handle.wait()` at `model_agent.py:317` must be deleted. |
| `_draft_probs_scratch` continuous batching & DP | **FAIL (P0-1, P0-3)** | Consecutive-prefill tail overwrite (**P0-1**) and AV + `DP > 1` `src=0` + post-`_prepare_dp_v1` desync (**P0-3**) are merge-blocking. |
| Upstream PR cleanliness & CPU-only safe imports | **FAIL (P1-3, P2-1, P2-2)** | Zero debug leftovers in `lmdeploy/`; fix CPU/no-TileLang import path (**P1-3**), remove dead `packed_q_lengths`/`packed_graph_shape` (**P2-1**), and wire `av.reset_slots` (**P2-2**). |
