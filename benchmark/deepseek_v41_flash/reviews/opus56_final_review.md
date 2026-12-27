# Phase 5 Merge Gate—Principal Architectural & Code Review

**Scope**
- **Stack‑1** `feat/deepseek-v4.1-flash` @ `3e31c86b`—`/home/daixu/GLM5.3-flash/lmdeploy-ds-v41-flash` (range `00cfa72b..3e31c86b`, 40 commits; Wave 1–3c tail `bedc102d..3e31c86b`).
- **Stack‑2** `feat/deepseek-v4.1-flash-dspark` @ `486d072b`—`/nvme1/home/daixu/daixu_v41_work/worktrees/wt_stack2` (range `3e31c86b..486d072b`, 7 commits).
- Read‑only audit: no files were modified. Prior Phase A design review (`opus56_design_review.md`) was used as the baseline checklist and every item was re‑verified against current source.

---

## 1. Executive Verdict & Merge Gate Table

| Layer | Branch / HEAD | Verdict | P0 | P1 | P2 |
|---|---|---|---|---|---|
| **Stack‑1** (V4.1 SM90 target, single‑forward internal checkpoint, widened replay, replay‑tail CG, scheduler) | `feat/deepseek-v4.1-flash` @ `3e31c86b` | **APPROVE WITH MINOR FIXES** | 0 | 0 | 3 |
| **Stack‑2** (bundled DSpark + Confidence‑Gated AV, thin `spec_decode/` adapter) | `feat/deepseek-v4.1-flash-dspark` @ `486d072b` | **REQUEST CHANGES** | 0 | 4 | 7 |

**Gate summary**
- **Stack‑1** is merge‑clean: no P0/P1 defects found in the new single‑forward internal checkpoint export, widened `<=192` decoder replay, scheduler starvation fix, or replay‑tail CUDA graph lifecycle. Three P2 hardening/dead‑path items (P2‑1..P2‑3) should be folded in before or immediately after merge.
- **Stack‑2** has four P1 defects that must be fixed before merge: (1) a deterministic crash when **guided decoding (response_format / grammar / tool‑call grammar) is combined with AV pruning**, (2) missing `num_ignore_eos` adjustment on the AV bonus row, and (3)/(4) blocking NCCL collectives on the steady‑state AV/draft decode path that violate the zero‑sync design and serialize TP8. None are P0 (no default‑path corruption, deadlock in default config, or unsound math), but P1‑1 and P1‑2 produce wrong/crashing behavior in supported feature combinations, and P1‑3/P1‑4 erase the steady‑state latency benefit of AV/bundled DSpark on 8×H200.

---

## 2. Findings (strictly by severity)

### P0 Blocking
**None.** No default‑path corruption, deadlock, unsound probabilistic acceptance math, or cross‑rank graph divergence was found. Stack‑1 is approved modulo P2; Stack‑2 requires the P1 fixes below.

---

### P1 High‑Priority / Pre‑Merge Recommended

#### P1‑1—Guided decoding + AV packed verify layout → deterministic `RuntimeError` in `_guided_spec_logits_process`
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/spec_decode/spec_agent.py:510` (called from `:388-394`), `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:1034-1046`, `:814-897`
- **Verified code path & trigger:**
  1. `spec_agent._rejection_sampling` first calls `try_pure_greedy_rejection_sample(...)`. That helper explicitly excludes any batch with `guided_processors` (`dspark_av.py:1034-1046`), so **any** guided request falls through to the general path.
  2. When AV is enabled and `packed_rejection_sample` would prune (`draft_budget < batch_size * num_spec_tokens`, or `anchors_only`), `pack_verify_inputs` returns packed inputs whose `target_logits` have `T = sum_i (verified_i + 1)` rows (`dspark_av.py:884-895`; for `anchors_only`, `T = B`) and sets `verification_layout` on `extra_inputs` (`:893`).
  3. `spec_agent.py:388-394` then calls `_guided_spec_logits_process(target_logits, expanded_sampling_inputs, ..., batch_size, num_expand_sampling, draft_token_ids=extra_inputs.output_draft_token_ids)`, unconditionally when `guided_processors` is non‑empty—there is **no `layout is None` guard** (the only layout guard is at `:400` *after* the call).
  4. `spec_agent.py:510` executes `scores_3d = scores.view(batch_size, num_expand, -1)`. With packed logits `[T, V]`, `T = B + draft_budget < B*(K+1)` whenever any pruning occurs (and `T = B` with `num_expand = K+1` on the anchors‑only path), so `view` raises `RuntimeError: shape ... is invalid for input of size ...`. Even if an accidental T were divisible, `apply_serial_bitmask(..., draft_token_ids)` expects rectangular `[B, K+1]` draft ids, which are not in packed row order.
  5. The subsequent `packed_rejection_sample` also asserts `logits.size(0) == layout.rows.numel()` (`dspark_av.py:971-972`).
  - **Trigger:** `--speculative-enable-adaptive-verification` (or config `enable_adaptive_verification=true`) plus any request with `response_format` / grammar / guided processor, on a decode step where AV prunes (which is the normal operating point under load or long KV). No config validation in `spec_decode/dspark_utils.py` or `config.py` rejects `guided + AV`.
- **Concrete minimal fix:** Disable AV pruning (keep the pre‑existing rectangular layout) whenever guided processors are active:
  - Thread a `guided_active = bool(sampling_inputs.response_formats)` (or the already‑computed `guided_processors`) into the packing decision: either in `spec_agent._rejection_sampling` pass `guided_active` to `av.pack_verify_inputs(inputs, extra_inputs, ...)` (currently called from `agent.py`'s forward task *before* `spec_agent`—so store a per‑request bool on `extra_inputs`/`model_inputs`, or check `SamplingInputs.response_formats` is non‑empty on the CPU in the agent), and in `pack_verify_inputs` return `(model_inputs, extra_inputs)` unchanged right after the full‑budget early return (`dspark_av.py:866-868`) when `guided_active` is true. With `layout is None`, the existing `_expand_sampling_inputs` + `_guided_spec_logits_process` rectangular path and `_StaleConfidenceRing` remain valid.
  - Alternatively (larger change): keep packing but rewrite `_guided_spec_logits_process` to apply `apply_serial_bitmask` per request using `layout.rows`/`layout.columns` mapped into `draft_token_ids`, then scatter masked rows back into the packed tensor. Not recommended for merge; the disable‑pruning path is ~5 lines and correct.

#### P1‑2—AV bonus row misses `num_ignore_eos - verified` decrement in `packed_rejection_sample`
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:975-983` (compare `expand_sampling_inputs_packed` at `:899-933`; mask consumed in `lmdeploy/pytorch/engine/logits_process.py:498-502`)
- **Verified code path & trigger:**
  - For every packed verified row, `expand_sampling_inputs_packed` adjusts `random_offsets += columns` and `num_ignore_eos -= columns` (`dspark_av.py:920-931`), so later positions in a request stop masking EOS/stop strings once the ignore window is exhausted.
  - The independent bonus draw at `dspark_av.py:978-983` does:
    ```python
    bonus_inputs = replace(
        request_inputs,
        random_offsets=request_inputs.random_offsets + layout.verified.to(...),
    )
    ```
    It updates `random_offsets` but **does not** subtract `layout.verified` from `num_ignore_eos`. The bonus position is `verified` generated tokens past the request's current `num_ignore_eos` counter (the un‑packed `_expand_sampling_inputs` path gives the bonus position row `num_ignore_eos - K`).
  - `FusedLogitsProcessor.filter_logits` (`logits_process.py:498-502`) masks stop words/EOS while `num_ignore_eos > 0`. With `min_new_tokens`/ignore‑EOS active and AV pruning (`verified < K`), the bonus logits are masked for `K - verified` **extra** positions, so the bonus token is sampled from a distribution that wrongly bans EOS/stop words (and any stop‑word masking applied to `bonus_logits` diverges from the un‑packed path). This is a sampling‑distribution bug, not just a perf issue.
  - **Trigger:** any request with `ignore_eos=True`/`min_new_tokens > 0` (or stop words) decoding with AV enabled on a pruned step. Reproducible deterministically by comparing bonus samples against `layout=None` for the same seed and `verified < K`.
- **Concrete minimal fix:** In `bonus_inputs = replace(...)`, also pass
  `num_ignore_eos=request_inputs.num_ignore_eos - layout.verified.to(request_inputs.num_ignore_eos.dtype)`
  (matching `expand_sampling_inputs_packed`'s `num_ignore_eos` arithmetic; `request_inputs` is the per‑request batched 1‑D tensor, and `layout.verified` is already `[B]`). Add a unit test asserting `bonus` equality between packed (`verified = K-1`) and rectangular layouts for a request with `min_new_tokens`.

#### P1‑3—Blocking NCCL broadcast of AV `capacities` every pruned decode step in `build_layout`
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:764-769`, caller passing `tp_group=gpu_tp_group` at `:873-883`
- **Verified code path & trigger:**
  - `pack_verify_inputs` calls `self.build_layout(..., tp_group=gpu_tp_group if slot_ids.is_cuda else cpu_tp_group)` (`:875-883`) for every decode step where `draft_budget < batch_size * num_spec_tokens`.
  - `build_layout` computes `capacities` on GPU via `_assign_draft_token_budget_kernel`, then executes:
    ```python
    dev_tp_group = getattr(tp_group, 'gpu_group', tp_group) ...
    dist.broadcast(capacities, src=src_global, group=dev_tp_group)
    ```
    with default `async_op=False` → host blocks on a NCCL collective on the hot decode path on every pruned step. That directly contradicts the zero‑sync/async design (contrast `select_budget`, which deliberately uses the **Gloo** `cpu_tp_group` + `broadcast_object_list` at `:709-721`). This also serializes the CPU forward thread against the GPU work of the previous step and can interact badly with CUDA graph capture/replay scheduling.
  - **Trigger:** any TP>1 (e.g. 8×H200 TP8) deployment with AV enabled and any pruning at decode.
- **Concrete minimal fix:** Do the cross‑rank agreement on the **CPU/Gloo** group, as `select_budget` already does:
  - Compute `capacities` deterministically from the host‑available inputs (`slots_np`, `_ring.live_gpu`—or copy the small `[B, K]` confidences to host), run the tiny deterministic `assign_draft_token_budget` logic on CPU (numpy, `[B]` ints), broadcast the int list via `dist.broadcast_object_list(..., group=cpu_tp_group)` (or reuse the `select_budget` result, since `draft_budget` was already agreed on CPU), then H2D a single `[B]` int32 tensor once and keep the rest of `build_layout` on GPU. If the Triton kernel must stay for perf, at minimum make the NCCL broadcast `async_op=True` on a dedicated comm stream and wait its event on the compute stream immediately before the rejection sampler consumes `capacities`—but that still leaves a collective in the critical path; the Gloo/CPU path is the right fix.

#### P1‑4—K blocking NCCL broadcasts per draft step in bundled DSpark probabilistic `sample_proposal`
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/models/deepseek_v41/dspark.py:2002-2141` (broadcast at `:2132-2133`)
- **Verified code path & trigger:**
  - Bundled V4.1 DSpark defaults to `draft_sample_method='probabilistic'` (`spec_decode/dspark_utils.py` bundled default). On TP>1, `sample_proposal` sets `tp_group` to the GPU TP group for the probabilistic branch and, inside the per‑draft‑token loop (`for idx in range(...)`, `:2110-2135`), calls `dist.broadcast(sampled_i, src=tp_src_rank, group=tp_group)` **for each of the K draft positions** with default `async_op=False`.
  - Only the owner rank (`tp_src_rank`) computes local logits (`_compute_sharded_local_base_logits` / full head); non‑owner ranks skip sampling (`sampled_i = torch.empty((batch_size,))`). In the probabilistic path all sampling and the autoregressive Markov‑embed step happen on the owner; non‑owner ranks only need the final `proposal_ids` tensor.
  - **Trigger:** 8×H200 TP8 bundled DSpark decode (the headline deployment) → 4–5 blocking NCCL broadcasts per proposal step on top of the target forward, plus a host sync each.
- **Concrete minimal fix:** Remove the per‑iteration `dist.broadcast(sampled_i, ...)` (`:2132-2133`). Keep filling the preallocated `proposal_ids[:, idx]` on the owner (non‑owner leaves it uninitialized), and after the loop do **one** broadcast of the whole `proposal_ids` tensor on the GPU TP group:
  ```python
  if tp_group is not None:
      dist.broadcast(proposal_ids, src=tp_src_rank, group=tp_group)
  ```
  (The greedy sharded path that needs per‑step agreement via `all_reduce(MAX)` is a separate `else` branch and is unaffected.) Then convert that single broadcast to async on the existing post‑broadcast/comm stream if desired, mirroring `ARSpecExtraInputs.post_broadcast`.

---

### P2 Polish / Follow‑up

#### P2‑1—Decoder replay DP TP‑subgroup override updates only own `gathered` entry → possible cross‑TP divergence
- **Stack:** Stack‑1
- **Location:** `lmdeploy/pytorch/models/deepseek_v41/model.py:2898-2906`
- **Verified code path & trigger:** In `_build_decoder_replay_plan`, when `attn_tp_ws > 1` and some TP peer in `tp_ranks` has `local_wants=False`, the current rank sets `local_wants=False`, `rows=None`, `replay_meta=None`, `local_kept = int(num_tokens) if ... else int(v41_meta.q_seqlens.sum().item())`, and then updates only `gathered[my_rank] = (False, local_kept)`. Because `local_kept` here is the *untrimmed* total token count and may differ from a peer's previously gathered *trimmed* `local_kept` (e.g. `128*bsz`), each rank's `all_kept` list still contains the other TP peers' stale trimmed values, so `_build_dp_replay_updates` can compute different `dp_token_counts`/`tp_sizes`/`replay_max_tokens` per TP peer. The override is a defensive path (normally TP peers agree on `local_wants`, since `q_seqlens`/`save_offsets` are identical across TP), but if it ever fires the DP `_gather_tp_sizes`/token counts would not agree across ranks.
- **Concrete minimal fix:** Replace `gathered[my_rank] = (False, local_kept)` with
  ```python
  for r in tp_ranks:
      gathered[r] = (False, local_kept)
  ```
  since the untrimmed `local_kept` (`num_tokens`/`sum_q_seqlen`) is identical across TP peers. Also recompute `all_kept` from `gathered` afterwards (already derived after this block, so the single change suffices).

#### P2‑2—Silent fallback when internal checkpoint end offsets length mismatches `state_save_plan` → internal checkpoint misclassified as exact‑end
- **Stack:** Stack‑1
- **Location:** `lmdeploy/pytorch/engine/inputs_maker.py:1354-1385` (especially `:1382-1385`); consumer `lmdeploy/pytorch/engine/model_agent/agent.py:274-296, 310-314, 317-327`
- **Verified code path & trigger:** `_prepare_prefill_cache_inputs` builds `end_offsets_list` only for sequences whose `seq.prefix_cache.pending_save.is_pending` (`:1365-1368`), while `state_save_plan[0]` is the source‑slot tuple from `state_checkpoints.reserve_prefill_save_batch(messages, save_steps)` (`:1313`). If the two lengths ever differ (e.g. a save reservation produced for a sequence without a pending checkpoint entry, or a future save planning change), the condition `if has_internal and len(end_offsets_list) == len(state_save_plan[0])` is false and the function **silently** leaves `state_save_end_offsets=None`, `state_save_dst_slots=None`, `state_save_offsets=None`. Downstream:
  - `_split_state_save_plan` returns `(None, state_save_plan)` (agent.py:281-282) → optimization: treats the pending internal checkpoint slot as an exact‑end checkpoint;
  - `_restore_cache_checkpoint` does not pre‑seed the dst slot from the live slot (:312-314);
  - the model forward sees `save_dst_slots is None` and skips the internal window/r2/Engram export;
  - `_save_cache_checkpoint` then copies the **post‑forward end‑of‑chunk** state into the checkpoint slot (:325-327), while the KV save plan/metadata place that checkpoint at `save_step` (earlier in the chunk). A later request hitting that prefix checkpoint restores KV at `save_step` with SSM/window/Engram state from `chunk_end`—silent cache corruption.
  - Even if the two lists are currently always the same length by construction, a silent numeric fallback on a cache‑correctness invariant is unacceptable.
- **Concrete minimal fix:** When `has_internal` is true and the lengths do not match, raise `ValueError(f'state_save_end_offsets length mismatch: {len(end_offsets_list)} vs {len(state_save_plan[0])}')`; and/or build `dst_slots`/`save_offsets`/`end_offsets_list` in one pass over `zip(state_save_plan[0], state_save_plan[1], messages)` keyed by source slot to guarantee alignment. Keep the exact‑end `tail_delta == 0` entries included, as today.

#### P2‑3—Per‑sequence `.item()` D2H syncs in `_prepare_prefill_cache_inputs`
- **Stack:** Stack‑1
- **Location:** `lmdeploy/pytorch/engine/inputs_maker.py:1367-1369`
- **Verified code path & trigger:** For each pending sequence, `q_len = int(model_inputs.seq_length[idx].item())` and `hist_len = int(model_inputs.history_lengths[idx].item())` force a device→host sync per sequence per prefill submission (plus pending.step read). Prefill is not the decode hot path, so severity is P2, but with large batches of short chunks (DP8 long‑context chunking) this adds serial syncs in the scheduler thread.
- **Concrete minimal fix:** Compute `q_lens = model_inputs.seq_length.cpu()` and `hist_lens = model_inputs.history_lengths.cpu()` once (or `tolist()` once each) outside the loop and index Python lists; no per‑sequence `.item()`.

#### P2‑4—Dead code: `uniform_ep_token_hint` has no call sites
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:118-132`
- **Verified code path & trigger:** Tree‑wide grep for `uniform_ep_token_hint` (both `lmdeploy/` trees) returns only the definition. It also performs a host `dist.all_gather_object`, which would be a sync collective if ever wired into decode.
- **Concrete minimal fix:** Delete the function (or wire it deliberately if an EP token‑hint unification path is planned, but then it must be CPU/Gloo/asynchronous).

#### P2‑5—`ARSpecExtraInputs.merge` silently drops `draft_confidences` when only one side has them
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/strategies/ar_spec/model_agent.py:70-107` (confidences at `:75-78`); consumer `dspark_av.py:520-549` (`_StaleConfidenceRing.record`)
- **Verified code path & trigger:** `confidences` is only concatenated when **both** `self.draft_confidences` and `other.draft_confidences` are non‑None; if one side is `None`, the merged `ARSpecExtraInputs.draft_confidences` becomes `None` for the whole merged batch. On the next step, `pack_verify_inputs` reads `conf_live = getattr(extra_inputs, 'draft_confidences', None)` (`dspark_av.py:869`) and `build_layout(..., confidence_probs=conf_live)` falls back to `_ring.live_gpu` only for slots present in the ring; if `record(None)` skips updating slots (`:520-549`), those slots keep stale confidences (or zero‑initialized live buffer), steering budget selection incorrectly for the affected requests. Reachable if microbatch/merge combines an AV‑producing decode batch with a sub‑batch that has no confidences (e.g. a prefill/dummy/anchors sub‑batch or after a partial reset).
- **Concrete minimal fix:** When exactly one side is `None`, fill the missing side with ones `(n, K)` (max confidence = never prune) before `torch.cat`, or assert both‑or‑neither with a clear error if merge is only ever called for uniform decode batches.

#### P2‑6—Redundant second `handle.wait()` in `ARSpecExtraInputs.broadcast_next_token`
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/strategies/ar_spec/model_agent.py:284-317` (`finally:` wait at `:306-307`, stray `handle.wait()` at `:317`)
- **Verified code path & trigger:** The contextmanager already waits in `finally` before copying non‑src slices. The unconditional `handle.wait()` after the `finally` block is a duplicate (currently harmless because `Work.wait()` is idempotent, but it obscures the async handoff and would become a bug if the handle were ever swapped for a one‑shot future/waitable).
- **Concrete minimal fix:** Delete line `:317`.

#### P2‑7—`maybe_build_dspark_av` defaults `attn_tp` to 8 when `dist_cfg` is unavailable
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:1128-1149` (`:1138-1139`), cost tables `:415-460`
- **Verified code path & trigger:** `dist_cfg = getattr(dist_ctx, 'dist_config', None) or getattr(specdecode_config, 'dist_config', None)`; `SpecDecodeConfig` has no `dist_config` attribute, so if `dist_ctx` is `None` (as in some unit tests/offline builds) or lacks `dist_config`, `attn_tp` silently defaults to **8**. That selects the TP8 analytical cost curve on TP1/TP4 hardware, mis‑ranking budgets until online profiling overrides (and potentially biasing the first steps).
- **Concrete minimal fix:** Derive `attn_tp` from the live process group when available, e.g. `get_tp_world_rank('attn')[0]` (it returns `(1, 0)` before init, which is a sane default), falling back to `getattr(dist_cfg, 'attn_tp', 1)`; pass `1` (not `8`) as the final default so unknown topology takes the conservative TP1 table.

#### P2‑8—Host slot list fallback still performs a D2H sync in `pack_verify_inputs`
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/models/deepseek_v41/dspark_av.py:841-849`; producer/refresher `lmdeploy/pytorch/engine/model_agent/agent.py:1503-1505, 1688-1697, 637`
- **Verified code path & trigger:** `slots_np` uses the maintained `_av_decode_slots_cpu` only if `slots_cpu is not None and len(slots_cpu) == batch_size`; otherwise `slots_np = slot_ids.detach().cpu().numpy()`—a device→host stall on the decode hot path. After `reset_runtime_state()` (`agent.py:637` sets it to `None`, e.g. sleep(2) wakeup or decode after a restart), and on the first step where the merged prefill/decode tracking leaves it `None` (`:1690-1697`), exactly this fallback fires once.
- **Concrete minimal fix:** Maintain `_av_decode_slots_cpu` across wakeup/reset by reconstructing it from the scheduler/inputs maker host state (the agent already has the `ModelInputsDelta` slot metadata on CPU at `:1424-1445`), or at minimum assert/log when the fallback path is taken so the sync is observable in profiling rather than hidden.

#### P2‑9—Owner‑rank `_draft_probs_scratch` is never released on `sleep(2)`/`release`
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/models/deepseek_v41/dspark.py:2701-2722`; agent lifecycle `lmdeploy/pytorch/engine/model_agent/agent.py` (no reference to `_draft_probs_scratch` anywhere in `agent.py`; `spec_agent.cache_engine/state_cache_engine` are cleared in sleep(2)/release)
- **Verified code path & trigger:** `alloc_dspark_draft_probs_scratch` allocates on the attn‑TP owner rank a `[max_batches, num_spec_tokens, vocab_size]` **float32** tensor (`agent._draft_probs_scratch`) and binds it to the draft model (`object.__setattr__(draft_model, '_draft_probs_scratch', ...)`). For `max_batches=256, K=5, V≈129k` this is ≈0.66 GB per owner rank. Neither the agent `sleep(2)` path nor `DSpark.on_sleep/on_release` (`dspark.py:2436-2460`) drops it, and the model stores a reference to the same tensor. Under RL `sleep(1)/sleep(2)` memory offload, this tensor stays resident and is invisible to the offload accounting, shrinking the memory reclaimed for KV cache / weight CPU offload and risking OOM on wakeup re‑allocations.
- **Concrete minimal fix:** In the agent's sleep(2) path, set `self._draft_probs_scratch = None` and `object.__setattr__(draft_model, '_draft_probs_scratch', None)` (after clearing `spec_agent`); restore by calling `alloc_dspark_draft_probs_scratch(self)` on wakeup (or register it with the state‑cache memory reservation so it is counted in `_reserve_state_cache_mem`).

#### P2‑10—Multiple `.tolist()` D2H syncs per `_slice_prefill_context_with_internal_save` call
- **Stack:** Stack‑2
- **Location:** `lmdeploy/pytorch/models/deepseek_v41/dspark.py:1446-1568`
- **Verified code path & trigger:** The bundled‑DSpark long‑prefill / internal‑checkpoint path reads `q_seqlens`, `acc_lens`, `state_ids`, `history_lengths`, and save slot/offset tensors with several `.tolist()` calls to build the live+checkpoint row ranges and choose disjoint vs overlapping dual‑slot copies. This runs only on context materialization for prefill / internal checkpoint export (not steady‑state decode), so it is acceptable for correctness, but for long DP8 chunked prefills with many short chunks the host round trips add per‑chunk scheduler latency.
- **Concrete minimal fix:** Batch all needed 1‑D tensors into a single CPU transfer (e.g. `torch.stack` on GPU then one `.cpu()`, or keep the metadata on CPU from the inputs maker) and slice Python lists from one host copy.

---

## 3. 4‑Pillar Verification Checklist (verified clean areas with citations)

### Pillar 1—PR readiness & clean 2‑layer stack separation—**CLEAN**
- **Zero leakage of upstream `#5383` / `#5384`:** `git diff 3e31c86b..486d072b --stat` filtered for `dp_utils|ray_local_ipc|ray_executor|event-driven|af_unix` is empty; tree‑wide `grep -rn "ray_local_ipc\|AF_UNIX\|event-driven\|EventWait\|poll_events"` in both `lmdeploy/` trees returns nothing. No event‑driven DP wait fields or AF_UNIX IPC transport code was pulled in.
- **Stack‑2 boundary cleanliness:** Stack‑2's changes under `lmdeploy/pytorch/spec_decode/` are 119 insertions / 48 deletions across the adapter files (`spec_agent.py`, `reject_sampler.py`, `dspark_utils.py`, `proposers/dspark.py`, `proposers/dflash.py`, `proposers/base.py`, `base.py`, `config.py`); all substantive DSpark/AV logic lives in the new model files `lmdeploy/pytorch/models/deepseek_v41/dspark.py` and `dspark_av.py`, and DSpark config/validation in `lmdeploy/pytorch/spec_decode/dspark_utils.py`. The V4.1 target hooks added in Stack‑1 (`configurations/deepseek_v41.py`, `model.py` `snapshot_spec_state`/`commit_spec_state`, `v41_meta`) are separate from DSpark/AV, and Stack‑2 gates bundled DSpark through `is_deepseek_v41_bundled_dspark`/`prepare_v41_dspark_hf_config` and `validate_dspark_target_config` (V4.1 target ↔ bundled draft pairing enforced).
- **Non‑V4.1 isolation of stack glue:** `is_ssm` (used to gate the scheduler/inputs‑maker changes, `inputs_maker.py:1749-1758`) is set only by the DeepSeek‑V4/V4.1 config bridges (`configurations/deepseek_v4.py:163`, `configurations/deepseek_v41.py:251`). `DSparkConfig`/`SpecDecodeConfig` additions (`enable_adaptive_verification`, `draft_sample_method`, `confidence_threshold`, `bundled_draft`, `ring_storage_capacity`) are only consumed for `method == 'dspark'`/`dflash` under `dspark_utils.py` validation.
- **CPU‑safe lazy imports:** `from ..models.deepseek_v41.dspark_av import ...` is performed inside `_rejection_sampling` (`spec_agent.py:376`), not at module import; `dspark_av.py` imports Triton/dist lazily inside functions; `dspark_utils.py` and `config.py` import only pure Python/config helpers at top level. No `torch.cuda` calls at import time.
- **Tests & leftovers:** New/extended tests present (`tests/test_lmdeploy/test_deepseek_v41_encoding.py` +1778 lines, `tests/pytorch/kernel/test_v41_mxfp4_moe.py`, `tests/pytorch/test_flashinfer_allreduce.py` +45, `tests/pytorch/paging/test_prefill_scheduler.py`, `tests/pytorch/nn/test_moe_deepep.py`). No debug prints/breakpoints or leftover feature flags found in the diffs.

### Pillar 2—Single‑forward internal checkpoint export, widened `<=192` replay, scheduler—**CLEAN (modulo P2‑1..P2‑3)**
- **Stride plumbing:** `CacheConfig.internal_prefill_checkpoint_stride` (`config.py`) is populated to `V41_BLOCK_SIZE=64` in `configurations/deepseek_v41.py`; `SequenceMeta.internal_prefill_checkpoint_stride` (`messages.py:232`) is set only for non‑compact, `is_ssm`, prefix‑cache, non‑Mooncake‑Store sequences (`paging/scheduler.py:120`); forwarded through `CacheCheckpointInputs.state_save_end_offsets` with validation (`cache_inputs.py`) and `ModelInputs.state_save_dst_slots`/`state_save_offsets` (`model_inputs.py`); consumed by `model.py:_v41_c2_internal_save` (`:198-...`), `_build_internal_window_save` (`:255`), Engram `_update_history_cache` (save offsets at `model.py:3337-3345`), and both `agent.py` split plans (`:274-297`) and `inputs_maker.py` prefill save paths (`:1354-1395`).
- **`save_off == 1` / `save_off < 128` and ring wrap:** The checkpoint destination slot is pre‑seeded from the sequence's live slot **before** the forward (`agent.py:310-314`, `_restore_cache_checkpoint` → `copy_slots(*internal_plan, checkpoint_only=True)`), then the model's dual‑destination pack (`v4_pack_window.py:159` `pack_window_tokens_fp8(..., dst2_cache, slot2, positions2)`; `_build_internal_window_save` at `model.py:255` selects `[save_step-128, save_step)` with `tok_abs_pos % ring_cap`) overwrites only positions covered by the current chunk while inheriting earlier ring rows from the pre‑seed. So partial‑window checkpoints (`save_step - hist < 128`) and mid‑chunk save offsets ≥1 are correct; `tail_delta < 0 or tail_delta >= q_len` raises (`inputs_maker.py:1371-1376`). Same pattern for the bundled draft context (`dspark.py:_slice_prefill_context_with_internal_save:1446-1568`, live `[valid-win, valid)` and checkpoint `[min(soff,valid)-win, min(soff,valid))`, unified dual‑slot when overlapping, separate copy when disjoint, plus `_run_context_kv_proj_and_pack` dual‑dst at `:1416-1444`).
- **Long‑context planning agreement:** `limit_long_context_checkpoint` (`long_context.py:200-210`) accepts internal export when `(input_end_pos - step) < 128 and (step - num_history_ids) % internal_stride == 0`, matching `plan_long_context_chunk` (`long_context.py:250-259` for `save_end == end` or `(end - save_end) < 128 and (save_end - start) % internal_stride == 0`); `_PrefillReorderer._estimate_long_chunks` (`prefill_scheduler.py:167-174`) treats both compact and internal strides as ordinary‑chunk estimates, so no extra forced cuts are introduced.
- **Widened `<=192` replay interaction:** `_build_local_decoder_replay` (`model.py:2716-...`) returns `None` for decoding (`v41_meta.is_decoding`), dummy, `require_all_logits`, and `max_q <= window`; the fast uniform path avoids `.tolist()` via `sum_q_seqlen`/`num_tokens`; the DP branch (`:2825-2925`) skips collectives when `global_decoding` (`:2868-2872`), uses CPU `all_gather_object` on a group covering all ranks, and builds `_V41DPReplayUpdates` (`:2588-2627`) with restored `DpMeta` fields after the cut (`:3723-3724`). The replay tail rebuilds the internal window checkpoint save plan against `replay_meta` (`:3527-3531`) and enlarges the CG eligibility cap to `min(2*window-1, window+64)` when `save_dst_slots` is present (`:3538-3542`), covering `[save_step-128, save_step)` rows when `save_end - chunk_start <= 64`. Replay is disabled under `capturing`, `enable_deterministic`, `return_routed_experts`/`_any_rank_return_routed_experts` (`:2833-2840`), microbatch (`:2837`), `get_dcp_world_rank > 1`, early aux (`:2841`), MooncakeStoreConnector (`:2845`), and late aux layers `[37,38,39]` are kept out of the trimmed tail via `aux_layers`/`_has_early_aux_hidden_states(cut)` (`:2795` and late capture branch at `:3590-...`); replay CG additionally requires `replay_dp_updates is None and dp_meta is None and image_mask is None and all_routed_experts is None` (`:3548-3557`).
- **Scheduler (`do_prefill_default`):** The spec‑aware `prefill_interval` and ramp‑up/burst drain branches are inside `if ssm_prefix_cache:` (`inputs_maker.py:1749-1772`), gated on `config.is_ssm and enable_prefix_caching` (`:1056-1058`); the non‑SSM legacy path (`:1774-1797`) is byte‑for‑byte the prior logic (consecutive decode cap, `max_prefill_token_num`, `max_batches*0.5`). `_interleaved_prefill_enabled()` preserves the decode‑turn accounting contract; no non‑V4.1 behavior change.

### Pillar 3—Bundled DSpark + AV zero‑sync safety & replay‑tail CUDA graphs—**CLEAN except P1‑1..P1‑4 / P2‑4..P2‑10**
- **Collective groups:** AV budget selection uses Gloo `cpu_tp_group` + `dist.broadcast_object_list` (`dspark_av.py:709-721`); packed layout uses NCCL GPU broadcast (P1‑3); `_assign_draft_token_budget_kernel` implements deterministic binary‑search threshold survival with a shared scratch and is invoked identically on all TP ranks before the broadcast (so capacities agree); EP token hint helper is uncalled (P2‑4).
- **Probabilistic owner sampling math:** `_sample_gumbel_max` (`dspark.py:1131-1168`) computes `probs = softmax(logits / temperature)` into `probs_out`, perturbs by `Exponential(1)` and takes `argmax(probs / E)` (equivalent to Gumbel‑max on log‑probs), with per‑request greedy override; greedy‑row draft probs are near one‑hot and greedy rows are excluded from p/q sampling via `is_greedy = request_inputs.top_k == 1` / `logits.where(top_k==1, filtered)` (`dspark_av.py:985-991`) and the `forward_greedy` path. Owner scratch is `[max_batches, num_spec, vocab]` FP32 per attn‑TP owner (`dspark.py:2701-2722`), sliced by owner and returned through `run_dspark_propose_epilogue`; `ARSpecExtraInputs.clone/update/merge` slice/repair from `_draft_probs_base` with zero‑fill for missing batches (`strategies/ar_spec/model_agent.py:60-135`), and `spec_agent` clears `draft_probs`/`verification_layout` on new extra inputs (`spec_agent.py:360-367`).
- **Sampling expansion & fast greedy:** `expand_sampling_inputs_packed` (`dspark_av.py:899-933`) correctly maps rows (`index_select`) and adjusts `random_offsets += columns`, `num_ignore_eos -= columns` for verified rows; bonus row lacks the `num_ignore_eos` decrement (P1‑2). `try_pure_greedy_rejection_sample` (`:1026-1125`) declines when `layout` is None? (it requires layout), when guided processors/logprobs/logits_processors/repetition penalty/ngram/bad_words are active, applies stop‑word masking per packed row (`sw.index_select(0, layout.rows)`), handles `anchors_only`, adjusts `num_ignore_eos` per row (`nie.index_select(0, layout.rows) - layout.columns`), clamps draft ids non‑negative, and computes `last_token_indices = layout.offsets[:-1] + (num_spec - num_rejected).clamp_min(0)`.
- **Two‑region `128+8=136` ring & 3‑state rollback:** `compute_v41_dspark_ring_capacity` (`dspark.py:157-174`) returns `window_size + aligned(max(min_scratch, block_size+2))` = `136` for `window=128, block_size=5`, with Region A `[0,128)` committed context at `abs_pos % window` and Region B `[128,136)` ephemeral draft rows—no anchor aliasing, both partitions aligned. Target rollback: `snapshot_spec_state`/`commit_spec_state` (`model.py:4266`, `:4361`) auto‑snapshot when `v41_meta.is_decoding and max_q_seqlen > 1` (`:3240-3260`, captured graph txs tracked by `input_ids.data_ptr()` and restored in `fill_buffers_cudagraph`), `V41SpecTransaction` (`v41_spec_rollback.py:964`, `:1041`) commits window `v41_window_kv_fp8` split layout `[W*576 | W*8]` via `restore_window_slots_fp8` (`:441`) with `accepted_ring` exclusion for rejected rows, `v41_compress_state_r2` last even/odd slots, and `v41_engram_history` concat `[-hist_w:]`; `slot < 0` padding rows are skipped; PyTorch fallback mirrors the same split layout and r2/Engram logic (`model.py:4361-4500`). Agent `_commit_model_spec_state` passes `accepted_lengths = (num_spec+1 - num_rejected).clamp_min(0)` with `state_offsets/history_lengths/seq_length` from the unpacked inputs; under AV packed layout `inputs.seq_length = layout.q_seqlens = verified+1`, so `accepted_lengths ∈ [1, verified+1]`, and the snapshot width `max_q_seqlen = max_width` (non‑anchors) covers all rejected rows; anchors‑only yields `accepted = 1 = q`, so rollback is skipped.
- **Replay‑tail CG safety (Stack‑1):** `_build_replay_tail_graph_key` (`model.py:3876`) is TP‑rank invariant (no `data_ptr`; keys on dtype/shape/flags, `sum_q_seqlen`, `sum_kv_seqlen`, `compress_width`, `kv_floor is not None`, `ring_storage_capacity`, token/slot tensor numels); pointer changes are tracked separately in `self._replay_tail_cache_ptrs = (state_cache(...cut), main_kv, index_k, r1_kv, r1_idx)` (`:4009-4011`) and invalidate graphs; graphs live in a private shared pool and when `len >= 16` return `None` instead of evicting (`:4067`, `_V41_REPLAY_TAIL_GRAPH_MAX_ENTRIES=16` at `:125`); `max_kv_seqlen > 65536` returns `None` (`:3976`, `:126`); `_can_capture_replay_tail_cudagraph` (`:2669-2712`) checks `envs.v41_decoder_replay_cudagraph`, FlashInfer AR `_disabled`, `supports(dtype)`, `_workspace/_hidden_dim/_dtype`, `_max_size` vs `_V41_FLASHINFER_MAX_TOKEN_NUM`/row bytes, and `_supports_input`—matching the actual `FlashInferAllReduce` attributes (`backends/cuda/comm/flashinfer_allreduce.py:102, 106, 113-148, 216-218`). `_clear_replay_tail_graphs` (`:2129-2135`) synchronizes before clearing and resets `_replay_tail_cache_ptrs = None`; it is invoked on sleep/reset paths.

### Pillar 4—RL lifecycle, VL `#5336`, S3 `runai_streamer`, non‑V4.1 regression safety—**CLEAN**
- **`sleep(1)` / `sleep(2)` / `wakeup`:**
  - Engram DP8 NVLink peers (`engram.py:896-995`): `on_sleep(1)` copies weights/scales to pageable CPU, records peer meta `(peer_gpu_pg, peer_cpu_pg, peer_rank, peer_world_size, part_rows)`, closes the peer handle with `barrier=True`; `on_wakeup` re‑`allocate_and_connect_peer_shard`, copies back, `torch.cuda.synchronize`, `peer_handle.barrier()` before `set_tables` (which defaults `weight_populated=True`, `scale_populated=True` at `:655-678`), or falls back to `load_from_source`; CPU placement parks persistent `/dev/shm` handles with `park_persistent_cpu_shm_handle` on `level>=2` (`:914-924`) and releases on `on_release` (`:1021-1049`). No `is_loaded` false‑negative after peer wakeup.
  - MegaMoE/MXFP4 post‑`sleep(2)` warmup guard (`ec3d180a`): `_is_unmaterialized_warmup` (`v41_mega_moe_fp4.py:637-653`) only matches `not repacked, not needs_repack, target_device not meta, weights on device`; forward returns `hidden_states.new_zeros(...)` with a one‑time warning instead of raising (`:791-803`); the same guard is in `v41_mxfp4.py:454-470`; `requires_weight_repack = True` is added only on the V4.1 `Sm90V41FP4MegaMoEImpl`/`FlashInferV41MXFP4MoEImpl`, while shared `backends/cuda/moe/v4_fp4.py` / `nn/moe/v4_fp4.py` only gain the default‑False hooks (non‑V4.1 unaffected). `swiglu`/`activation_clamp=10.0` ordering and EP‑uniform `num_tokens_for_block_m` (`v41_mega_moe_fp4.py:19-25, 396, 479-480, 494-527`) remain intact; `SymmBuffer` `release_workspaces`/`restore_workspaces` and `clear_context_materialize_graphs` on sleep/wakeup/release in `dspark.py:2436-2460` with `_refresh_derived_weights` and `wo_a` on_wakeup.
  - `V41GroupedWoA`/`v41_mxfp8_gemv.py` pointer stability: `on_sleep`/`on_wakeup` only swap contents in place and re‑refresh derived weights through `begin_weight_update`/`abort_weight_update`/`update_weights` (`model.py:2927-...` `_refresh_derived_weights`, `dspark.py:2391-2435`), preserving captured graph pointers; `dspark.py` RL `update_weights` handles shared `embed`/`head` and `mtp.*` split via `_loaded_checkpoint_keys`/`begin_weight_update` semantics (`:2180-2240`).
- **`#5331` R3 (`return_routed_experts`):** `enable_return_routed_experts`/`set_global_return_routed_experts` (`model.py:1926, 2082, 2117-2119`); disables replay (`:2840`) and replay‑tail CG (`:3548`); routed experts returned via output buffers and sliced in `get_outputs_cudagraph` (`:2250-2262`).
- **`#5336` VL:** `bias_vl` always allocated for strict weight accounting (`model.py:1332-1333`), applied via `torch.where(image_mask..., self.bias_vl, bias)` (`:1460`), loaded via `...ffn.gate.bias_vl` mapping (`:4643`, and draft `dspark.py:2375`); expanded image IDs and context tool‑image order landed in `bedc102d`; replay disabled whenever `image_mask is not None` (`:3552`).
- **S3 `runai_streamer` 3‑shard draft loading:** `DSpark.is_unused_checkpoint_weight` (`dspark.py:2337-2346`) streams only `mtp.*` shards (`00044..00046`, exact key set from `expected_checkpoint_weight_names` `:2344`), and `load_weights` skips unused checkpoint names before loading (`:2598-2604`), so no re‑streaming of shards. Missing weights are checked as `expected_checkpoint_weight_names() - _loaded_checkpoint_keys` (`:2505`).
- **Non‑V4.1 regression isolation:** Scheduler changes gated on `is_ssm` (V4 only); `input_maker` internal‑stride path gated on `SequenceMeta.internal_prefill_checkpoint_stride` (set only by V4.1 config); `agent.py` `_split_state_save_plan`/pre‑seed no‑ops when `state_save_end_offsets is None` (legacy exact‑end behavior identical); replay/replay‑tail CG disabled by `envs.v41_decoder_replay*` and `_can_use_decoder_replay` for non‑V4.1 models; `comm/policy.py`, `blockedf8_modules.py`, `blocked_gemm_fp8.py`, `blockedf8_modules.py` have no behavioral changes beyond the V4.1 `requires_weight_repack=False` default hooks; `v4_pack_window.py` dual‑dst args are keyword‑only optional, preserving single‑dst callers.

---

**Recommendation:** Merge **Stack‑1** (`3e31c86b`) now, applying P2‑1..P2‑3 as a small follow‑up or fold‑in. Hold **Stack‑2** (`486d072b`) until P1‑1 through P1‑4 are fixed and covered by tests (guided + AV packed decode, `num_ignore_eos` bonus parity, and no host‑blocking NCCL on the AV/draft decode path); P2‑4..P2‑10 can land in the same cleanup.
