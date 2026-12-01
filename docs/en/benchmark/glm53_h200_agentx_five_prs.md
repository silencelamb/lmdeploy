# GLM-5.3-Flash AgentX and GSM8K on 8×H200

The five-PR stack passed at **C110** with **2,101.24 decode tok/s, 2.3647 completed requests/s and 1.4076 good requests/s**. C120 reached 2,289.28 tok/s and missed the 25 ms median TPOT gate at 25.29 ms. Among its measured windows, C100 delivered the highest request-level goodput, **1.4766 good requests/s**.

[Follow-up: nine-PR serving results and GSM8K](#nine-pr-stack-with-two-sparse-mla-backends)

## Tested revisions

| PR | Enabled change | PR revision used for AgentX |
|---|---|---|
| [#5186](https://github.com/InternLM/lmdeploy/pull/5186) | DeepGEMM SM90 MegaMoE, interleaved FC1 and fused shared expert | [`d8e46833`](https://github.com/silencelamb/lmdeploy/commit/d8e468337ae82702430341ffb4886bf75ab0659b) |
| [#5211](https://github.com/InternLM/lmdeploy/pull/5211) | 16,384-token Mooncake recurrent-state checkpoint interval | [`3fdb16bb`](https://github.com/silencelamb/lmdeploy/commit/3fdb16bb505b760e0fe23cdaf38e667229b180ca) |
| [#5212](https://github.com/InternLM/lmdeploy/pull/5212) | Direct SM90 indexed FlashKDA prefill | [`eaaa56d9`](https://github.com/silencelamb/lmdeploy/commit/eaaa56d9a09f11064b13f16fdfdaa1207438c7d2) |
| [#5216](https://github.com/InternLM/lmdeploy/pull/5216) | Fused mHC decode through the shared GLM / DeepSeek-V4 implementation | [`99add054`](https://github.com/silencelamb/lmdeploy/commit/99add054e88b7e1d8dfd6be926ebfc411cd0e570) |
| [#5187](https://github.com/InternLM/lmdeploy/pull/5187) | 4,096-token busy prefill limit, initially DP admission period 2, then 4 | [`b45dad94`](https://github.com/silencelamb/lmdeploy/commit/b45dad94688a258af4d4ae03cf644fc6321dd042) |

All stages share upstream [`3d6f0bbf`](https://github.com/InternLM/lmdeploy/commit/3d6f0bbfceda3095d7959c72d534f9bb385f15ae). This branch contains the exact merged runtime snapshots recorded below. The FlashKDA window used the provider switch from its tested commit. The newer PR head uses `LMDEPLOY_FLASH_KDA_LIB=1`. Native MTP3 draft vocabulary projection was used throughout.

## Incremental measurements

For orientation, the historical LMDeploy QA deployment at **C70** used Mooncake with native MoE and native KDA prefill. It served **1,206.72 output tok/s, 1.25 requests/s, and 0.6978 good requests/s**. The PR increments below use equal concurrency within each comparison. [Archived QA comparison](https://github.com/silencelamb/lmdeploy/blob/cae37c39640189a40b9655ac00ba37eb720d20e1/docs/zh_cn/benchmark/glm53_agentx_mooncake.md#与历史-qa-表对照)

The first three stages were compared at C90. The three-PR stack was then measured at C100 to give mHC and scheduling a same-concurrency control. Within each table, each row inherits the preceding row's features. Changing the concurrency between tables changes the workload.

| Cumulative configuration | C | Decode tok/s | Requests/s | Good req/s | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | Both P50s pass |
|---|---:|---:|---:|---:|---:|---:|---|
| #5186 MegaMoE | 90 | 1,307.87 | 1.5125 | 0.7451 | 840.7 / 3,574.7 | 24.38 / 74.94 | Yes |
| + #5211 16K checkpoint | 90 | 1,429.08 | 1.6489 | 0.9902 | 809.5 / 2,771.4 | 21.91 / 56.49 | Yes |
| + #5212 FlashKDA | 90 | 1,560.46 | 1.7380 | 1.1973 | 726.4 / 2,523.6 | 19.44 / 48.79 | Yes |

| Cumulative configuration | C | Decode tok/s | Requests/s | Good req/s | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | Both P50s pass |
|---|---:|---:|---:|---:|---:|---:|---|
| #5186 + #5211 + #5212 | 100 | 1,620.37 | 1.8272 | 1.1592 | 737.1 / 2,627.5 | 20.96 / 49.79 | Yes |
| + #5216 mHC | 100 | 1,640.66 | 1.8560 | 1.2114 | 729.6 / 2,553.7 | 20.64 / 47.81 | Yes |
| + #5187, period 2 | 100 | 1,695.13 | 1.9033 | 1.2989 | 721.2 / 2,629.2 | 20.02 / 45.26 | Yes |
| Same five PRs, period 4 | 100 | 1,754.58 | 1.9739 | 1.4766 | 709.3 / 2,926.0 | 19.03 / 33.45 | Yes |

| Same-concurrency comparison | Change in decode tok/s | Change in requests/s | Change in goodput |
|---|---:|---:|---:|
| #5211 added, C90 | +9.27% | +9.02% | +32.90% |
| #5212 added, C90 | +9.19% | +5.41% | +20.91% |
| #5216 added, C100 | +1.25% | +1.58% | +4.50% |
| #5187 added with period 2, C100 | +3.32% | +2.55% | +7.22% |
| Only the period changed from 2 to 4, C100 | +3.51% | +3.71% | +13.68% |
| #5187 with period 4 versus original scheduling, C100 | +6.94% | +6.35% | +21.89% |

At C100, switching from period 2 to period 4 lowered TPOT P95 from 45.26 to 33.45 ms and raised TTFT P95 from 2.63 to 2.93 s. A separate historical C32 control isolates MegaMoE versus native DeepEP. At MTP3 with local prefix caching and Mooncake disabled, it measured **966.51 → 1,052.21 tok/s (+8.87%)**. The first C90 row above is the deployment starting point. [Historical isolated MegaMoE benchmark](https://github.com/silencelamb/lmdeploy/blob/cae37c39640189a40b9655ac00ba37eb720d20e1/docs/zh_cn/benchmark/glm53_sm90_megamoe.md)

## Concurrency limits

| Cumulative configuration | C | Decode tok/s | Requests/s | Good req/s | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | Both P50s pass |
|---|---:|---:|---:|---:|---:|---:|---|
| Three-PR stack | 90 | 1,560.46 | 1.7380 | 1.1973 | 726.4 / 2,523.6 | 19.44 / 48.79 | Yes |
| Three-PR stack | 100 | 1,620.37 | 1.8272 | 1.1592 | 737.1 / 2,627.5 | 20.96 / 49.79 | Yes |
| Three-PR stack | 110 | 1,870.44 | 2.1658 | 0.8266 | 785.8 / 2,560.0 | 27.88 / 63.04 | No |
| Five-PR stack, period 4 | 100 | 1,754.58 | 1.9739 | 1.4766 | 709.3 / 2,926.0 | 19.03 / 33.45 | Yes |
| Five-PR stack, period 4 | 110 | 2,101.24 | 2.3647 | 1.4076 | 728.8 / 3,108.3 | 22.41 / 38.84 | Yes |
| Five-PR stack, period 4 | 120 | 2,289.28 | 2.5875 | 1.1783 | 760.3 / 3,525.3 | 25.29 / 40.92 | No |

Each point is a separate 1,800 s Weka 256K AgentX profiling window (seed 20260707), following a cold server/store start and standard QA warmup. All use one 8×H200 node, DP8/EP8/TP1, native MTP3, a sticky least-loaded router, RDMA Mooncake with 160 GiB per worker, max batch 32 per rank, prefill limit 8,192 and 3,071,936 usable KV tokens per rank. Output throughput uses delivered completion tokens. Request throughput uses successfully completed requests. Both use AIPerf's scored duration including drain.

A request counts toward goodput when TTFT is at most 3 s and average per-user generation speed is at least 40 tok/s. A concurrency level passes when its unrounded TTFT P50 is below 3,000 ms and its TPOT P50 is below 25 ms. The number of completed turns and cache-hit lengths can change between closed-loop windows. The observed percentages come from one formal window per configuration.

[Per-window counters, latencies and source commits](../../../benchmark/glm53_mega_moe/results/glm53_h200_agentx_five_prs.json)

## Full-set GSM8K accuracy and repeatability

With all five PRs enabled and DP admission period 4, GLM-5.3-Flash FP8 scored **1,220/1,319 (92.49%)**. The historical QA image (`3437245cf520`) scored **91.74% / 91.58%** on the exact same model checkpoint (mean **91.66%**). The full stack ran once. Its observed difference from that mean is +0.83 percentage points. Both per-baseline paired 95% intervals include zero.

Each percentage below is one full run on the same 1,319 test questions. A slash separates independent cold starts. The original standalone PR suite and the later repeatability blocks are labeled separately.

| GLM-5.3-Flash FP8 configuration | Original standalone PR run | Follow-up runs, in block order |
|---|---:|---|
| Historical QA image, same weights | — | 91.74% / 91.58% |
| [#5186](https://github.com/InternLM/lmdeploy/pull/5186) MegaMoE | 92.27% | — |
| [#5211](https://github.com/InternLM/lmdeploy/pull/5211) 16K checkpoint | 92.27% | — |
| [#5212](https://github.com/InternLM/lmdeploy/pull/5212) FlashKDA | 92.04% | — |
| [#5216](https://github.com/InternLM/lmdeploy/pull/5216) mHC | 92.04% | — |
| #5187, optimization disabled on the same head | — | 91.74% / 91.66% / 91.58% |
| [#5187](https://github.com/InternLM/lmdeploy/pull/5187), period 2 | 91.81% | 92.34% / 92.57% / 92.27% |
| [#5187](https://github.com/InternLM/lmdeploy/pull/5187), period 4 | 92.34% | 91.51% / 92.49% / 91.89% |
| **All five PRs, period 4** | — | **92.49%** |

All accuracy runs used 8×H200, DP8/EP8/TP1, native MTP3, RDMA Mooncake, C32, five training examples, greedy decoding and seed 42. Each standalone row enables its named feature. The combined GSM8K row uses the PR heads `0647531c`, `3fdb16bb`, `a0784181`, `99add054` and `b45dad94`, in the order shown above. The AgentX revisions are listed separately under Tested revisions.

### How the output limit affects scoring

The historical QA client explicitly sets `max_tokens=1024` on every completions request. This is a per-question generation budget. Prompt tokens, including the five demonstrations, are counted separately. Generation can end earlier at EOS or the configured stop string (`Question`). The grader compares the last parsable number following `####` with the gold answer and keeps every question in the denominator. Reaching the cap triggers a truncation count. Correctness still depends on the returned answer.

Across the 12 follow-up runs, all 15,828 requests completed. Completion lengths at P50 / P95 / P99 were 62 / 128 / 166 tokens. One output reached 1,024 tokens (period 2, follow-up block 1, zero-based item 153). It contained no parsable final number and counted as incorrect. The full-stack run had zero truncated outputs and zero missing answers.

### Interpreting the scheduling results

The original period-2 run had seven fewer correct answers than period 4. On 51 questions the verdict changed. Of these, 29 favored period 4 and 22 favored period 2. In three new counterbalanced blocks, period 2 had **11 / 1 / 5 more** correct answers than period 4. Their follow-up means were **92.39% / 91.96%** (period 2 minus period 4, +0.43 percentage points, paired question-bootstrap 95% interval −0.23 to +1.09 points). The comparison uses the same scheduler head and the native expert path in each arm.

Replaying those 51 selected questions serially on a fixed rank after the C32 runs still gave 22 differing verdicts. Starting both services with an empty store and using that same rank and serial request order from the start gave identical full output text on 51/51. The serving runs show sensitivity to execution and cache history. They did not establish a consistent accuracy loss for period 2.

[Per-PR scores, follow-up counts, truncation audit and paired statistics](../../../benchmark/glm53_mega_moe/results/glm53_five_prs_gsm8k.json)

<!-- glm53-nine-pr-agentx -->
## Nine-PR stack with two sparse MLA backends

At C120, bounded FlashMLA measured **2,309.78 output tok/s**, 2.5957 completed req/s and 1.2359 good req/s. Its unrounded median TPOT was **25.0166 ms** against the strict 25 ms gate. FlashInfer FA3 delivered 2,049.59 tok/s initially and 2,192.76 tok/s with the earlier Triton cache. Their median TPOTs were 31.83 and 27.09 ms, respectively.

Starting from the five current PR heads and period-four prefill admission, we merged four Hopper decode changes in the order below. The expert backend is DeepGEMM MegaMoE. Both attention choices used the same nine-PR source, cu130 runtime image, BF16 KV cache, native MTP3 and the same locally staged FlashInfer 0.7.4 dependency.

The five starting heads were #5186 `0647531c`, #5211 `3fdb16bb`, #5212 `a0784181`, #5216 `99add054`, #5187 `b45dad94`. The full component SHAs and integrated tree hash are in the data file below.

| Added PR | Change on eligible steps | Tested head |
|---|---|---|
| [#5221](https://github.com/InternLM/lmdeploy/pull/5221) | One packed BF16 projection of KDA beta and gate inputs for 1–32 local SM90 decode rows | [`4a5b25b8`](https://github.com/InternLM/lmdeploy/commit/4a5b25b8d355c63cad478c50cdefaaf716231558) |
| [#5222](https://github.com/InternLM/lmdeploy/pull/5222) | One shared causal index when all closed KPool groups fit across the DP step | [`3a4bb2d7`](https://github.com/InternLM/lmdeploy/commit/3a4bb2d7450a1f758ea7ebbf266828b2b079caa8) |
| [#5223](https://github.com/InternLM/lmdeploy/pull/5223) | Map sparse indices and compute a per-row live upper bound in FlashMLA | [`24d38205`](https://github.com/InternLM/lmdeploy/commit/24d38205bc842b9f47ecca9612b9d8572fe00b6c) |
| [#5224](https://github.com/InternLM/lmdeploy/pull/5224) | Select FlashInfer FA3 sparse MLA for supported Hopper BF16 decode and clamp its planned work on replay | [`8289676d`](https://github.com/InternLM/lmdeploy/commit/8289676d326d78b56fbd1a4bd078a9f9e0f539d8) |

The nine-PR source includes all four changes. `LMDEPLOY_SPARSE_MLA_BACKEND=flashmla` selects the #5223 path. Setting it to `flashinfer` selects #5224 for eligible decode calls, with FlashMLA available for fallback. These are alternative executions of the same attention layer. The independent single-request kernel timings in the component PRs measure a different workload.

### AgentX at C120 and above

| Configuration | C | Decode tok/s | Requests/s | Good req/s | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | Median gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Previous five PRs | 120 | 2,289.28 | 2.5875 | 1.1783 | 760.3 / 3,525.3 | 25.29 / 40.92 | Miss |
| Nine PRs, FlashMLA | 120 | 2,309.78 | 2.5957 | 1.2359 | 760.4 / 3,427.5 | 25.02 / 41.20 | Miss |
| Nine PRs, FlashInfer FA3 | 120 | 2,049.59 | 2.3636 | 0.5408 | 887.8 / 4,063.6 | 31.83 / 50.97 | Miss |
| Nine PRs, FlashInfer FA3, reused compile cache | 120 | 2,192.76 | 2.5071 | 0.9239 | 793.5 / 3,747.8 | 27.09 / 42.60 | Miss |

Every row is an independent 1,800 s window with the Weka 256K trace, seed 20260707, DP8/EP8/TP1, MTP3, prefill limit 8192, 4096 busy prefill tokens, admission period 4, RDMA Mooncake and 3,071,936 usable GPU KV tokens per rank. The control row is the previously published five-PR C120 window. The new sweep starts at C120 and increases by 10 while both unrounded medians meet TTFT < 3000 ms and TPOT < 25 ms. Goodput counts individual requests meeting both per-request thresholds.

- With FlashMLA, C120 decode throughput changed +0.90%, requests/s +0.32%, and goodput +4.89% relative to the five-PR C120 run. C120 missed the TPOT gate.
- With FlashInfer FA3, C120 decode throughput changed -10.47%, requests/s -8.65%, and goodput -54.11% relative to the five-PR C120 run. C120 missed the TPOT gate.
- With FlashInfer FA3, reused compile cache, C120 decode throughput changed -4.22%, requests/s -3.11%, and goodput -21.59% relative to the five-PR C120 run. C120 missed the TPOT gate.

In the FlashMLA C120 window, 103 of 4,776 completed turns (2.16%) started with at most 2,051 prompt tokens. The KPool shortcut also requires the whole decode group's longest KV to fit. This prompt-length count is an upper bound on the number of potentially eligible turns. The FlashMLA C120 window contained 1 empty scored response.

The additional FlashInfer C120 run started with **2,280** compiled packing variants from the first run. Its service, router, model and Mooncake store were restarted. Relative to the first FlashInfer C120 window, decode throughput changed +6.99%, RPS +6.07% and goodput +70.85%. The same closed-loop seed can still realize different page-table widths.

### Sparse index JIT specialization

The compile cache was separate for each backend. The first C120 run had the previous five-PR Triton cache and the normal QA warmup. Its new sparse-index kernels could still compile during profiling. For each C120 arm, we counted cache entries by cubin creation time (file modification time within the AIPerf scoring interval) and inspected the table-column bounds in their Triton IR. Each count is a distinct on-disk specialization shared across ranks. The count alone does not quantify JIT wall time.

| C120 backend | Kernel | Entries captured at the end of the window | New entries during scoring | Distinct table widths recovered from new IR |
|---|---|---:|---:|---:|
| FlashMLA | `_map_sparse_prefix` | 3 | 0 | — |
| FlashInfer FA3 | `_pack_sparse_slots` | 2,280 | 2,185 | 2185 |
| FlashInfer FA3, reused compile cache | `_pack_sparse_slots` | 2,735 | 442 | 442 |

In #5224, `_pack_sparse_slots` takes `table_width: tl.constexpr`. In #5223, `_map_sparse_prefix` takes the page count as a runtime argument. AgentX encounters many page-table widths as requests advance through long contexts, while the single-request microbenchmark samples a small set of shapes.

### GSM8K on the nine-PR source

Full test set, five training demonstrations, greedy decoding, seed 42, `/v1/completions`, C32 and a maximum of 1,024 generated tokens per question. Numeric exact match uses the last parsable `####` marker. Each new backend was evaluated on a fresh service and store.

| Configuration | Correct / 1,319 | Accuracy | Missing answer | Outputs at limit | HTTP errors |
|---|---:|---:|---:|---:|---:|
| Previous five PRs, period 4 | 1,220 / 1,319 | 92.49% | 0 | 0 | 0 |
| Nine PRs, FlashMLA | 1,212 / 1,319 | 91.89% | 0 | 0 | 0 |
| Nine PRs, FlashInfer FA3 | 1,209 / 1,319 | 91.66% | 1 | 1 | 0 |

The largest realized prompt plus completion among both GSM8K runs was 1,543 tokens. The AgentX trace includes much longer histories. These workloads therefore exercise the short-context eligibility condition at different rates.

Scores are single whole-model runs. Changes in the group of questions answered correctly can be larger than changes in the total score.

- FlashMLA changed 13 answers from wrong to correct and 21 from correct to wrong relative to the five-PR run (-0.61 percentage points).
- FlashInfer FA3 changed 23 answers from wrong to correct and 34 from correct to wrong relative to the five-PR run (-0.83 percentage points).

[Nine-PR per-window measurements, configuration and score evidence](../../../benchmark/glm53_mega_moe/results/glm53_h200_nine_prs.json)
<!-- /glm53-nine-pr-agentx -->
