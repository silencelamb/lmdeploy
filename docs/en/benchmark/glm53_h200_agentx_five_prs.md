# Five incremental AgentX optimizations for GLM-5.3-Flash on 8×H200

The final stack passed at **C110** with **2,101.24 decode tok/s, 2.3647 completed requests/s and 1.4076 good requests/s**. C120 reached 2,289.28 tok/s and missed the 25 ms median TPOT gate at 25.29 ms. Among its measured windows, C100 delivered the highest request-level goodput, **1.4766 good requests/s**.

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

[Per-window counters, latencies and source commits](../../../benchmark/glm53_mega_moe/results/glm53_h200_agentx_five_prs.json) · [GSM8K scores for individual PR heads](../../../benchmark/glm53_mega_moe/results/glm53_five_prs_gsm8k.json)
