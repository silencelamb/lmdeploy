### AgentX C100 on scheduler head `d987c93b`

Independent cold starts of the same unmodified PR commit and image on 8×H200, DP8/EP8/TP1, native MTP3, MegaMoE, FlashKDA and RDMA Mooncake. Both arms used the same cached Weka 256K dataset, seed 20260707, concurrency 100, 1,800 s injection, an 8,192-token engine budget and fixed 48,000 KV blocks/rank. Each arm ran once with the same DEBUG logging enabled. Only the busy prefill budget and admission period changed.

| Scheduler | Output tok/s | TTFT p50 / p95 / p99 (ms) | TPOT p50 / p95 / p99 (ms) | Goodput (req/s) | Completed / meeting SLO |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off (0 / 0) | 1,440.16 | 790.91 / 3,255.97 / 10,688.03 | 24.28 / 75.29 / 131.92 | 0.8299 | 3,046 / 1,527 |
| 4,096 / period 2 | 1,515.28 | 761.40 / 4,002.96 / 11,605.17 | 23.22 / 61.14 / 87.10 | 0.9005 | 3,183 / 1,657 |

Rank zero recorded the actual non-dummy prefill rank count after the existing DP metadata gather. The histogram uses the client’s 1,800 s injection interval; the per-round CSVs also label warmup and drain. A query-token count alone does not identify a rank’s phase.

| Scheduler | Prefill rounds | Mean prefill ranks/round | Even-numbered rounds | 1 rank | 2 ranks | 3 ranks | 4 ranks | 5 ranks | 6 ranks | 7 ranks | 8 ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 4,068 | 1.224 | 2,072 (50.9%) | 3340 | 575 | 125 | 24 | 4 | 0 | 0 | 0 |
| Period 2 | 5,413 | 1.430 | 4,574 (84.5%) | 3593 | 1382 | 376 | 57 | 5 | 0 | 0 | 0 |

Measured change (period 2 vs off): output throughput +5.22%, TTFT p95 +747.0 ms, TPOT p95 -14.15 ms, goodput +0.0707 req/s. Goodput requires TTFT ≤3 s and user generation ≥40 tok/s. These are closed-loop windows; completed turns can differ.
