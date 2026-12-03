### AgentX C100 on scheduler head `d987c93b`

Each policy ran once from a cold start on the same unmodified commit and image. We used 8×H200, DP8/EP8/TP1, MTP3, MegaMoE, FlashKDA, and RDMA Mooncake. All windows used the Weka 256K workload, seed 20260707, concurrency 100, 1,800 s injection, an 8,192-token engine budget, 48,000 KV blocks/rank and identical DEBUG logging. The enabled policies used a 4,096-token busy prefill budget.

| Scheduler | Output tok/s | Completed requests/s | TTFT p50 / p95 (ms) | TPOT p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 1,440.16 | 1.6554 | 790.91 / 3,255.97 | 24.28 / 75.29 |
| Period 2 | 1,515.28 | 1.7299 | 761.40 / 4,002.96 | 23.22 / 61.14 |
| Period 4 | 1,675.28 | 1.8831 | 748.61 / 4,172.72 | 21.51 / 38.71 |

Completed requests/s comes from the client’s request throughput for each scored window, including drain. Rank counts below use the 1,800 s injection interval. The worker on rank zero logs the number of non-dummy prefill ranks after each real collective containing prefill.

| Scheduler | Prefill rounds | Mean prefill ranks/round | Even rounds | Rounds divisible by 4 | 1 rank | 2 ranks | 3 ranks | 4 ranks | 5 ranks | 6 ranks | 7 ranks | 8 ranks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 4,068 | 1.224 | 50.9% | 25.1% | 3340 | 575 | 125 | 24 | 4 | 0 | 0 | 0 |
| Period 2 | 5,413 | 1.430 | 84.5% | 42.1% | 3593 | 1382 | 376 | 57 | 5 | 0 | 0 | 0 |
| Period 4 | 4,661 | 1.770 | 97.8% | 97.4% | 2308 | 1428 | 665 | 219 | 32 | 9 | 0 | 0 |

The per-round CSVs include round number, timestamp, measurement phase, active prefill rank count, and per-rank query-token counts.
