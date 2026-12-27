# DeepSeek-V4.1-Flash-1214 (8× H200 SM90) Competitor Baselines & Harnesses

All baselines below were measured on Node 0 (`gpu-lg-cmc-h-h200-0019`, 8× NVIDIA H200 141 GiB, SM90) against the exact GPFS snapshot:
`/mnt/shared-storage-user/gpfs2-shared-public/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe`
using identical reusable harnesses in `/nvme1/home/daixu/daixu_v41_work/benchmarks/`:
- `bench_dynamic_8turn.py`: Static (`8192->512`, `32768->512`) and Dynamic 8-Turn (`Turn 1: 16K->1K`, `7×(+4K->1K)` up to `53K` ctx, `ignore_eos=True`, `chat_template_kwargs={"thinking": False}`, persistent `X-Correlation-ID`, streaming SSE).
- `run_agentx_eval.sh` + `score_agentx.py`: AIPerf 0.12.0 + `semianalysis_cc_traces_weka_062126_256k` (256K offline), `5m` dev runs (`300s` + `30s` grace; `30s` warmup ramp for Fixed), scored via official `infx.results.agentic.request_metrics` + `profile_export_aiperf.json` (SLO Goodput: `TTFT <= 3000ms` and `TPS >= 40 tok/s`).

---

## 1. Tested Competitor Configurations

| Baseline | Directory | Image | Parallelism & Key Flags | Startup / Weights / KV |
|---|---|---|---|---|
| **vLLM 0.35.0 Opt DSpark+AV (TP8)** | `vllm_035_opt_dspark_tp8/` | `lmdeploy-dev:vllm-v0.35.0-opt-dsv41` | `--tp 8`, prefix cache ON, `max-num-batched-tokens 8192`, `max-num-seqs 64`, `max-model-len 262144`, `--speculative-config '{"method":"dspark","num_speculative_tokens":5}'`, AV enabled, `PYTHONHASHSEED=0` | `600.0s` / `46.87 GiB` / `77.04 GiB` (`33.76M` tok) |
| **vLLM 0.35.0 Opt AR (TP8)** | `vllm_035_opt_ar_tp8/` | `lmdeploy-dev:vllm-v0.35.0-opt-dsv41` | Identical to above, without `--speculative-config` (pure autoregressive TP8 + Prefix Cache) | `203.2s` / `45.16 GiB` / `79.89 GiB` (`37.42M` tok) |
| **SGLang 0.5.21 DSpark+Marlin (TP8)** | `sglang_0521_dspark_marlin_tp8/` | `lmsysorg/sglang:v0.5.21-cu130` | Official SGLang H200 AgentX recipe (`PR #5347`): `--tp 8 --ep-size 1 --attention-backend dsv4 --moe-runner-backend marlin --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enable-decoder-swa-bounded-replay --swa-prefix-tails 1024 --prefill-decode-interval 16 --chunked-prefill-size 4096 --cuda-graph-max-bs-decode 64 --mem-fraction-static 0.75 --enable-cache-report`, host Engram (`per_rank`) | `798.1s` / `114.9 GiB` idle total (Engram in host RAM) |
| **SGLang 0.5.21 AR (TP8+EP8 W4A8)** | `sglang_0521_ar_tp8/` | `lmsysorg/sglang:v0.5.21-cu130` | Official SGLang H200 cookbook AR (`--tp 8 --ep 8 --flashinfer-mxfp4-moe-precision fp8 --enable-decoder-swa-bounded-replay --chunked-prefill-size 8192 --max-running-requests 64 --cuda-graph-max-bs-decode 64 --mem-fraction-static 0.88`) | `523.0s` / `61.45 GiB` / `60.02 GiB` (`37.18M` tok) |

> **SM90 SGLang Architectural Root Cause:** Verified directly in both `lmsysorg/sglang:v0.5.21-cu130` (`fp8_utils.py:595`) and latest `monokernel/sglang` (PR `#61538`, `docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx:269`: `"H200: 8x H200, TP8 + EP8. No MXFP8 dense path on Hopper"`): SGLang has **no SM90 block-32 (`[32, 32]`) UE8M0 dense FP8 GEMV or BF16-dequant cuBLAS path**, forcing every dense linear onto untuned Triton `triton_w8a8_block_fp8_linear`. This caps H200 prefill to `~15–18K tok/s` (vs vLLM `~120K+ tok/s`) and single-user AR decode ITL to `12.8ms` (`4.03ms` with DSpark 5, mean accept length `3.31`).

---

## 2. Static Benchmarks (`0` errors across all runs)

### Static `8192 -> 512` (Output tok/s | TTFT p50 ms | ITL p50/p95 ms)

| C | vLLM 0.35 Opt DSpark+AV (TP8) | vLLM 0.35 Opt AR (TP8) | SGLang 0.5.21 DSpark+Marlin (TP8) | SGLang 0.5.21 AR (TP8+EP8 W4A8) |
|---:|---:|---:|---:|---:|
| **1** | **424.4** \| 144.9ms \| 2.07/2.07ms | 215.8 \| 157.4ms \| 4.33/4.33ms | 142.1 \| 836.6ms \| 5.42/5.42ms | 46.5 \| 4466.7ms \| 12.80/12.80ms |
| **8** | **1,325.2** \| 677.5ms \| 3.64/4.57ms | 985.5 \| 843.9ms \| 6.45/7.56ms | 302.4 \| 5712.6ms \| 10.85/13.92ms | 303.6 \| 3187.9ms \| 20.16/22.77ms |
| **32** | **2,096.8** \| 2149.0ms \| 9.11/12.04ms | 1,713.2 \| 2757.7ms \| 13.13/17.29ms | 367.1 \| 20790.3ms \| 12.49/15.36ms | 645.0 \| 8005.8ms \| 34.03/45.69ms |
| **64** | **2,288.2** \| 4182.1ms \| 17.08/22.09ms | 2,124.9 \| 4707.4ms \| 20.52/27.52ms | 371.1 \| 42736.1ms \| 13.02/21.51ms | 768.1 \| 14803.7ms \| 54.43/78.24ms |

### Static `32768 -> 512` (Output tok/s | TTFT p50 ms | ITL p50/p95 ms)

| C | vLLM 0.35 Opt DSpark+AV (TP8) | vLLM 0.35 Opt AR (TP8) | SGLang 0.5.21 DSpark+Marlin (TP8) | SGLang 0.5.21 AR (TP8+EP8 W4A8) |
|---:|---:|---:|---:|---:|
| **1** | **364.6** \| 540.6ms \| 1.68/1.68ms | 184.4 \| 541.4ms \| 4.37/4.37ms | 89.2 \| 2462.9ms \| 6.41/6.41ms | 59.0 \| 2111.8ms \| 12.83/12.83ms |
| **8** | **725.0** \| 2270.9ms \| 5.90/8.75ms | 560.7 \| 2543.1ms \| 9.18/12.40ms | 107.9 \| 18783.6ms \| 10.62/10.72ms | 165.4 \| 9382.5ms \| 30.08/41.61ms |
| **32** | **903.9** \| 7987.5ms \| 18.20/30.27ms | 745.8 \| 9190.6ms \| 24.28/38.44ms | 109.4 \| 74831.3ms \| 10.63/14.59ms | 226.6 \| 32013.4ms \| 78.83/130.17ms |
| **64** | **917.7** \| 16354.9ms \| 32.87/44.39ms | 802.3 \| 17895.3ms \| 43.12/70.99ms | 109.2 \| 149892.4ms \| 11.46/15.97ms | 239.3 \| 62300.2ms \| 145.97/250.20ms |

---

## 3. Dynamic 8-Turn (`Turn 1: 16K->1K, 7×(+4K->1K)`, up to `53K` ctx, `0` errors)

| C | vLLM 0.35 Opt DSpark+AV (TP8) | vLLM 0.35 Opt AR (TP8) | SGLang 0.5.21 DSpark+Marlin (TP8) | SGLang 0.5.21 AR (TP8+EP8 W4A8) |
|---:|---:|---:|---:|---:|
| **1** | **686.4** \| 168.8ms \| 1.24/1.43ms \| 81.6% | 219.9 \| 177.4ms \| 4.36/4.37ms \| 82.1% | 195.4 \| 560.5ms \| 4.03/5.80ms \| 82.7% | 74.1 \| 677.9ms \| 12.82/12.84ms \| *(hit)* |
| **8** | **2,253.5** \| 197.4ms \| 2.83/4.07ms \| 82.0% | 1,203.1 \| 569.6ms \| 6.00/6.52ms \| 82.1% | 643.2 \| 1375.8ms \| 9.14/12.66ms \| 81.0% | 350.0 \| 3008.8ms \| 19.62/22.04ms \| *(hit)* |
| **16** | **3,006.9** \| 221.1ms \| 4.34/6.63ms \| 82.3% | 1,731.0 \| 1121.5ms \| 7.96/9.46ms \| 82.3% | 730.7 \| 5996.1ms \| 12.17/16.18ms \| 81.4% | 570.4 \| 4901.7ms \| 22.65/26.76ms \| *(hit)* |
| **32** | **3,838.4** \| 256.3ms \| 6.54/11.04ms \| 82.2% | 2,527.3 \| 1513.8ms \| 10.55/14.60ms \| 82.2% | 754.4 \| 24975.1ms \| 11.98/15.99ms \| 81.4% | 851.4 \| 8006.3ms \| 28.55/37.09ms \| *(hit)* |
| **64** | **4,844.1** \| 314.9ms \| 10.29/18.07ms \| 82.1% | 3,188.2 \| 1758.0ms \| 16.83/24.47ms \| 82.1% | 745.3 \| 63173.7ms \| 12.22/17.53ms \| 81.2% | 1,028.9 \| 16005.1ms \| 44.23/61.52ms \| *(hit)* |

*(Note: SGLang AR had RadixAttention active — 612 cached prefill batches in `server.log` — but omitted `--enable-cache-report` so OpenAI usage did not populate `cached_tokens`; SGLang DSpark+Marlin enabled `--enable-cache-report` and recorded `81.0–82.7%` hit.)*

---

## 4. AgentX 256K (`5m` dev, `0` profiling errors)

| Workload | Metric | vLLM 0.35 Opt DSpark+AV (TP8) | vLLM 0.35 Opt AR (TP8) | SGLang 0.5.21 DSpark+Marlin (TP8) | SGLang 0.5.21 AR (TP8+EP8) |
|---|---|---:|---:|---:|---:|
| **Fixed C32** | Out tok/s (reqs) | **3,201.3** (`1,222`) | 1,828.6 (`748`) | 388.8 (`112`) | 11.7 (`16`) |
| | ITL P50/P95 (ms) | **11.75 / 22.30** | 16.08 / 24.89 | 22.44 / 33.59 | 775.8 / 13618 |
| | TPS P5/P50 | **44.84 / 85.13** | 40.18 / 62.18 | 29.77 / 44.57 | 0.07 / 1.29 |
| | TTFT P50/P95 (ms) | **402.2 / 2191.3** | 423.7 / 1333.7 | 66168 / 114037 | 86539 / 277878 |
| | Cache Hit / Goodput | 93.55% / **94.60%** | 94.34% / 92.78% | 89.67% / 0.00% | N/A / 0.00% |
| **Fixed C64** | Out tok/s (reqs) | **3,471.7** (`1,396`) | 2,183.9 (`919`) | 84.2 (`28`) | 0 reqs (330s prefill stall) |
| | ITL P50/P95 (ms) | **16.71 / 27.85** | 25.82 / 36.66 | 12.06 / 15.45 | — |
| | TPS P5/P50 | **35.91 / 59.83** | 27.28 / 38.72 | 64.73 / 82.91 | — |
| | TTFT P50/P95 (ms) | **4191.1 / 30643.4** | 4147.7 / 26272.7 | 130479 / 255485 | — |
| | Cache Hit / Goodput | 93.67% / **31.52%** | 94.28% / 14.15% | 35.11% / 0.00% | — |
| **Std C32** | Out tok/s (reqs) | **900.3** (`422`) | 748.6 (`329`) | 353.6 (`204`) | *(not run — superseded)* |
| | ITL P50/P95 (ms) | **3.07 / 5.36** | 6.34 / 9.20 | 14.55 / 22.48 | — |
| | TPS P5/P50 | **186.56 / 325.29** | 108.65 / 157.59 | 44.48 / 68.72 | — |
| | TTFT P50/P95 (ms) | **277.1 / 571.8** | 368.0 / 651.9 | 3203.5 / 14328.9 | — |
| | Cache Hit / Goodput | 95.72% / **100.00%** | 95.24% / 99.70% | 93.49% / 47.55% | — |
| **Std C64** | Out tok/s (reqs) | **1,745.5** (`651`) | 1,266.6 (`488`) | 91.2 (`43`) | *(not run — superseded)* |
| | ITL P50/P95 (ms) | **4.23 / 6.46** | 8.44 / 13.01 | 13.11 / 18.21 | — |
| | TPS P5/P50 | **154.89 / 236.54** | 76.84 / 118.44 | 54.92 / 76.28 | — |
| | TTFT P50/P95 (ms) | **312.9 / 748.5** | 389.0 / 938.1 | 95986 / 220789 | — |
| | Cache Hit / Goodput | 95.60% / **99.69%** | 95.45% / 99.59% | 63.43% / 0.00% | — |
