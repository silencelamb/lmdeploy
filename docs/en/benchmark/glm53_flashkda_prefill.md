# GLM-5.3-Flash indexed prefill on H200

## Motivation

GLM-5.3-Flash on CUDA uses LMDeploy's compact indexed KDA prefill. On the base branch that path composes FLA primitives directly and bypasses the public dispatcher used by [#5073](https://github.com/InternLM/lmdeploy/pull/5073). This change connects an SM90 FlashKDA provider to the indexed path and retains shared read-only source states, separate destinations and intermediate checkpoints. On 8×H200, it saves **411 ms** per 64K prefill versus indexed FLA and **226 ms** versus dispatching the #5073 wheel on the same indexed pool.

## Implementation

CUDA 13 production and development Docker builds include two independently importable providers. They share the compact state gather/export adapter. The direct path uses SM90, BF16 Q/K/V, head dimension 128, a bounded gate and an internally contiguous FP32/BF16 state unit. It accepts the convolution's row-strided Q/K/V, snapshots inputs before writing any destinations, and preserves read-only unit zero. Terminal checkpoints use the final state even on a partial tile; interior checkpoints use a 64-token boundary.

### Docker packaging and runtime configuration

Build either `docker/Dockerfile` or `docker/Dockerfile_dev` with `--build-arg CUDA_VERSION=cu130`. Both options default to off. Set the environment before worker startup:

| `FLA_FLASH_KDA` | `LMDEPLOY_FLASH_KDA_LIB` | Eligible H200 compact indexed prefill |
|---|---|---|
| 0 | 0 | Original indexed FLA |
| 1 | 0 | **A (Docker FlashKDA)** through FLA's public dispatcher when no checkpoint metadata is present. Batches carrying checkpoint metadata use indexed FLA. |
| 0 or 1 | 1 | **C**, the direct provider with row-strided Q/K/V and checkpoint support. |

A uses the MoonshotAI `flash_kda` wheel at `d7e3b3a` from #5073. Keep `FLA_DISABLE_BACKEND_DISPATCH` unset for A. Ordinary non-indexed calls keep FLA's existing selection. The cu130 packaging here includes #5073's pinned wheel and opt-in default so the two image modes can be used from this branch.

C builds the kernel from `vllm-project/FlashKDA@9d9e928e` and the stable operator registration from `vllm-project/vllm@5328ae2fef`. vLLM imports `vllm._flashkda_C` to register `torch.ops._flashkda_C`. LMDeploy packages the same registration as `lmdeploy_flashkda._flashkda_C` in a separate abi3 wheel. Set **`LMDEPLOY_FLASH_KDA_LIB=1`**; Python resolves the installed extension without a mount or a manually configured path. C works without either the old `flash_kda` or the vLLM Python distribution. An explicit `LMDEPLOY_FLASH_KDA_LIB_PATH` overrides discovery; a path alone preserves the previous opt-in, and an explicit boolean zero disables C even if that path is set. B is C's benchmark-only contiguous-copy control. [vLLM build target](https://github.com/vllm-project/vllm/blob/5328ae2fef/cmake/external_projects/flashkda.cmake) · [vLLM import](https://github.com/vllm-project/vllm/blob/5328ae2fef/vllm/models/glm5next/common/kda.py#L552)

The CUDA KDA backend selects the direct provider by state layout, GPU capability, dtype and head geometry. GLM-5.3-Flash is the current LMDeploy model wired to this path. `LMDEPLOY_GLM53_FLASHKDA` and `LMDEPLOY_GLM53_FLASHKDA_LIBRARY` remain compatibility aliases for the switch and path, respectively; the corresponding new name takes precedence. Seven startup configuration cases cover defaults, the rename, path-only opt-in and overrides.

## H200 prefill latency

- **A (FLA)** runs the original indexed FLA implementation.
- **A (Docker FlashKDA)** uses the actual CUDA 13 wheel pinned in #5073, `0.0.1+d7e3b3a`, through FLA 0.5.2's public `chunk_kda` with `FLA_FLASH_KDA=1`. The measurement used a benchmark adapter that gathered and exported the same indexed state and packed Q/K/V; this route is now available from the indexed backend. Raw extension calls were counted on every rank. The wheel's ordinary-state configuration is reported separately below.
- **B** calls this PR's provider with three Q/K/V `.contiguous()` copies inside the timer. **C** is the submitted code and consumes the original views. B and C use the same binary. Docker FlashKDA → B changes both provider revision and calling interface.

| Scope | A (FLA) | A (Docker FlashKDA) | B (contiguous) | C (strided) | Docker → C | B → C | FLA → C |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K KDA recurrence, indexed state I/O | 2.235 ms | 1.725 ms | 1.079 ms | 0.627 ms | 63.64% | 41.89% | 71.94% |
| 8K layer 20, convolution + recurrence | 3.100 ms | 2.657 ms | 1.934 ms | 1.462 ms | 44.98% | 24.43% | 52.85% |
| 8K layer 20, attention incl. projections and norm | 6.344 ms | 5.890 ms | 5.218 ms | 4.823 ms | 18.10% | 7.55% | 23.97% |
| 8K layer 20, decoder block incl. MoE | 14.504 ms | 13.932 ms | 13.320 ms | 12.986 ms | 6.79% | 2.51% | 10.47% |
| 64K whole-model prefill | 5.590 s | 5.406 s | 5.291 s | 5.179 s | 4.19% | 2.11% | 7.35% |

The percentage columns are wall/device **time reductions** from the indicated baseline. For 64K prefill, B → C saves **112 ms** by removing the three copies. The three layer-20 rows have nested timing boundaries.

**Setup.** GLM-5.3-Flash, snapshot `3f1971b7b5f7a528c9c4ef6212c8785298a8c24a`, PyTorch 2.12.1+cu130, DP8/EP8/TP1 with DeepGEMM MegaMoE fixed across arms. The KDA adapter accepts FP32/BF16 state. The timed four-arm run uses FP32. The layer microbenchmark uses one H200, 64 heads, D=128, packed BF16 activations and FP32 state. Values are medians over 12 CUDA-graph rounds × 30 replays. Model timings use the integrated fixed-shape harness at `cb2b9b53`, with a byte-identical FlashKDA adapter to this PR. Each rank processes one prompt of 65,536 tokens in eight 8,192-token forwards, ending with logits and greedy argmax. Each arm sees the same weights, tokens and reset caches. Eight paired blocks cover four execution orders twice. Model rows use the mean of the slowest rank per observation, with warmup passes, tokenization and cache resets excluded. Model weights are loaded once per run. There is no intermediate checkpoint in the four-way latency comparison because the Docker wheel exposes only the final state. [Fixed-shape harness and prompt construction](https://github.com/silencelamb/lmdeploy/blob/427c58e3/benchmark/glm53_mega_moe/fixed_shape.py)

<details><summary>Docker wheel on ordinary request slots, and the original three-arm run</summary>

The unmodified ordinary-state KDA forward also supports #5073. The harness explicitly selects ordinary state at construction. The following measurements use its own convolution/state layout and the same model, hardware and input lengths. For the 64K rows, the extension call counter is 272 per rank/request with the wheel enabled and zero with it disabled. The paired 64K control was 5.539 s disabled and 5.361 s enabled.

| Scope | Ordinary state + Docker FlashKDA |
|---|---:|
| 8K KDA recurrence, ordinary state I/O | 1.732 ms |
| 8K layer 20, convolution + recurrence | 2.495 ms |
| 8K layer 20, attention incl. projections and norm | 5.717 ms |
| 8K layer 20, decoder block incl. MoE | 13.737 ms |
| 64K whole-model prefill | 5.361 s |

The earlier three-arm run used 12 paired model blocks. Its independently measured results are reproduced here for comparison.

| Scope | A (FLA) | B | C | B → C | A → C |
|---|---:|---:|---:|---:|---:|
| 8K KDA recurrence, indexed state I/O | 2.234 ms | 1.077 ms | 0.625 ms | 41.95% | 72.01% |
| 8K layer 20, convolution + recurrence | 3.139 ms | 1.950 ms | 1.451 ms | 25.56% | 53.76% |
| 8K layer 20, attention incl. projections and norm | 6.454 ms | 5.263 ms | 4.785 ms | 9.08% | 25.86% |
| 8K layer 20, decoder block incl. MoE | 14.630 ms | 13.433 ms | 12.980 ms | 3.37% | 11.28% |
| 64K whole-model prefill | 5.584 s | 5.292 s | 5.180 s | 2.11% | 7.23% |

</details>

## Numerical evaluation

Relative L2 is `norm(candidate - reference) / norm(reference)`, with the left-hand arm as reference. The first two columns use the same seeded 8K input and include the full recurrent state. The logit metrics use the **complete final-position vocabulary** on 32 distinct fixed 64K prompts (four per rank). We saved one copy per prompt/arm, converted logits to FP64 for error reductions and pooled all vocabulary entries. Repeats were excluded from sample counts. All 128 within-arm repeat comparisons had identical logit hashes.

| Reference → candidate | 8K output rel. L2 | 8K final state rel. L2 | 64K logit rel. L2 | Logit MAE | Max abs. logit error | Same first token |
|---|---:|---:|---:|---:|---:|---:|
| A (FLA) → A (Docker FlashKDA) | 0.0058959 | 0.0046826 | 0.42487 | 0.74919 | 6.28125 | 10/32 |
| A (FLA) → B | 0.0058959 | 0.0046828 | 0.28439 | 0.50203 | 4.98438 | 10/32 |
| A (FLA) → C | 0.0058959 | 0.0046828 | 0.28439 | 0.50203 | 4.98438 | 10/32 |
| A (Docker FlashKDA) → B | 2.6723e-05 | 2.7634e-05 | 0.4092 | 0.73285 | 7.5625 | 6/32 |
| A (Docker FlashKDA) → C | 2.6723e-05 | 2.7634e-05 | 0.4092 | 0.73285 | 7.5625 | 6/32 |
| B → C | 0 | 0 | 0 | 0 | 0 | 32/32 |

B and C were exactly equal for the tested 8K activations and state, and for every final-position logit on all 32 prompts. **B versus A (Docker FlashKDA)** has small single-layer differences and selects the same first token on **6/32** long prompts. This fixed-prompt evaluation measures numerical agreement. Task accuracy on this specific build remains unmeasured. For a comparison including the ordinary-state Docker route, its logits versus B have relative L2 0.4092, maximum absolute difference 7.5625, and 6/32 matching first tokens. The ordinary-state and benchmark-adapted indexed calls to the same Docker wheel returned identical final-position logits on all 32 prompts.

## Where the long-context outputs diverge

We replayed the first differing prompt (rank 0, sequence 0, 65,536 fixed input IDs; SHA-256 of the int64 token tensor `904caa0b5f973fec5db0596e97badf47de3e4a10e4a2c2c93e57f0cb321b3a51`). Peers retained their original prompts for EP8. Both trajectories reproduced their archived final vocabulary logits exactly on all eight ranks. The reported norms use A (Docker FlashKDA) as reference unless stated otherwise.

**First measurable difference.** In chunk 1, zero-based layer 0, Q/K/V, gate, beta and zero initial state match. The first 32 BF16 output token rows match; row index 32 (token 33) is the first differing row. Over this first 8K chunk, core output relative L2 is **0.002339**, recurrent final state **0.01931**, dense FFN input **0.003765**, FFN output **0.02563** and decoder output **0.02106**. This predates any routed expert. Even on identical layer-1 inputs and state, KDA output error is **0.02741** and final-state error **0.10513**. The earlier 2.67e-5 comes from the seeded synthetic tensor. We also compared B and C with identical live Docker inputs and recurrent states at all 272 KDA calls on rank 0; their outputs and final states matched exactly.

**Tile-boundary control.** The #5073 wheel rounds its resident state to BF16 after each 16-token update. The direct provider keeps the accumulator in FP32 between tiles. On the exact chunk-1 activations of layers 0, 1 and 8, running B as 512 consecutive 16-token calls and passing each exported state to the next call reproduced the full-chunk Docker output **and** final state element-for-element at all three layers. With an independent token-serial FP64 KDA recurrence as reference, the full-chunk final-state relative L2 (Docker / B) was **1.952% / 0.363%** at layer 0, **10.127% / 0.269%** at layer 1, and **10.165% / 0.247%** at layer 8. This identifies a precision mechanism on these real inputs; task quality still requires an independent evaluation. [Docker kernel update](https://github.com/MoonshotAI/FlashKDA/blob/d7e3b3a9f448500630fa60fb5200f4f9c9b1fc72/csrc/smxx/fwd_kernel2.cuh#L718-L719) · [Direct provider accumulator](https://github.com/vllm-project/FlashKDA/blob/9d9e928edc42475a67a523dd37814540d105f51c/csrc/smxx/fwd_kernel2.cuh#L519-L526)

**Propagation.** In the first chunk the full decoder output first exceeds 5% relative L2 at layer 9 and 10% at layer 13. By chunk 8 those crossings are at layers 1 and 3. Layer 3 is the first MLA/MoE layer; in chunk 1, 1,669/8,192 rows change expert sets and 6,123/8,192 change logical sparse attention index sets. These counts compare sets independent of ordering. The separate counterfactuals below replay the Docker choices on all ranks.

| Prefix tokens | End-position logit rel. L2 | Docker top-1 | B top-1 |
|---:|---:|---:|---:|
| 8,192 | 0.1023 | 98891 | 98891 |
| 16,384 | 0.1350 | 98327 | 98327 |
| 24,576 | 0.1892 | 15 | 15 |
| 32,768 | 0.1810 | 100278 | 100278 |
| 40,960 | 0.2160 | 5373 | 5373 |
| 49,152 | 0.3024 | 98555 | 98555 |
| 57,344 | 0.2699 | 100694 | 100694 |
| 65,536 | 0.3510 | 2 | 99833 |

At 64K the logits for (token 2, token 99833) are **(14.0000, 11.3125)** with Docker and **(12.9375, 14.0000)** with B. Giving only the final B chunk the Docker prefix cache reduces the logit error from 0.3510 to 0.2636. Keeping B but replaying Docker expert IDs **and combine weights** throughout gives 0.2033. Replaying only Docker sparse positions gives 0.3654. Replaying both gives 0.1817. Switching only layer 0 to B and leaving all other KDA layers on Docker gives 0.3279 but retains Docker's winning token. These interventions interact; their effects are not additive.

<details><summary>All 45 decoder layers × 8 chunks: relative L2 of the complete block output (all token rows)</summary>

| Layer (zero-based) | 8K | 16K | 24K | 32K | 40K | 48K | 56K | 64K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (KDA) | 0.0211 | 0.0255 | 0.0283 | 0.0293 | 0.0299 | 0.0298 | 0.0298 | 0.0299 |
| 1 (KDA) | 0.0209 | 0.0255 | 0.0329 | 0.0403 | 0.0450 | 0.0484 | 0.0513 | 0.0540 |
| 2 (KDA) | 0.0212 | 0.0235 | 0.0268 | 0.0309 | 0.0340 | 0.0361 | 0.0382 | 0.0406 |
| 3 (MLA) | 0.0290 | 0.0375 | 0.0516 | 0.0681 | 0.0893 | 0.1059 | 0.1184 | 0.1292 |
| 4 (KDA) | 0.0315 | 0.0421 | 0.0568 | 0.0725 | 0.0978 | 0.1142 | 0.1263 | 0.1379 |
| 5 (KDA) | 0.0346 | 0.0459 | 0.0603 | 0.0764 | 0.1052 | 0.1217 | 0.1340 | 0.1469 |
| 6 (KDA) | 0.0467 | 0.0645 | 0.0844 | 0.1025 | 0.1377 | 0.1532 | 0.1668 | 0.1855 |
| 7 (MLA) | 0.0476 | 0.0656 | 0.0855 | 0.1036 | 0.1395 | 0.1553 | 0.1690 | 0.1881 |
| 8 (KDA) | 0.0493 | 0.0674 | 0.0871 | 0.1053 | 0.1414 | 0.1571 | 0.1711 | 0.1904 |
| 9 (KDA) | 0.0581 | 0.0758 | 0.0949 | 0.1130 | 0.1507 | 0.1665 | 0.1804 | 0.2002 |
| 10 (KDA) | 0.0902 | 0.1119 | 0.1317 | 0.1490 | 0.1871 | 0.2020 | 0.2175 | 0.2405 |
| 11 (MLA) | 0.0925 | 0.1160 | 0.1363 | 0.1543 | 0.1935 | 0.2098 | 0.2264 | 0.2532 |
| 12 (KDA) | 0.0946 | 0.1185 | 0.1388 | 0.1567 | 0.1961 | 0.2124 | 0.2292 | 0.2565 |
| 13 (KDA) | 0.1003 | 0.1256 | 0.1462 | 0.1641 | 0.2034 | 0.2200 | 0.2370 | 0.2645 |
| 14 (KDA) | 0.1159 | 0.1413 | 0.1613 | 0.1790 | 0.2176 | 0.2347 | 0.2520 | 0.2795 |
| 15 (MLA) | 0.1400 | 0.1634 | 0.1819 | 0.1993 | 0.2374 | 0.2567 | 0.2744 | 0.3004 |
| 16 (KDA) | 0.1246 | 0.1890 | 0.2058 | 0.2236 | 0.2610 | 0.2830 | 0.2999 | 0.3249 |
| 17 (KDA) | 0.0303 | 0.2524 | 0.2632 | 0.2839 | 0.3169 | 0.3456 | 0.3592 | 0.3830 |
| 18 (KDA) | 0.0470 | 0.2934 | 0.3100 | 0.3458 | 0.3934 | 0.4374 | 0.4570 | 0.4850 |
| 19 (MLA) | 0.0746 | 0.3569 | 0.3736 | 0.4158 | 0.4534 | 0.5066 | 0.5165 | 0.5435 |
| 20 (KDA) | 0.0777 | 0.3876 | 0.4046 | 0.4484 | 0.4792 | 0.5341 | 0.5318 | 0.5592 |
| 21 (KDA) | 0.0954 | 0.4179 | 0.4496 | 0.4887 | 0.5225 | 0.5926 | 0.5880 | 0.6171 |
| 22 (KDA) | 0.0907 | 0.5371 | 0.5877 | 0.6276 | 0.6559 | 0.7355 | 0.7333 | 0.7620 |
| 23 (MLA) | 0.0853 | 0.5453 | 0.6062 | 0.6444 | 0.6857 | 0.7616 | 0.7706 | 0.8139 |
| 24 (KDA) | 0.0794 | 0.5164 | 0.5739 | 0.6267 | 0.6674 | 0.7420 | 0.7470 | 0.7779 |
| 25 (KDA) | 0.0489 | 0.4882 | 0.5367 | 0.6057 | 0.6502 | 0.7225 | 0.7223 | 0.7454 |
| 26 (KDA) | 0.0510 | 0.4788 | 0.5235 | 0.5895 | 0.6361 | 0.7107 | 0.7184 | 0.7393 |
| 27 (MLA) | 0.0580 | 0.4900 | 0.5304 | 0.6008 | 0.6513 | 0.7261 | 0.7327 | 0.7497 |
| 28 (KDA) | 0.0631 | 0.4401 | 0.4726 | 0.5425 | 0.5860 | 0.6580 | 0.6701 | 0.6737 |
| 29 (KDA) | 0.0547 | 0.4377 | 0.4709 | 0.5383 | 0.5855 | 0.6583 | 0.6664 | 0.6672 |
| 30 (KDA) | 0.0565 | 0.4282 | 0.4643 | 0.5249 | 0.5767 | 0.6424 | 0.6600 | 0.6624 |
| 31 (MLA) | 0.0762 | 0.2762 | 0.3083 | 0.3581 | 0.4161 | 0.4893 | 0.5398 | 0.5504 |
| 32 (KDA) | 0.0791 | 0.2795 | 0.3071 | 0.3600 | 0.4161 | 0.4942 | 0.5433 | 0.5461 |
| 33 (KDA) | 0.0755 | 0.2937 | 0.3229 | 0.3784 | 0.4363 | 0.5167 | 0.5623 | 0.5616 |
| 34 (KDA) | 0.0832 | 0.2371 | 0.2628 | 0.3080 | 0.3603 | 0.4203 | 0.4578 | 0.4564 |
| 35 (MLA) | 0.0919 | 0.2248 | 0.2516 | 0.2974 | 0.3530 | 0.4070 | 0.4398 | 0.4458 |
| 36 (KDA) | 0.1001 | 0.2039 | 0.2284 | 0.2695 | 0.3204 | 0.3714 | 0.4020 | 0.4063 |
| 37 (KDA) | 0.1026 | 0.2038 | 0.2281 | 0.2695 | 0.3214 | 0.3727 | 0.4032 | 0.4077 |
| 38 (KDA) | 0.1044 | 0.2059 | 0.2305 | 0.2721 | 0.3248 | 0.3757 | 0.4055 | 0.4104 |
| 39 (MLA) | 0.1088 | 0.2061 | 0.2309 | 0.2732 | 0.3288 | 0.3809 | 0.4114 | 0.4186 |
| 40 (KDA) | 0.1073 | 0.2074 | 0.2321 | 0.2750 | 0.3314 | 0.3827 | 0.4132 | 0.4206 |
| 41 (KDA) | 0.1006 | 0.2001 | 0.2246 | 0.2670 | 0.3235 | 0.3721 | 0.4007 | 0.4078 |
| 42 (KDA) | 0.0911 | 0.2121 | 0.2380 | 0.2836 | 0.3415 | 0.3939 | 0.4241 | 0.4302 |
| 43 (MLA) | 0.0989 | 0.1921 | 0.2158 | 0.2599 | 0.3145 | 0.3668 | 0.3997 | 0.4097 |
| 44 (KDA) | 0.1086 | 0.1776 | 0.2015 | 0.2431 | 0.2935 | 0.3391 | 0.3637 | 0.3746 |

</details>

## Validation and follow-up

- CUDA 13.0 / PyTorch 2.12.1: built the SM90 abi3 wheel without a visible GPU. In a clean validation image with the installed LMDeploy wheel, enabling C alone loaded the packaged extension with both `flash_kda` and `vllm` absent. Its strided output and complete state pools (FP32 and BF16, interior and terminal checkpoints) matched the reference vLLM binary element-for-element on H200. A second validation image installed both providers and passed **12/12** provider and backend-dispatch cases, including the A-only public wheel, C-only, both-on precedence, baseline, and checkpoint fallback.
- **8×H200 shipped-wheel model replay:** each of the 32 archived 65,536-token prompts produced exactly the same complete final-position vocabulary logits as the original vLLM-built C binary (all 32 equal, maximum absolute difference 0). This uses the same integrated fixed-shape harness, eight 8192-token chunks, and 272 direct-provider calls per rank/request. The separate installed-wheel test above verifies automatic discovery in the PR backend.
- Earlier H200 regression: all 4 direct-provider tests passed for both state dtypes, optional checkpoints, invalid/empty rows, shared-state ownership and CUDA Graph replay.
- All 8 selected compact KDA backend aliasing cases passed (`test_exclusive_backend_dispatch_matches_disjoint_full_outputs`). The per-rank dispatch counters also check each measured 64K forward's 272 KDA calls.
- Ruff 0.15.4 and `git diff --check` passed on the changed runtime/test files.

The strided-QKV optimization in [vLLM #61614](https://github.com/vllm-project/vllm/pull/61614) is included here. Two possible follow-ups are sharing scratch across layers and reserving its capacity during KV-cache sizing, and reporting per-call fallback reasons. vLLM also routes mixed speculative outputs directly into an existing layer buffer. LMDeploy currently consumes the returned KDA output directly in gated normalization. The potential memory and latency gains from scratch reuse require a separate measurement with CUDA Graph lifetimes and compact checkpoints. [vLLM GLM integration](https://github.com/vllm-project/vllm/pull/55737) · [Workspace reservation in vLLM's Kimi KDA path](https://github.com/vllm-project/vllm/pull/63989)

A further provider-level option is to accept separate input, final and checkpoint unit IDs directly. [vLLM #63544](https://github.com/vllm-project/vllm/pull/63544) demonstrates in-place indexed-pool updates in its SM10x FlashInfer prefill path. An H200 implementation would need a kernel with LMDeploy’s shared-source and distinct-destination ownership contract.
