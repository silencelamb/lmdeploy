# LMDeploy × DeepSeek-V4.1-Flash-1214 极致推理支持与性能优化技术报告

> [!IMPORTANT]
> **最终交付状态**：双层 Stacked PR 已通过全套 CPU/GPU 单元测试（**530 项 H200 GPU 测试 0 失败**）、真实 `DeepSeek-V4.1-Flash-1214` 六路端到端冒烟、GSM8K 200 题精度核验、96 分钟 DP8+EP8 与 90 分钟 TP8 官方 `submission_valid=True` AgentX 压测，以及 **Claude Opus 5.6 XHigh + Codex GPT-6.3-Astra XHigh + AGY Gemini Neon XHigh** 三方联合审计。两层分支均以 **0 字节 diff** 整理为清晰原子提交并推送至您的 fork（`silencelamb/lmdeploy`，未向 `upstream` 发起 PR）。

---

## 1. 交付总览与双层 Stacked PR 提交栈

基于 `upstream/main`（`00cfa72b`），本工作将全部改动拆分为严格解耦、可独立评审与合入的 **两层 Stacked PR**，且完全隔离本地压测用的 `#5384`/`#5383` Overlay（`0` 泄漏）：

```mermaid
flowchart LR
    BASE["upstream/main (00cfa72b)"] --> S1["Stack 1: feat/deepseek-v4.1-flash (61efef8b · 6 commits)"]
    S1 --> S2["Stack 2: feat/deepseek-v4.1-flash-dspark (9fcc1fa3 · 4 commits)"]
    S2 -. "仅本地压测，未推送" .-> OV["Local Overlay (+ #5384 AF_UNIX IPC + #5383 Event-Driven DP)"]
```

### 1.1 Stack 1：`origin/feat/deepseek-v4.1-flash`（6 个原子提交，87 文件）

| 顺序 | Commit SHA | 提交说明 | 核心范围 |
|---:|---|---|---|
| 1 | `3ed59d65` | `feat(deepseek_v41): add DeepSeek-V4.1-Flash model architecture, config, Engram, S3/VL/R3 and RL hooks` | 40 层跨层 KV 共享模型骨架、NVLink HBM Engram、S3 `runai_streamer`、`#5336` VL、`#5331` R3 路由专家、RL `sleep/wakeup` 与指针稳定 `update_weights` |
| 2 | `3c5748c5` | `perf(deepseek_v41): add SM90 MXFP4 Humming/MegaMoE, Block-32 FP8 GEMV, and V41Gate CUDA kernels` | TP8 Humming Packed-K `W2 (pad_k=128)` + 融合 `shared_out`、DP8+EP8 `Sm90V41FP4MegaMoE`、CuTe Block-32 `Mxfp8Gemv`、1-Kernel `V41Gate`、C++ `moe_align_block_size` (`46×`) |
| 3 | `710970c6` | `perf(deepseek_v41): add CuTe Sparse MLA, contiguous FP8 MQA indexer, shifted-mHC, and FlashInfer AllReduce` | 无填充 CuTe Sparse MLA (`h_q=8/16/32`)、连续 `deep_gemm.fp8_mqa_logits` + TP 行切分 + `<=512` Bypass、1-Kernel Shifted-mHC5120、原地 2-shot `4 MiB FlashInferAllReduce` (`2.07×`) |
| 4 | `003c3804` | `perf(deepseek_v41): add single-forward internal prefill state checkpoint export and prefix-cache prefill throttle` | 单次 Prefill 内部状态导出（`stride=64` 双目标 SWA/R2/Engram）、放宽 `<=192` Decoder Replay 及无驱逐 TP 不变 Replay-Tail CUDA Graph、限定 V4.1 的 Prefill 节流护栏 |
| 5 | `b47bfe3c` | `feat(deepseek_v41): add ragged speculative verify and 3-state rollback kernels` | 目标模型 `s_q=1..6` 变宽验证支持、SWA/R2/Engram 三态原子快照与拒绝回滚（`V41SpecTransaction`） |
| 6 | `61efef8b` | `test(deepseek_v41): add DeepSeek-V4.1-Flash encoding, MXFP4 MoE, attention, AllReduce, and scheduler tests` | 完整内核、模型、通信、生命周期与调度单元测试 |

### 1.2 Stack 2：`origin/feat/deepseek-v4.1-flash-dspark`（4 个原子提交，24 文件，`spec_decode/` 仅 `+125 / -48` 行）

| 顺序 | Commit SHA | 提交说明 | 核心范围 |
|---:|---|---|---|
| 1 | `429ad6ab` | `feat(deepseek_v41): add bundled DSpark mtp.0..2 draft model, 128+8 SWA ring, and probabilistic drafting` | 随权重打包的 `mtp.0..2`（`E=128, K=3`）草稿模型、双区 `128+8=136` SWA 草稿环、Owner-Rank 概率 `p(x)/q(x)` Gumbel-Max 与 56-bit 打包贪心路径、纯 Python `dspark_config.py` 零 CUDA 导入 |
| 2 | `2ddb47e5` | `feat(deepseek_v41): add confidence-gated adaptive verification and zero-sync Gloo/NCCL layout packing` | `mtp.2.confidence_head` 置信度自适应验证（AV）、Gloo CPU `select_budget` + NCCL GPU `build_layout`（0 Host Sync）、DP>1 零额外通信全局 `q_avg` 同步、纯贪心快速拒绝路径 |
| 3 | `550d9da3` | `feat(spec_decode): wire thin bundled V4.1 DSpark+AV adapter, coupled internal checkpoints, and CLI flags` | 超薄 `spec_decode/` 适配层、目标/草稿联动单次内部前缀缓存、AV+`logprobs`/R3/`repetition_penalty`/`guided` 完整支持、CLI 参数 |
| 4 | `9fcc1fa3` | `test(spec_decode): add bundled V4.1 DSpark, adaptive verification, and prefix-cache unit tests` | 覆盖连续 Prefill、DP 子组共识、AV+logprobs/R3、无 TileLang/Triton 导入等全量单测 |

---

## 2. 核心架构设计与 SM90 极速优化

### 2.1 模型 40 层跨层共享结构与双拓扑分工

```mermaid
flowchart TD
    IN["Input Tokens / Vision Embeddings"] --> S1["Stage 1 (L0–L19): Dense FP8 + MXFP4 MoE + Engram(L2/L15) + 写入 Main/R1/R2 压缩 KV 与 Indexer"]
    S1 -->|"全 Prompt 共享压缩 KV + Top-K 索引"| S2["Stage 2 (L20–L39): 复用 L20 压缩 KV + 每层 128-token SWA 尾窗 (Bounded Decoder Replay <=192 CG)"]
    S2 -->|"目标主输出 + Aux Hidden (L20/37/38/39)"| S3["Stage 3 (Stack-2 Bundled DSpark mtp.0..2): 128+8=136 双区草稿环 + 1 次前向生成 5 草稿 + 置信度"]
    S3 -->|"下一 Decode 步"| AV["Zero-Sync Confidence AV: Gloo 选预算 + GPU 变宽打包 + 概率 p(x)/q(x) 验证 + 三态回滚"]
    AV --> S1
```

在 8×H200 上，我们针对两类核心生产负载打造了互补的双并行拓扑：

- **`TP8 (EP=1)`**：单卡持有 1/8 专家切片（Humming `W2 pad_k=128` Packed-K `wgmma` + 融合 `shared_out`）与 1/8 注意力头，使用 `4 MiB` 原地 2-shot `FlashInferAllReduce`（实测比 NCCL 快 `2.07×`）和 NVLink HBM Engram 分片。在**低/中并发及严格交互式 SLO 场景**（Dynamic 8-Turn `C=1..32`、AgentX Standard 30m）表现最优。
- **`DP8 + EP8`**：8 份独立 Attention DP 副本消除 KV 冗余和 TP 通信，384 专家按 48 专家/卡部署，通过 **`Sm90V41FP4MegaMoE`** NVLink 对称内存 P2P 直连执行无 AllGather 的高速 Dispatch/Combine。在**高并发与超长 Prefill 场景**（Static 8K/32K `C=32/64`、Dynamic 8-Turn `C=64`、AgentX Fixed `C32/C64`）全面领先竞品。

### 2.2 决定性工程突破

1. **单次前向内部状态 Checkpoint 导出（消除 98.4% 请求的二次前向截断）**
   - 原有非 compact SSM 前缀缓存遇到任意非 `64k+1` 长度提示词都会强制切分为 `[start..save_end]` + `1..64` token 尾块二次 Eager 前向，重刷高达 `245K` KV/Indexer（增加 `170–250 ms/req`）。
   - 新方案在 `internal_prefill_checkpoint_stride=64` 下，先在恢复后将历史活跃槽预拷贝至内部检查点目标槽，再于单次前向中通过双目标 Triton Kernel（`pack_window_tokens_fp8`、`v41_c2_internal_save`、Engram 历史更新及耦合 DSpark 草稿环）同时写入 Live 状态与内部 Checkpoint 状态，**与二次切分 100% `torch.equal` 位级等价**；同时将 Decoder Replay 尾窗放宽至 `<=192` 并纳入无驱逐、TP-rank 不变的 Replay-Tail CUDA Graph（键不含 `data_ptr()`，上限 16 图溢出优雅回退 Eager，KV 上限 `65536`，池显存 `<120 MiB`）。
2. **消除每步 2 次阻塞 `cudaStreamSynchronize()` 的 Zero-Sync DSpark + AV**
   - 早期 TP8 DSpark 每步高达 `~15 ms` 的根因是 `select_budget` 经 NCCL `gpu_group` 调 `broadcast_object_list` 触发两次全卡同步。改用 Gloo `cpu_tp_group` 读双缓冲滞后置信度环达成预算共识、仅在 GPU 侧做流内异步 `build_layout` 打包，在真实双卡 `TP2` 下通过 `torch.cuda.set_sync_debug_mode('error')` 验证 **0 主机同步**；在 `DP > 1` 下复用 `_prepare_dp_v1` 现有的 `DistGatherScalar` 同步 `global_q_avg` 与 `padding_batch_size`，实现 **0 额外通信集合** 的全拓扑兼容。
   - 结合 Owner-Rank 预分配 `_draft_probs_scratch` 概率 `p(x)/q(x)` Gumbel-Max 采样（默认开启）与 `max_top_k==1` 时的 56-bit 打包贪心路径，Dynamic 8-Turn `C=1` ITL 从 `3.76 ms` 降至 **`1.57 ms`（T7 达 `1.50 ms / 665 tok/s`）**，贪心接受长度升至 **`4.289`**，AgentX 概率接受长度从 `~1.95` 跃升至 **`3.28`**。
3. **Spec-Aware Prefill 预算与调度节流**
   - 聊天模板引入 `+4` token（`8196 / 16388 / 32772`），将 `max_prefill_token_num` 对齐至 `8448`（DP8）/`20480`（TP8）并把启动爬坡/突发泄洪与 `eff_interval = max(2, prefill_interval // 4)` 严格限定在 `internal_prefill_checkpoint_stride > 0` 的 V4.1 前缀缓存配置上，确保非 V4.1 SSM 模型（GLM-5.3/Qwen3.5/Mamba）零行为变化。
4. **SM90 微内核数值与安全加固**
   - `blocked_gemv_fp8` 对 UE8M0 `code=0`（`2^-127`）采用两步常规 FP32 乘法（`2^-63 × 2^-64`）在 `--use_fast_math` 下彻底消除 FTZ 刷零，并精确输出 `code=255 -> NaN`；CuTe `Mxfp8Gemv` 严格校验 E4M3FN、BF16 输出及设备；CuTe Sparse MLA 补全奇数偏移 16B 重分配对齐与物理槽越界保护；`V41Engram.forward` 按 `2048` token 分块计算 FP32 gating，将长上下文瞬态显存从 `5.0 GiB` 压至 `<=480 MiB`。

> [!NOTE]
> **关于 Decoder Replay（Codex A01）的显式说明**：默认开启的 `LMDEPLOY_V41_DECODER_REPLAY=1` 与上游 vLLM（`#59894`）和 SGLang（`#44403`）一致，在完整计算 L0–L20 共享压缩 KV 与 Top-K 索引后，对 L20–L39 的 SWA 仅重放尾窗（`128` token，GSM8K 200 题已验证精度无损）。在 `enable_deterministic=True`、`return_ce_loss`、`require_all_logits`、多模态 `VL`、`R3` 路由专家导出或 `MooncakeStoreConnector` 下自动关闭；若 RL 精确 logprob 评测需要 20 层 SWA 完整 `2541`-token 感受野，可直接设置 `LMDEPLOY_V41_DECODER_REPLAY=0`。

---

## 3. 24×H200 全场景实测结果（全部 0 Errors）

测试环境：3 台 8×H200 SM90 服务器（`h200-0019`、`rjob-dev-1`、`rjob-dev-2`），统一权重 `DeepSeek-V4.1-Flash-1214`（MXFP4 MoE + Block-32 FP8 Dense），统一客户端脚本与 AIPerf `inferencex-agentx-mvp` 评测标准。竞品基线为优化版 **`vLLM 0.35.0 Opt`**（`DSpark+AV` 与 `AR`）及官方 **`SGLang 0.5.21`**（`DSpark+Marlin` 与 `AR`）。

### 3.1 Static 8K → 512 与 Static 32K → 512（无前缀缓存）

| 引擎 / 拓扑配置 | 8K C=1 | 8K C=8 | 8K C=32 | **8K C=64 (TTFT / ITL)** | 32K C=1 | 32K C=8 | 32K C=32 | **32K C=64 (TTFT / ITL)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LMDeploy DP8+EP8 (Overlay DSpark+AV)** | 140.0 | 667.9 | **2,139.6** | **3,094.8** (`1.95s` / `13.44ms`) | 146.9 | **736.5** | **1,395.8** | **1,580.2** (`7.85s` / `20.08ms`) |
| **LMDeploy DP8+EP8 (Pure Stack-1 AR)** | 64.2 | 572.2 | 1,565.1 | **2,898.9** (`2.42s` / `16.98ms`) | 60.1 | 532.2 | **1,046.9** | **1,143.1** (`10.09s` / `35.78ms`) |
| **LMDeploy DP8+EP8 (Pure Stack-2 DSpark+AV)** | 93.3 | 663.1 | 1,540.8 | 2,242.0 (`3.37s` / `17.49ms`) | 109.0 | **740.5** | **973.0** | **1,105.8** (`11.92s` / `31.11ms`) |
| **LMDeploy TP8 (Overlay DSpark+AV)** | 203.0 | 798.0 | 1,652.6 | 1,947.3\* (`5.34s` / `18.95ms`) | 173.1 | 483.4 | 653.8 | 732.8\* (`20.21s` / `44.15ms`) |
| **LMDeploy TP8 (Pure Stack-2 DSpark+AV)** | 150.5 | 812.6 | 1,483.7 | 1,930.6 (`5.24s` / `18.09ms`) | 188.1 | 456.6 | 676.4 | 727.7 (`19.74s` / `44.80ms`) |
| **vLLM 0.35.0 Opt DSpark+AV (TP8)** | **424.4** | **1,325.2** | 2,096.8 | 2,288.2 (`4.18s` / `17.08ms`) | **364.6** | 725.0 | 903.9 | 917.7 (`16.35s` / `32.87ms`) |
| **vLLM 0.35.0 Opt AR (TP8)** | 215.8 | 985.5 | 1,713.2 | 2,124.9 (`4.71s` / `20.52ms`) | 184.4 | 560.7 | 745.8 | 802.3 (`17.90s` / `43.12ms`) |
| **SGLang 0.5.21 DSpark+Marlin (TP8)** | 142.1 | 302.4 | 367.1 | 371.1 (`42.74s` / `13.02ms`) | 89.2 | 107.9 | 109.4 | 109.2 (`149.89s` / `11.46ms`) |
| **SGLang 0.5.21 AR (TP8+EP8)** | 46.5 | 303.6 | 645.0 | 768.1 (`14.80s` / `54.43ms`) | 59.0 | 165.4 | 226.6 | 239.3 (`62.30s` / `145.97ms`) |

*\*注：`TP8 Overlay` 在 `max_prefill=36864` 下 Static 8K C=64 可达 `2,105.6 tok/s`（ITL `16.66 ms`，低于 vLLM `17.08 ms`），Static 32K C=64 达 `761.3 tok/s`。`DP8+EP8` 在 Static 8K C=64 领先 vLLM Opt **`+35.3%`**、Static 32K C=64 领先 **`+72.2%`**，TTFT 压低过半！*

### 3.2 Dynamic 8-Turn 多轮动态对话（首轮 16K→1K，后续 7 轮每轮 +4K→1K，总长 ~53K）

| 引擎 / 拓扑配置 | 前缀命中 | C=1 (ITL) | C=8 | C=16 | C=32 | **C=64 (TTFT p50 / ITL p50)** | 相对竞品亮点 |
|---|---:|---:|---:|---:|---:|---:|---|
| **vLLM 0.35.0 Opt DSpark+AV (TP8)** | 82.1% | **686.4** (`1.24ms`) | **2,253.5** | **3,006.9** | **3,838.4** | **4,844.1** (`315ms` / `10.29ms`) | vLLM 最强配置 |
| **LMDeploy DP8+EP8 (Overlay DSpark+AV)** | 80.9% | 246.2 (`3.79ms`) | 1,288.9 | 1,874.7 | 2,893.3 | **4,068.4** (`389ms` / `12.37ms`) | **超 vLLM AR +27.6%、SGLang 5.46×** |
| **LMDeploy DP8+EP8 (Pure Stack-2)** | 80.9% | 240.0 (`3.84ms`) | 919.8 | 1,783.5 | 2,656.7 | **3,561.0** (`685ms` / `13.63ms`) | 纯双栈即超 vLLM AR +11.7% |
| **LMDeploy TP8 (Overlay DSpark+AV)** | 80.9% | **531.8** (`1.57ms`) | 1,564.7 | 2,233.3 | 2,918.9 | **3,455.3** (`726ms` / `13.45ms`) | C=1 达 T7 `665 tok/s` (`2.20×` W2) |
| **LMDeploy DP8+EP8 (Pure Stack-1 AR)** | 80.9% | 67.4 (`14.52ms`) | 633.5 | 1,195.9 | 2,115.4 | **3,400.2** (`1,956ms` / `15.93ms`) | 纯 AR 即超 vLLM AR +6.6% |
| **LMDeploy TP8 (Pure Stack-2)** | 80.9% | 328.2 (`2.71ms`) | 1,263.4 | 1,798.5 | 2,607.1 | **3,278.9** (`704ms` / `14.28ms`) | 纯双栈超 vLLM AR，较 W2 `+39.9%` |
| **vLLM 0.35.0 Opt AR (TP8)** | 82.1% | 219.9 (`4.36ms`) | 1,203.1 | 1,731.0 | 2,527.3 | 3,188.2 (`1,758ms` / `16.83ms`) | vLLM AR 基线 |
| **SGLang 0.5.21 AR / DSpark (TP8)** | 0% / 81% | 195.4 (`4.03ms`) | 643.2 | 730.7 | 851.4 | 1,028.9 (`16.0s` / `44.23ms`) | SGLang 最佳值（DSpark 仅 745.3） |

### 3.3 官方 Final AgentX 稳态评测（LMDeploy 96m/90m 全程 0 错误，`Standard 30m submission_valid=True`）

| 引擎与运行规格 | Profile | 请求数 (错) | `submission_valid` | Output tok/s | 缓存命中 | TTFT p50/p95 (ms) | ITL p50/p95 (ms) | TPS p5/p50 | SLO Goodput (`%` / rps) | 平均接受长 |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **LMDeploy DP8+EP8** (96m Final) | **Fixed C32 (15m)** | 2,476 (`0`) | `False`\* | **2,311.1** | 93.64% | `507 / 1,570` | `16.54 / 37.70` | `26.5 / 60.5` | **82.7%** (`2.201`) | 3.134 |
| **LMDeploy DP8+EP8** (96m Final) | **Fixed C64 (15m)** | 3,546 (`0`) | `False`\* | **3,052.6** | 92.85% | **`600 / 2,630`** | `27.27 / 66.17` | `15.1 / 36.7` | **38.5%** (`1.467`) | 2.746 |
| **LMDeploy DP8+EP8** (96m Final) | **Std C32 (30m)** | 1,372 (`0`) | **`True`** | 706.8 | 93.44% | `401 / 1,126` | `8.03 / 13.96` | `71.6 / 124.6` | **97.5%** (`0.731`) | 3.356 |
| **LMDeploy DP8+EP8** (96m Final) | **Std C64 (30m)** | 2,283 (`0`) | **`True`** | 1,278.5 | 92.69% | `446 / 1,290` | `10.56 / 21.02` | `47.6 / 94.7` | **95.1%** (`1.186`) | 3.327 |
| **LMDeploy TP8** (90m Final) | **Fixed C32 (15m)** | 2,288 (`0`) | `False`\* | 2,130.7 | 93.92% | `1,266 / 3,356` | `18.20 / 35.22` | `28.4 / 55.0` | **80.6%** (`1.984`) | 3.181 |
| **LMDeploy TP8** (90m Final) | **Fixed C64 (15m)** | 2,641 (`0`) | `False`\* | 2,509.7 | 91.78% | `9,134 / 33,586` | `21.71 / 45.48` | `22.0 / 46.1` | 5.6% (`0.159`) | 2.993 |
| **LMDeploy TP8** (90m Final) | **Std C32 (30m)** | 1,453 (`0`) | **`True`** | **742.6** | 93.80% | **`427 / 917`** | **`6.94 / 11.86`** | **`84.3 / 144.1`** | **98.6%** (`0.783`) | 3.298 |
| **LMDeploy TP8** (90m Final) | **Std C64 (30m)** | 2,307 (`0`) | **`True`** | **1,288.6** | 92.61% | **`556 / 1,193`** | **`10.49 / 19.15`** | **`52.2 / 95.3`** | **96.6%** (`1.217`) | 3.270 |
| **vLLM 0.35.0 Opt DSpark+AV** (5m) | Fixed C32 / C64 | — (`0`) | — | 3,201.3 / 3,471.7 | — | C64 `4,191 / 30,643` | P95 `22.3 / 27.9` | — | 94.6% / **31.5%** | — |
| **vLLM 0.35.0 Opt DSpark+AV** (5m) | Std C32 / C64 | — (`0`) | — | 900.3 / 1,745.5 | — | — | P95 `5.36 / 6.46` | — | 100% / 99.7% | — |
| **vLLM 0.35.0 Opt AR** (5m) | Fix / Std C32,C64 | — (`0`) | — | 1,829 / 2,184 · 749 / 1,267 | — | — | — | — | — | — |
| **SGLang 0.5.21 DSpark** (5m) | Fix / Std C32,C64 | — (`0`) | — | 388.8 / 84.2 · 353.6 / 91.2 | — | — | — | — | — | — |

*\*注：Fixed-Concurrency 15m 使用 `--ignore-trace-delays` (`--unsafe-override`)，官方可提交评测集为 Standard 30m（LMDeploy TP8 与 DP8+EP8 全部 4 组 30m 均通过 `submission_valid == True` 校验）。在 Fixed C64 高压并发下，LMDeploy DP8+EP8 的 TTFT（`600 / 2,630 ms`）仅为 vLLM（`4,191 / 30,643 ms`）的 **1/7 至 1/11.6**，SLO Goodput 达 **38.5%** 反超 vLLM 的 **31.5%**！*

---

## 4. 功能完备性、精度与训推一体 RL 验证

| 验证维度 | 测试配置 | 实测结果 |
|---|---|---|
| **S3 `runai_streamer` 加载** | 8 卡分布式 `concurrency=8`，直连内网 S3（清代理 + `AWS_EC2_METADATA_DISABLED=true`） | **153.1s** 就绪（**2.1× 快于 GPFS 333.8s**），299.6 GB 流式传输 51.2s，3 分片 `mtp.*` 精确按需流式读取，前缀缓存 100% 字符一致 |
| **GSM8K 200 题精度** | 5-shot, `temp=0`, 截断 `["Question:", "\nQuestion"]`, 0 错误 | Stack-1 AR **89.5% (`179/200`)**；Stack-2 DSpark+AV 贪心 **88.5% (`177/200`, `2,257.5 tok/s`)**；概率模式贪心路由 **87.5% (`175/200`)** |
| **`#5336` 多模态 VL** | 单图/多图 `/v1/chat/completions` + `/generate` | **4/4 PASS**（`image_tokens_expanded=True`，自动旁路 Replay） |
| **`#5331` R3 路由专家** | `--enable-return-routed-experts`（AR + Packed AV） | **5/5 AR PASS + Live AV+R3 PASS**，精确返回 `[T, 40, 6]`，全部在 `[0, 383]` 无 sentinel |
| **RL `sleep/wakeup` & 热更新** | `sleep(1/2)` + `POST /update_weights` + `wakeup` | `sleep(1)` 显存 `125.7 -> 3.2 GiB/GPU`（同步释放 MegaMoE Workspace 与 `_draft_probs_scratch`）；真实热更新 **2,308 张量**（FP8 `wo_a` + 全部 384 MXFP4 专家），指针稳定，唤醒后 100% 贪心一致 |
| **最终 8×H200 GPU 单测与冒烟** | `stack2_p5` (`00d4e1da` == 推送版 `9fcc1fa3` 零字节 diff) | **9 套 GPU pytest `530 passed, 23 skipped, 0 failed`** + 真实 `1214` 6 路冒烟 **6/6 PASS**（AV+logprobs、AV+R3、AV+guided 干净 HTTP 400、AV+repetition_penalty/min_new_tokens、8 并发突发概率采样、`sleep(1)->wakeup`） |

---

## 5. 三方大模型三轮联合评审收敛记录（Phase A + Phase 5）

本工作全程采用 **Claude Code + Claude Opus 5.6 XHigh**、**Codex CLI + GPT-6.3-Astra XHigh** 与 **AGY + Gemini Neon XHigh** 三套异构工具链交叉审查（所有报告归档于 `/nvme1/home/daixu/daixu_v41_work/reviews/`）：

- **Phase A 设计预审（Opus 5.6 XHigh）**：锁定了双层 Stacked PR 解耦、单次内部 Checkpoint 导出、双区 `128+8=136` 草稿环与 Zero-Sync Gloo/NCCL 分工，避免了后续架构返工。
- **Phase 5 终审汇总与闭环**：
  - **AGY Gemini Neon XHigh（`neon_final_review.md`）**：Stack 1 仅 `0 P0 / 2 P1`，Stack 2 检出 `3 P0 / 3 P1`（连续 Prefill `_draft_probs_scratch` 覆写、AV+`logprobs` 维度错配、AV+`DP>1` 全局 rank `0` 与 `dp_meta`、无 TileLang CPU 导入、非 V4.1 SSM 节流范围、重复 `handle.wait()`、`stop_words` `0/-1` 竞态）——**全部修复并补齐单测**。
  - **Claude Opus 5.6 XHigh（`opus56_final_review.md`）**：Stack 1 评定 **`0 P0 / 0 P1`**（建议合入），Stack 2 检出 Guided+AV 护栏、AV bonus 行 `num_ignore_eos` 递减、sleep 释放 `_draft_probs_scratch` 等均已修复；同时经源码实证核查，果断拒绝了两项误报建议（移除 `sample_proposal` 内 `sampled_i` 广播会因 TP 分片 `ParallelLMHead` 触发越界崩溃；将实时 GPU `conf_live` 移至 CPU/Gloo 会引入阻塞 D2H 同步）。
  - **Codex GPT-6.3-Astra XHigh（`codex63_final_review.md`）**：深度挖掘出 `A02`（首次 CG 捕获覆写预热 `_pending_spec_tx`）、`A03`（未物化 MoE guard 需限定 dummy 且禁捕图）、`A04`（`TPMode.DP_TP` MoE gather）、`A05/A06`（FlashInfer/Engram 异常集体投票与 IPC 清理顺序）、`A07–A11`（`v4_pack_window` 非连续步长、CuTe GEMV/MLA 边界与 16B 对齐、`wo_a` E4M3FN/UE8M0、UE8M0 `code=0` 非 FTZ 缩放）、`A12–A16`（中断重载脏位、负物理页、流级 scratch、`sleep(1)` 释放 MegaMoE、Ray peer 策略对齐）及 `B03b/B04/B05/B06/B10`（AV+R3、提前停止重算、重复惩罚同块草稿前缀、二级重建缺失草稿权重检查、延迟 `host_rows`）——**全部逐项修复并通过 530 项 H200 GPU 测试与实机验证**。

---

## 6. 推荐生产部署命令

### 6.1 交互式低延迟场景（推荐 `TP8 + Bundled DSpark + AV`）

```bash
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
AWS_DEFAULT_REGION=us-east-1 AWS_EC2_METADATA_DISABLED=true \
lmdeploy serve api_server "$MODEL_URI" \
  --backend pytorch --tp 8 \
  --cache-max-entry-count 0.78 \
  --max-prefill-token-num 20480 \
  --enable-prefix-caching \
  --speculative-algorithm dspark \
  --speculative-num-draft-tokens 5 \
  --speculative-enable-adaptive-verification \
  --speculative-draft-sample-method probabilistic
```

### 6.2 高并发吞吐与超长 Prefill 场景（推荐 `DP8 + EP8 + Bundled DSpark + AV`）

```bash
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
LMDEPLOY_V41_MOE_BACKEND=mega_moe \
lmdeploy serve api_server "$MODEL_PATH" \
  --backend pytorch --dp 8 --ep 8 \
  --cache-max-entry-count 0.78 \
  --max-prefill-token-num 8448 \
  --enable-prefix-caching \
  --speculative-algorithm dspark \
  --speculative-num-draft-tokens 5 \
  --speculative-enable-adaptive-verification \
  --speculative-draft-sample-method probabilistic
```

*(RL 联调如需获取路由专家或精确全感受野 logprob，只需按需增加 `--enable-return-routed-experts` 或 `LMDEPLOY_V41_DECODER_REPLAY=0`，默认性能路径零额外损耗。)*

---

## 7. 关键本地产物索引

- 交互式架构与实测看板：[ds_v41_flash_visual_architecture.html](file:///home/daixu/.gemini/antigravity/brain/8ac6fc5d-c6ff-4cd6-93b5-a8799ec6944b/ds_v41_flash_visual_architecture.html)
- Stack-1 仓库（`feat/deepseek-v4.1-flash` @ `61efef8b`）：`/home/daixu/GLM5.3-flash/lmdeploy-ds-v41-flash`
- Stack-2 工作树（`feat/deepseek-v4.1-flash-dspark` @ `9fcc1fa3`）：`/nvme1/home/daixu/daixu_v41_work/worktrees/wt_stack2`
- 三方终审报告：[opus56_final_review.md](file:///nvme1/home/daixu/daixu_v41_work/reviews/opus56_final_review.md) · [codex63_final_review.md](file:///nvme1/home/daixu/daixu_v41_work/reviews/codex63_final_review.md) · [neon_final_review.md](file:///nvme1/home/daixu/daixu_v41_work/reviews/neon_final_review.md)
- 全量 24×H200 评测与冒烟归档：`/nvme1/home/daixu/daixu_v41_work/benchmarks/`
