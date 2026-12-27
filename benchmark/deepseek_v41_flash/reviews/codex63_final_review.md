# Phase-5 Final Code Review

**审查结论：两个 Stack 均为 Request Changes。**

本次审查严格遵守只读限制。已核对两个仓库的 HEAD、指定提交区间的 `git log --oneline` 和 `git diff --stat`，并确认审查涉及的工作树源码与对应 HEAD 一致。未修改、创建或删除文件，未启动服务，未运行 CUDA 测试、分配 GPU Tensor 或执行 GPU kernel。

以下结论来自源码、调用链、静态地址计算及数学推导。报告区分了可直接构造反例的缺陷、依赖特定运行条件的风险，以及静态检查通过的局部不变量。没有实际 GPU 验证的结论不表述为实测结果。外部 Humming、DeepGEMM、FlashInfer 的二进制内部行为也未作运行时验证。

---

# 一、Executive Verdict & Severity Summary

## 1.1 审查范围

| Stack | 实际 HEAD | Commit 数 | 变更规模 | Verdict |
|---|---|---:|---|---|
| Stack 1 | `3e31c86bf46933ea10d917dc2d131fca2d3efee5` | 40 | 86 files，49,651 additions，488 deletions | **Request Changes** |
| Stack 2 | `486d072bcd96e63f594321ccd86c7cbe64f7fe37` | 7 | 21 files，7,145 additions，97 deletions | **Request Changes** |

## 1.2 严重性统计

| Stack | P0 | P1 | P2 | 合计 |
|---|---:|---:|---:|---:|
| Stack 1 | 11 | 5 | 3 | 19 |
| Stack 2 | 6 | 2 | 2 | 10 |
| **合计** | **17** | **7** | **5** | **29** |

Stack 2 继承 Stack 1 的问题，表中不重复计数。

其中，P0 包括正常推理配置下的缺陷、指定异常路径下的分布式挂起，以及可由 kernel API 直接触发的非法访存。后两类在详细报告中单独说明触发前提。

## 1.3 最重要的审查结果

我认为以下五项最值得优先处理。

1. **默认开启的 Decoder Replay 不满足严格的多层 SWA 数学等价性。** 只保留最后 128 个 token，会丢失后续层计算所依赖的历史信息。
2. **首次 CUDA Graph capture 可以覆盖真实 forward 的 speculative rollback transaction。** 首个未预热 bucket 上的 rejection 可能使用尚未执行的 capture 缓冲区。
3. **DSpark 连续 prefill 存在确定性的 `_draft_probs_scratch` 生命周期冲突。** 它能直接改变 rejection sampling 的输出分布。
4. **AV 的 TP 子组广播使用了错误的全局 source rank。** 混合 DP/TP 配置存在确定性失败路径。
5. **`ec3d180a` 修复了未物化 MoE 的 warmup 崩溃，但没有将零输出限制在 warmup 内。** 未完成权重提交的模型具有重新接收真实请求的路径。

---

## 1.4 Master Findings Table

为保持表格可读性，以下文件名使用所属目录的相对路径。`M/` 表示 `lmdeploy/pytorch/models/deepseek_v41/`，`K/` 表示 `lmdeploy/pytorch/kernels/cuda/`，`C/` 表示 `lmdeploy/pytorch/backends/cuda/`。其他路径默认相对于 `lmdeploy/pytorch/`。

| ID | Stack | Sev | Area | Location (file:line) | Summary |
|---|---|---|---|---|---|
| A01 | 1 | P0 | Decoder Replay | `M/model.py:2758–2786,3493–3529` | 单窗口裁剪破坏多层 SWA 依赖 |
| A02 | 1 | P0 | CUDA Graph / rollback | `M/model.py:3236–3258` | 首次 capture 覆盖实际执行的 transaction |
| A03 | 1 | P0 | sleep(2) | `C/moe/v41_mxfp4.py:1226–1239,1485–1499` | 未物化权重的零输出没有限定到 warmup |
| A04 | 1 | P0 | DP-TP MoE | `nn/moe/v4_fp4.py:765–822` | 缺少 DP-TP gather，直接 reduce-scatter |
| A05 | 1 | P0 | FlashInfer / TP | `C/comm/flashinfer_allreduce.py:124–147` | Workspace 初始化失败可以造成 rank 间 backend 分叉 |
| A06 | 1 | P0 | Engram peer | `M/engram_loader.py:1634–1683` | 单 rank 加载失败后，其他 rank 可能永久等待 |
| A07 | 1 | P0 | Dual-dst pack | `K/v4_pack_window.py:77–84,232–239` | 非连续 slot / position 输入被错误寻址 |
| A08 | 1 | P0 | CuTe GEMV | `K/v41_mxfp8_gemv.py:932–962` | 未检查输出 dtype 和设备，存在实际越界写 |
| A09 | 1 | P0 | CuTe sparse MLA | `K/v41_sparse_mla_cute.py:376–388,1024–1074` | 非负越界 slot、异设备指针和错误对齐可进入 kernel |
| A10 | 1 | P0 | FP8 wo_a | `M/model.py:4858–4906` | E5M2 被当作 E4M3 位模式解码 |
| A11 | 1 | P0 | UE8M0 | `K/blocked_gemv_fp8.py:156,513` | code 0 在 CUDA GEMV 和 Triton FP4 路径语义不一致 |
| A12 | 1 | P1 | Weight reload | `M/model.py:2199–2208` | 中断更新没有失效 dirty mask 和已覆盖的 packed 权重 |
| A13 | 1 | P1 | MQA / page table | `K/v41_indexer.py:216–222` | Contiguous gather 缺少物理页校验，R2 内部空洞可能参与 top-k |
| A14 | 1 | P1 | Scratch / streams | `K/v41_router_cuda.py:1007–1019` | Router、mHC 和部分 GEMV scratch 跨流共享 |
| A15 | 1 | P1 | MegaMoE sleep | `C/moe/v41_mega_moe_fp4.py:673–679` | sleep(1) 保留 V4.1 symmetric workspace |
| A16 | 1 | P1 | Ray / peer visibility | `C/comm/policy.py:39–60` | Auto MegaMoE 的选择条件与 peer 可见性条件不一致 |
| A17 | 1 | P2 | MoE padding | `K/moe/v4_fp4_grouped_gemm.py:257–275` | Masked GEMM 的未初始化行进入 SwiGLU 量化 |
| A18 | 1 | P2 | CuTe JIT | `K/v41_mxfp8_gemv.py:878–887` | Warmup 没有覆盖同一 M tile 下的全部配置 |
| A19 | 1 | P2 | Sparse MLA launch | `K/v41_sparse_mla_cute.py:323–328` | Grid-Y 和 int32 stride 缺少显式上界 |
| B01 | 2 | P0 | Probabilistic drafting | `M/dspark.py:2814–2817` | 连续 prefill 覆盖仍存活的 proposal q |
| B02 | 2 | P0 | AV TP consensus | `M/dspark_av.py:715–720` | 子组广播错误使用全局 rank 0 |
| B03 | 2 | P0 | Packed AV / outputs | `spec_decode/spec_agent.py:338–343,469` | Packed logits、R3 与 rectangular 输出布局不一致 |
| B04 | 2 | P0 | Stop / rollback | `engine/model_agent/agent.py:1211–1236` | Stop 截断前已提交多余 speculative state |
| B05 | 2 | P0 | Sampling policy | `M/dspark_av.py:913–930` | 重复惩罚没有纳入同一 verify block 的已接受前缀 |
| B06 | 2 | P0 | Draft reload | `M/dspark.py:2495–2515` | 初次 draft 更新缺失全部 MTP 权重仍可通过 |
| B07 | 2 | P1 | RNG | `M/dspark.py:1161–1166,2819–2826` | Draft RNG 未绑定请求 seed / offset |
| B08 | 2 | P1 | Graph VRAM | `engine/model_agent/agent.py:780–812` | AV 图组合数量放大持久 rollback 显存 |
| B09 | 2 | P2 | Confidence gate | `M/dspark_av.py:676–682,865–878` | Threshold 约束 stale budget，不能保证 live survival floor |
| B10 | 2 | P2 | Zero-sync | `M/dspark_av.py:527,849,925–929` | AV 热路径仍存在同步和 D2H |

---

# 二、Stack 1 — Kernels, Runtime Safety & Numerical

## A01 — P0：Decoder Replay 不满足多层 SWA 的因果等价性

**位置** `[Stack-1 @ 3e31c86b]`

- `M/model.py:1935,2655–2667,2758–2786,2788–2822,3493–3529`
- `C/attention/v41.py:294–332,580–588`
- `K/v4_sparse_indices.py:314–329`
- `envs.py:308–311`
- `lmdeploy/hf_configs/configuration_deepseek_v41.py:88–93,154–164`

**根因**

模型在最后一个 KV source layer，默认第 20 层，完整执行压缩 KV 写入，然后将后续计算裁剪到最后 `window_size=128` 个 token。

对被裁剪的请求，代码设置：

\[
F=\mathrm{kv\_length}-128
\]

并将后续 SWA 的可见下界限制为 `kv_floor=F`。

这保证了不会读取已经跳过的 ring 数据，却改变了保留区间靠前 token 的 attention。

**最小反例**

取单请求，历史长度为 0，prefill 长度为 192。默认 `min_dropped=64`，因此触发 replay。

- 保留位置为 `[64,191]`。
- 完整 forward 中，第 20 层位置 64 的 SWA 可见 `[0,64]`。
- Replay 中，该位置仅可见 `[64,64]`。

构造该位置 query 为零，所有 compressed value 为零，只有 SWA 位置 0 的 value 非零。完整 attention 的输出包含位置 0 的贡献，replay 输出不包含。

第 21 层位置 191 的 SWA 又会读取位置 64 的投影，因此最终用于 LM head 的最后一行也可能不同。

共享的 compressed KV 无法补偿这个差异，因为每层的 `wq_a_wkv` 独立计算当前层 SWA KV，见 `M/model.py:1194–1198`。

对于最后一个 token，经过 \(L\) 个连续 SWA 层，理论上需要的原始输入依赖跨度为：

\[
1+L(W-1)
\]

默认尾部有 20 层，代入得到：

\[
1+20\times127=2541
\]

当前只保留 128 行。

已有测试 `tests/pytorch/models/test_deepseek_v41_model.py:2243–2259` 验证了完整 compressed cache 和未裁剪请求的等价性，这不能证明被裁剪请求的尾部严格等价。

**修复建议**

立即关闭默认 replay，或者明确将其作为允许近似误差的独立选项。

严格等价实现需要根据剩余层数逐层收缩有效计算区间。对于内部 checkpoint，还要从 `save_pos` 和当前 forward 末端同时反推所需依赖范围。

这一问题同样影响 Stack 2 的 late auxiliary hidden states。

---

## A02 — P0：首次 CUDA Graph capture 覆盖已执行的 speculative transaction

**位置** `[Stack-1 @ 3e31c86b]`

- `C/graph_runner/full_graph.py:156–175,204–223`
- `C/graph_runner/runner.py:242–275`
- `M/model.py:2539–2544,3236–3258,4382–4412`
- `K/v41_spec_rollback.py:999–1038`

**根因**

首次 graph miss 的实际执行顺序为：

```text
warmup forward
    snapshot A
    写入真实 SWA / R2 / Engram
    pending_tx = A

CUDA graph capture
    创建 snapshot B 对应的 tensor
    pending_tx = B
    graph_spec_txs[input_ptr] = B

返回 warmup forward 的输出
```

CUDA capture 阶段只记录 GPU 操作。这里没有在返回 warmup 输出之前 replay 新图。

因此 rejection 阶段处理的是实际执行结果 A，而 `commit_spec_state()` 读取的可能是尚未执行对应 GPU 写入的 B。

`B.window_payload_snap`、`B.r2_before_state`、`B.r2_verify_kv` 等来自 `torch.empty`。

**触发条件**

- speculative decode，`q_len>1`；
- 第一次遇到一个未预捕获的 graph key；
- 至少一个请求存在 rejected suffix。

例如关闭预热，或者实际 KV 长度超出 262144 的默认预热范围，进入新的 block-table bucket。

即使所有请求都接受，也不能保证 R2 的 capture buffer 已经有效。

**修复建议**

区分 eager transaction 和 captured transaction。

```python
if is_cap:
    self._graph_spec_txs[input_ptr] = (spec_tx, input_ids)
else:
    self._pending_spec_tx = spec_tx
    self._pending_spec_verify_input_ids = input_ids
```

只在确实执行 graph replay 时绑定 captured transaction。首次 capture 返回 warmup 输出时，必须保留 warmup 所创建的 transaction。

不能简单在 capture 后再次执行真实 forward，因为它已经修改过状态。

---

## A03 — P0：`ec3d180a` 的未物化 MoE guard 会对真实请求返回零

**位置** `[Stack-1 @ 3e31c86b]`

- `C/moe/v41_mxfp4.py:463–476,674–683,935–944,1019–1028,1226–1239,1485–1499`
- `C/moe/v41_mega_moe_fp4.py:637–650,793–802`
- `nn/moe/v4_fp4.py:773–780`
- `engine/model_agent/agent.py:1823–1833,2826–2868,2876–2906`
- `engine/engine.py:837–853`

**根因**

`_is_unmaterialized_warmup()` 检查的是以下状态：

- 两个权重尚未 repack；
- `_needs_repack=False`；
- 权重位于目标设备；
- 目标设备不是 meta。

它没有检查当前调用是否属于 warmup，也没有检查 `StepContext.is_dummy`。

**触发链**

```text
sleep(2)
→ wakeup(tags=None)
→ empty_init=True 重建模型
→ 没有加载普通模型权重
→ warmup 捕获零输出路径
→ state.is_sleeping=False
→ Engine 清空 sleeping tags
→ 真实请求进入
```

普通非 RL Store 配置没有 `_rl_store_needs_commit` 的强制保护。

真实请求在 `update_params()` 成功前可以继续走零输出路径；已捕获的图也会保留这一行为。

`tests/pytorch/kernel/test_v41_mxfp4_moe.py:1955–2055` 覆盖了未物化 warmup 和 dirty-before-finalize，没有覆盖上述真实请求准入。

**修复建议**

同时增加两层保护。

1. MoE 零输出只允许显式 warmup/dummy 上下文。
2. 引入模型级 `weights_ready` 状态。Level-2 rebuild 后置为 false，仅在所有 rank 的权重完整性检查、repack 和图失效成功后置为 true。

在此之前不允许真实推理。未物化阶段捕获的图必须全部丢弃。

---

## A04 — P0：DP-TP routed MoE 缺少输入 gather

**位置** `[Stack-1 @ 3e31c86b]`

- `config.py:346–387`
- `M/model.py:1585–1607`
- `nn/moe/v4_fp4.py:496–505,765–822`
- `nn/moe/base.py:58–77,80–93`
- `distributed.py:567–576`

**根因**

`FusedMoEV4FP4.forward()` 直接使用当前 rank 的局部 hidden states 和路由结果执行专家计算，然后调用 `moe_reduce()`。

在 `TPMode.DP_TP` 下，`moe_reduce()` 要求输入已经完成跨 DP 分区 gather，因为其后会执行：

```python
outs = list(out.split(tp_sizes, -2))
```

当前路径没有调用与其对应的 `moe_gather_inputs()`。

**反例**

配置 `dp=2, ep=1, mlp_tp=2, moe_tp=2, attn_tp=1`，两个 rank 分别有 1 和 2 个 token。

此时：

```text
moe_tp_sizes = [1, 2]
rank 0 local output = [1, H]
rank 1 local output = [2, H]
```

两个 rank 都无法把自己的局部输出按 `[1,2]` 拆分。

**修复建议**

在非 EP、`TPMode.DP_TP` 分支，使用现有 `moe_gather_inputs` 收集 hidden states、weights 和 expert IDs，再调用局部 GEMM 与 reduce-scatter。

如果计划暂时不支持该拓扑，在配置构建阶段明确拒绝。

---

## A05 — P0：FlashInfer workspace 初始化失败允许 TP rank 选择不同 collective

**位置** `[Stack-1 @ 3e31c86b]`

- `C/comm/communicator.py:29–36,76–81`
- `C/comm/flashinfer_allreduce.py:113–147,150–173`
- `M/model.py:2679–2720,4139–4161`

**根因**

Communicator 初始化时已经对 `FlashInferAllReduce.is_available()` 做跨 rank 投票。

真正的 workspace 创建发生在后续 `_get_workspace()`，其失败处理只修改本 rank：

```python
except Exception as e:
    self._disable(...)
    return None
```

**触发条件**

TP8 中，某个 rank 在首次建立 workspace 时因局部显存不足、IPC 建立失败或 provider 返回异常而失败，其他 rank 成功。

随后可能发生：

```text
rank 0..6 → FlashInfer allreduce_fusion
rank 7    → process-group all_reduce
```

两边等待不同的通信协议。

这是异常路径下的分布式挂起风险。是否由外部 provider 内部提前统一失败，无法通过当前仓库保证。

Replay-tail 捕获失败时 `model.py:4159–4161` 同样在本地直接回退 eager，没有统一 capture 结果。

**修复建议**

- 首次 workspace 创建完成后、首次使用之前执行 CPU group 的一致性投票。
- 任一 rank 失败，全部 rank 关闭该 provider。
- TP replay-tail 首次 capture 结果也应集体确认，统一发布 graph entry 或统一回退。

---

## A06 — P0：Engram peer 加载异常路径存在 collective 失配

**位置** `[Stack-1 @ 3e31c86b]`

- `M/engram_loader.py:978–1025,1060–1112,1492–1508,1634–1683`
- `M/engram_loader.py:883–920`
- `M/engram.py:1310–1326,1379–1393`

**根因**

初始化路径至多对 symmetric-memory allocation 和 rendezvous 做了部分一致性检查。前置显存检查和后续权重读取仍然存在不对称退出。

**反例**

两个 peer rank 已经成功建立跨卡映射。

- Rank 0 的 `_stream_ranges_into_gpu()` 读取 S3 分片失败。
- Rank 0 进入异常路径，`peer_handle.close(barrier=False)` 并抛出异常。
- Rank 1 成功读取，进入 `peer_handle.barrier()`。

Rank 1 等待已经退出的 rank。

更早的 `_check_cuda_free_memory()` 也可以在任一 rank 单独抛出异常。

CUDA IPC cleanup 还有一个顺序问题。现有 barrier 位于进口映射关闭之前，某个 rank 可以先 `cudaFree()` 自己的 allocation，而其他 rank 尚未完成对应的 `cudaIpcCloseMemHandle()`。

**修复建议**

复用在线更新的两阶段错误投票机制。

```text
本地校验 → 全组投票
分配及建立映射 → 全组投票
本地读取及同步 → 全组投票
成功发布或协调清理
```

IPC 清理顺序应为停止所有访问、关闭所有进口映射、跨 rank barrier、释放本地 allocation。

---

## A07 — P0：Dual-destination pack_window 错误处理非连续索引

**位置** `[Stack-1 @ 3e31c86b]`

- `K/v4_pack_window.py:75–89,116–135,200–209,232–239`

**根因**

kernel 使用同一个 `stride_slot` 访问 slot 和 position，launcher 又将两个 stride 硬编码为 1。

```python
stride_slot=1
stride_slot2=1
```

Python 入口没有强制这四个 Tensor 连续。

**最小反例**

第二目标只有一个 slot，两个 token 的逻辑 `slot2` 为 `[0,0]`，但来源是：

```python
base = tensor([0, 2, 0])
slot2 = base[::2]
```

逻辑 stride 为 2。

处理第二个 token 时，kernel 读取 `base[1]=2`，进而写入不存在的 slot 2。

这属于可由 API 直接触发的非法访存。当前模型主要调用点生成的是连续 Tensor，Stack 2 的包装函数还显式调用了 `.contiguous()`，因此没有证明默认请求必然触发。

**修复建议**

入口统一连续化并校验长度、设备及 dtype，或者分别传入四个真实 stride。增加 `num_slots`、`ring_capacity` 对应的 device-side bounds mask。

---

## A08 — P0：CuTe GEMV 的 raw pointer 输出缺少 dtype 和设备保护

**位置** `[Stack-1 @ 3e31c86b]`

- `K/v41_mxfp8_gemv.py:306–318,925–962,987–999,1115–1136`

**根因**

`mxfp8_gemv()` 对 `out` 检查 shape、stride 和 8-byte 对齐，但没有检查：

- `out.dtype == torch.bfloat16`
- `out.device == x.device`
- `counters.device == x.device`

内部地址按每元素 2 字节计算，写指令固定为 `st.global.v2.u32`。

**最小反例**

`M=1, N=32, K=32`，给出连续、8-byte 对齐且 shape 为 `[1,32]` 的 `uint8` 输出。

实际分配为 32 字节，kernel 会写入 64 字节。

`try_cute_mxfp8_gemv()` 同样没有拒绝这个输出。

**修复建议**

在 raw pointer 转换前对全部输入、输出、counter 做统一检查。还应拒绝输出与输入或 packed weight 的存储重叠，以及 `stride(0)<N` 的重叠输出行。

正常模型的内部输出分配为 BF16，因此这是公共 kernel 入口的安全缺陷。

---

## A09 — P0：CuTe sparse MLA 缺少物理索引和指针安全检查

**位置** `[Stack-1 @ 3e31c86b]`

- `K/v41_sparse_mla_cute.py:373–391,588–619,849–850,905–935,1024–1074`

### 物理 slot 越界

`_stage_key()` 仅检查 `slot>=0`。

取 SWA cache `[1,128,584]`，`swa_indices=[[128]]`，`swa_lens=[1]`。

计算得到：

\[
\mathrm{page}=128//128=1
\]

实际只有 page 0，随后从 `cache + stride(0)` 读取，超出缓存。

### 错误设备

`q` 检查了 CUDA，其他 cache、indices、lens、sink 没有统一验证与 `q` 同设备。CPU tensor 的 `data_ptr()` 可以被传入 GPU kernel。

### 非对齐 Tensor

`q_3d` 对齐失败时调用 `.contiguous()`。已有连续布局、但 storage offset 为一个 BF16 元素的 Tensor，`.contiguous()` 可以返回原 Tensor，指针仍然偏移两字节。

随后 `_tensor_ptr(...,16)` 声明了错误的对齐保证。

**修复建议**

- 所有参数在 launcher 校验 dtype、device、长度和布局。
- 仅由于地址错位而不满足对齐时，使用新 allocation 加 `copy_()`。
- 传入两种 cache 的总物理行数，在 `_stage_key()` 生成地址前进行上下界判断。
- 对零物理页缓存使用独立合法 dummy record，避免无效 slot 仍发出默认地址读取。

以上是 kernel API 层面的可触发缺陷。正常内部 metadata 的负 slot 保护另见后面的检查表。

---

## A10 — P0：`wo_a` 接受 E5M2，但 CuTe 内核固定按 E4M3 解码

**位置** `[Stack-1 @ 3e31c86b]`

- `M/model.py:322–340,935–958,4858–4906`
- `K/v41_mxfp8_gemv.py:322–329,685–703,722–759`

**根因**

`_load_wo_a()` 允许：

```python
(torch.float8_e4m3fn, torch.float8_e5m2)
```

`pack_mxfp8_weight()` 只检查 `weight.element_size()==1`，随后将权重解释为原始字节。

CuTe 的 `decode_pairs()` 固定采用 E4M3 的指数和尾数布局。

**精确反例**

原始字节 `0x3C`：

| 格式 | 数值 |
|---|---:|
| E5M2 | 1.0 |
| E4M3 | 1.5 |

取 scale code 127，即 scale=1；输入为 one-hot，只有这个权重参与输出。

- BF16 dequant fallback 输出 1。
- CuTe packed 路径输出 1.5。

因此结果随 batch size 或 kernel dispatch 改变。

还有一个相关入口问题。`_dequantize_wo_a_shard()` 对 scale 直接 `.float()`；CuTe 却允许 `uint8` 作为编码后的 UE8M0。原始 scale byte 127 的两个路径数值可以分别为 127 和 1。

**修复建议**

CuTe packing 明确限制 E4M3FN 权重。将 scale 归一化为统一语义后再分发到 BF16 和 packed 路径。E5M2 单独 fallback 或实现专用 decode。

Stack 2 的 `M/dspark.py:2569–2596` 复用同一组函数，同样受到影响。

---

## A11 — P0：UE8M0 code 0 在部分 kernel 中被当成零

**位置** `[Stack-1 @ 3e31c86b]`

- `K/blocked_gemv_fp8.py:95,156,511–514`
- `K/moe/v4_fp4.py:168–175,277–280`
- `K/v41_mxfp8_gemv.py:661–669`
- `M/engram.py:267–273`

UE8M0 正确语义为：

\[
s(c)=2^{c-127},\quad 0\le c\le254
\]

其中：

- `0x00` 对应 \(2^{-127}\)，FP32 位模式 `0x00400000`；
- `0x7F` 对应 1；
- `0xFF` 对应 NaN。

`Engram` 的转换对此做了正确处理。

### Triton FP4 fallback

当前代码：

```python
b_scale = (b_scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)
```

当 code 为 0 时得到 `0x00000000`，当 code 为 255 时得到正无穷。

例如激活贡献为 \(2^{120}\)，FP4 权重为 1，scale code 为 0。

正确结果为：

\[
2^{120}\times2^{-127}=2^{-7}
\]

当前逻辑得到零。

### CUDA Block-32 GEMV

该扩展使用 `--use_fast_math` 编译，FP32 运算存在 subnormal flush-to-zero 问题。code 0 所对应的 FP32 scale 本身就是 subnormal。

因此 `fmaf(dot,s,acc)` 对这一极端 scale 无法保证与标准 dequant 等价。

**修复建议**

统一使用具有 code 0 与 code 255 特判的转换函数。CUDA GEMV 删除可能改变该边界语义的 FTZ 设置，或在 pack/update 阶段识别 code 0 并选择可靠 fallback。

这是极端 scale 下的数值正确性问题，没有证据表明当前真实 checkpoint 普遍包含该值。

---

## A12 — P1：失败的在线更新可以污染下一次 reload

**位置** `[Stack-1 @ 3e31c86b]`

- `M/model.py:2189–2208,4947–4953`
- `nn/moe/v4_fp4.py:316–356,426–446,659–702`
- `engine/model_agent/agent.py:2233–2264,2317–2350`

**触发过程**

1. 模型已有有效 packed W2。
2. 更新 A 写入 expert 7 的 down weight，设置 `_dirty_w[7]`。
3. 同一更新中的其他 tensor 加载失败。
4. `abort_weight_update()` 清理模型级标志和 `_load_buffers`。
5. 更新 B 只发送 expert 7 的 down scale。

`_dirty_w[7]` 仍来自 A，`_dirty_s[7]` 来自 B。对于支持 partial reload 的实现，两者可以组成合法的完整 mask。

此外，`_prepare_for_write()` 可能已经替换整个 packed parameter storage。仅清理 mask 也无法恢复先前权重。

失败后没有成功执行统一 graph reset，还存在旧图继续引用旧地址或已变更 canonical storage 的风险。

**修复建议**

引入每次更新独立的 generation ID。更新失败后将涉及的实现和 graph 标为不可用，要求被污染的专家或整组权重重新加载。需要原子恢复时，使用 staging storage，在完整提交后交换引用。

---

## A13 — P1：负物理页在 contiguous indexer 和 R2 top-k 路径处理不一致

**位置** `[Stack-1 @ 3e31c86b]`

- `K/v41_indexer.py:213–222,867–877,1013–1059`
- `K/v41_mqa_logits.py:219–239,295–315,556–558`
- `K/v4_flatten_kv.py:208–223`

**根因与反例**

页号为负、且处于有效 `compress_lens` 内时，三条路径表现不同。

| 路径 | 行为 |
|---|---|
| Candidate MQA | 输出 `-inf` 和 `-1` |
| R2 MQA | 跳过写入 |
| Contiguous gather | 直接使用负物理页计算地址 |

例如 `page_table=[[0,-1]]`，`EPB=32`，`compress_lens=64`。

R2 使用 `torch.empty` 创建 scores，后 32 个位置保留未初始化内容。下游 top-k 只知道长度为 64，仍然可能选中这些值。

`_gather_paged_index_k_kernel()` 更直接，会计算 `k_vals_ptr - stride_kv_p`。

现有负页测试 `tests/pytorch/kernel/test_v41_mqa_and_mhc5120.py:678–688` 使用预填 sentinel 的输出，因此没有覆盖运行时 `torch.empty` 接入 top-k 的情形。

**修复建议**

区分两类无效位置。

- `pos>=cl` 的尾部可以保持未写，前提是所有消费者都以长度屏蔽。
- `pos<cl` 的无效物理页必须明确产生 `-inf`，或在输入 metadata 生成时拒绝。

Contiguous gather 和 flatten 路径应增加物理页上下界保护。

正常连续有效页表下，该问题不会触发。

---

## A14 — P1：Router、mHC 和部分 CuTe counter 的 scratch 以设备为唯一作用域

**位置** `[Stack-1 @ 3e31c86b]`

- `K/v41_router_cuda.py:480–505,1007–1019,1207–1226`
- `K/dsv4/hc_shifted_5120.py:283–323,590–602`
- `K/v41_mxfp8_gemv.py:569–601,848–850,1115–1136`

**根因**

上述缓存没有区分调用流或并发执行实例。

以 router 为例，两个 stream 同时执行两个 `E=384` 的路由 kernel，共享 `done_counter`。两个 launch 的 CTA 合计到达 384 次时，其中一个 CTA 就会被判定为最后一个 CTA，尽管它所属的 launch 可能只完成了一半。

此时读取的 score 可以混合两次调用的数据。

mHC 的 `partials_scratch`、`barriers` 和 `_shared_counters()` 存在同类问题。

`fence`、atomic ticket 和 CTA barrier 无法隔离不同 launch 的 scratch 所有权。

**修复建议**

让 scratch 归属于模型实例及实际执行流，或者显式保证前后调用通过 event 串行化。CUDA Graph capture 应持有自己的稳定 scratch 引用。

目前主模型正常单 forward stream 串行执行可以满足这一约束。Engram 预取流本身不会运行这些 router 和 mHC kernel。

---

## A15 — P1：MegaMoE 的 symmetric workspace 未随 sleep(1) 释放

**位置** `[Stack-1 @ 3e31c86b]`

- `nn/moe/v4_fp4.py:731–758`
- `C/moe/v41_mega_moe_fp4.py:340–365,573–597,670–685`
- `engine/model_agent/agent.py:2806–2819`
- `M/model.py:2959–2980`

**根因**

Level-1 offload 调用：

```python
self.release_weights(drop_residuals=False)
```

MegaMoE 仅在 `drop_residuals=True` 时执行 `runner.release_workspaces()`。

Agent 的补充清理只寻找 `model.mega_moe`。V4.1 的 runner 实际由每层 `layer.ffn.experts.impl.runner` 持有。

所以模型参数已经转移到 CPU，decode/prefill symmetric workspace 仍然有强引用。

**影响**

按 FP8 输入缓冲区估算，仅 `capacity=65536,H=5120` 的 `ws.x` 就约为：

\[
65536\times5120=320\ \mathrm{MiB}
\]

实际 workspace 还包含 scale、路由和 provider 的其他通信区域。

**修复建议**

在 V4.1 模型的 `on_sleep(1)` 中收集唯一 runner，按一致顺序执行 `release_workspaces()`。在 `on_wakeup()` 及图重新建立之前恢复。

---

## A16 — P1：Auto MegaMoE 与 Ray peer-device 可见性策略脱节

**位置** `[Stack-1 @ 3e31c86b]`

- `envs.py:301–305,320–321`
- `C/comm/policy.py:39–60`
- `C/moe/v41_mega_moe_fp4.py:148–179,199–200`
- `engine/executor/ray_executor.py:317–322,828–833`
- `M/engram_loader.py:819–837`

**反例配置**

```text
DP=8
EP=8
attn_tp=1
moe_tp=1
backend_config.moe_backend=default
LMDEPLOY_V41_MOE_BACKEND=auto
LMDEPLOY_ENGRAM_PLACEMENT=auto
```

在 SM90 且 `deep_gemm_mega` 可用时，`should_use_v41_mega_moe()` 可以返回 true。

但 Ray worker 初始化阶段，`requires_cuda_peer_visibility()` 对 V4.1 MegaMoE 只显式匹配 `mega_moe`，对 Engram 只匹配 `gpu`。

DP>1 又会关闭普通 communicator 的自动可见性路径。

由此可以出现各个 Ray actor 只看到自己的 GPU，而模型最终选择 symmetric-memory MegaMoE 的情况。Engram 还可能因为所有进程的局部设备编号都是 0，无法通过 `distinct` 检查，退回 CPU。

**修复建议**

让 Ray 的设备绑定决策和模型 backend selection 使用统一的拓扑判断。对满足条件的 auto 模式也提前配置 peer visibility，或者在模型初始化时统一禁止依赖不可见 peer 的 backend。

外部 provider 对受限设备列表是否有替代机制，本次没有运行验证。

---

## A17 — P2：Masked EP GEMM 的未初始化 padding 行进入量化

**位置** `[Stack-1 @ 3e31c86b]`

- `K/moe/v4_fp4_grouped_gemm.py:106–130,257–285`
- `K/moe/v4_fp4.py:63–67,86–88,185–190`
- `K/moe/v4_swiglu_quant.py:56–82`
- `C/moe/v41_mxfp4.py:1033–1069`

**触发条件**

取 `E=2,max_m=4,masked_m=[1,0]`。

`gateup_output` 使用 `torch.empty` 创建。首个 masked GEMM 只写入一个有效行，随后 SwiGLU 对八行全部进行 load、`amax` 和 requantization。

当前 scale reduction 是每行局部的，第二个 GEMM 同样使用 `masked_m`，因此没有证明这些垃圾值会污染有效 token。

但它确实违反了 padding 内容应可控的要求，也会增加无效计算和 NaN 调试噪声。

**修复建议**

优先给 SwiGLU kernel 传入 `masked_m`，对无效行直接跳过或显式写零。简单实现可以先将中间缓冲区初始化为零。

---

## A18 — P2：CuTe GEMV 的 warmup key 不能覆盖真实 kernel specialization

**位置** `[Stack-1 @ 3e31c86b]`

- `K/v41_mxfp8_gemv.py:793–827,830–845,859–891,937–950`
- `C/blockedf8_modules.py:171–196,218–228`

**根因**

warmup 按 `x_tiles=ceil(M/8)` 去重，默认只取 `1,9,17,25`。

实际 `_compiled_kernel()` 的 cache key 还包括 `GemvConfig`，后者的代价模型使用真实 `rows`。

按源码的代价公式，对 132 SM、227328 字节 shared-memory 上限做静态枚举，得到：

| N | K | M | warps_n | warps_k | groups |
|---:|---:|---:|---:|---:|---:|
| 5120 | 1024 | 1 | 1 | 16 | 2 |
| 5120 | 1024 | 6 | 4 | 4 | 8 |

两者 `x_tiles` 都为 1，编译 key 却不同。

另外，候选 `groups` 可达到 16，而 kernel 在 `501–512` 为每组执行独立的 `cp.async.commit_group` 并使用 `wait_group(groups)`。这一范围需要结合实际 CuTe/PTX 工具链额外确认。本次未编译，不能断言具体工具链一定会拒绝。

**修复建议**

warmup 对所有计划使用的 M 计算完整 `(x_tiles, config)` 集合后去重。限制异步 copy 的在途 group 数量，或实现有界流水线，并在 warmup 编译失败时禁用对应 specialization。

---

## A19 — P2：CuTe sparse MLA 的 Grid-Y 和 32 位 stride 缺少上界

**位置** `[Stack-1 @ 3e31c86b]`

- `K/v41_sparse_mla_cute.py:323–328,432–455,1096–1123`
- `C/attention/v41.py:842–862`

Partial kernel 的 grid 为：

```python
grid=(splits, rows, head_groups)
```

其中 `rows` 没有限制，`tokens=65536` 会超过 CUDA Grid-Y 的 65535 上限。

此外，索引 stride 在 host 端转为 `Int32`，之后 kernel 内才转到 `Int64` 计算。若原始 stride 超过 int32 范围，后续转换无法恢复被截断的值。

默认该路径主要执行 decode 和 verify，实际触发概率较低。TP8 的 `num_heads<=8` 分支没有 token 数硬上限。

**修复建议**

将 token 维移到 Grid-X，或对 rows 分块。将可能较大的 stride 直接声明为 `Int64`，并在 launcher 中显式检查有效范围。

---

# 三、Stack 2 — DSpark、Spec-Decode、AV 与 Rejection Sampling

## B01 — P0：连续 prefill 确定性覆盖有效 proposal q

**位置** `[Stack-2 @ 486d072b]`

- `M/dspark.py:2701–2720,2743–2770,2805–2826`
- `strategies/ar_spec/model_agent.py:62–135`
- `strategies/ar_spec/step_inputs.py:143–161`
- `engine/inputs_maker.py:703–728,1616–1626`
- `engine/model_agent/agent.py:1140–1152`

这是 Stack 2 中最确定、且直接破坏概率正确性的问题。

### 生命周期反例

设 scratch 容量为 4，每次有一个随机采样请求。

#### 第一次 prefill A

```text
scratch[0] = unused
scratch[1] = unused
scratch[2] = unused
scratch[3] = q_A
```

`sample_dspark_from_inputs()` 对 prefill 固定从尾部申请：

```python
probs_out = scratch[scratch.size(0) - local_batch:]
```

第一次 `merge_prefill()` 因为此前没有 decode inputs，直接保存 `extra_inputs.clone()`。

其 `clone()` 没有深拷贝 `draft_probs`，所以 A 继续引用 `scratch[3]`。

#### 第二次 prefill B

A 尚未结束，`create_model_inputs_delta_valid_only()` 在 `all(valid_mask)` 时返回 `None`。

因此没有触发 `update()`，也没有将 A 的概率搬到 scratch 头部。

B 再次写入 `scratch[3]`。

```text
A.draft_probs → scratch[3] = q_B
B.draft_probs → scratch[3] = q_B
```

在 `merge()` 中对 B 执行 `.clone()` 已经太迟。此时 A 的原始 q 已经丢失。

已有测试 `tests/pytorch/spec_decode/test_dspark_v41_av_prefix.py:920–989` 覆盖的是 `decode → update → prefill → merge`，没有覆盖这里的 `prefill → prefill`。

### 数学上的偏差

取二元词表：

\[
p=(0.5,0.5),\quad q_A=(0.9,0.1),\quad q_B=(0.1,0.9)
\]

A 的 proposal 实际按照 \(q_A\) 生成，验证却使用 \(q_B\)。

- A 提出 token 0 的概率为 0.9，验证接受率为 1。
- A 提出 token 1 的概率为 0.1，接受率为 \(5/9\)。
- 拒绝时，错误 residual \((p-q_B)_+\) 全部落在 token 0。

最终：

\[
P(Y=0)=0.9+0.1(1-5/9)=\frac{17}{18}
\]

即约 **94.44%**，正确结果应为 50%。

### 修复建议

最小安全修复是在 prefill 发布 proposal 时保存独立 `draft_probs`。

进一步优化可以维护显式的 scratch occupancy，并保证以下不变量：

```text
所有有效旧请求占用 [0, n_live)
新 prefill 独占 [n_live, n_live+n_new)
任何新写入前完成必要的 reindex
```

初次安装 `step_inputs` 也必须执行相同的 compact/publish 逻辑。

---

## B02 — P0：AV 的 TP CPU 广播源使用错误的全局 rank

**位置** `[Stack-2 @ 486d072b]`

- `M/dspark_av.py:715–720,762–769,832–863`
- `distributed.py:84–105`
- `spec_decode/config.py:27–30,78–89`

**根因**

CPU budget consensus 使用：

```python
dist.broadcast_object_list(payload, src=0, group=cpu_tp_group)
```

PyTorch 中 `src` 是 global rank。

**反例**

```text
world_size = 8
dp = 2
attn_tp = 4

TP group 0 = [0,1,2,3]
TP group 1 = [4,5,6,7]
```

第二组的 source 应为 global rank 4。现有代码传入不属于该组的 rank 0。

这会造成 group source 校验失败，并可能连带使其他 rank 卡在后续 collective。

同一文件 GPU capacities 广播已经正确使用 `dist.get_global_rank()`。

**修复建议**

```python
src = dist.get_global_rank(cpu_tp_group, 0)
dist.broadcast_object_list(payload, src=src, group=cpu_tp_group)
```

需要加入至少两个非重叠 TP 子组的测试。只有 global ranks `[0,1]` 的 TP2 测试无法覆盖此错误。

---

## B03 — P0：Packed AV 的 generated logprobs 与 R3 输出仍按固定宽度消费

**位置** `[Stack-2 @ 486d072b]`

- `M/dspark_av.py:771–811,880–896,952–960`
- `spec_decode/spec_agent.py:332–348,399–425,469`
- `M/model.py:3392–3398`
- `engine/model_agent/agent.py:1530,1568–1571,1244–1252`
- `strategies/ar_spec/sequence.py:232–242`

### Generated logprobs

设 `B=1,K=5`，AV 只验证一个 draft token。

```text
target_logits     = [2, V]
raw_logprobs      = [2, V]
output_token_ids  = [1, 6]
```

`__compute_logprobs()` 将输出 token 展平后执行：

```python
raw_logprobs.gather(-1, clamped_indices)
```

此时 `clamped_indices.shape=[6,1]`，大于 `raw_logprobs` 的行数 2，直接发生 shape 错误。

### Routed experts

相同例子中，模型返回的路由记录为 `[2,L,topk]`。

Scheduler 仍使用原始 rectangular delta：

```python
all_routed_experts.split([6], dim=0)
```

拆分长度与真实 Tensor 不匹配。

**修复建议**

在清除 `verification_layout` 之前，将需要返回的 metadata 恢复为 `[B,K+1,...]` 排布。

对 logprobs 尽量只 gather 实际输出 token 所需的行和概率，避免直接创建整个 `[B,K+1,V]` 副本。

R3 可以通过 `layout.restore` 或 packed offsets 映射回固定宽度，未验证位置填充约定 sentinel。

---

## B04 — P0：提前停止时提交的 SWA/R2/Engram 和 draft ring 超过真实会话边界

**位置** `[Stack-2 @ 486d072b]`

- `engine/model_agent/agent.py:1206–1236,1296–1317`
- `strategies/ar_spec/model_agent.py:180–205`
- `strategies/ar_spec/sequence.py:99–119,144–160,262–265`
- `spec_decode/proposers/dflash.py:140–147`
- `M/dspark.py:566–574`
- `paging/seq_states/states.py:223–234`

**根因**

执行顺序为：

1. rejection sampling；
2. 广播结果；
3. 提交 target speculative state；
4. Draft context materialization；
5. 检查 EOS、stop words 和 max_new_tokens。

停止规则发生时，两个模型的状态可能已经推进超过实际保留的输出。

**反例**

设 `K=5`，verify 返回：

```text
[D1, D2, replacement, -1, -1, -1]
```

其中 `D1` 是 stop token，或者只剩一个允许生成的 token。

- rejection 得到 accepted length 3；
- target 和 draft 将 `[anchor,D1,D2]` 提交到状态；
- scheduler 根据 `stop_pos=0` 只保留 `D1`；
- 逻辑历史只应推进一个位置。

假设原始 Engram history 为 `[a,b,c]`。

正确提交后的历史：

```text
[b, c, anchor]
```

实际提交后的历史：

```text
[anchor, D1, D2]
```

若会话继续使用现有 paging state，下一轮的 n-gram、R2 parity 和窗口 KV 均可能错误。

当前 `_recompute_compact_on_resume` 仅针对 compact state。V4.1 使用非 compact state cache。

**修复建议**

在状态提交之前计算最终有效长度：

\[
A_{\rm commit}=\min(K+1-R,\ \mathrm{stop\_pos}+1)
\]

`stop_pos<0` 时保持原长度。将该长度纳入 TP 一致的广播和 target/draft 提交。

另一种保守修复是对被截断的非 compact speculative sequence 设置强制重算标志，重新进入会话时放弃已有状态。

---

## B05 — P0：带 repetition penalty 的验证目标分布不正确

**位置** `[Stack-2 @ 486d072b]`

- `spec_decode/spec_agent.py:69–86,380–397`
- `M/dspark_av.py:913–930`
- `engine/logits_process.py:63–69,467–485`
- `strategies/ar/sampling.py:32–45`
- `strategies/ar_spec/sampling.py:18–25`

**根因**

针对 rectangular 或 packed verifier，代码展开原始请求的 `generated_ids`，却没有为位置 \(i\) 追加当前 proposal 的前缀 \(x_{<i}\)。

正确的目标分布应为：

\[
p_i(x)=P_{\rm target}(x\mid H,x_0,\ldots,x_{i-1})
\]

其中历史相关的 sampling processor 也必须看到这一前缀。

**反例**

取 repetition penalty 为 2，历史中没有 A。

第一枚 draft token A 被接受。第二个验证位置的原始 logits 为：

```text
A = 2.0
B = 1.5
```

正确 AR 路径应该惩罚刚刚生成的 A。

```text
A → 1.0
B → 1.5
```

贪心结果为 B。

现有 verify 路径再次使用原始历史，A 仍为 2.0，结果变成 A。

这也会影响依赖完整历史的 n-gram 和 custom logits processor。

**修复建议**

为每个验证位置构建包含其先前 draft token 的历史视图，并以 `layout.columns` 控制可见范围。

在完成支持之前，可对这些 sampling policy 将 speculative verification 降为 anchor-only，保证目标分布正确。

---

## B06 — P0：Level-2 重建后，缺失全部 draft 权重仍可完成更新

**位置** `[Stack-2 @ 486d072b]`

- `spec_decode/base.py:89–115`
- `spec_decode/proposers/base.py:123–133`
- `M/dspark.py:2391–2408,2495–2515`
- `engine/model_agent/agent.py:2440–2449,2975–2980,3045–3055`

**根因**

Draft 的首次完整性检查条件是：

```python
if self._loaded_checkpoint_keys and not self._has_completed_initial_load:
```

当一个 draft key 都没有收到时，条件为 false。

**触发条件**

1. 正常加载 bundled DSpark。
2. 执行 `sleep(2)`。
3. 唤醒时通过 `empty_init=True` 重建。
4. Online update 只发送 target 权重，遗漏所有 `mtp.*`。
5. Agent 仍对两个模型调用 `process_weights_after_loading()`。

Target 有完整权重，draft 的 `_loaded_checkpoint_keys` 为空。Draft 跳过缺失检查，继续进入 `_refresh_derived_weights()`。

由此可以对未初始化的 draft 参数执行 repack 和后续推理。

对于有限、合法且准确保存的 q，较差的 draft 本身只会降低接受率。但未初始化参数还可能产生非有限 logits、非法 proposal 或失效的 q，已经不能保证 rejection 的输入契约。

**修复建议**

```python
if not self._has_completed_initial_load:
    missing = self.expected_checkpoint_weight_names() - self._loaded_checkpoint_keys
    if missing:
        raise RuntimeError(...)
```

可选 confidence head 的 fallback 保留独立处理。

如果产品约定不允许 bundled DSpark 的 level-2 rebuild，应在进入 sleep 之前明确拒绝该模式。目前 `spec_decode/config.py:39–43` 已拒绝启动时 empty-init，却没有覆盖后续 rebuild。

---

## B07 — P1：Probabilistic draft RNG 未绑定请求级 seed 和 offset

**位置** `[Stack-2 @ 486d072b]`

- `M/dspark.py:1131–1167,2105–2135,2792–2826`
- `K/rejection_sampling.py:13–23,119–142,199–216`
- `strategies/ar_spec/step_inputs.py:191–205`

**根因**

Draft 的 Gumbel-max 等价实现使用：

```python
buf.exponential_(1.0, generator=generator)
```

生产调用没有传入 generator，也没有使用 `sampling_inputs.random_seeds` 或 `random_offsets`。

因此 draft 使用设备默认 RNG，accept/recovery 却使用请求级 Philox 参数。

**反例**

固定请求 A 的 seed、prompt 和 sampling 配置。

- 一次单独运行 A；
- 一次将随机请求 B 放在 A 之前；
- 两次调用默认 generator 时消耗的随机数窗口不同。

A 的 proposal 可以改变，最终输出也可能改变。

在同一个 TP 组内，owner 逐步广播已采样 ID，所以这里没有发现正常 TP rank 的 proposal 分叉。问题集中在请求级可复现性和 continuous batching 的调度敏感性。

**修复建议**

采用与 rejection kernel 一致的 stateless RNG，至少使用如下独立索引：

```text
request_seed
absolute_generation_offset
draft_step
vocab_lane
dedicated_draft_rng_stream
```

Draft、acceptance、recovery 和 bonus 各自使用区分开的 RNG stream。

---

## B08 — P1：AV 全宽度预热造成大量长期驻留的 rollback buffer

**位置** `[Stack-2 @ 486d072b]`

- `engine/model_agent/agent.py:780–812`
- `C/graph_runner/runner.py:33–48,175–190`
- `M/model.py:2400–2436,3236–3258`
- `K/v41_spec_rollback.py:233–245,649–656,1011–1024`
- `M/dspark.py:2701–2720`

**根因**

AV 预热对每个 batch bucket 和 KV bucket 捕获完整宽度及所有较小宽度。

对 `K=5`，实际 decode 宽度为 1 至 6。宽度 2 至 6 的图都需要保留对应的 speculative transaction。

由于 `_graph_spec_txs` 持有这些 Tensor，即使注册了共享 CUDA Graph memory pool，也不能将这些仍然存活的 snapshot storage 任意复用。

### 静态显存估算

使用以下条件：

- 40 层 SWA；
- 3 个 R2 source；
- `D=512`；
- `window record=584` 字节；
- `K=5`；
- `max_batches=256`；
- KV warmup buckets 为 256、512、1024、2048、4096 blocks。

默认 batch bucket 的容量总和为 511。

| 缓冲区 | 每个 batch row 的字节数 |
|---|---:|
| SWA snapshot | `40 × 6 × 584 = 140160` |
| R2 before-state | `3 × 2 × 2 × 512 × 4 = 24576` |
| R2 verify KV + score | `12288 × q_avg` |
| Engram history | 12 |

仅这些 transaction tensor，按上述配置估算约为 **2.545 GiB/GPU**。

另外，owner rank 的 dense proposal scratch 在 `B=128,K=5,V=129280` 时为：

\[
128\times5\times129280\times4
=315.625\ \mathrm{MiB}
\]

该 scratch 使用普通对象属性保存，`on_sleep()` 和 `reset_runtime_state()` 没有释放它。

这些是根据分配形状得到的理论容量，不是实测显存峰值。实际总量还受图输出、allocator、模型和 KV 缓冲区影响。

**修复建议**

- 对串行 verify/commit 生命周期使用共享最大容量的 rollback arena。
- 将实际有效 buffer 用量预先纳入 cache memory profiling。
- AV 宽度采用有限的预热集合。
- 在 sleep/release 时显式解除 draft scratch 引用，wakeup 后按当前配置恢复。

---

## B09 — P2：Confidence threshold 无法保证当前请求的实际生存概率下界

**位置** `[Stack-2 @ 486d072b]`

- `M/dspark_av.py:676–682,705–713,751–761,865–878`
- `lmdeploy/cli/utils.py:962–965`

**根因**

Threshold 应用于 stale confidence 的累计生存概率，产生一个全局预算。

之后 live confidence 只影响排序，不受同一个 threshold 限制。

**反例**

`B=1,K=5,threshold=0.5`。

上轮 confidence 为 `[1,1,1,1,1]`，当前 confidence 为 `[0.01,0.01,...]`。

stale cost model 可以批准全部五个 draft，随后：

```python
if draft_budget >= batch_size * self.num_spec_tokens:
    return model_inputs, extra_inputs
```

当前第一步 survival 只有 0.01，仍会执行全部验证。

这一般影响 AV 策略和性能，不会单独改变正确 rejection sampler 的目标分布。

**修复建议**

如果 threshold 是硬约束，需要在 GPU 端先根据 live cumulative survival 计算每个请求的 capacity，再按预算分配。若继续使用 stale 估计，应调整 CLI 说明，明确其为预算启发式参数。

---

## B10 — P2：AV 仍然存在热路径主机同步

**位置** `[Stack-2 @ 486d072b]`

- `M/dspark_av.py:520–547,840–849,911–930`
- `strategies/ar/sampling.py:188–195,221–230`
- `M/dspark.py:1468–1477`

发现三个不同的同步来源。

1. `_StaleConfidenceRing.record()` 每次执行 `event.synchronize()`。复制落后时会阻塞 host。
2. CPU slot mirror 缺失时执行 `slot_ids.detach().cpu().numpy()`。
3. `expand_sampling_inputs_packed()` 为 list、tuple 和 NumPy 字段调用 `layout.rows.tolist()` 或 `.cpu().numpy()`。

第三点尤其重要。正常 sampling inputs 包含 `session_ctx`、`response_formats` 和 `logits_processors`，即使没有自定义处理器也可能进入该路径。

此外，内部 checkpoint 相关的 prefill slicing 仍有 `.tolist()`，该部分属于 prefill 开销。

**修复建议**

- 对异步 confidence ring 采用 `event.query()`，未完成时继续使用上一份可用快照。
- 对不参与 GPU sampling 的 host metadata 避免逐 token 展开。
- 只有真正启用需要 host 数据的处理器时，才显式进入同步分支。

现有实现可以描述为减少同步的 AV，尚不能整体认定为 zero-sync。

---

# 四、关键算法与边界验证

## 4.1 Block-32 FP8 的主路径

**位置** `[Stack-1 @ 3e31c86b]`

- `nn/linear/blocked_fp8.py:116–151,183–195`
- `C/blockedf8_modules.py:131–143,154–203,212–238`
- `K/blocked_gemm_fp8.py:330–349,439–453,483–495`
- `K/blocked_gemv_fp8.py:77–95`
- `K/v41_mxfp8_gemv.py:477–514,631–703`

标准 `[32,32]` 权重块的数学契约：

\[
W_{n,k}=\widehat W_{n,k}
S_{\lfloor n/32\rfloor,\lfloor k/32\rfloor}
\]

静态检查结果：

| 路径 | 检查结果 |
|---|---|
| BF16 cached dequant | 正确按两个 block 维度广播 |
| CUDA GEMV | `n_base >> 5` 和 `k >> 5` 对应正确 block |
| Triton GEMM | `offs_bn // group_bn` 和 `k_start // group_bk` 索引正确 |
| CuTe GEMV | 两个 16-row MMA tile 共享同一 32-row scale |
| `[1,32]` row-expanded scale | 仅在 32 行一致时接受压缩为共享 scale |
| `[128,128]` | 不应直接进入 block-32 packed kernel |
| code 135–254 | CuTe pack 明确回退，避免 BF16 combined factor 溢出 |

CuTe 使用的 combined factor：

\[
2^{c-7}
\]

与位操作产生的临时 BF16 权重的指数偏差相抵消，最终恢复 UE8M0 的 \(2^{c-127}\) 比例。

code 134 时 combined factor 指数为 127，仍在有限正常数范围。code 135 将超过此范围，因此 `MAX_SCALE_CODE=134` 的保护有数学依据。

未通过的特殊情况见 A10、A11。

---

## 4.2 MXFP4 Packed-K 与 reload

**位置** `[Stack-1 @ 3e31c86b]`

- `nn/moe/v4_fp4.py:261–294,375–402,426–446`
- `C/moe/v41_mxfp4.py:1241–1248,1363–1409,1449–1462,1558–1587`
- `K/moe/v4_swiglu_quant.py:39–82,107–120`
- `K/moe/v4_fp4.py:106–166`

TP8 默认 shape 推导如下。

| 项目 | 数值 |
|---|---:|
| Global FFN hidden | 2304 |
| Valid local FFN | 288 |
| W13 padded half | 320 |
| W13 output | 640 |
| W2 Packed-K logical input | 288 |
| W2 internal padded K | 384 |
| Activation groups | 3 |
| Canonical valid W2 weight bytes / row | 144 |
| Canonical valid W2 scale bytes / row | 9 |

W13 的 gate 和 up 对应：

```text
gate valid    [0,288)
gate padding  [288,320)
up valid      [320,608)
up padding    [608,640)
```

SwiGLU 使用 `IN_HALF=320` 定位 up，使用 `K=288` 限制有效范围，最后一个 128 元素组只有 32 个有效 activation，其余 96 个位置在 reduction 中按零处理。

这个索引规则正确。

W2 的 Packed-K 实际零填充由外部 Humming 的 `prepare_layer_config()` 和 `transform_humming_tensors()` 承担。本仓库能够验证的是传入的有效 shape、`pad_k_to_multiple=128` 和 compact activation 的 mask，无法仅凭这些调用证明外部实现内部每一个 padding byte 的内容。

E2M1 的 Triton LUT 对应：

\[
[0,0.5,1,1.5,2,3,4,6]
\]

高低 nibble 的符号提取和 `tl.join` 重排顺序正确。

FlashInfer partial reload 在 `C/moe/v41_mxfp4.py:363–406` 对指定专家更新 residual，完整与局部路径均乘以 `64.0`。正常成功提交过程中未发现 residual 缩放重复应用。

---

## 4.3 内部 checkpoint 导出边界

**位置** `[Stack-1 @ 3e31c86b]`

- `engine/inputs_maker.py:1354–1385`
- `engine/model_agent/agent.py:274–327`
- `M/model.py:163–195,255–274,3300–3313,3337–3359`
- `M/engram.py:502–546`
- `K/v41_compressor.py:151–176,224–239`
- `K/v4_pack_window.py:75–135`

设：

- \(H\) 为当前 forward 前的历史长度；
- \(Q\) 为实际 prefill 长度；
- \(s\) 为 `save_off`；
- \(S=H+s\) 为 checkpoint 的排他结束位置。

### SWA

内部保存应写入：

\[
[H,S)\cap[\max(0,S-128),S)
\]

通过 `_build_internal_window_save()`，实际写入位置为 `absolute_pos % ring_capacity`。

关键是 `_restore_cache_checkpoint()` 会先恢复命中的旧 checkpoint，再把 live slot 的历史复制到内部 checkpoint destination。

因此不需要依靠本次 prefill 重新生成全部 128 行。

| 边界 | 预期 | 静态检查 |
|---|---|---|
| `save_off==0` | 不执行内部写入 | 通过 |
| `save_off==1` | 继承旧窗口，替换一个位置 | 通过 |
| `1<save_off<128` | 继承仍有效的旧行 | 通过 |
| `save_off==128` | 正好覆盖整个窗口 | 通过 |
| `save_off>128` | 仅写 checkpoint 之前最后 128 行 | 通过 |
| `save_off==q_len` | forward 完成后复制最终状态 | 通过 |
| `H=127,s=2` | 写 ring 127 和 0 | 通过 |

`save_off==0` 在正常调度中是没有内部导出的占位值。试图实际保存 `save_step==history` 会在 `inputs_maker.py:1372–1376` 被拒绝。

### R2 compressor

最终 token 所占的 parity：

\[
p=(H+s-1)\bmod2
\]

第二个最近 token 使用另一个 slot。

| H | s | 写入结果 |
|---:|---:|---|
| 126 | 1 | 更新 parity 0，继承 parity 1 |
| 127 | 1 | 更新 parity 1，继承 parity 0 |
| 127 | 2 | 更新 parity 1 和 0 |
| 128 | 3 | 最新 parity 0，前一个 parity 1 |

`_v41_c2_internal_save` 与 `_c2_prefill_update_state_kernel` 在正常输入上遵循相同规则。`save_off==1` 保留另一半状态依赖前述 destination pre-seeding，调用顺序正确。

### Engram

对三 token 历史 `[a,b,c]`：

| save_off | 结果 |
|---:|---|
| 0 | `[a,b,c]` |
| 1 | `[b,c,x0]` |
| 2 | `[c,x0,x1]` |
| 3 | `[x0,x1,x2]` |
| 4 | `[x1,x2,x3]` |

`old_col_idx` 的计算与这一推导一致。历史不足时使用 `DEAD`，图像 token 同样替换为 `DEAD`。

**结论：** 该组 checkpoint 的局部写入规则通过静态边界检查。完整模型 checkpoint 与 clean prefill 的严格等价性仍受到 A01 的影响，不能签署整体 bitwise-equivalent 结论。

---

## 4.4 DSpark 两区域 136-slot ring

**位置** `[Stack-2 @ 486d072b]`

- `M/dspark.py:154–173,490–527,552–581,1486–1568,1712–1744,2174–2189`
- `spec_decode/proposers/dspark.py:144–153`
- `spec_decode/proposers/dflash.py:140–147`

当前实现的两个区域并非同一个模 136 的循环队列。

```text
0                                                 127 128            135
┌───────────────────────────────────────────────────┬─────────────────┐
│                 Committed region A                │ Draft region B  │
│                 absolute_pos % 128                │ 128 + draft_pos │
└───────────────────────────────────────────────────┴─────────────────┘
```

以 \(H=127,Q_{\rm draft}=5\) 为例：

| 内容 | 地址 |
|---|---|
| 历史位置 126 | 126 |
| Draft query 0 | 128 |
| Draft query 1 | 129 |
| Draft query 4 | 132 |
| Guard | 133–135 |

若 target verify 最终接受三个输入位置，新的已提交位置为：

```text
127 → 127
128 → 0
129 → 1
```

代码通过已接受 target auxiliary hidden states 重新执行 context KV projection，将结果写入 Region A。**没有将 Region B 的预测 KV 直接复制到 Region A。**

这一设计正确。Draft query 的 KV 与由 target auxiliary states 生成的 committed context KV 具有不同语义。

Rejected suffix 在 `_prepare_dspark_ctx_meta_kernel()` 中被赋值为 `slot=-1,ring=-1`，因此不会写入 Region A。

Prefix restore 使用包含完整 ring 的 state slot。恢复后，下一轮 draft 会重写当前有效 Region B，旧的 staging 数据不会被索引为新的 committed history。

前述结论要求提交长度正确。B04 是该前提的例外。

---

## 4.5 Gumbel-max 和 rejection sampling 的数学正确性

**位置** `[Stack-2 @ 486d072b]`

- `M/dspark.py:1131–1167,2105–2141`
- `spec_decode/reject_sampler.py:48–87`
- `C/rejection_sampling.py:54–97`
- `K/rejection_sampling.py:13–23,124–165,199–219`
- `M/dspark_av.py:979–1023`

### Proposal

对独立的 \(E_i\sim\operatorname{Exp}(1)\)：

\[
X=\arg\max_i\frac{q_i}{E_i}
\]

与 Gumbel-max 等价，因为：

\[
\log(q_i/E_i)=\log q_i-\log E_i
\]

在 q 有限、归一化且随机变量独立的条件下，proposal 的数学形式正确。

### Acceptance

对 \(q_i>0\)：

\[
\alpha_i=\min(1,p_i/q_i)
\]

kernel 中使用 `p_i/q_i >= uniform_prob`，与上述表达式等价。`uniform_prob` 位于开区间内，比例大于 1 时自然接受。

### Residual

\[
r_i=\frac{(p_i-q_i)_+}{\sum_j(p_j-q_j)_+}
\]

接受贡献：

\[
q_i\alpha_i=\min(p_i,q_i)
\]

拒绝总概率：

\[
Z=1-\sum_i\min(p_i,q_i)=\sum_i(p_i-q_i)_+
\]

所以最终结果为：

\[
P(Y=i)=\min(p_i,q_i)+Zr_i=p_i
\]

`_sample_recovered_tokens_kernel()` 使用正差值与指数竞争，省略归一化常数在数学上成立。

### 边界

- 正常 `q_i=0` 的 token 不应被正确的 proposal sampler 抽中。
- 验证端检查了 `draft_prob>0`。
- `p=q` 时拒绝概率为零，不需要采样零 residual。
- Draft 只应用 temperature，target 额外应用 top-k、top-p、min-p，原则上允许，因为 proposal 可以是任意已知分布。
- Mixed greedy 行通过独立 greedy kernel 处理，随机 recovery kernel 跳过它们。

真正破坏上述证明的关键条件是：

1. B01 导致验证使用的 q 与实际采样 q 不同。
2. B05 导致目标 p 与逐 token AR 的目标分布不同。
3. B06 允许未物化 draft 权重产生无效分布。
4. 非有限 logits 的处理没有足够强的端到端保证。

因此，**基础 acceptance/residual 数学成立，当前集成实现尚不能认定为无偏。**

---

## 4.6 Packed AV 与 Markov 的 int64 布局

**位置** `[Stack-2 @ 486d072b]`

- `M/dspark.py:98–99,614–630,1952–1964,2050–2059`
- `M/dspark_av.py:164–206,771–811`
- `strategies/ar_spec/model_agent.py:284–317`

实际需要区分三种布局。

### Sharded Markov argmax

其编码为：

\[
P=(\operatorname{ord}(s)\ll24)\;|\;(2^{24}-1-\mathrm{id})
\]

其中 `ord` 是 FP32 的单调整数映射。

- score 占 32 bits；
- token ID 占 24 bits；
- 总计 56 bits；
- 不占用有符号 int64 的 sign bit。

默认 `vocab_size=129280` 明显小于 \(2^{24}\)。

同分时较小 token ID 对应较大的 inverse ID，TP `MAX` 能得到左侧优先的 argmax。正负零也显式进行了归一化。

### AV 分配

`dspark_av.py` 的 survival ranking 使用非负 FP32 的 int32 bitcast，并通过 threshold 二分和按请求顺序的 tie-breaking 分配预算。

只要置信度有效，累计 survival 单调不增，选择前缀的逻辑成立。

### Acceptance 广播

`ARSpecModelAgentStrategy.broadcast_next_token()` 使用四个 Tensor 的 flat int64 拼接。接受数量没有被压缩进 24-bit vocab 字段。

这个实现没有额外的 acceptance count 位宽限制，`-1` placeholder 也可以正常保留。

问题 B02 出现在 CPU budget 广播源，和上述位编码机制相互独立。

---

## 4.7 Replay-tail CUDA Graph 与 FlashInfer 容量

**位置** `[Stack-1 @ 3e31c86b]`

- `M/model.py:125–126,3544–3558,3876–3951,3976–4011,4053–4072`
- `M/model.py:4133–4173`
- `C/comm/flashinfer_allreduce.py:16–49,106–125,150–174`

### TP8 AR 容量

对于 BF16、hidden size 5120：

\[
\mathrm{row\ bytes}=5120\times2=10240
\]

| Workspace cap | 可容纳的完整 token 数 |
|---|---:|
| 2 MiB | 204 |
| 4 MiB | 409 |

HEAD 中 SM90 TP8 的实际 `_FUSION_MAX_SIZE` 为 4 MiB。

普通 replay-tail 最多 128 个 token，内部 checkpoint 情况最多 192 个 token。

\[
192\times10240=1,966,080
\]

小于 2 MiB，也小于 4 MiB。

因此**仅从当前 replay-tail 的 AR 输入字节数判断，没有发现 2 MiB 或 4 MiB 的直接 workspace overflow。**

### Graph key

`3e31c86b` 已经将跨 rank 不一致的原始设备指针从 key 移除，并加入：

- hidden shape 和 dtype；
- metadata shape 与 schedule signature；
- 最大、总 Q/KV 长度；
- replay floor 是否存在；
- ring capacity；
- internal save 是否存在；
- candidate 和 auxiliary-layer signature。

变化的 tensor 内容通过 `entry.inputs[k].copy_(src)` 刷新。

DP 路径、R3、image mask 等在外层有额外的捕获限制。

### 禁止 eviction 后是否存在无限 VRAM 增长

没有发现 replay-tail graph entry 本身无限增长。

- 最大 entry 数为 16。
- 最大 KV 长度为 65536。
- 达到容量后，新 key 回退 eager。
- 睡眠和权重更新清理 graph。
- replay 输出在返回前 clone。

`_replay_tail_graph_seen` 是单独的 Python set。在图缓存尚未达到 16 项时，大量只出现一次的 shape 会增加 CPU metadata，没有发现它持有对应的 GPU Tensor。

仍需保留 A05 的单 rank fallback 风险，以及 A02 的首次 capture transaction 问题。FlashInfer 的 in-place API 内部读写次序属于外部 provider 契约，静态调用点不足以证明其所有实现均支持 alias。

---

# 五、Verified-Clean Checklist

以下“通过”只表示所列不变量在静态分析中成立，不覆盖同模块已列出的其他缺陷。

## Stack 1

| 检查项 | 结果 | 代码依据 |
|---|---|---|
| CUDA router `T<=8` 与 8 个 warp 映射 | 通过 | `K/v41_router_cuda.py:404–408,507–509,754–763` |
| `E<=512`、`topk<=8`、`topk<=E` | 通过 | `K/v41_router_cuda.py:1128–1140` |
| Text/VL bias 选择及原始 score 权重归一化 | 通过 | `K/v41_router_cuda.py:461–482,564–578` |
| R3 的 64-bit stride 地址计算 | 通过 | `K/v41_router_cuda.py:584–594,1180–1198` |
| `moe_align` small/large 路径基本同步顺序 | 通过 | `K/v41_router_cuda.py:86–114,142–203,654–682` |
| MoE layout 最大 block 数估计 | 通过 | `K/v41_router_cuda.py:1062–1081` |
| CUDA GEMV K=32 scale indexing 和跨 warp reduction | 通过 | `K/blocked_gemv_fp8.py:77–95,162–213` |
| CuTe GEMV 不完整 M tile 的 zero-fill | 通过 | `K/v41_mxfp8_gemv.py:460–475` |
| Block-32 packed scale 的精确幂次检查 | 通过 | `K/v41_mxfp8_gemv.py:631–669` |
| TP8 W13 双半区 padding 与 W2 有效 K | 通过 | `nn/moe/v4_fp4.py:266–294,375–402` |
| Packed-K 激活最后一组的 mask | 通过 | `K/moe/v4_swiglu_quant.py:44–82` |
| MXFP4 成功 partial reload 的完整 shard mask | 通过 | `nn/moe/v4_fp4.py:141–166,332–357` |
| Humming residual 的 full/partial 缩放一致性 | 通过 | `C/moe/v41_mxfp4.py:388–406` |
| MegaMoE 的 MN-major E8M0 int32 packing/view | 通过 | `C/moe/v41_mega_moe_fp4.py:261–300` |
| MegaMoE 多 chunk 的统一循环次数 | 条件通过 | `C/moe/v41_mega_moe_fp4.py:508–569` |
| Candidate MQA 输出 stride、重叠及 alias 检查 | 通过 | `K/v41_mqa_logits.py:380–419` |
| Candidate MQA negative-page 与 causal mask | 通过 | `K/v41_mqa_logits.py:125–161` |
| R2 输出尾部 `pos>=cl` 不写 | 通过 | `K/v41_mqa_logits.py:201–239,279–315` |
| Indexer 16K candidate bypass | 通过 | `K/v41_indexer.py:695–705,722–744` |
| TP interleaved 分片与恢复顺序 | 通过 | `K/v41_indexer.py:135–152,781–796,885–892` |
| Verify 的每 token causal compressed length | 通过 | `C/attention/v41.py:541–553` |
| Verify scratch ring 避免原始窗口提前覆盖 | 通过 | `C/attention/v41.py:467–504,1066–1096` |
| CuTe sparse MLA 非整 head tile mask | 通过 | `K/v41_sparse_mla_cute.py:461–465,715–745` |
| 全无效 key、零长度及正无穷 sink 输出零 | 通过 | `K/v41_sparse_mla_cute.py:186–200,671–690,812–843` |
| SWA rollback 的 576-byte payload 与 8-byte scale 分离 | 通过 | `K/v41_spec_rollback.py:61–80,174–200` |
| R2 rollback 的 `acc=0/1/≥2` | 通过 | `K/v41_spec_rollback.py:585–634` |
| Engram rollback 历史列选择 | 通过 | `K/v41_spec_rollback.py:805–825` |
| mHC 5120 的 10-way 分块完整覆盖 | 通过 | `K/dsv4/hc_shifted_5120.py:62–68,136–138,175–177` |
| mHC Sinkhorn 的行列 shuffle 与 20 次迭代 | 通过 | `K/dsv4/hc_shifted_5120.py:338–359` |
| Flushed mHC 先 BF16 舍入再生成 auxiliary mean | 通过 | `K/dsv4/hc_shifted_5120.py:1276–1286,1359–1374` |
| Engram chunked FP32 gate 与未分块公式一致 | 通过 | `M/engram.py:1542–1575` |
| Engram prefetch fork / consumer wait | 通过 | `M/model.py:2310–2332,3479–3489` |
| Eager 预取 Tensor 的跨流生命周期记录 | 通过 | `M/engram.py:1508–1516` |
| GPU loader worker 的 device 与 inference mode | 通过 | `M/engram_loader.py:1324–1355` |
| Parked UVA 的设备匹配与跨 rank consensus | 通过 | `M/engram_loader.py:1512–1543` |
| Replay-tail 图缓存容量和 KV 长度上限 | 通过 | `M/model.py:125–126,3976–3977,4067–4072` |
| FlashInfer TP8 字节容量检查 | 通过 | `C/comm/flashinfer_allreduce.py:16–21,106–125` |

## Stack 2

| 检查项 | 结果 | 代码依据 |
|---|---|---|
| 128+8 的 ring capacity 计算 | 通过 | `M/dspark.py:154–173` |
| Region A `%128` 与 Region B `128+offset` | 通过 | `M/dspark.py:509–527,2174–2189` |
| Draft bidirectional query 的有效长度 | 通过 | `M/dspark.py:512–523,715–742` |
| 已拒绝 target token 不写 committed draft ring | 条件通过 | `M/dspark.py:552–574` |
| Internal-save 与 live 窗口相交或分离时的行选择 | 通过 | `M/dspark.py:1486–1568` |
| Context materialization graph 稳定 staging buffer | 通过 | `M/dspark.py:1570–1585,1757–1800` |
| Context graph key 包含目标缓存地址及 dtype | 通过 | `M/dspark.py:1774–1778` |
| Draft 权重刷新、休眠时清理 context graph | 通过 | `M/dspark.py:2410–2459` |
| Context WKV 与各 draft stage 共用 checkpoint 权重 | 通过 | `M/dspark.py:2650–2664` |
| Sharded Markov 的 24-bit token ID 和 56-bit 总宽度 | 通过 | `M/dspark.py:614–630,1952–1954` |
| Markov 使用前一步输入 token | 通过 | `M/dspark.py:2034–2061,2105–2137` |
| Confidence head 使用 pre-norm hidden 和 FP32 投影 | 通过 | `M/dspark.py:789–796,1932–1940` |
| Probabilistic owner 逐步 TP 广播 proposal | 通过 | `M/dspark.py:2065–2081,2132–2137` |
| DP padding 后只发布本地真实 batch | 通过 | `M/dspark.py:2732–2769,2783–2790` |
| `update()` 重排时先 index_select，再写回 head | 通过 | `strategies/ar_spec/model_agent.py:112–135` |
| Mixed greedy 行跳过随机 acceptance/recovery | 通过 | `K/rejection_sampling.py:111–115,192–197` |
| AV survival 的单调前缀与 tie-breaking | 通过 | `M/dspark_av.py:164–206` |
| AV 统一按 `K+1-rejected` 恢复接受长度 | 通过 | `M/dspark_av.py:1008–1023` |
| Step decode 仍使用原 rectangular inputs | 通过 | `engine/model_agent/agent.py:1653–1667` |
| Accepted metadata 的 flat int64 广播及解包 | 通过 | `strategies/ar_spec/model_agent.py:284–316` |

---

# 六、建议的合并验收顺序

建议将以下项目作为下一轮修复后的验收矩阵。此次没有执行这些测试。

| 优先级 | 验收项目 | 必须覆盖的场景 |
|---|---|---|
| 1 | Decoder Replay 等价性 | 191、192、256、2541、4096 tokens，逐层比较 SWA KV、最后 logits、late aux |
| 2 | 首次 capture rollback | 禁止预热、首次新 KV bucket、真实 rejection、连续两次 decode |
| 3 | Probability scratch | 连续两次及三次 prefill、全量保留、部分淘汰、请求重排、混合 greedy |
| 4 | 采样无偏性 | 二元及小词表精确分布，覆盖不同 temperature、top-p、penalty |
| 5 | TP/DP consensus | TP2、TP8、DP2×TP4、DP8×EP8，包含不对称错误注入 |
| 6 | Stop 后恢复 | EOS 位于每一个 draft 位置、max_new_tokens 截断、继续同一 session |
| 7 | Packed metadata | AV + logprobs、AV + R3、anchors-only、异长验证 |
| 8 | Weight lifecycle | sleep(1)、sleep(2)、untagged wakeup、只更新 target、失败后重试 |
| 9 | 数值边界 | UE8M0 codes 0、1、126、127、134、135、254、255；E4M3/E5M2 |
| 10 | GPU memory safety | 非连续索引、错位 storage、异设备指针、非法页号、并发 stream |
| 11 | VRAM 生命周期 | AV 全宽预热、重复 sleep/wakeup、不同 KV bucket、shared workspace 回收 |

---

## 最终判定

### Stack 1 — `3e31c86b`

**Request Changes**

Wave-3 的 Packed-K 布局、dual-destination state export、R2 parity、Engram history、TP8 AR 容量和 replay-tail 缓存上限都包含合理且可验证的改进。

当前阻止合并的核心问题是 Decoder Replay 的数学正确性、首次捕获的回滚状态归属、level-2 wakeup 的真实请求准入，以及分布式异常路径的一致性。

### Stack 2 — `486d072b`

**Request Changes**

136-slot 双区域 ring 的设计和基础 rejection sampling 推导成立。当前实现存在可以直接构造输出分布反例的 probability scratch 覆盖，以及 packed AV 的 TP、logprobs、R3 和 stop-state 集成缺陷。

**建议优先修复 A01、A02、A03、B01、B02、B03、B04、B05，再进行性能验收。** 在这些问题解决之前，接受率、吞吐量和延迟数据都不足以作为正确性验收依据。