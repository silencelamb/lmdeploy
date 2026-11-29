# GLM-5.3-Flash 的 Mooncake 周期状态保存

在相同的 C90、准入周期 2 下，启用 16K prefill checkpoint 后，AgentX 输出吞吐由 1,483.79 升至 1,633.69 tok/s（+10.10%），达标请求吞吐由 0.9636 升至 1.3207 req/s。八个 rank 在启用窗口额外成功写入 448 份状态，累计 61.59 GiB。每组均为一个独立冷启动窗口。[各窗数值、配置及 AIPerf 导出校验值](../../../benchmark/glm53_mega_moe/results/h200_kda_store_checkpoints.json)

## 策略与回退

混合注意力模型恢复共享前缀时，需要同一 token 边界的 attention KV 和 KDA 状态。原来的末端保存策略可能已经发布较长的 KV 前缀，但另一个请求在更浅处开始分叉，能恢复的 KDA 状态仍然很浅。该改动让生产方在处理长输入时顺便导出若干中间状态，供之后匹配到同一前缀键的请求恢复。

在启用 Mooncake Store、compact state 和末端保存的配置下，启动服务前设置：

```bash
export LMDEPLOY_STORE_PREFILL_CHECKPOINT_INTERVAL=16384
```

间隔以绝对输入 token 位置计数，须同时满足保存对齐和模型的 checkpoint 步长。常规 checkpoint 优先；只有当前 forward 还有导出机会时，才尝试在其中最深的安全网格位置额外保存一份。多个分块可为一个请求保存多份。额外 PUT 只含 group 1 状态，使用该前缀的块哈希。常规 attention KV 的发布位置仍由常规写入维护。

每个 rank 同时最多有两笔可选写入在途，并为常规写入保留额度。可选状态单元不足时跳过该次导出。异步传输结束后释放对应的 GPU 引用，快照受 Mooncake 容量和淘汰策略管理。将环境变量设为 0（默认值）并重启服务即可停止产生新的周期快照。[边界选择](../../../lmdeploy/pytorch/long_context.py) · [额度、发布与完成处理](../../../lmdeploy/pytorch/kv_connector/mooncake/store/scheduler.py)

## C90 单变量对照

两组均使用单机 8 × H200、DP8/EP8/TP1、MTP3、MegaMoE、FlashKDA prefill、草稿词表分片、4K 忙时 prefill、准入周期 2。RDMA Mooncake 每 rank 分配 160 GiB 主机内存 segment 和 4 GiB 本地缓冲，八个 segment 共 1.25 TiB。Weka 256K AgentX，seed 20260707，每组正式注入 1,800 秒，速率使用 AIPerf 的计分观测窗。

| 指标 | 末端保存 | 加 16K 周期保存 |
| --- | ---: | ---: |
| 输出吞吐（tok/s） | 1,483.79 | 1,633.69 |
| SLO goodput（req/s） | 0.9636 | 1.3207 |
| TTFT p95（ms） | 3,636.37 | 2,543.02 |
| TPOT p95（ms/token） | 54.38 | 41.26 |
| 状态专用 PUT（成功笔数 / 累计 GiB） | 0 / 0 | 448 / 61.59 |
| 全 Store 平均占用率（每窗 184 个采样点） | 59.3% | 66.9% |
| 首次容量淘汰（自正式窗开始，s） | 1,586.4 | 1,271.9 |
| 全服务单卡峰值 HBM（MiB，采样） | 133,951 | 136,751 |

该模型一份对齐状态为 147,619,840 字节，含 34 层 KDA 的递归状态和卷积历史。累计 PUT 统计按 rank 和 save ID 将零 KV 块的状态保存与成功传输配对。平均占用包含普通缓存，并随闭环请求推进变化；GPU 状态槽预算在两组中相同。全服务峰值之差包含运行时负载影响。

## 集成配置的容量验证

保留 16K checkpoint，将准入周期设为 4 后进行升档。通过条件为 TTFT p50 < 3,000 ms 且 TPOT p50 < 25 ms/token。Goodput 按单条请求 TTFT ≤ 3 秒且平均生成速率 ≥ 40 tok/s 计。下表反映完整部署在不同并发下的结果，checkpoint 的单项收益见上表。

| 并发 | 输出 tok/s | Goodput req/s | TTFT p50 ms | TPOT p50 ms/token | 升档判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| 90 | 1,691.23 | 1.5065 | 688.13 | 17.34 | 通过 |
| 90（独立复测） | 1,687.11 | 1.4832 | 693.09 | 17.45 | 通过 |
| 100 | 1,753.34 | 1.5033 | 704.64 | 18.95 | 通过 |
| 110 | 2,071.25 | 1.3609 | 738.37 | 22.59 | 通过 |
| 120 | 2,329.66 | 1.2620 | 763.63 | 24.80 | 通过 |
| 130 | 2,457.68 | 1.0728 | 773.63 | 26.96 | 首次未通过 |

C120 的请求级联合达标率为 48.30%，额外状态成功 PUT 748 笔、累计 102.84 GiB。该档缺同配置关闭周期保存的窗口。数值验证中，相同激活和初态下的一次 64 对齐边界导出与截断前向的递归状态逐元素相等；整模型的分段冷算与跨 rank 恢复在抽查的 8 个预测位置有 6 个 top-1 一致。上线前仍需在目标模型、provider 和业务输入上验收输出质量。

## 版本与审阅入口

实测服务使用集成基线 `e4d28713a56e159b84fb1fe4b6e14678d439fa5d` 加运行时补丁。提交 `a475a68b4d6d65359668e16a1a25bb08d6726ae1` 将这四个运行时文件和回归用例纳入版本控制。集成基线已包含 MegaMoE、执行与调度改动。准备独立 PR 时可把该功能提交单独移植到目标基线，再用目标版本复跑回归和服务验收。

```bash
git diff e4d28713 a475a68b -- lmdeploy | sha256sum
# a81c19270ee7597fe282d55e308e4551410263df92cb6dbfa300dca7b1e9a048
python -m pytest -q tests/pytorch/engine/test_store_interval_checkpoint.py
```

专项测试覆盖分块末端和内部边界、关闭策略、常规写入额度保留、异步保存失败时的 KV 高水位及资源释放。测试使用缩小的周期和真实调度组件。[测试代码](../../../tests/pytorch/engine/test_store_interval_checkpoint.py)

2026-11-29 在两张可见 H200 上复跑以下范围，503 项通过。上面的性能数据来自此前的八卡正式窗口。

```bash
python -m pytest -q tests/pytorch/engine/test_store_interval_checkpoint.py \
  tests/pytorch/engine/test_compact_inputs_maker.py tests/pytorch/kv_connector
```
