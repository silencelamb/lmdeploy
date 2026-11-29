# 小批 MTP 草稿的 DP 词表投影

基线为 #5186 的 `42dc6d31`。本分支从历史执行分支提取 `d6848aec` 的投影、`4bf4ab83` 的回归及 `7d16ec99` 的回退修正。实现使用基线中的 `BuildModelContext.moe_backend` 和 `DPMeta.dp_token_counts`。验收时可单独开启 MegaMoE 与草稿分片，使用原调度和默认 KDA prefill。

在所有 rank 启动前设置 `LMDEPLOY_GLM53_DP_DRAFT_HEAD=1`。默认关闭。仅在 DeepGEMM MegaMoE、DP8/EP8/TP1、非确定性模式、复制的无偏置 BF16 词表 head、词表能均分且当前全局处于 decode 时启用；各 rank 的最大请求行数需为 1–16。每个 rank 将本地隐藏状态补齐后 all-gather，使用当前权重的本地词表切片做投影，再经 all-to-all 将完整 logits 交还每条请求的 owner。超过上限或缺少所需 DP 元数据时调用原本地投影。关闭环境变量并重启可恢复原配置。[模型入口](../../../lmdeploy/pytorch/spec_decode/proposers/deepseek_mtp.py) · [回归测试](../../../tests/pytorch/spec_decode/test_glm_moe_dsa_mtp.py)

```bash
python -m pytest -q tests/pytorch/spec_decode/test_glm_moe_dsa_mtp.py tests/pytorch/spec_decode/test_spec_agent.py
```

2026-11-29 在拆分后的代码上运行上述测试，62 项通过。另用 GLM-5.3-Flash checkpoint 的真实 BF16 词表和八个 H200 rank，在均匀与不均匀输入、空行、1/4/8/12/16 行及 17/32 行回退上与复制投影对照。启用分片形状的 6,516 行 top-1 全部匹配，完整 logits 最大绝对误差为 0。[八卡验证脚本](https://github.com/silencelamb/lmdeploy/blob/427c58e3486d8ed75f36197e035b0ba548d85542/benchmark/glm53_mega_moe/bench_mtp_draft_head.py)

历史 AgentX C90 四组开关中，原调度上仅开分片为 1,371.36 → 1,373.60 tok/s；跨 rank 对齐调度上开分片为 1,451.81 → 1,483.79 tok/s。完整服务的收益取决于批量、接受率和调度策略。此次拆分复验的是投影与回退；性能数字沿用原集成版本。[测量报告与四组开关](https://github.com/silencelamb/lmdeploy/blob/427c58e3486d8ed75f36197e035b0ba548d85542/docs/zh_cn/benchmark/glm53_mtp_draft_head.md)
