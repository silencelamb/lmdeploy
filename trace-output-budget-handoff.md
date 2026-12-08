# LMDeploy 输出预算 Trace 交接

这项改动用于排查长思考和长度截断。用同一个请求的 Trace 对齐客户端申请的额度、预处理后交给引擎的额度、实际生成量和思考用量，再结合部署配置定位限额和结束原因。改动已提交在 [LMDeploy PR #5267](https://github.com/InternLM/lmdeploy/pull/5267/files)，提交为 `eaaa3532`。

## 原有记录与这次改动

以 #5267 的基线 `6e792e49` 为准，原 Trace 已有以下数据。

| 数据 | 原有记录 | #5267 的改动 |
| --- | --- | --- |
| 输入、实际输出、缓存 token 和结束原因 | OTLP 的 `inference` span 以及 JSONL 的 `engine_request_finished` | 继续用这些字段核对实际用量和结束原因 |
| 客户端申请的输出上限 | 缺少独立字段 | 新增 `lmdeploy.requested_max_output_tokens`，并在 JSONL 的 `engine_request_finished` 加 `requested_max_output_tokens` |
| 预处理后的输出上限 | JSONL 的 `engine_request_finished.max_output_tokens` 已有 | 将同一个值导出到 OTLP 的 `lmdeploy.max_output_tokens`，沿用 JSONL 原字段 |
| 思考 token 数量 | API usage 可返回解析器计数。原 Trace 有思考首末时间等字段 | 将解析器计数写入 OTLP 的 `lmdeploy.reasoning_tokens` 和 JSONL 的 `request_finished.reasoning_tokens` |

本次补了两项采集，并把 JSONL 已有的上限值补进 OTLP。[基线 JSONL](https://github.com/InternLM/lmdeploy/blob/6e792e49c45c592cb7a0188996e6965e43ddc746/lmdeploy/serve/observability/request_trace.py#L457-L481) · [基线 OTLP](https://github.com/InternLM/lmdeploy/blob/6e792e49c45c592cb7a0188996e6965e43ddc746/lmdeploy/serve/observability/otel_trace.py#L201-L237)

## 字段采集与导出

1. **两个上限。** `trace_preprocess` 在预处理前从传入的 `gen_config.max_new_tokens` 取客户端申请值。此时 Messages、Responses、Chat Completions 的字段已经归一。预处理结束后，从返回的 `PreprocessedRequest.gen_config.max_new_tokens` 取准备提交给引擎的上限。这个值包含 API 侧的默认值、服务硬上限和剩余上下文计算。若后端在 admission 时进一步收紧，当前字段仍表示提交给引擎的值。
2. **思考用量。** `ChatRunner` 持有当前 prompt 的 `RequestTrace`。流式在 `stream()` 的 `finally` 写入，非流式在 `parse_complete()` 后写入，数值取自 `response_parser.reasoning_tokens`。非流式解析可能晚于 `finish_engine()`，因此由 `RequestTraceMiddleware` 在 HTTP 收尾、关闭 `inference` span 前写入 OTLP，并记录到 `request_finished`。
3. **缺省与汇总。** 请求省略上限或解析器没有计数时，OTLP 省略对应属性，JSONL 记为 `null`。解析器报告的 `0` 照常保留。取消的流可能只有部分计数，排障时结合 `lmdeploy.outcome` 和 `lmdeploy.token_counts_complete` 判断。HTTP 根 span `llm_request` 仅在每个 prompt 或 choice 都有思考计数时汇总。JSONL 可用 `request_id`、`prompt_index` 和 `choice_index` 关联两个完成事件。

新增 OTLP 属性也写入了 `docs/en/serving/request_trace_contract.json`。适用的请求与后端范围沿用现有 Trace 支持矩阵。[字段文档](https://github.com/silencelamb/lmdeploy/blob/eaaa353244bc7a54059d5c9ba04cb0cc4f373343/docs/en/serving/request_trace.md#L203-L207)

## 接线示例

```python
# request_trace.py / trace_preprocess
trace.requested_max_output_tokens = getattr(
    kwargs.get('gen_config'), 'max_new_tokens', None
)
prepared = await func(*args, **kwargs)
trace.max_output_tokens = prepared.gen_config.max_new_tokens
prepared.trace = trace

# ChatRunner.prepare 构造 runner 时传入 trace=getattr(preprocessed, 'trace', None)。
# 在 stream 的 finally 或 collect 完成解析后写入计数。
if self.trace is not None:
    self.trace.reasoning_tokens = self.response_parser.reasoning_tokens

# otel_trace.py / finish_engine 内合并到 inference span 属性
attrs.update({
    'lmdeploy.requested_max_output_tokens': t.requested_max_output_tokens,
    'lmdeploy.max_output_tokens': t.max_output_tokens,
})

# request_trace.py / HTTP 收尾，关闭 inference span 前
otel_trace.attributes(trace.otel_span, {
    'lmdeploy.reasoning_tokens': trace.reasoning_tokens,
})
```

例如，服务上下文为 524,288，输入为 500,000 token。客户端申请 131,072 token 输出，剩余上下文只允许 24,288。假设这些输出全部用于思考，`inference` span 可以查到以下属性。

```json
{
  "gen_ai.usage.input_tokens": 500000,
  "lmdeploy.requested_max_output_tokens": 131072,
  "lmdeploy.max_output_tokens": 24288,
  "gen_ai.usage.output_tokens": 24288,
  "lmdeploy.reasoning_tokens": 24288,
  "lmdeploy.finish_reason": "length"
}
```

## 验收和接手

- 三个 API 都覆盖流式和非流式。显式请求超过服务上限时，能同时查到原值和准备提交给引擎的值。请求省略上限时，也能查到准备提交给引擎的值。
- 取一个能报告思考用量的用例，核对 API usage、`inference` 和 JSONL 计数。多 choice 用例再核对 HTTP 根 span 的和。
- Trace 逻辑只消费已有的 `GenerationConfig` 和解析器计数。如果 Trace 单独提 PR，可以对照 #5267 中 `request_trace.py`、`otel_trace.py`、`chat_runner.py` 的 Trace 接线，以及文档和回归测试。合入时协调两条 PR 里的同一组字段。

[三个 API 的 HTTP 回归](https://github.com/silencelamb/lmdeploy/blob/eaaa353244bc7a54059d5c9ba04cb0cc4f373343/tests/test_lmdeploy/serve/test_output_token_limits.py#L65) · [多 choice 汇总测试](https://github.com/silencelamb/lmdeploy/blob/eaaa353244bc7a54059d5c9ba04cb0cc4f373343/tests/test_lmdeploy/serve/test_request_trace_fanout.py#L105)
