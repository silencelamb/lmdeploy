#!/usr/bin/env python3
"""Reusable Static & Multi-Turn Dynamic Streaming Benchmark Harness (vLLM / SGLang / LMDeploy).

Supports:
  - Dynamic multi-turn workload (default):
      Turn 1: 16K input -> 1K output
      Follow-up turns (default 7, configurable --followup-turns): +4K new input -> 1K output
      (Reaches ~52-53K context at 8 turns total, ~57K at 9 turns total.)
  - Static workload (--mode static):
      Single-turn fixed input_len -> output_len across concurrency sweep.

Uses /v1/chat/completions (or /v1/completions) with streaming SSE, ignore_eos=True,
persistent X-Correlation-ID per session (for DP+EP router affinity & prefix cache),
and exact token-count calibration using DeepSeek-V4.1-Flash tokenizer.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import aiohttp

DEFAULT_TOKENIZER = (
    "/mnt/shared-storage-user/gpfs2-shared-public/huggingface/hub/"
    "models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/"
    "8108c1f477ea07125394e8be834696f6f9b13cfe/tokenizer.json"
)

FILLER_PARAGRAPHS = [
    "Distributed inference engines coordinate tensor parallelism, expert parallelism, and paged key-value caches across Hopper GPUs connected via high-bandwidth NVLink fabrics. Each attention block computes compressed latent projections, rotary position embeddings, sliding window summaries, and sparse top-k selection indices while routing mixture-of-experts tokens through quantized block-scaled matrix multiplications.",
    "Systems engineers measure time to first token, inter-token latency, tail decode throughput, and prefix cache hit rates across multi-turn coding sessions. Deterministic replay traces preserve context growth, cache locality, and burst concurrency so optimizations in kernel fusion, CUDA graph capture, and speculative verification can be compared fairly across engines.",
    "Modern language models pair dense linear layers in block-32 FP8 with fine-grained routed experts in MXFP4 and large external Engram lookup tables stored in shared host memory or distributed GPU HBM. Careful overlap of communication, memory copies, and compute keeps tensor cores saturated from single-stream latency to high-concurrency batching.",
    "Verification pipelines inspect token logprobs, greedy outputs, tool-call serialization, reasoning delimiters, and routed expert traces to ensure performance tuning never silently alters numerical behavior. Clean artifact logs capture per-turn timings, cache reuse ratios, and hardware utilization snapshots for reproducible engineering audits.",
]


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def summarize(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"mean": None, "p5": None, "p50": None, "p95": None}
    return {
        "mean": round(statistics.mean(vals), 3),
        "p5": round(percentile(vals, 5.0), 3),
        "p50": round(percentile(vals, 50.0), 3),
        "p95": round(percentile(vals, 95.0), 3),
    }


def discover_model_id(base_url: str) -> str:
    url = base_url.rstrip("/") + "/v1/models"
    with urllib.request.urlopen(url, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned by {url}: {data}")
    return models[0]["id"]


class ExactTextBuilder:
    """Build deterministic unique text segments with exact token counts under tokenizer.json."""

    def __init__(self, tokenizer_json: str) -> None:
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(tokenizer_json)
        self.para_ids = [self.tok.encode(p + "\n", add_special_tokens=False).ids for p in FILLER_PARAGRAPHS]
        # Single-token word pool for exact fine trimming
        self.pad_unit = " data"
        assert len(self.tok.encode(self.pad_unit, add_special_tokens=False).ids) == 1

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def make_segment(self, target_tokens: int, seed: int, header: str) -> str:
        """Return a deterministic string of approximately exact `target_tokens` tokens."""
        parts = [header]
        cur = self.count(header)
        idx = seed
        while cur + 128 < target_tokens:
            # Vary numbered prefix slightly so chunks across turns/sessions don't accidentally collide
            line = f"[sec-{seed}-{idx % 997}] {FILLER_PARAGRAPHS[idx % len(FILLER_PARAGRAPHS)]}\n"
            parts.append(line)
            cur += self.count(line)
            idx += 1
        text = "".join(parts)
        cur = self.count(text)
        if cur < target_tokens:
            # Binary/linear pad with single-token words
            rem = target_tokens - cur
            text = text + (self.pad_unit * rem)
        elif cur > target_tokens:
            ids = self.tok.encode(text, add_special_tokens=False).ids[:target_tokens]
            text = self.tok.decode(ids, skip_special_tokens=True)
        return text


async def stream_chat_turn(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    correlation_id: str,
    endpoint: str,
    disable_thinking: bool,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "X-Correlation-ID": correlation_id,
    }
    if endpoint == "chat":
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"thinking": False}
    else:
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
        }
    if extra_body:
        payload.update(extra_body)

    t0 = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    chunk_itls_ms: list[float] = []
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    streamed_chunks = 0
    usage: dict[str, Any] | None = None
    error: str | None = None

    try:
        async with session.post(url, json=payload, headers=headers) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {
                    "ok": False,
                    "status": resp.status,
                    "error": body[:500],
                    "e2el_ms": (time.perf_counter() - t0) * 1000.0,
                }
            buf = b""
            async for raw in resp.content.iter_any():
                buf += raw
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    line = line_b.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj.get("usage"), dict) and obj["usage"]:
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if choices:
                        ch = choices[0]
                        if endpoint == "chat":
                            delta = ch.get("delta") or {}
                            c_txt = delta.get("content") or ""
                            r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        else:
                            c_txt = ch.get("text") or ""
                            r_txt = ""
                        if c_txt or r_txt:
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            else:
                                chunk_itls_ms.append((now - t_prev) * 1000.0)
                            t_prev = now
                            streamed_chunks += 1
                            if c_txt:
                                content_chunks.append(c_txt)
                            if r_txt:
                                reasoning_chunks.append(r_txt)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    if error is not None or t_first is None:
        return {
            "ok": False,
            "status": 0,
            "error": error or "no_tokens_received",
            "e2el_ms": (t_end - t0) * 1000.0,
        }

    prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
    completion_tokens = int((usage or {}).get("completion_tokens") or 0)
    if completion_tokens <= 0:
        completion_tokens = max(1, streamed_chunks)
    pt_details = (usage or {}).get("prompt_tokens_details") or {}
    cached_tokens = pt_details.get("cached_tokens")
    if cached_tokens is None:
        cached_tokens = (usage or {}).get("cached_tokens")
    cached_tokens = int(cached_tokens) if cached_tokens is not None else None

    ttft_ms = (t_first - t0) * 1000.0
    decode_s = max(1e-6, (t_prev - t_first) if t_prev and t_prev > t_first else (t_end - t_first))
    e2el_s = max(1e-6, t_end - t0)
    tpot_ms = (decode_s * 1000.0) / max(1, completion_tokens - 1) if completion_tokens > 1 else 0.0
    decode_tps = (completion_tokens - 1) / decode_s if completion_tokens > 1 else completion_tokens / e2el_s
    e2e_tps = completion_tokens / e2el_s
    reply_text = "".join(content_chunks) or "".join(reasoning_chunks)

    return {
        "ok": True,
        "status": 200,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "streamed_chunks": streamed_chunks,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "chunk_itl_p50_ms": percentile(chunk_itls_ms, 50.0),
        "chunk_itl_p95_ms": percentile(chunk_itls_ms, 95.0),
        "e2el_ms": e2el_s * 1000.0,
        "decode_tps": decode_tps,
        "e2e_tps": e2e_tps,
        "reply_text": reply_text,
    }


async def run_session_worker(
    sem: asyncio.Semaphore,
    http_session: aiohttp.ClientSession,
    url: str,
    model: str,
    endpoint: str,
    disable_thinking: bool,
    session_idx: int,
    concurrency: int,
    turn_prompts: list[str],
    output_len: int,
    stagger_s: float,
    run_tag: str,
) -> list[dict[str, Any]]:
    if stagger_s > 0:
        await asyncio.sleep(stagger_s * session_idx)
    corr_id = f"{run_tag}-c{concurrency}-s{session_idx:04d}"
    messages: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []
    async with sem:
        for t_idx, user_text in enumerate(turn_prompts):
            messages.append({"role": "user", "content": user_text})
            r = await stream_chat_turn(
                http_session,
                url,
                model,
                messages,
                max_tokens=output_len,
                correlation_id=corr_id,
                endpoint=endpoint,
                disable_thinking=disable_thinking,
            )
            reply = r.pop("reply_text", "")
            r["turn"] = t_idx + 1
            r["session"] = session_idx
            r["correlation_id"] = corr_id
            results.append(r)
            if not r["ok"]:
                break
            messages.append({"role": "assistant", "content": reply or "acknowledged"})
    return results


def aggregate_turns(all_turns: list[dict[str, Any]], wall_s: float, num_turns: int) -> dict[str, Any]:
    ok = [r for r in all_turns if r.get("ok")]
    errs = [r for r in all_turns if not r.get("ok")]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ttfts = [r["ttft_ms"] for r in rows]
        tpots = [r["tpot_ms"] for r in rows]
        dtps = [r["decode_tps"] for r in rows]
        etps = [r["e2e_tps"] for r in rows]
        p_sum = sum(r["prompt_tokens"] for r in rows)
        c_sum = sum(r["completion_tokens"] for r in rows)
        cached_vals = [r["cached_tokens"] for r in rows if r.get("cached_tokens") is not None]
        cached_sum = sum(cached_vals) if cached_vals else None
        hit_pct = round(100.0 * cached_sum / p_sum, 2) if (cached_sum is not None and p_sum > 0) else None
        return {
            "count": len(rows),
            "prompt_tokens_mean": round(p_sum / len(rows), 1) if rows else 0.0,
            "completion_tokens_mean": round(c_sum / len(rows), 1) if rows else 0.0,
            "prompt_tokens_total": p_sum,
            "completion_tokens_total": c_sum,
            "cached_tokens_total": cached_sum,
            "prefix_cache_hit_pct": hit_pct,
            "ttft_ms": summarize(ttfts),
            "itl_ms": summarize(tpots),
            "decode_tps": summarize(dtps),
            "e2e_tps": summarize(etps),
        }

    overall = _agg(ok)
    overall["errors"] = len(errs)
    if errs:
        overall["sample_errors"] = [e.get("error") for e in errs[:5]]
    overall["wall_s"] = round(wall_s, 3)
    overall["output_tok_per_s"] = round(overall["completion_tokens_total"] / max(1e-6, wall_s), 2)
    overall["total_tok_per_s"] = round(
        (overall["prompt_tokens_total"] + overall["completion_tokens_total"]) / max(1e-6, wall_s), 2
    )
    per_turn = {}
    for t in range(1, num_turns + 1):
        t_rows = [r for r in ok if r["turn"] == t]
        if t_rows:
            per_turn[f"turn_{t}"] = _agg(t_rows)
    return {"overall": overall, "per_turn": per_turn}


async def run_sweep(args: argparse.Namespace, model: str, builder: ExactTextBuilder) -> dict[str, Any]:
    path = "/v1/chat/completions" if args.endpoint == "chat" else "/v1/completions"
    url = args.base_url.rstrip("/") + path
    concurrencies = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    num_turns = 1 if args.mode == "static" else (1 + args.followup_turns)

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    run_tag = f"v41-{args.mode}-{int(time.time())}"

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as http_session:
        if not args.skip_warmup:
            print(f"[warmup] sending 1x {args.warmup_input_len}->{args.warmup_output_len}...", flush=True)
            w_txt = builder.make_segment(args.warmup_input_len, seed=99991, header="Warmup-0:\n")
            wr = await stream_chat_turn(
                http_session,
                url,
                model,
                [{"role": "user", "content": w_txt}],
                max_tokens=args.warmup_output_len,
                correlation_id=f"{run_tag}-warmup",
                endpoint=args.endpoint,
                disable_thinking=args.disable_thinking,
            )
            print(
                f"[warmup] ok={wr['ok']} p={wr.get('prompt_tokens')} c={wr.get('completion_tokens')} "
                f"ttft={wr.get('ttft_ms', 0):.1f}ms e2el={wr.get('e2el_ms', 0):.1f}ms err={wr.get('error')}",
                flush=True,
            )
            if not wr["ok"]:
                raise RuntimeError(f"Warmup failed: {wr}")

        sweep_results: list[dict[str, Any]] = []
        for c in concurrencies:
            n_sessions = args.num_sessions if args.num_sessions is not None else c
            # Pre-generate deterministic prompts before starting timer so CPU tokenization never skews TTFT!
            t_gen0 = time.perf_counter()
            all_session_prompts: list[list[str]] = []
            for s in range(n_sessions):
                seed_base = args.seed + c * 10000 + s * 100
                t1_len = args.input_len if args.mode == "static" else args.turn1_input_len
                t1 = builder.make_segment(
                    t1_len,
                    seed=seed_base,
                    header=f"Session {run_tag} C={c} S={s:04d} Turn 1:\n",
                )
                turns = [t1]
                for ft in range(1, num_turns):
                    tk = builder.make_segment(
                        args.followup_input_len,
                        seed=seed_base + ft,
                        header=f"\nFollow-up Turn {ft + 1} (S={s:04d}):\n",
                    )
                    turns.append(tk)
                all_session_prompts.append(turns)
            t_gen = time.perf_counter() - t_gen0
            print(
                f"\n[bench] mode={args.mode} C={c} sessions={n_sessions} turns={num_turns} "
                f"(pre-built prompts in {t_gen:.2f}s)",
                flush=True,
            )

            sem = asyncio.Semaphore(c)
            t_start = time.perf_counter()
            tasks = [
                run_session_worker(
                    sem,
                    http_session,
                    url,
                    model,
                    args.endpoint,
                    args.disable_thinking,
                    s,
                    c,
                    all_session_prompts[s],
                    args.output_len,
                    args.stagger_ms / 1000.0,
                    run_tag,
                )
                for s in range(n_sessions)
            ]
            session_lists = await asyncio.gather(*tasks)
            wall_s = time.perf_counter() - t_start
            flat_turns = [r for sl in session_lists for r in sl]
            agg = aggregate_turns(flat_turns, wall_s, num_turns)
            agg["concurrency"] = c
            agg["num_sessions"] = n_sessions
            sweep_results.append(agg)

            ov = agg["overall"]
            print(
                f"  -> wall={ov['wall_s']:.2f}s | out_tok/s={ov['output_tok_per_s']:.1f} | "
                f"TTFT p50/p95={ov['ttft_ms']['p50']}/{ov['ttft_ms']['p95']}ms | "
                f"ITL p50/p95={ov['itl_ms']['p50']}/{ov['itl_ms']['p95']}ms | "
                f"TPS p5/p50={ov['decode_tps']['p5']}/{ov['decode_tps']['p50']} | "
                f"cache_hit={ov['prefix_cache_hit_pct']}% | errs={ov['errors']}",
                flush=True,
            )
            if num_turns > 1:
                for tk, tv in agg["per_turn"].items():
                    print(
                        f"     {tk}: p={tv['prompt_tokens_mean']:.0f} c={tv['completion_tokens_mean']:.0f} "
                        f"cache={tv['prefix_cache_hit_pct']}% "
                        f"TTFT_p50={tv['ttft_ms']['p50']}ms ITL_p50/p95={tv['itl_ms']['p50']}/{tv['itl_ms']['p95']}ms "
                        f"TPS_p5/p50={tv['decode_tps']['p5']}/{tv['decode_tps']['p50']}",
                        flush=True,
                    )
            if args.output:
                out_obj = {
                    "config": vars(args),
                    "model": model,
                    "runs": sweep_results,
                }
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(json.dumps(out_obj, indent=2) + "\n")

    return {"config": vars(args), "model": model, "runs": sweep_results}


def main() -> None:
    ap = argparse.ArgumentParser(description="Static & Dynamic 8-Turn Streaming Benchmark Harness")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None, help="Served model name (auto-discovered if omitted)")
    ap.add_argument("--endpoint", choices=["chat", "completions"], default="chat")
    ap.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    ap.add_argument("--concurrency", default="1,8,16,32,64")
    ap.add_argument("--num-sessions", type=int, default=None, help="Total sessions per C (default: C)")
    ap.add_argument("--input-len", type=int, default=8192, help="Static mode input token length")
    ap.add_argument("--turn1-input-len", type=int, default=16384, help="Dynamic Turn 1 input tokens")
    ap.add_argument("--followup-turns", type=int, default=7, help="Number of follow-up turns after Turn 1")
    ap.add_argument("--followup-input-len", type=int, default=4096, help="New user tokens per follow-up turn")
    ap.add_argument("--output-len", type=int, default=1024, help="Output tokens per turn (static or dynamic)")
    ap.add_argument("--tokenizer-json", default=DEFAULT_TOKENIZER)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--stagger-ms", type=float, default=0.0, help="Optional per-session start stagger in ms")
    ap.add_argument("--disable-thinking", action="store_true", default=True)
    ap.add_argument("--enable-thinking", dest="disable_thinking", action="store_false")
    ap.add_argument("--skip-warmup", action="store_true")
    ap.add_argument("--warmup-input-len", type=int, default=2048)
    ap.add_argument("--warmup-output-len", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--output", "-o", default=None, help="Output JSON path")
    args = ap.parse_args()

    model = args.model or discover_model_id(args.base_url)
    print(f"[bench] base_url={args.base_url} model={model} mode={args.mode} endpoint={args.endpoint}", flush=True)
    builder = ExactTextBuilder(args.tokenizer_json)
    res = asyncio.run(run_sweep(args, model, builder))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(res, indent=2) + "\n")
        print(f"\n[bench] saved results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
