#!/usr/bin/env python3
"""10-prompt greedy parity, acceptance-length, and Prometheus /metrics checker for DSpark+AV."""

import argparse
import json
import re
import time
import urllib.request

PROMPTS = [
    "Solve step by step and give the final integer answer: A store sells apples for $2 each and oranges for $3 each. If Maria buys 7 apples and 5 oranges and pays with a $50 bill, how much change does she receive?",
    "Write a concise Python function `merge_intervals(intervals)` that merges overlapping intervals and returns them sorted.",
    "What are the three laws of thermodynamics? Summarize each in one concise sentence.",
    "Compute 17 * 29 + 144 / 12 - 37. Show the arithmetic clearly.",
    "Return a valid JSON object with keys `name`, `year`, and `features` describing the Transformer architecture.",
    "Explain the difference between sliding window attention and full causal self-attention in two short paragraphs.",
    "Write a SQL query to find the top 5 customers by total order amount from tables `customers(id, name)` and `orders(id, customer_id, amount)`.",
    "If a train travels 240 km in 3 hours and then 180 km in 2 hours, what is its average speed for the entire trip?",
    "List 5 prime numbers between 100 and 130.",
    "Translate the following into concise French: 'Speculative decoding accelerates autoregressive inference without changing the target output distribution.'",
]


def fetch_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/metrics")
        with urllib.request.urlopen(req, timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+0-9.eE]+)", line)
            if m:
                out[m.group(1)] = float(m.group(2))
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    m_before = fetch_metrics(args.base_url)

    results = []
    t_all = time.perf_counter()
    for idx, prompt in enumerate(PROMPTS):
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "stream": False,
        }
        t0 = time.perf_counter()
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        usage = data.get("usage", {})
        comp_toks = int(usage.get("completion_tokens", 0))
        tok_s = comp_toks / max(dt, 1e-6)
        results.append({
            "idx": idx,
            "prompt": prompt[:80],
            "completion_tokens": comp_toks,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "elapsed_s": round(dt, 4),
            "tok_s": round(tok_s, 1),
            "finish_reason": data["choices"][0].get("finish_reason"),
            "content_preview": (content or reasoning)[:160],
        })
        print(
            f"[prompt {idx:02d}] comp={comp_toks:3d} tok | {dt:.3f}s | {tok_s:6.1f} tok/s | "
            f"{(content or reasoning).replace(chr(10), ' ')[:90]}",
            flush=True,
        )

    total_s = time.perf_counter() - t_all
    m_after = fetch_metrics(args.base_url)
    metric_deltas = {}
    for k, v in m_after.items():
        if any(tag in k.lower() for tag in ("spec", "draft", "accept", "cache", "prefix", "av", "verify")):
            metric_deltas[k] = round(v - m_before.get(k, 0.0), 4)

    total_comp = sum(r["completion_tokens"] for r in results)
    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "num_prompts": len(results),
        "total_completion_tokens": total_comp,
        "total_elapsed_s": round(total_s, 3),
        "mean_tok_s": round(total_comp / max(total_s, 1e-6), 1),
        "metric_deltas": metric_deltas,
        "results": results,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n=== SUMMARY: {total_comp} tokens in {total_s:.2f}s ({summary['mean_tok_s']:.1f} tok/s) ===")
    if metric_deltas:
        print("Metric deltas:", json.dumps(metric_deltas, indent=2))


if __name__ == "__main__":
    main()
