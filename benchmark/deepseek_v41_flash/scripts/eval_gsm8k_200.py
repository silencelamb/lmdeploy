#!/usr/bin/env python3
"""Evaluate N samples of GSM8K (5-shot, temp=0, exact numeric match) against an OpenAI /v1/completions endpoint."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from decimal import Decimal
from pathlib import Path

import aiohttp

ANSWER_RE = re.compile(r"####\s+(-?\d[\d,]*(?:\.\d+)?)")
ANNOTATION_RE = re.compile(r"<<[^>]*>>")
FALLBACK_NUM_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)")


def extract_answer(text: str) -> Decimal | None:
    marks = ANSWER_RE.findall(text)
    if marks:
        try:
            return Decimal(marks[-1].replace(",", ""))
        except Exception:
            return None
    return None


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def eval_one(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    endpoint: str,
    model: str,
    index: int,
    row: dict,
    prefix: str,
    max_tokens: int,
) -> dict:
    expected = extract_answer(row["answer"])
    assert expected is not None
    prompt = f"{prefix}Question: {row['question']}\nAnswer:"
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stop": ["Question"],
        "stream": False,
    }
    async with sem:
        t0 = time.perf_counter()
        try:
            async with session.post(endpoint, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    return {"index": index, "error": f"HTTP {resp.status}: {body[:300]}"}
                result = await resp.json()
                choice = result["choices"][0]
                text = choice.get("text") or ""
                trimmed = text
                for sep in ("Question:", "\nQuestion"):
                    pos = trimmed.find(sep)
                    if pos != -1:
                        trimmed = trimmed[:pos]
                pred = extract_answer(trimmed)
                return {
                    "index": index,
                    "expected": str(expected),
                    "predicted": str(pred) if pred is not None else None,
                    "correct": pred == expected,
                    "finish_reason": choice.get("finish_reason"),
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "usage": result.get("usage"),
                    "text": trimmed,
                }
        except Exception as exc:
            return {"index": index, "error": f"{type(exc).__name__}: {exc}"}


async def run(args: argparse.Namespace) -> int:
    train = args.data / "train.jsonl"
    test = args.data / "test.jsonl"
    examples = read_rows(train)[:5]
    rows = read_rows(test)[: args.num_samples]
    prefix = "".join(
        f"Question: {r['question']}\nAnswer: {ANNOTATION_RE.sub('', r['answer'])}\n\n"
        for r in examples
    )

    sem = asyncio.Semaphore(args.concurrency)
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    timeout = aiohttp.ClientTimeout(total=300)
    t0 = time.perf_counter()

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        tasks = [
            eval_one(
                session, sem, args.endpoint, args.model, i, row, prefix, args.max_tokens
            )
            for i, row in enumerate(rows)
        ]
        records = await asyncio.gather(*tasks)

    wall = round(time.perf_counter() - t0, 2)
    completed = sum(1 for r in records if "error" not in r)
    errors = sum(1 for r in records if "error" in r)
    correct = sum(1 for r in records if r.get("correct") is True)
    missing = sum(1 for r in records if "error" not in r and r.get("predicted") is None)
    truncated = sum(1 for r in records if r.get("finish_reason") == "length")
    comp_tokens = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in records)

    summary = {
        "model": args.model,
        "endpoint": args.endpoint,
        "num_samples": len(rows),
        "completed": completed,
        "errors": errors,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(1, len(rows)), 2),
        "missing_answer": missing,
        "output_limit": truncated,
        "total_completion_tokens": comp_tokens,
        "throughput_tok_per_s": round(comp_tokens / max(1e-6, wall), 2),
        "wall_s": wall,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": args.max_tokens,
        "concurrency": args.concurrency,
        "train_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(test.read_bytes()).hexdigest(),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    brief = {k: v for k, v in summary.items() if k != "records"}
    print(json.dumps(brief, indent=2), flush=True)
    return 0 if errors == 0 else 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("/nvme1/home/daixu/glm53-mega-moe/nine-pr-rjob-20261203/final/release/gsm8k-data"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--endpoint", default="http://127.0.0.1:28000/v1/completions")
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=1024)
    raise SystemExit(asyncio.run(run(p.parse_args())))


if __name__ == "__main__":
    main()
