#!/usr/bin/env python3
"""Score an AgentX AIPerf artifact directory and print key SLO/competitive metrics."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _pick_metric(d: dict, key: str, field: str = "avg"):
    v = d.get(key)
    if isinstance(v, dict):
        return v.get(field)
    return v


def main() -> None:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <artifact_dir> [hf_home]", file=sys.stderr)
        sys.exit(2)

    p = Path(sys.argv[1])
    hf_home = sys.argv[2] if len(sys.argv) > 2 else "/home/daixu/agentx/.cache/huggingface"
    aiperf_json = p / "profile_export_aiperf.json"
    jsonl_path = p / "profile_export.jsonl"

    if not aiperf_json.exists():
        print(f"ERROR: missing {aiperf_json}", file=sys.stderr)
        sys.exit(1)

    agg = json.loads(aiperf_json.read_text())

    # Optional official InferenceX request-level scorer
    infx_flat = None
    infx_accounting = None
    infx_phases = None
    infx_dir = Path("/home/daixu/GLM5.3-pd/vendor/InferenceX/inferencex-e2e")
    if infx_dir.exists() and jsonl_path.exists():
        try:
            sys.path.insert(0, str(infx_dir))
            from infx.results.agentic.artifacts import (
                iter_trace_blobs,
                load_aggregate,
                load_records_with_accounting,
            )
            from infx.results.agentic.request_metrics import compute_request_metrics

            records, infx_accounting = load_records_with_accounting(jsonl_path)
            a_obj = load_aggregate(aiperf_json)
            infx_flat, _ = compute_request_metrics(
                records, a_obj, traces=iter_trace_blobs(a_obj, {"HF_HOME": hf_home})
            )
            infx_phases = {}
            for line in jsonl_path.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ph = r.get("metadata", {}).get("benchmark_phase", "unknown")
                c = infx_phases.setdefault(
                    ph, {"records": 0, "errors": 0, "cancelled": 0, "overflow_skips": 0}
                )
                c["records"] += 1
                c["cancelled"] += int(bool(r.get("metadata", {}).get("was_cancelled")))
                c["overflow_skips"] += int(bool(r.get("metadata", {}).get("context_overflow_skip")))
                if r.get("error"):
                    c["errors"] += 1
        except Exception as exc:
            infx_flat = {"scorer_error": f"{type(exc).__name__}: {exc}"}

    # Extract submission_valid from metadata if present
    meta = agg.get("metadata") or agg.get("input_config") or {}
    sub_valid = None
    sub_reasons = None
    for cand in (agg, meta, agg.get("scenario_outcome") or {}, (agg.get("metadata") or {})):
        if isinstance(cand, dict):
            if "submission_valid" in cand and sub_valid is None:
                sub_valid = cand["submission_valid"]
            if "_validator_submission_valid" in cand and sub_valid is None:
                sub_valid = cand["_validator_submission_valid"]
            if "submission_invalid_reasons" in cand and sub_reasons is None:
                sub_reasons = cand["submission_invalid_reasons"]

    # Prefer official infx_flat (seconds -> ms) when available, else profile_export_aiperf.json (already ms for latencies)
    itl_p95_ms = None
    itl_p50_ms = None
    tps_p5 = None
    tps_p50 = None
    ttft_p50_ms = None
    ttft_p95_ms = None
    out_tok_s = None
    if isinstance(infx_flat, dict) and "p95_itl" in infx_flat:
        itl_p95_ms = round(infx_flat["p95_itl"] * 1000.0, 3)
        itl_p50_ms = round(infx_flat["p50_itl"] * 1000.0, 3)
        tps_p5 = round(infx_flat["p95_intvty"], 2)
        tps_p50 = round(infx_flat["p50_intvty"], 2)
        ttft_p50_ms = round(infx_flat["p50_ttft"] * 1000.0, 2)
        ttft_p95_ms = round(infx_flat["p95_ttft"] * 1000.0, 2)
        out_tok_s = round(infx_flat["output_tput_tps"], 2)
    else:
        itl_p95_ms = _pick_metric(agg, "inter_token_latency", "p95")
        itl_p50_ms = _pick_metric(agg, "inter_token_latency", "p50")
        tps_p5 = _pick_metric(agg, "output_token_throughput_per_user", "p5")
        tps_p50 = _pick_metric(agg, "output_token_throughput_per_user", "p50")
        ttft_p50_ms = _pick_metric(agg, "time_to_first_token", "p50")
        ttft_p95_ms = _pick_metric(agg, "time_to_first_token", "p95")
        out_tok_s = _pick_metric(agg, "output_token_throughput", "avg")

    summary = {
        "artifact_dir": str(p),
        "itl_p50_ms": itl_p50_ms,
        "itl_p95_ms": itl_p95_ms,
        "tps_p5": tps_p5,
        "tps_p50": tps_p50,
        "ttft_p50_ms": ttft_p50_ms,
        "ttft_p95_ms": ttft_p95_ms,
        "output_tok_per_s": out_tok_s,
        "cache_hit_pct": _pick_metric(agg, "overall_usage_prompt_cache_read_pct", "avg"),
        "theoretical_cache_hit_pct": (
            round(infx_flat["theoretical_cache_hit_rate"] * 100.0, 2)
            if isinstance(infx_flat, dict) and "theoretical_cache_hit_rate" in infx_flat
            else _pick_metric(agg, "theoretical_prefix_cache_hit", "avg")
        ),
        "slo_goodput_rps": _pick_metric(agg, "goodput", "avg"),
        "slo_good_fraction": _pick_metric(agg, "good_request_fraction", "avg"),
        "submission_valid": sub_valid,
        "submission_invalid_reasons": sub_reasons,
        "accounting": infx_accounting,
        "phases": infx_phases,
        "infx_flat": infx_flat,
    }
    (p / "score.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== AgentX Score Summary ===")
    for k in (
        "itl_p50_ms",
        "itl_p95_ms",
        "tps_p5",
        "tps_p50",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "output_tok_per_s",
        "cache_hit_pct",
        "theoretical_cache_hit_pct",
        "slo_goodput_rps",
        "slo_good_fraction",
        "submission_valid",
    ):
        print(f"  {k:28s}: {summary[k]}")
    if infx_phases:
        print(f"  phases                      : {infx_phases}")
    print(f"Saved full score to {p / 'score.json'}")


if __name__ == "__main__":
    main()
