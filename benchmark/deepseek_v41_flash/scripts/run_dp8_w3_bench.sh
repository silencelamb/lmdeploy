#!/usr/bin/env bash
set -euo pipefail
# Usage: run_dp8_w3_bench.sh <OUT_DIR> <REMOTE_RUN_DIR> <ROUTER_PORT> <INCLUDE_STATIC: 1|0>
OUT="$1"
RDIR="$2"
RPORT="$3"
INCLUDE_STATIC="${4:-1}"
BENCH=/nvme1/home/daixu/daixu_v41_work/benchmarks
PY="/home/daixu/agentx/.venv-agentx/bin/python3"
URL="http://10.102.232.69:${RPORT}"

mkdir -p "$OUT"
echo "[dp8_w3_bench] url=$URL out=$OUT static=$INCLUDE_STATIC"
ssh rjob-dev-1 "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader; df -h /dev/shm" | tee "$OUT/gpu_idle.txt"

snap_spec_metrics() {
  local dst="$1"
  python3 - "$dst" << 'PYEOF'
import json, re, sys, urllib.request
dst = sys.argv[1]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
tot = {}
for p in range(28400, 28408):
    txt = opener.open(f"http://10.102.232.69:{p}/metrics", timeout=10).read().decode()
    for line in txt.splitlines():
        if line.startswith("lmdeploy:spec_decode_"):
            m = re.match(r"^(lmdeploy:spec_decode_[a-zA-Z0-9_]+)(\{[^}]*\})?\s+([0-9eE.+-]+)$", line)
            if m:
                k = m.group(1)
                lbl = m.group(2) or ""
                v = float(m.group(3))
                key = f"{k}{lbl}" if "pos=" in lbl else k
                tot[key] = tot.get(key, 0.0) + v
open(dst, "w").write(json.dumps(tot, indent=2, sort_keys=True) + "\n")
d = tot.get("lmdeploy:spec_decode_num_drafts_total", 0.0)
a = tot.get("lmdeploy:spec_decode_num_accepted_tokens_total", 0.0)
t = tot.get("lmdeploy:spec_decode_num_draft_tokens_total", 0.0)
print(f"[spec_snap -> {dst}] drafts={d:.0f} acc={a:.0f} dtok={t:.0f} mean_accept_len={1.0 + a/max(d,1):.3f}")
PYEOF
}

if [[ "$INCLUDE_STATIC" == "1" ]]; then
  echo "=== 1. Static 8192 -> 512 (C=1, 8, 32, 64) ==="
  NO_PROXY='*' no_proxy='*' "$PY" -u "$BENCH/bench_dynamic_8turn.py" \
    --base-url "$URL" --mode static --endpoint chat \
    --input-len 8192 --output-len 512 --concurrency 1,8,32,64 \
    --output "$OUT/static_8k_512.json"

  echo "=== 2. Static 32768 -> 512 (C=1, 8, 32, 64) ==="
  NO_PROXY='*' no_proxy='*' "$PY" -u "$BENCH/bench_dynamic_8turn.py" \
    --base-url "$URL" --mode static --endpoint chat --skip-warmup \
    --input-len 32768 --output-len 512 --concurrency 1,8,32,64 \
    --output "$OUT/static_32k_512.json"
  DYN_WARMUP="--skip-warmup"
else
  DYN_WARMUP=""
fi

echo "=== 3. Dynamic 8-Turn (16K->1K, 7x(4K->1K)) (C=1, 8, 16, 32, 64) ==="
NO_PROXY='*' no_proxy='*' "$PY" -u "$BENCH/bench_dynamic_8turn.py" \
  --base-url "$URL" --mode dynamic --endpoint chat $DYN_WARMUP \
  --turn1-input-len 16384 --followup-turns 7 --followup-input-len 4096 --output-len 1024 \
  --concurrency 1,8,16,32,64 \
  --output "$OUT/dynamic_8turn.json"

snap_spec_metrics "$OUT/spec_metrics_pre_agentx.json"

echo "=== 4. AgentX 5m dev: Fixed C32 ==="
bash "$BENCH/run_agentx_eval.sh" --mode fixed --profile dev --url "$URL" --concurrency 32 --out-dir "$OUT/agentx_fixed_c32"

echo "=== 5. AgentX 5m dev: Fixed C64 ==="
bash "$BENCH/run_agentx_eval.sh" --mode fixed --profile dev --url "$URL" --concurrency 64 --out-dir "$OUT/agentx_fixed_c64"

echo "=== 6. AgentX 5m dev: Standard C32 ==="
bash "$BENCH/run_agentx_eval.sh" --mode standard --profile dev --url "$URL" --concurrency 32 --out-dir "$OUT/agentx_std_c32"

echo "=== 7. AgentX 5m dev: Standard C64 ==="
bash "$BENCH/run_agentx_eval.sh" --mode standard --profile dev --url "$URL" --concurrency 64 --out-dir "$OUT/agentx_std_c64"

snap_spec_metrics "$OUT/spec_metrics_post_agentx.json"

python3 - "$OUT" << 'PYEOF' | tee "$OUT/spec_metrics.txt"
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
pre = json.loads((out / "spec_metrics_pre_agentx.json").read_text())
post = json.loads((out / "spec_metrics_post_agentx.json").read_text())
def show(label, d, a, t):
    if d <= 0:
        print(f"{label}: drafts=0")
        return
    print(f"{label}: mean_accept_len={1.0 + a/d:.3f} (acc/drafts={a/d:.3f}, acc/dtok={a/max(t,1):.3f}, drafts={d:.0f}, acc={a:.0f})")
d0, a0, t0 = pre.get("lmdeploy:spec_decode_num_drafts_total", 0.0), pre.get("lmdeploy:spec_decode_num_accepted_tokens_total", 0.0), pre.get("lmdeploy:spec_decode_num_draft_tokens_total", 0.0)
d1, a1, t1 = post.get("lmdeploy:spec_decode_num_drafts_total", 0.0), post.get("lmdeploy:spec_decode_num_accepted_tokens_total", 0.0), post.get("lmdeploy:spec_decode_num_draft_tokens_total", 0.0)
show("GREEDY_STATIC_PLUS_8TURN", d0, a0, t0)
show("AGENTX_PROBABILISTIC_ONLY", d1 - d0, a1 - a0, t1 - t0)
show("CLUSTER_OVERALL", d1, a1, t1)
PYEOF

ssh rjob-dev-1 "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader; df -h /dev/shm" | tee "$OUT/gpu_post_bench.txt"
scp rjob-dev-1:"$RDIR/ready.json" "$OUT/ready.json" >/dev/null || true
scp rjob-dev-1:"$RDIR/server.log" "$OUT/server.log" >/dev/null || true
scp rjob-dev-1:"$RDIR/router.log" "$OUT/router.log" >/dev/null || true
echo "[dp8_w3_bench] ALL BENCHMARKS COMPLETE for $OUT!"
