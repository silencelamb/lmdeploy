#!/usr/bin/env bash
set -euo pipefail

CONTAINER="${1:?usage: $0 <container_name> <out_dir>}"
OUT="${2:?usage: $0 <container_name> <out_dir>}"
BENCH=/nvme1/home/daixu/daixu_v41_work/benchmarks
PY="/home/daixu/agentx/.venv-agentx/bin/python3"
URL="http://127.0.0.1:28000"

t0=$(date +%s)
while true; do
  if ! docker exec "$CONTAINER" bash -c 'kill -0 "$(cat /logs/server.pid)"' 2>/dev/null; then
    echo "ERROR: SGLang server PID exited before becoming healthy!" >&2
    tail -n 80 "$OUT/server.log" >&2 || true
    exit 1
  fi
  if curl -sf --noproxy '*' "$URL/health" >/dev/null 2>&1; then
    now=$(date +%s.%N)
    echo "$now" > "$OUT/ready_ts.txt"
    wall=$(python3 -c "print(f'{float(open(\"$OUT/ready_ts.txt\").read()) - float(open(\"$OUT/launch_ts.txt\").read()):.1f}')")
    echo "[sglang] HTTP 200 ready! startup_wall=${wall}s"
    break
  fi
  elapsed=$(( $(date +%s) - t0 ))
  if [ "$elapsed" -gt 1200 ]; then
    echo "ERROR: SGLang health timeout after ${elapsed}s" >&2
    tail -n 60 "$OUT/server.log" >&2 || true
    exit 1
  fi
  sleep 5
done

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | tee "$OUT/gpu_idle.txt"
curl -sf --noproxy '*' "$URL/v1/models" | tee "$OUT/models.json"
echo ""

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

echo "=== 3. Dynamic 8-Turn (16K->1K, 7x(4K->1K)) (C=1, 8, 16, 32, 64) ==="
NO_PROXY='*' no_proxy='*' "$PY" -u "$BENCH/bench_dynamic_8turn.py" \
  --base-url "$URL" --mode dynamic --endpoint chat --skip-warmup \
  --turn1-input-len 16384 --followup-turns 7 --followup-input-len 4096 --output-len 1024 \
  --concurrency 1,8,16,32,64 \
  --output "$OUT/dynamic_8turn.json"

echo "=== 4. AgentX Fixed C32 & C64 + Standard C32 & C64 (5m dev) ==="
for spec in "fixed:32:agentx_fixed_c32_5m" "fixed:64:agentx_fixed_c64_5m" "standard:32:agentx_std_c32_5m" "standard:64:agentx_std_c64_5m"; do
  IFS=: read -r mode conc sub <<< "$spec"
  echo "--- AgentX $mode C=$conc ($sub) ---"
  bash "$BENCH/run_agentx_eval.sh" \
    --mode "$mode" --profile dev \
    --url "$URL" --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --concurrency "$conc" --metrics-url "$URL/metrics" \
    --out-dir "$OUT/$sub" || echo "WARN: AgentX $sub exited with code $?"
  rm -rf "$BENCH/aiperf_mmap_runs"/*
done

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | tee "$OUT/gpu_post.txt"
df -h / /nvme1
echo "[sglang] ALL COMPLETE ($CONTAINER -> $OUT)!"
