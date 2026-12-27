#!/usr/bin/env bash
set -euo pipefail
BENCH=/nvme1/home/daixu/daixu_v41_work/benchmarks
OUT="$BENCH/vllm_035_opt_dspark_tp8"
PY="/home/daixu/agentx/.venv-agentx/bin/python3"
URL="http://127.0.0.1:28000"

# Wait for vLLM /health (abort immediately if server PID exits)
t0=$(date +%s)
while true; do
  if ! docker exec vllm_opt_dspark_tp8 bash -c 'kill -0 "$(cat /logs/server.pid)"' 2>/dev/null; then
    echo "ERROR: vLLM server PID exited before becoming healthy!" >&2
    tail -n 60 "$OUT/server.log" >&2 || true
    exit 1
  fi
  if curl -sf --noproxy '*' "$URL/health" >/dev/null 2>&1; then
    now=$(date +%s.%N)
    echo "$now" > "$OUT/ready_ts.txt"
    wall=$(python3 -c "print(f'{float(open(\"$OUT/ready_ts.txt\").read()) - float(open(\"$OUT/launch_ts.txt\").read()):.1f}')")
    echo "[vllm_suite] HTTP 200 ready! startup_wall=${wall}s"
    break
  fi
  elapsed=$(( $(date +%s) - t0 ))
  if [ "$elapsed" -gt 1200 ]; then
    echo "ERROR: vLLM health timeout after ${elapsed}s" >&2
    exit 1
  fi
  sleep 5
done

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | tee "$OUT/gpu_idle.txt"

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

nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | tee "$OUT/gpu_post_dyn.txt"
echo "[vllm_suite] Static + Dynamic 8-Turn COMPLETE!"
