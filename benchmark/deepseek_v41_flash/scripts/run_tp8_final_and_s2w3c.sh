#!/usr/bin/env bash
set -euo pipefail

BENCH="/nvme1/home/daixu/daixu_v41_work/benchmarks"
PY="/home/daixu/agentx/.venv-agentx/bin/python3"
URL="http://10.102.212.29:28200"
FINAL_OUT="$BENCH/agentx_final_tp8"
S2_OUT="$BENCH/lmd_w3c_stack2_dspark_av_tp8"

mkdir -p "$FINAL_OUT" "$S2_OUT"

echo "=== [$(date -u '+%H:%M:%S UTC')] PART 1: Final Submission-Valid AgentX on warm overlay_w3c (478ddab6) ==="
curl -sf --noproxy '*' "$URL/v1/models" > "$FINAL_OUT/ready.json"
ssh -o ConnectTimeout=5 rjob-dev-2 'nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader' > "$FINAL_OUT/gpu_warm_start.txt"
curl -sf --noproxy '*' "$URL/metrics" > "$FINAL_OUT/metrics_0_start.txt"

for spec in \
  "fixed:32:agentx_fixed_c32_15m:metrics_1_fixed_c32.txt" \
  "fixed:64:agentx_fixed_c64_15m:metrics_2_fixed_c64.txt" \
  "standard:32:agentx_std_c32_30m:metrics_3_std_c32.txt" \
  "standard:64:agentx_std_c64_30m:metrics_4_std_c64.txt"
do
  IFS=: read -r mode conc sub mfile <<< "$spec"
  echo "--- [$(date -u '+%H:%M:%S UTC')] Starting Final AgentX $mode C=$conc ($sub) ---"
  bash "$BENCH/run_agentx_eval.sh" \
    --mode "$mode" --profile final \
    --url "$URL" --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --concurrency "$conc" --metrics-url "$URL/metrics" \
    --out-dir "$FINAL_OUT/$sub"
  curl -sf --noproxy '*' "$URL/metrics" > "$FINAL_OUT/$mfile" || true
  echo "--- [$(date -u '+%H:%M:%S UTC')] Completed Final AgentX $mode C=$conc ($sub) ---"
done

scp -o ConnectTimeout=5 rjob-dev-2:/tmp/daixu_v41/w3c_c3_server.log "$FINAL_OUT/server.log" || true
ssh -o ConnectTimeout=5 rjob-dev-2 '
  if [ -f /tmp/daixu_v41/w3c_c3_server.pid ]; then
    kill $(cat /tmp/daixu_v41/w3c_c3_server.pid) 2>/dev/null || true
  fi
  sleep 2
  ray stop --force >/dev/null 2>&1 || true
  sleep 2
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
' > "$FINAL_OUT/gpu_post_teardown.txt"
cat "$FINAL_OUT/gpu_post_teardown.txt"
chown -R daixu:daixu "$FINAL_OUT"

echo "=== [$(date -u '+%H:%M:%S UTC')] PART 2: Booting pure stack2_w3c (486d072b) on rjob-dev-2 ==="
ssh -o ConnectTimeout=5 rjob-dev-2 'cat > /tmp/daixu_v41/launch_w3c_b3.sh << "EOF"
#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
ray stop --force >/dev/null 2>&1 || true
sleep 2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader > /tmp/daixu_v41/w3c_b3_gpu_idle.txt
rm -f /tmp/daixu_v41/w3c_b3_server.log /tmp/daixu_v41/w3c_b3_server.pid
MODEL="/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe"
export PYTHONPATH="/tmp/daixu_v41/stack2_w3c/lmdeploy:/tmp/daixu_v41/py_extra"
export LMDEPLOY_ENGRAM_PLACEMENT=gpu
export LMDEPLOY_LOG_LEVEL=INFO
t0=$(date +%s)
nohup lmdeploy serve api_server "$MODEL" \
  --server-port 28200 \
  --tp 8 \
  --model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --enable-prefix-caching \
  --session-len 262144 \
  --max-batch-size 64 \
  --max-prefill-token-num 20480 \
  --cache-max-entry-count 0.78 \
  --language-model-only \
  --speculative-algorithm dspark \
  --speculative-num-draft-tokens 5 \
  --speculative-enable-adaptive-verification \
  --speculative-draft-sample-method probabilistic \
  > /tmp/daixu_v41/w3c_b3_server.log 2>&1 < /dev/null &
SERVER_PID=$!
echo "$SERVER_PID" > /tmp/daixu_v41/w3c_b3_server.pid
echo "Launched pure stack2_w3c server PID=$SERVER_PID (SHA=$(cat /tmp/daixu_v41/stack2_w3c/lmdeploy/.git_commit_sha))"
for i in $(seq 1 360); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "SERVER CRASHED after $(( $(date +%s) - t0 ))s!"
    tail -n 120 /tmp/daixu_v41/w3c_b3_server.log
    exit 1
  fi
  if curl -sf http://127.0.0.1:28200/v1/models >/dev/null 2>&1; then
    echo "SERVER READY in $(( $(date +%s) - t0 ))s!"
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
    exit 0
  fi
  sleep 3
done
echo "TIMEOUT waiting for stack2_w3c server"
exit 1
EOF
chmod +x /tmp/daixu_v41/launch_w3c_b3.sh
bash /tmp/daixu_v41/launch_w3c_b3.sh'

scp -o ConnectTimeout=5 rjob-dev-2:/tmp/daixu_v41/w3c_b3_gpu_idle.txt "$S2_OUT/gpu_idle.txt" || true
ssh -o ConnectTimeout=5 rjob-dev-2 'nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader' > "$S2_OUT/gpu_ready.txt"
curl -sf --noproxy '*' "$URL/metrics" > "$S2_OUT/metrics_start.txt"

echo "=== [$(date -u '+%H:%M:%S UTC')] stack2_w3c Static 8192 -> 512 ==="
NO_PROXY='*' no_proxy='*' "$PY" -u "$BENCH/bench_dynamic_8turn.py" \
  --base-url "$URL" --mode static --endpoint chat \
  --input-len 8192 --output-len 512 --concurrency 1,8,32,64 \
  --output "$S2_OUT/static_8k_512.json"

echo "=== [$(date -u '+%H:%M:%S UTC')] stack2_w3c Static 32768 -> 512 ==="
NO_PROXY='*' no_proxy='*' "$PY" -u "$BENCH/bench_dynamic_8turn.py" \
  --base-url "$URL" --mode static --endpoint chat --skip-warmup \
  --input-len 32768 --output-len 512 --concurrency 1,8,32,64 \
  --output "$S2_OUT/static_32k_512.json"

echo "=== [$(date -u '+%H:%M:%S UTC')] stack2_w3c Dynamic 8-Turn ==="
NO_PROXY='*' no_proxy='*' "$PY" -u "$BENCH/bench_dynamic_8turn.py" \
  --base-url "$URL" --mode dynamic --endpoint chat --skip-warmup \
  --turn1-input-len 16384 --followup-turns 7 --followup-input-len 4096 --output-len 1024 \
  --concurrency 1,8,16,32,64 \
  --output "$S2_OUT/dynamic_8turn.json"

curl -sf --noproxy '*' "$URL/metrics" > "$S2_OUT/metrics_end.txt" || true
scp -o ConnectTimeout=5 rjob-dev-2:/tmp/daixu_v41/w3c_b3_server.log "$S2_OUT/server.log" || true

ssh -o ConnectTimeout=5 rjob-dev-2 '
  if [ -f /tmp/daixu_v41/w3c_b3_server.pid ]; then
    kill $(cat /tmp/daixu_v41/w3c_b3_server.pid) 2>/dev/null || true
  fi
  sleep 2
  ray stop --force >/dev/null 2>&1 || true
  sleep 2
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
' > "$S2_OUT/gpu_post.txt"
cat "$S2_OUT/gpu_post.txt"
chown -R daixu:daixu "$FINAL_OUT" "$S2_OUT" "$BENCH/run_tp8_final_and_s2w3c.sh"
echo "=== [$(date -u '+%H:%M:%S UTC')] ALL FINAL TP8 AGENTX + STACK2_W3C REFRESH COMPLETE! ==="
