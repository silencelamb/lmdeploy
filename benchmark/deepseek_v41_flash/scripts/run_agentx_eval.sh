#!/usr/bin/env bash
# Reusable AgentX (AIPerf 0.12.0 + semianalysis_cc_traces_weka_062126_256k) wrapper.
# Supports:
#   --mode fixed    : Fixed-Concurrency AgentX (trace sleep gaps stripped, 30s warmup ramp + 5m dev / 15m final)
#   --mode standard : Standard AgentX (real trace gaps preserved, 5m dev / 30m final + 30s grace)
#   --profile dev|final
# All mmap caches and artifacts are stored strictly on /nvme1 (NEVER / or /tmp).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODE="standard"
PROFILE="dev"
URL="http://127.0.0.1:8000"
MODEL=""
TOKENIZER="deepseek-ai/DeepSeek-V4.1-Flash-1214"
TOKENIZER_REVISION="8108c1f477ea07125394e8be834696f6f9b13cfe"
CONCURRENCY="32"
OUT_DIR=""
METRICS_URL=""
DURATION=""
WARMUP_DURATION=""
GRACE_PERIOD="30"
SEED="20260707"
MAX_CONTEXT_LEN="256000"
EXTRA_INPUTS=("ignore_eos:true")

usage() {
  cat <<EOF
Usage: $0 [options]
  --mode fixed|standard        Benchmark mode (default: standard)
  --profile dev|final          dev (5m=300s) or final (fixed=15m/900s, standard=30m/1800s)
  --url URL                    OpenAI server base URL (default: http://127.0.0.1:8000)
  --model NAME                 Served model name (auto-discovered from /v1/models if omitted)
  --tokenizer PATH             Tokenizer path (default: DeepSeek-V4.1-Flash-1214 GPFS snapshot)
  --concurrency N              Session concurrency (e.g. 32 or 64)
  --out-dir DIR                Artifact output directory (must not already contain profile_export.jsonl)
  --metrics-url URL            Optional Prometheus /metrics endpoint
  --duration SEC               Override profiling duration in seconds
  --warmup SEC                 Override warmup duration in seconds (default: 30 for fixed, 0 for standard)
  --grace SEC                  Grace period after duration ends (default: 30)
  --seed N                     Random seed (default: 20260707)
  --max-context-len N          Max context length (default: 256000)
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --url) URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --tokenizer-revision) TOKENIZER_REVISION="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --metrics-url) METRICS_URL="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --warmup) WARMUP_DURATION="$2"; shift 2 ;;
    --grace) GRACE_PERIOD="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --max-context-len) MAX_CONTEXT_LEN="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "Unknown arg: $1" >&2; usage ;;
  esac
done

if [[ -z "$OUT_DIR" ]]; then
  echo "ERROR: --out-dir is required" >&2
  usage
fi
if [[ -e "$OUT_DIR/profile_export.jsonl" ]]; then
  echo "ERROR: $OUT_DIR/profile_export.jsonl already exists; pass a fresh --out-dir" >&2
  exit 1
fi

if [[ -z "$DURATION" ]]; then
  if [[ "$PROFILE" == "dev" ]]; then
    DURATION=300
  elif [[ "$MODE" == "fixed" ]]; then
    DURATION=900
  else
    DURATION=1800
  fi
fi

if [[ -z "$WARMUP_DURATION" ]]; then
  if [[ "$MODE" == "fixed" ]]; then
    WARMUP_DURATION=30
  else
    WARMUP_DURATION=0
  fi
fi

source /home/daixu/agentx/activate-agentx.sh

# Strictly keep all mmap caches, HF symlinks, and run files on /nvme1 (NEVER /!)
export HF_HOME="$SCRIPT_DIR/hf_home"
mkdir -p "$HF_HOME/hub"
[[ -e "$HF_HOME/datasets" ]] || ln -sfn /home/daixu/agentx/.cache/huggingface/datasets "$HF_HOME/datasets"
for _x in /home/daixu/agentx/.cache/huggingface/hub/*; do
  [[ -e "$HF_HOME/hub/$(basename "$_x")" ]] || ln -sfn "$_x" "$HF_HOME/hub/$(basename "$_x")"
done
[[ -e "$HF_HOME/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214" ]] || \
  ln -sfn /mnt/shared-storage-user/gpfs2-shared-public/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214 \
          "$HF_HOME/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export AIPERF_DATASET_MMAP_CACHE_DIR="$SCRIPT_DIR/aiperf_mmap_cache"
export AIPERF_DATASET_MMAP_BASE_PATH="$SCRIPT_DIR/aiperf_mmap_runs"
export NO_PROXY='*'
export no_proxy='*'
mkdir -p "$AIPERF_DATASET_MMAP_CACHE_DIR" "$AIPERF_DATASET_MMAP_BASE_PATH" "$OUT_DIR"

if [[ -z "$MODEL" ]]; then
  MODEL="$(python3 -c "import json,urllib.request; d=json.loads(urllib.request.urlopen('${URL%/}/v1/models', timeout=15).read()); print(d['data'][0]['id'])")"
fi

CMD=(
  aiperf profile
  --scenario inferencex-agentx-mvp
  --url "$URL"
  --model "$MODEL"
  --tokenizer "$TOKENIZER"
  --endpoint-type chat
  --public-dataset semianalysis_cc_traces_weka_062126_256k
  --max-context-length "$MAX_CONTEXT_LEN"
  --concurrency "$CONCURRENCY"
  --benchmark-duration "$DURATION"
  --benchmark-grace-period "$GRACE_PERIOD"
  --streaming
  --use-server-token-count
  --goodput "time_to_first_token:3000 output_token_throughput_per_user:40"
  --random-seed "$SEED"
  --ui simple
  --artifact-dir "$OUT_DIR"
)

if [[ -n "$TOKENIZER_REVISION" ]]; then
  CMD+=(--tokenizer-revision "$TOKENIZER_REVISION")
fi

for ei in "${EXTRA_INPUTS[@]}"; do
  CMD+=(--extra-inputs "$ei")
done

if [[ -n "$METRICS_URL" ]]; then
  CMD+=(--server-metrics "$METRICS_URL")
fi

if [[ "$MODE" == "fixed" ]]; then
  CMD+=(--unsafe-override --ignore-trace-delays --no-fixed-schedule)
  if [[ "$WARMUP_DURATION" -gt 0 ]]; then
    CMD+=(--warmup-duration "$WARMUP_DURATION")
  fi
elif [[ "$MODE" == "standard" ]]; then
  if [[ "$DURATION" -lt 900 ]]; then
    CMD+=(--unsafe-override)
  fi
  if [[ "$WARMUP_DURATION" -gt 0 ]]; then
    CMD+=(--warmup-duration "$WARMUP_DURATION")
  else
    CMD+=(--warmup-request-count 1)
  fi
else
  echo "ERROR: invalid --mode '$MODE' (expected fixed or standard)" >&2
  exit 2
fi

echo "[agentx] mode=$MODE profile=$PROFILE C=$CONCURRENCY dur=${DURATION}s warmup=${WARMUP_DURATION}s grace=${GRACE_PERIOD}s"
echo "[agentx] url=$URL model=$MODEL out=$OUT_DIR"
printf '[agentx] cmd:'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}" 2>&1 | tee "$OUT_DIR/aiperf.log"
python3 "$SCRIPT_DIR/score_agentx.py" "$OUT_DIR" "$HF_HOME" 2>&1 | tee -a "$OUT_DIR/aiperf.log"
