#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/../../venv"

SERVE_HOST="${HOST:-127.0.0.1}"
SERVE_PORT="${PORT:-8000}"
MODEL_PATH=""
DEFAULT_REPO_ID="bowmanslayer/Qwen4-35B-A3B-W4A16"
REPO_ID="${HF_REPO_ID:-$DEFAULT_REPO_ID}"
DEFAULT_MODEL="${ROOT_DIR}/models/bowmanslayer__Qwen4-35B-A3B-W4A16"

usage() {
  cat <<EOF
Usage: $(basename "${BASH_SOURCE[0]}") [MODEL_PATH] [OPTIONS]
Tested Architecture: 2x A100 (40GB) - Frees GPUs 2 and 3 for other workloads

Options:
  --host HOST        Host/interface (default: ${SERVE_HOST})
  --port PORT        Port to listen on (default: ${SERVE_PORT})
  --repo-id REPO     Hugging Face repo ID to download if MODEL_PATH is missing
                     (default: ${DEFAULT_REPO_ID})
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)      SERVE_HOST="$2"; shift 2 ;;
    --host=*)    SERVE_HOST="${1#*=}"; shift ;;
    --port)      SERVE_PORT="$2"; shift 2 ;;
    --port=*)    SERVE_PORT="${1#*=}"; shift ;;
    --repo-id)   REPO_ID="$2"; shift 2 ;;
    --repo-id=*) REPO_ID="${1#*=}"; shift ;;
    -h|--help)   usage; exit 0 ;;
    -*)          echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    *)
      if [[ -z "${MODEL_PATH}" ]]; then MODEL_PATH="$1"; else
        echo "Unexpected argument: $1" >&2; usage >&2; exit 1
      fi
      shift
      ;;
  esac
done

MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL}"

if [[ -f "${VENV_DIR}/bin/activate" ]]; then source "${VENV_DIR}/bin/activate"; else
  echo "Virtual environment not found at ${VENV_DIR}" >&2; exit 1
fi

# Download the model if the local directory or config.json does not exist
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "[PRE-FLIGHT] Model not found at ${MODEL_PATH}."
  echo "[PRE-FLIGHT] Downloading ${REPO_ID} from Hugging Face (~45.7 GB)..."
  mkdir -p "${MODEL_PATH}"

  if command -v hf >/dev/null 2>&1; then
    hf download "${REPO_ID}" --local-dir "${MODEL_PATH}"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${REPO_ID}" --local-dir "${MODEL_PATH}"
  else
    python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='${REPO_ID}', local_dir='${MODEL_PATH}')"
  fi

  if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
    echo "[PRE-FLIGHT][ERROR] Download failed or config.json missing in ${MODEL_PATH}" >&2
    exit 1
  fi
  echo "[PRE-FLIGHT][OK] Download complete."
fi

# Lock vLLM to GPUs 0 and 1 (leaving GPU 2 available and GPU 3 dedicated to Image Editing)
export CUDA_VISIBLE_DEVICES="0,1"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export FLASHINFER_DISABLE_VERSION_CHECK=1

echo "============================================================"
echo " ▶️ vLLM High-Throughput Launcher: Qwen4-35B-A3B (W4A16)"
echo " Target Arch: 2x A100 40GB (TP2 + EP on GPUs 0,1)"
echo " Model:       ${MODEL_PATH}"
echo " Endpoint:    ${SERVE_HOST}:${SERVE_PORT}"
echo "============================================================"

echo "[PRE-FLIGHT] Checking GPU memory availability on physical GPUs 0,1..."
GPU_MEM_FREE_0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d '[:space:]')
GPU_MEM_FREE_1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1 | tr -d '[:space:]')

if [[ -z "${GPU_MEM_FREE_0}" || -z "${GPU_MEM_FREE_1}" ]]; then
  echo "[PRE-FLIGHT][WARN] Could not query free memory for GPUs 0,1. Proceeding anyway."
elif [[ "${GPU_MEM_FREE_0}" -lt 15360 || "${GPU_MEM_FREE_1}" -lt 15360 ]]; then
  echo "[PRE-FLIGHT][ERROR] Insufficient free memory on target GPUs."
  echo "                 GPU 0: ${GPU_MEM_FREE_0}MiB free / GPU 1: ${GPU_MEM_FREE_1}MiB free"
  echo "                 At least 15360MiB is required per GPU."
  exit 1
else
  echo "[PRE-FLIGHT][OK] GPU 0: ${GPU_MEM_FREE_0}MiB free | GPU 1: ${GPU_MEM_FREE_1}MiB free"
fi

echo "[PRE-FLIGHT] Clearing PyTorch distributed and CUDA cache..."
python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true

exec vllm serve "${MODEL_PATH}" \
  --host "${SERVE_HOST}" \
  --port "${SERVE_PORT}" \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --enable-expert-parallel \
  --disable-custom-all-reduce \
  --max-model-len 262144 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype auto \
  --enable-prefix-caching \
  --trust-remote-code \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --reasoning-parser qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --default-chat-template-kwargs '{"reasoning_effort": "none"}' \
  --limit-mm-per-prompt '{"image": 4}'