#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/../../venv"

SERVE_HOST="${HOST:-127.0.0.1}"
SERVE_PORT="${PORT:-8000}"
MODEL_PATH="${MODEL_PATH:-}"
HF_REPO_ID="${HF_REPO_ID:-philbert440/Qwen4-35B-A3B-AWQ}"
TP_SIZE="${TP_SIZE:-2}"

# 2x A100 40GB = 80GB total VRAM (SM80, no native FP8 or NVFP4).
# - 4-bit AWQ/GPTQ checkpoint (~18-22 GB weights) leaves ample VRAM across
#   2 GPUs for activations, MTP-3 draft heads, and BF16 KV cache.
# - 30 Gated DeltaNet layers keep a fixed-size state; only the 10 QSA layers
#   scale KV memory with sequence length.
# - ~20.5 GB N-gram table resides in host RAM (keep >= 32 GB free host RAM).
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
DEFAULT_MODEL="${ROOT_DIR}/models/Qwen4-35B-A3B-AWQ"

usage() {
  cat <<EOF
Usage: $(basename "${BASH_SOURCE[0]}") [MODEL_PATH] [OPTIONS]
Target Architecture: 2x NVIDIA A100 40GB (80GB total VRAM, SM80 - no FP8/NVFP4)

Notes:
- A100 (SM80) lacks native FP8 and NVFP4 support; use an AWQ/GPTQ 4-bit
  checkpoint (verified free of FP8 layers) with BF16 KV cache.
- Context defaults to ${MAX_MODEL_LEN} tokens for 2x 40GB GPUs; adjust via
  --max-len or MAX_MODEL_LEN as needed.
- Keeps MTP-3 speculative decoding enabled.
- ~20.5 GB N-gram table resides in host RAM (ensure >= 32 GB free RAM).

Options:
  --model PATH        Local model directory (default: ${DEFAULT_MODEL})
  --repo ORG/REPO     Hugging Face repo ID (default: ${HF_REPO_ID})
  --host HOST         Host/interface (default: ${SERVE_HOST})
  --port PORT         Port to listen on (default: ${SERVE_PORT})
  --tp N              Tensor-parallel size (default: ${TP_SIZE})
  --max-len N         Max model context length (default: ${MAX_MODEL_LEN})
  --gpu-util RATIO    GPU memory utilization 0.1-0.98 (default: ${GPU_MEM_UTIL})
  -h, --help          Show this help message

Environment:
  MODEL_PATH, HF_REPO_ID, HOST, PORT, TP_SIZE, MAX_MODEL_LEN, GPU_MEM_UTIL, CUDA_VISIBLE_DEVICES
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)      MODEL_PATH="$2"; shift 2 ;;
    --model=*)    MODEL_PATH="${1#*=}"; shift ;;
    --repo)       HF_REPO_ID="$2"; shift 2 ;;
    --repo=*)     HF_REPO_ID="${1#*=}"; shift ;;
    --host)       SERVE_HOST="$2"; shift 2 ;;
    --host=*)     SERVE_HOST="${1#*=}"; shift ;;
    --port)       SERVE_PORT="$2"; shift 2 ;;
    --port=*)     SERVE_PORT="${1#*=}"; shift ;;
    --tp)         TP_SIZE="$2"; shift 2 ;;
    --tp=*)       TP_SIZE="${1#*=}"; shift ;;
    --max-len)    MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-len=*)  MAX_MODEL_LEN="${1#*=}"; shift ;;
    --gpu-util)   GPU_MEM_UTIL="$2"; shift 2 ;;
    --gpu-util=*) GPU_MEM_UTIL="${1#*=}"; shift ;;
    -h|--help)    usage; exit 0 ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -z "${MODEL_PATH}" ]]; then
        MODEL_PATH="$1"
      else
        echo "Unexpected argument: $1" >&2
        usage >&2
        exit 1
      fi
      shift
      ;;
  esac
done

MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL}"

if [[ -f "${VENV_DIR}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
else
  echo "Virtual environment not found at ${VENV_DIR}" >&2
  exit 1
fi

resolve_repo_id() {
  local path_or_repo="$1"
  if [[ -n "${HF_REPO_ID}" ]]; then
    echo "${HF_REPO_ID}"
    return 0
  fi
  local models_prefix="${ROOT_DIR}/models/"
  if [[ "${path_or_repo}" == "${models_prefix}"* ]]; then
    local base
    base="$(basename "${path_or_repo}")"
    echo "${base/__//}"
  else
    echo "${path_or_repo}"
  fi
}

ensure_model_local() {
  local model_path="$1"
  local repo_id
  repo_id="$(resolve_repo_id "${model_path}")"

  if [[ -f "${model_path}/config.json" ]]; then
    echo "[AUTO-DOWNLOAD][OK] Verified local model files at ${model_path}"
    return 0
  fi

  if [[ "${repo_id}" != */* ]]; then
    echo "[AUTO-DOWNLOAD][ERROR] Invalid repo ID '${repo_id}'. Pass --repo owner/repo." >&2
    return 1
  fi

  echo "[AUTO-DOWNLOAD] Model not found at '${model_path}' (repo: ${repo_id})."
  mkdir -p "${model_path}"

  if python3 - "${repo_id}" "${model_path}" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
print(f"[*] Materializing '{repo_id}' into '{local_dir}' (public access, reuses HF cache when available)...")
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    ignore_patterns=["*.msgpack", "*.h5"],
    token=False,
)
PY
  then
    if [[ -f "${model_path}/config.json" ]]; then
      echo "[AUTO-DOWNLOAD][OK] Model materialized at ${model_path}"
      return 0
    fi
  else
    echo "[AUTO-DOWNLOAD][WARN] snapshot_download failed; attempting offline cache salvage..." >&2
  fi

  local hf_home="${HF_HOME:-${HOME}/.cache/huggingface}"
  local cache_dir="${hf_home}/hub/models--${repo_id//\//--}"
  local snapshot_dir=""
  if [[ -d "${cache_dir}/snapshots" ]]; then
    snapshot_dir="$(find "${cache_dir}/snapshots" -mindepth 1 -maxdepth 1 -type d | head -n 1 || true)"
  fi

  if [[ -n "${snapshot_dir}" && -d "${snapshot_dir}" ]]; then
    echo "[AUTO-DOWNLOAD] Salvaging cache snapshot: ${snapshot_dir}"
    if cp -a -L "${snapshot_dir}/." "${model_path}/"; then
      if [[ -f "${model_path}/config.json" ]]; then
        echo "[AUTO-DOWNLOAD][OK] Salvaged model into ${model_path}"
        return 0
      fi
    fi
  fi

  echo "[AUTO-DOWNLOAD][ERROR] Unable to obtain model at ${model_path}" >&2
  return 1
}

if ! ensure_model_local "${MODEL_PATH}"; then
  exit 1
fi

# Default to first two GPUs for 2x A100 40GB setups.
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  if [[ "${TP_SIZE}" -eq 2 ]]; then
    export CUDA_VISIBLE_DEVICES="0,1"
  else
    devs="$(seq -s, 0 $((TP_SIZE - 1)))"
    export CUDA_VISIBLE_DEVICES="${devs}"
  fi
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export FLASHINFER_DISABLE_VERSION_CHECK=1
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

echo "============================================================"
echo " ▶️ vLLM Launcher: Qwen4-35B-A3B (2x A100 40GB SM80)"
echo " Target Arch: 2x A100 40GB / 80GB total (TP=${TP_SIZE})"
echo " KV Cache:    BF16 (no NVFP4 / no FP8 on SM80)"
echo " Context:     ${MAX_MODEL_LEN} tokens | GPU Util: ${GPU_MEM_UTIL}"
echo " Speculate:   MTP-3"
echo " Model:       ${MODEL_PATH}"
echo " Repo:        ${HF_REPO_ID}"
echo " Endpoint:    ${SERVE_HOST}:${SERVE_PORT}"
echo "============================================================"

if [[ -r /proc/meminfo ]]; then
  avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
  if [[ -n "${avail_kb}" ]]; then
    avail_gb=$((avail_kb / 1024 / 1024))
    echo "[PRE-FLIGHT] Host available RAM: ${avail_gb} GB"
    if [[ "${avail_gb}" -lt 28 ]]; then
      echo "[PRE-FLIGHT][WARN] Less than 28 GB free RAM; N-gram table (~20.5 GB) may pressure host memory." >&2
    fi
  fi
fi

echo "[PRE-FLIGHT] Verifying GPUs for TP=${TP_SIZE}..."
python3 - "${TP_SIZE}" <<'EOF'
import sys
import torch

tp = int(sys.argv[1])
if not torch.cuda.is_available():
    print("[PRE-FLIGHT][ERROR] No CUDA device detected.")
    sys.exit(1)

count = torch.cuda.device_count()
if count < tp:
    print(f"[PRE-FLIGHT][ERROR] Expected {tp} GPUs, but torch detected only {count}.")
    sys.exit(1)

for i in range(tp):
    props = torch.cuda.get_device_properties(i)
    free_bytes, total_bytes = torch.cuda.mem_get_info(i)
    free_gb = free_bytes / (1024**3)
    total_gb = total_bytes / (1024**3)
    print(f"  - GPU {i} ({props.name}, SM {props.major}.{props.minor}): {free_gb:.2f} / {total_gb:.2f} GB free")
    if total_gb < 35:
        print(f"    [WARN] GPU {i} has {total_gb:.1f} GB VRAM; profile tuned for 40 GB cards.")
EOF

echo "[PRE-FLIGHT] Clearing CUDA memory caches..."
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true

# On SM80:
# - BF16 KV cache (NVFP4 and FP8 are unsupported).
# - Disable custom all-reduce for TP>1 stability on SM80; rely on NCCL.
# - Keep MTP-3 speculative decoding enabled.
exec vllm serve "${MODEL_PATH}" \
  --host "${SERVE_HOST}" \
  --port "${SERVE_PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --disable-custom-all-reduce \
  --trust-remote-code \
  --enable-prefix-caching \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --kv-cache-dtype bfloat16 \
  --dtype auto \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --language-model-only \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
