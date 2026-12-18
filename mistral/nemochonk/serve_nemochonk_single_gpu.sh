
#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/../../venv"

SERVE_HOST="${HOST:-127.0.0.1}"
SERVE_PORT="${PORT:-8000}"
MODEL_PATH=""
DOWNLOAD_ONLY=false

# Official Hugging Face repository and local target directory
DEFAULT_MODEL="${ROOT_DIR}/models/mistralai__NemoChonk-Flash-422B-A24B-Preview"
DEFAULT_REPO_ID="mistralai/NemoChonk-Flash-422B-A24B-Preview"

usage() {
  cat <<EOF
Usage: $(basename "${BASH_SOURCE[0]}") [MODEL_PATH] [OPTIONS]
Target Architecture: Single GPU (>= 80GB VRAM, e.g. H100 / H200) - Quantized MoE Inference

Model: Mistral MoE - 422B total / 24B active parameters (A24B)

NOTE: 422B total parameters require a quantized checkpoint (FP8 / NVFP4) to fit
      on a single >= 80GB GPU. Pass a quantized MODEL_PATH or set QUANTIZATION.

Options:
  --host HOST         Host/interface (default: ${SERVE_HOST})
  --port PORT         Port to listen on (default: ${SERVE_PORT})
  -d, --download-only Only download/materialize the model and exit without running vLLM
  -h, --help          Show this help message

Environment:
  QUANTIZATION        vLLM --quantization value (default: nvfp4)
  MAX_MODEL_LEN       Max context length (default: 128000)
  GPU_MEM_UTIL        GPU memory utilization (default: 0.92)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)   SERVE_HOST="$2"; shift 2 ;;
    --host=*) SERVE_HOST="${1#*=}"; shift ;;
    --port)   SERVE_PORT="$2"; shift 2 ;;
    --port=*) SERVE_PORT="${1#*=}"; shift ;;
    -d|--download-only) DOWNLOAD_ONLY=true; shift ;;
    -h|--help) usage; exit 0 ;;
    -*)       echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    *)
      if [[ -z "${MODEL_PATH}" ]]; then MODEL_PATH="$1"; else
        echo "Unexpected argument: $1" >&2; usage >&2; exit 1
      fi
      shift
      ;;
  esac
done

MODEL_PATH="${MODEL_PATH:-$DEFAULT_MODEL}"
QUANTIZATION="${QUANTIZATION:-nvfp4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-128000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"

if [[ -f "${VENV_DIR}/bin/activate" ]]; then
  source "${VENV_DIR}/bin/activate"
else
  echo "Virtual environment not found at ${VENV_DIR}" >&2; exit 1
fi

# Derive the HF repo id from a local models/<org>__<repo> path, or pass through.
resolve_repo_id() {
  local path_or_repo="$1"
  local models_prefix="${ROOT_DIR}/models/"
  if [[ "${path_or_repo}" == "${models_prefix}"* ]]; then
    local base
    base="$(basename "${path_or_repo}")"
    echo "${base//__//}"
  else
    echo "${path_or_repo}"
  fi
}

# Ensure the model lives at MODEL_PATH (flat layout, config.json at root).
# 1) Already present -> no-op.
# 2) HF cache snapshot exists -> materialize via snapshot_download(local_dir=...)
#    (hardlinks from cache, no network) with cp -a -L fallback for offline salvage.
# 3) Otherwise -> download straight into MODEL_PATH.
ensure_model_local() {
  local model_path="$1"
  local repo_id
  repo_id="$(resolve_repo_id "${model_path}")"

  if [[ -f "${model_path}/config.json" ]]; then
    echo "[AUTO-DOWNLOAD][OK] Verified local model files at ${model_path}"
    return 0
  fi

  echo "[AUTO-DOWNLOAD] Model not found at '${model_path}' (repo: ${repo_id})."
  mkdir -p "${model_path}"

  # Primary path: snapshot_download with local_dir -> flat layout, reuses cache blobs.
  if python3 - "${repo_id}" "${model_path}" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
print(f"[*] Materializing '{repo_id}' into '{local_dir}' (reuses HF cache when available)...")
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    ignore_patterns=["*.msgpack", "*.h5"],
    resume_download=True,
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

  # Fallback: salvage an existing HF cache snapshot by dereferencing symlinks.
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
        echo "[AUTO-DOWNLOAD] Old cache dir can be removed: ${cache_dir}"
        return 0
      fi
    fi
    echo "[AUTO-DOWNLOAD][ERROR] Salvage copy did not produce config.json" >&2
  fi

  echo "[AUTO-DOWNLOAD][ERROR] Unable to obtain model at ${model_path}" >&2
  return 1
}

if ! ensure_model_local "${MODEL_PATH}"; then
  exit 1
fi

if [[ "${DOWNLOAD_ONLY}" == true ]]; then
  echo "[DOWNLOAD-ONLY] Model is fully verified at ${MODEL_PATH}. Exiting."
  exit 0
fi

# Single-GPU runtime environment locks
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export FLASHINFER_DISABLE_VERSION_CHECK=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "============================================================"
echo " ▶️ vLLM Single-GPU Launcher: NemoChonk-Flash-422B-A24B-Preview"
echo " Target Arch: 1x >= 80GB GPU (no tensor parallelism)"
echo " Quantization: ${QUANTIZATION}"
echo " Model:       ${MODEL_PATH}"
echo " Endpoint:    ${SERVE_HOST}:${SERVE_PORT}"
echo "============================================================"

echo "[PRE-FLIGHT] Verifying single-GPU memory..."
python3 - <<EOF
import torch
if not torch.cuda.is_available():
    print("[ERROR] No CUDA device available.")
    exit(1)
free_mem = torch.cuda.mem_get_info(0)[0] / (1024**3)
print(f"  - GPU 0: {free_mem:.2f} GB free VRAM")
EOF

echo "[PRE-FLIGHT] Clearing CUDA memory caches..."
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true

exec vllm serve "${MODEL_PATH}" \
  --host "${SERVE_HOST}" \
  --port "${SERVE_PORT}" \
  --quantization "${QUANTIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs 64 \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --enable-prefix-caching \
  --tool-call-parser mistral \
  --reasoning-parser mistral \
  --enable-auto-tool-choice \
  --trust-remote-code
