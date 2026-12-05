
#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/../../venv"

SERVE_HOST="${HOST:-127.0.0.1}"
SERVE_PORT="${PORT:-8000}"
MODEL_PATH=""
TP_SIZE="${TP_SIZE:-2}"
# A100 (SM80) cannot use an NVFP4 KV cache, so we store the KV cache in BF16
# and cap the context to keep it resident. The 30 Gated DeltaNet layers hold a
# fixed-size state regardless, so only the 10 QSA layers consume KV memory.
# A 2x 80GB node fits a smaller working set than the 4x variant, so the
# default cap is a little lower.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
DEFAULT_MODEL="${ROOT_DIR}/models/Qwen__Qwen4-35B-A3B-FP8"

usage() {
  cat <<EOF
Usage: $(basename "${BASH_SOURCE[0]}") [MODEL_PATH] [OPTIONS]
Target Architecture: 2x NVIDIA A100 (80GB) - SM80 fallback

Notes:
  A100 is SM80 and does NOT support the NVFP4 KV cache that this model is
  trained for. This launcher therefore:
    * keeps the checkpoint's native FP8 weights (no extra GPU quantization),
    * stores the KV cache in BF16 instead of NVFP4,
    * caps the context at ${MAX_MODEL_LEN} tokens to fit memory,
    * still enables MTP-3 speculative decoding.
  The 20.5 GB N-gram table stays in pinned host memory.

  For full 1M-token context on NVFP4 KV, use a Hopper/Blackwell script.

Options:
  --host HOST         Host/interface (default: ${SERVE_HOST})
  --port PORT         Port to listen on (default: ${SERVE_PORT})
  --tp N              Tensor-parallel size (default: ${TP_SIZE})
  -h, --help          Show this help message

Environment:
  MAX_MODEL_LEN       Max context length (default: ${MAX_MODEL_LEN})
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)   SERVE_HOST="$2"; shift 2 ;;
    --host=*) SERVE_HOST="${1#*=}"; shift ;;
    --port)   SERVE_PORT="$2"; shift 2 ;;
    --port=*) SERVE_PORT="${1#*=}"; shift ;;
    --tp)     TP_SIZE="$2"; shift 2 ;;
    --tp=*)   TP_SIZE="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    -*)        echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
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

resolve_repo_id() {
  local path_or_repo="$1"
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

  echo "[AUTO-DOWNLOAD] Model not found at '${model_path}' (repo: ${repo_id})."
  mkdir -p "${model_path}"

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

# Expose the two A100s. The model repository is the FP8 checkpoint; it loads
# its native FP8 weights. Only the KV cache dtype changes (BF16 vs NVFP4).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export FLASHINFER_DISABLE_VERSION_CHECK=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600

echo "============================================================"
echo " ▶️ vLLM Launcher: Qwen4-35B-A3B (2x A100 SM80 fallback)"
echo " Target Arch: 2x A100 80GB (Tensor Parallel: ${TP_SIZE})"
echo " Precision:   FP8 weights / BF16 KV cache (no NVFP4 on SM80)"
echo " Context:     ${MAX_MODEL_LEN} tokens (capped; A100 cannot hold 1M in BF16 KV)"
echo " Speculate:   MTP-3"
echo " Model:       ${MODEL_PATH}"
echo " Endpoint:    ${SERVE_HOST}:${SERVE_PORT}"
echo "============================================================"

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
    free_mem = torch.cuda.mem_get_info(i)[0] / (1024**3)
    print(f"  - GPU {i}: {free_mem:.2f} GB free VRAM")
EOF

echo "[PRE-FLIGHT] Clearing CUDA memory caches..."
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true

# On SM80 we use a BF16 KV cache instead of NVFP4, cap the context, and drop the
# FP8 indexer-KV dtype (tied to the NVFP4 sparse-attention path). MTP-3 stays.
# The custom all-reduce kernel is unstable on SM80 at TP>1, so we disable it and
# fall back to NCCL for the two-GPU tensor-parallel run.
exec vllm serve "${MODEL_PATH}" \
  --host "${SERVE_HOST}" \
  --port "${SERVE_PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --disable-custom-all-reduce \
  --trust-remote-code \
  --enable-prefix-caching \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype bfloat16 \
  --dtype bfloat16 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
