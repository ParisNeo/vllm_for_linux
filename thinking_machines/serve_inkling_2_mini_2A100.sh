
#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${ROOT_DIR}/../venv"

SERVE_HOST="${HOST:-127.0.0.1}"
SERVE_PORT="${PORT:-8000}"
MODEL_PATH=""
TENSOR_PARALLEL_SIZE=""
FORCE_UNSUPPORTED=0
UPGRADE_ONLY=0
# Feature toggles (env-overridable) for the reasoning / tool-call parsers.
# These off-by-default switches exist because on vLLM < 0.35.0 the parsers
# interact badly with the Inkling chat template and, combined with a wrong
# reasoning_effort default, can cause degenerate text repetition. On a full
# 0.35.0+ build they can be re-enabled.
ENABLE_REASONING="${ENABLE_REASONING:-0}"
ENABLE_TOOL_CALLING="${ENABLE_TOOL_CALLING:-0}"
# Anti-repetition sampling defaults. Without these, a bad parser or a stalled
# stop-token path can loop the same sentence forever. All env-overridable.
REPETITION_PENALTY="${REPETITION_PENALTY:-1.05}"
MIN_P="${MIN_P:-0.02}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.95}"
# Inkling 2 Mini is a reasoning model whose chat template injects a
# `reasoning_effort` system instruction. The template default (high ≈ 0.9)
# makes the model deliberate in long internal loops, which is the primary
# cause of the observed infinite repetition. "low" curbs that. Set to "skip"
# to omit the kwarg entirely (e.g. if a given chat template rejects it).
REASONING_EFFORT="${REASONING_EFFORT:-low}"
# Third-party plugin auto-loading is DISABLED by default. Inkling 2 Mini is
# plain text chat and does not need vllm-omni. vllm-omni monkey-patches vLLM
# internals and, when it drifts from the installed nightly, its import raises
# (e.g. cumem.unmap_and_release) and floods startup. Set ENABLE_VLLM_PLUGINS=1
# to opt back in if you actually need omni features.
ENABLE_VLLM_PLUGINS="${ENABLE_VLLM_PLUGINS:-0}"
DEFAULT_MODEL="${ROOT_DIR}/models/thinkingmachines__Inkling-2-Mini"

usage() {
  cat <<EOF
Usage: $(basename "${BASH_SOURCE[0]}") [MODEL_PATH] [OPTIONS]
Target Architecture: 2x NVIDIA A100 (80GB)

Notes:
  Inkling 2 Mini requires vLLM >= 0.35.0 (nightly). On older builds the model
  falls back to the generic Transformers multimodal backend which cannot load
  the NVFP4-quantized checkpoint correctly (see sink_proj assertion).

Parser defaults (on vLLM < 0.35.0 the scaffold is unstable):
  ENABLE_REASONING=0  ENABLE_TOOL_CALLING=0
  Set to 1 to re-enable --reasoning-parser/--tool-call-parser inkling.
Reasoning effort is trimmed via the chat template to curb repetition loops:
  REASONING_EFFORT=${REASONING_EFFORT}  (set to "skip" to omit)
Sampling defaults are written to a generation-config JSON and passed via
--generation-config (vllm serve has no sampling CLI flags). Env-overridable:
  REPETITION_PENALTY=${REPETITION_PENALTY} MIN_P=${MIN_P} TEMPERATURE=${TEMPERATURE} TOP_P=${TOP_P}
Third-party vLLM plugins (e.g. vllm-omni) are DISABLED by default for this
model (a drifted plugin breaks against newer nightlies). Set
ENABLE_VLLM_PLUGINS=1 to opt back in if you need omni features.

Options:
  --host HOST         Host/interface (default: ${SERVE_HOST})
  --port PORT         Port to listen on (default: ${SERVE_PORT})
  --tp N              Force tensor-parallel size (1 or 2; default: auto)
  --force             Bypass the vLLM >= 0.35.0 precondition (dangerous)
  --upgrade           Upgrade vLLM to the nightly wheel and exit
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)   SERVE_HOST="$2"; shift 2 ;;
    --host=*) SERVE_HOST="${1#*=}"; shift ;;
    --port)   SERVE_PORT="$2"; shift 2 ;;
    --port=*) SERVE_PORT="${1#*=}"; shift ;;
    --tp)     TENSOR_PARALLEL_SIZE="$2"; shift 2 ;;
    --tp=*)   TENSOR_PARALLEL_SIZE="${1#*=}"; shift ;;
    --force)  FORCE_UNSUPPORTED=1; shift ;;
    --upgrade) UPGRADE_ONLY=1; shift ;;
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

if [[ -f "${VENV_DIR}/bin/activate" ]]; then
  source "${VENV_DIR}/bin/activate"
else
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

if [[ "${UPGRADE_ONLY}" -eq 1 ]]; then
  echo "[UPGRADE] Installing vLLM nightly in the current virtual environment..."
  python3 -m pip install -U vllm --torch-backend=auto \
    --extra-index-url https://wheels.vllm.ai/nightly
  # vllm-omni is a plugin that monkey-patches vLLM internals. Tracking main
  # keeps the plugin aligned with the nightly API; --no-deps avoids pulling a
  # second vLLM copy.
  echo "[UPGRADE] Refreshing vllm-omni to main (aligned with nightly)..."
  python3 -m pip install -U --no-deps \
    "git+https://github.com/vllm-project/vllm-omni.git@main" \
    || echo "[UPGRADE][WARN] vllm-omni refresh failed; the plugin may fail to load." >&2
  echo "[UPGRADE] Done. Re-run without --upgrade to serve."
  exit 0
fi

if ! ensure_model_local "${MODEL_PATH}"; then
  exit 1
fi

# Expose both A100s. Actual usage depends on the resolved TP size below; TP=1
# keeps GPU 1 idle but preserves flexibility to force --tp 2 on nightly.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export FLASHINFER_DISABLE_VERSION_CHECK=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600

# Skip vLLM third-party plugin auto-loading unless explicitly requested. Inkling
# 2 Mini does not require vllm-omni; disabling plugins avoids startup noise and
# failures when an installed plugin's internals drift from the vLLM nightly API.
if [[ "${ENABLE_VLLM_PLUGINS}" != "1" ]]; then
  export VLLM_PLUGINS=""
  echo "[PRE-FLIGHT] vLLM third-party plugins disabled (set ENABLE_VLLM_PLUGINS=1 to enable)."
fi

echo "============================================================"
echo " ▶️ vLLM Cluster Launcher: Inkling 2 Mini (2x A100)"
echo " Target Arch: 2x A100 80GB (TP: auto, see pre-flight output)"
echo " Precision:   BF16 KV cache / BF16 expert activations (SM80)"
echo " Speculate:   DSpark (enabled if checkpoint declares draft token)"
echo " Model:       ${MODEL_PATH}"
echo " Endpoint:    ${SERVE_HOST}:${SERVE_PORT}"
echo "============================================================"

echo "[PRE-FLIGHT] Verifying aggregate memory across 2x A100..."
python3 - <<EOF
import torch
if torch.cuda.device_count() < 2:
    print(f"[ERROR] Expected 2 GPUs, but torch detected only {torch.cuda.device_count()}.")
    exit(1)
for i in range(2):
    free_mem = torch.cuda.mem_get_info(i)[0] / (1024**3)
    print(f"  - GPU {i}: {free_mem:.2f} GB free VRAM")
EOF

echo "[PRE-FLIGHT] Clearing CUDA memory caches..."
python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true

# --- vLLM version gate -------------------------------------------------------
# Inkling 2 Mini requires a vLLM build that ships the native Inkling model
# implementation (recipe: vLLM >= 0.35.0 / nightly). Confirmed-broken are the
# *tagged stable* releases (0.32.x, 0.34.x) — they fall back to the generic
# TransformersMultiModalMoE path, which cannot load this NVFP4 checkpoint:
#   * sink_proj is created at packed 4-bit width (uint8, 2304/2 = 1152) while
#     the checkpoint holds the BF16 width -> load-time AssertionError;
#   * Inkling2Processor lacks `_get_num_multimodal_tokens`, breaking vision.
# Nightly/dev builds are versioned under the 0.34.x line but ship features
# ahead of the published tag, so we cannot reject them on version alone. We
# classify the running build as one of:
#   supported  -> nominal tag >= 0.35.0
#   nightly    -> dev/nightly build (".devNNN" or local "+g<sha>" suffix)
#   stable_old -> a plain tagged release < 0.35.0 (known broken)
# `stable_old` hard-aborts; `nightly` warns and proceeds so the user can test
# whether *this* nightly already carries the Inkling implementation.
VLLM_VERSION="$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo 'unknown')"
echo "[PRE-FLIGHT] Detected vLLM ${VLLM_VERSION}"

MM_ARGS=()
VLLM_CLASS="unknown"

if [[ "${VLLM_VERSION}" != "unknown" ]]; then
  VLLM_CLASS="$(python3 - "${VLLM_VERSION}" <<'PY'
import sys
raw = sys.argv[1]
base = raw.split("+")[0]

def ver_tuple(text):
    parts = text.split(".")
    nums = []
    for token in parts[:3]:
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        nums.append(int(digits) if digits else 0)
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)

try:
    from packaging.version import Version
    ge_035 = Version(base) >= Version("0.35.0")
except Exception:
    ge_035 = ver_tuple(base) >= (0, 35, 0)

is_nightly = ("+g" in raw) or (".dev" in base)
if ge_035:
    print("supported")
elif is_nightly:
    print("nightly")
else:
    print("stable_old")
PY
)"
fi

case "${VLLM_CLASS}" in
  supported)
    echo "[PRE-FLIGHT] vLLM >= 0.35.0 — native Inkling 2 Mini implementation + vision enabled."
    ;;
  nightly)
    echo "[PRE-FLIGHT][INFO] vLLM ${VLLM_VERSION} is a nightly/dev build below the 0.35.0"
    echo "                   tag. Attempting to serve natively; if model load fails"
    echo "                   with the sink_proj assertion, this nightly lacks the"
    echo "                   Inkling implementation yet."
    echo "[PRE-FLIGHT][INFO] Vision stays disabled on <0.35.0 nightly to avoid the"
    echo "                   Inkling2Processor._get_num_multimodal_tokens error."
    MM_ARGS=(--limit-mm-per-prompt '{"image":0}')
    ;;
  stable_old)
    echo "[PRE-FLIGHT][ERROR] vLLM ${VLLM_VERSION} < 0.35.0 — Inkling 2 Mini cannot" >&2
    echo "                    be served on this tagged release:" >&2
    echo "                      * the NVFP4 checkpoint fails with a sink_proj" >&2
    echo "                        shape assertion ([24,2304] vs [24,1152]);" >&2
    echo "                      * Inkling2Processor lacks _get_num_multimodal_tokens." >&2
    echo >&2
    echo "  Fix (recommended):" >&2
    echo "    uv pip install -U vllm --torch-backend=auto \\" >&2
    echo "      --extra-index-url https://wheels.vllm.ai/nightly" >&2
    echo >&2
    echo "  Quick helper:  $0 --upgrade" >&2
    echo "  Bypass gate:   $0 --force" >&2
    MM_ARGS=(--limit-mm-per-prompt '{"image":0}')
    if [[ "${FORCE_UNSUPPORTED}" -ne 1 ]]; then
      exit 1
    fi
    echo "[PRE-FLIGHT][WARN] --force set: continuing anyway; expect failure." >&2
    ;;
  *)
    echo "[PRE-FLIGHT][WARN] Unable to classify vLLM version; proceeding defensively." >&2
    MM_ARGS=(--limit-mm-per-prompt '{"image":0}')
    ;;
esac

# --- DSpark speculative gating ----------------------------------------------
# vLLM's DSpark speculator requires the model config to expose one of these
# token-id fields so it can identify the noise / parallel-drafting token:
#   dflash_config.mask_token_id, mask_token_id, dspark_noise_token_id,
#   pard_token, ptd_token_id
# When the checkpoint/config lacks them, vLLM raises:
#   "Model config must specify ... for parallel drafting."
# We therefore only enable DSpark when the checkpoint advertises one of these.
SPEC_ARGS=()
HAS_DRAFT_TOKEN="$(python3 - "${MODEL_PATH}/config.json" <<'PY'
import json, sys

try:
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
except Exception:
    print("no")
    raise SystemExit(0)

candidates = (
    "mask_token_id",
    "dspark_noise_token_id",
    "pard_token",
    "ptd_token_id",
)
dflash = cfg.get("dflash_config") or {}
has = any(cfg.get(k) is not None for k in candidates) or (dflash.get("mask_token_id") is not None)
print("yes" if has else "no")
PY
)"
echo "[PRE-FLIGHT] DSpark parallel-drafting token present in config: ${HAS_DRAFT_TOKEN}"
if [[ "${HAS_DRAFT_TOKEN}" == "yes" ]]; then
  SPEC_ARGS=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
else
  echo "[PRE-FLIGHT][WARN] Checkpoint does not declare a parallel-drafting token id;" >&2
  echo "[PRE-FLIGHT][WARN] disabling DSpark speculative decoding for this run." >&2
fi

# --- Tensor-parallel size selection -----------------------------------------
GPU_COUNT="$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 0)"

if [[ -n "${TENSOR_PARALLEL_SIZE}" ]]; then
  echo "[PRE-FLIGHT] Tensor-parallel size forced to ${TENSOR_PARALLEL_SIZE} (--tp)."
else
  TENSOR_PARALLEL_SIZE="${GPU_COUNT}"
  if [[ "${TENSOR_PARALLEL_SIZE}" -lt 1 ]]; then TENSOR_PARALLEL_SIZE=1; fi
  if [[ "${TENSOR_PARALLEL_SIZE}" -gt 2 ]]; then TENSOR_PARALLEL_SIZE=2; fi
  echo "[PRE-FLIGHT] Auto tensor-parallel size: ${TENSOR_PARALLEL_SIZE}"
fi

# --- All-reduce backend selection -------------------------------------------
# vLLM's custom all-reduce kernel (`csrc/custom_all_reduce.cuh`) faults with
# "Cuda error ... 'invalid argument'" during CUDA-graph warm-up on this A100
# (SM80) build. That kernel only matters for TP>1; on failure we fall back to
# NCCL, which is well supported on 2x A100. Disable it whenever TP > 1 so the
# engine starts cleanly. (TP=1 has no cross-GPU all-reduce to optimize.)
COLLECTIVE_ARGS=()
if [[ "${TENSOR_PARALLEL_SIZE}" -gt 1 ]]; then
  COLLECTIVE_ARGS=(--disable-custom-all-reduce)
  echo "[PRE-FLIGHT] Custom all-reduce disabled for TP=${TENSOR_PARALLEL_SIZE}; using NCCL."
fi

# --- Reasoning / tool-call parsers ------------------------------------------
# Both parsers are opt-in (ENABLE_REASONING / ENABLE_TOOL_CALLING). On pre-0.35
# nightlies they can consume the streaming output incorrectly and leave the
# model without a stop signal, producing infinite repeated text. Default off.
PARSER_ARGS=()
if [[ "${ENABLE_REASONING}" == "1" ]]; then
  PARSER_ARGS+=(--reasoning-parser inkling)
  echo "[PRE-FLIGHT] Reasoning parser: inkling (ENABLE_REASONING=1)."
else
  echo "[PRE-FLIGHT] Reasoning parser: disabled (set ENABLE_REASONING=1 to enable)."
fi
if [[ "${ENABLE_TOOL_CALLING}" == "1" ]]; then
  PARSER_ARGS+=(--enable-auto-tool-choice --tool-call-parser inkling)
  echo "[PRE-FLIGHT] Tool-call parser: inkling (ENABLE_TOOL_CALLING=1)."
else
  echo "[PRE-FLIGHT] Tool-call parser: disabled (set ENABLE_TOOL_CALLING=1 to enable)."
fi

# --- Reasoning-effort chat-template hint ------------------------------------
# Inkling 2 Mini is a reasoning model; the chat template injects a
# `reasoning_effort` system message (default: high ≈ 0.9). High effort makes
# the model deliberate in long internal loops, which is the primary cause of
# the observed infinite repetition. Trim it via --default-chat-template-kwargs
# so requests that omit the kwarg inherit the calmer default. Set
# REASONING_EFFORT=skip to omit the kwarg entirely if a template rejects it.
CHAT_KW_ARGS=()
if [[ "${REASONING_EFFORT}" != "skip" ]]; then
  CHAT_KW_ARGS=(--default-chat-template-kwargs "{\"reasoning_effort\": \"${REASONING_EFFORT}\"}")
  echo "[PRE-FLIGHT] Reasoning effort (chat template): ${REASONING_EFFORT}"
else
  echo "[PRE-FLIGHT] Reasoning effort kwarg omitted (REASONING_EFFORT=skip)."
fi

# --- Sampling defaults (anti-repetition) ------------------------------------
# `vllm serve` has no --repetition-penalty/--min-p/--temperature/--top-p CLI
# flags. Defaults come from a generation-config *directory* (vLLM calls
# GenerationConfig.from_pretrained on it and expects a generation_config.json
# inside — passing a file path fails). We create such a directory with our
# anti-repetition defaults so requests that omit sampling params inherit them
# and cannot loop indefinitely.
GENCFG_DIR="${ROOT_DIR}/.vllm_gencfg"
mkdir -p "${GENCFG_DIR}"
GENCFG_FILE="${GENCFG_DIR}/generation_config.json"
python3 - "${GENCFG_FILE}" "${TEMPERATURE}" "${TOP_P}" "${MIN_P}" "${REPETITION_PENALTY}" <<'PY'
import json, sys
path, temp, top_p, min_p, rep = sys.argv[1:6]
data = {
    "temperature": float(temp),
    "top_p": float(top_p),
    "min_p": float(min_p),
    "repetition_penalty": float(rep),
}
with open(path, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2)
print(f"[PRE-FLIGHT] Wrote generation config defaults to {path}: {data}")
PY
echo "[PRE-FLIGHT] Sampling defaults: rep_penalty=${REPETITION_PENALTY} min_p=${MIN_P} temp=${TEMPERATURE} top_p=${TOP_P}"

exec vllm serve "${MODEL_PATH}" \
  --host "${SERVE_HOST}" \
  --port "${SERVE_PORT}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.94 \
  --max-num-batched-tokens 8192 \
  --kv-cache-dtype bfloat16 \
  --dtype bfloat16 \
  --enable-prefix-caching \
  --trust-remote-code \
  --generation-config "${GENCFG_DIR}" \
  "${CHAT_KW_ARGS[@]}" \
  "${PARSER_ARGS[@]}" \
  "${COLLECTIVE_ARGS[@]}" \
  "${SPEC_ARGS[@]}" \
  "${MM_ARGS[@]}"
