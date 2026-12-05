
# Qwen4-35B-A3B - vLLM Deployment Bundle

Scripts to serve **Qwen4-35B-A3B**, a multimodal MoE with **35B total / 3B active**
parameters, a native **1M-token context**, an N-gram embedding table, and an
**MTP-3** speculative-decoding head, on vLLM.

The model uses the **Qwen3.8-Flash-Next architecture**: 40 layers arranged as 10
blocks of three Gated DeltaNet layers + one Qwen Sparse Attention (QSA) layer,
each followed by a 256-expert (top-8) MoE. Only the 10 QSA layers keep a KV
cache, which vLLM stores in **NVFP4** (≈ 8 GiB per 1M-token context). The 20.5 GB
N-gram table lives in pinned host memory.

## 📂 Directory Architecture

- `download_hf.py` / `download_hf.sh`: Hugging Face snapshot downloader.
- `serve_qwen4_35b_a3b_1x_B300.sh`: Single-GPU launcher (B300/B200 SM10x or H100/H200 SM90), NVFP4 KV, full 1M context.
- `serve_qwen4_35b_a3b_8x_H100.sh`: 8x H100/H200 tensor-parallel launcher, NVFP4 KV, full 1M context.
- `serve_qwen4_35b_a3b_4x_A100.sh`: 4x A100 (SM80) fallback — BF16 KV cache, capped context (no NVFP4 on SM80).
- `serve_qwen4_35b_a3b_2x_A100.sh`: 2x A100 80GB (SM80) fallback — BF16 KV cache, lower context cap (no NVFP4 on SM80).

## 🗺️ Hardware Support

| Script | GPUs | KV cache | Context | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `..._1x_B300.sh` | 1x B300/B200, 1x H100/H200 | NVFP4 | up to 1M | Best single-GPU path |
| `..._8x_H100.sh` | 8x H100/H200 | NVFP4 | up to 1M | Tensor parallel across node |
| `..._4x_A100.sh` | 4x A100 (40GB) | BF16 | capped (32K default) | SM80 cannot use NVFP4 KV |
| `..._2x_A100.sh` | 2x A100 (80GB) | BF16 | capped (16K default) | SM80 cannot use NVFP4 KV |

> **Why an A100 fallback?** NVFP4 KV cache kernels target SM89/SM90/SM10x/SM12x.
> A100 is SM80, so the fallback keeps the FP8 weights but stores the KV cache in
> BF16 and caps the context to fit. The multi-GPU A100 path uses tensor
> parallelism to spread weights and KV.

## 🚀 Quick Start

### 1. Prerequisites
Activate the shared virtual environment at the project root:
```bash
source ../../venv/bin/activate
```

### 2. Download Models
Downloads land in `qwen/qwen_4/models/<org>__<repo>/`.
```bash
chmod +x download_hf.sh

# Default: FP8 checkpoint (recommended for serving)
./download_hf.sh

# Or explicitly, including the BF16 variant
./download_hf.sh Qwen/Qwen4-35B-A3B-FP8
./download_hf.sh Qwen/Qwen4-35B-A3B
```

### 3. Serve
```bash
chmod +x serve_qwen4_35b_a3b_1x_B300.sh

# Single GPU (Blackwell/Hopper), full 1M context
./serve_qwen4_35b_a3b_1x_B300.sh

# 8x H100 tensor parallel
./serve_qwen4_35b_a3b_8x_H100.sh

# 4x A100 fallback (BF16 KV, capped context)
./serve_qwen4_35b_a3b_4x_A100.sh

# 2x A100 80GB fallback (BF16 KV, tighter context cap)
./serve_qwen4_35b_a3b_2x_A100.sh
```


All serving scripts auto-download the model snapshot if it is missing and honor
`HOST` / `PORT` (and `TP_SIZE` / `MAX_MODEL_LEN` where applicable).

## ⚙️ Serving Flags (Hopper/Blackwell)

```
--trust-remote-code --enable-prefix-caching --max-model-len auto
--disable-flashinfer-autotune
--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8
--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

## 🧠 Recommended Sampling & Reasoning

Qwen4 thinks by default. Sampling defaults for benchmark prompts are
**temperature 1.0, top_p 0.95, top_k 20**. Control reasoning with
`reasoning_effort` (`xhigh` / `high` / `low`) or disable it with
`enable_thinking: false`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model=client.models.list().data[0].id,
    messages=[{"role": "user", "content": "Give me three primes above 100."}],
    temperature=1.0,
    top_p=0.95,
    extra_body={"top_k": 20, "chat_template_kwargs": {"reasoning_effort": "high"}},
)
print(resp.choices[0].message.content)
```

## 🔧 Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HOST` | `127.0.0.1` | Bind interface for the OpenAI-compatible API. |
| `PORT` | `8000` | Serving port. |
| `TP_SIZE` | `8` (H100) / `4` (4x A100) / `2` (2x A100) | Tensor-parallel size. |
| `MAX_MODEL_LEN` | `32768` (4x A100) / `16384` (2x A100) | Context cap on the A100 fallbacks. |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | PyTorch memory strategy. |
| `VLLM_USE_RUST_FRONTEND` | `1` | Enables the Rust frontend (Hopper/Blackwell scripts). |
