
# NemoChonk-Flash-422B-A24B-Preview — vLLM Serving Bundle

Serving bundle for **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** — a Mistral MoE
model with **422B total / 24B active** parameters (A24B).

## Files

| File | Purpose |
|------|---------|
| `serve_nemochonk_8_H100.sh` | 8× H100 80GB, TP=8, 256k ctx (full-tensor-parallelism deployment) |
| `serve_nemochonk_single_gpu.sh` | Single ≥80GB GPU (quantized checkpoint required), 128k ctx |

Both scripts:

- Auto-materialize the model from Hugging Face into `mistral/nemochonk/models/mistralai__NemoChonk-Flash-422B-A24B-Preview`
  (repo id derived from the local path, or pass an explicit `MODEL_PATH`).
- Reuse an existing HF cache snapshot via `snapshot_download(local_dir=...)`, with an offline
  `cp -a -L` cache-salvage fallback.
- Enable prefix caching and the Mistral tool/reasoning parsers (`--tool-call-parser mistral`,
  `--reasoning-parser mistral`, `--enable-auto-tool-choice`).
- Run pre-flight GPU-memory checks and clear CUDA caches before launching vLLM.

## Usage

```bash
# 8x H100 (TP=8)
./serve_nemochonk_8_H100.sh --host 0.0.0.0 --port 8000

# Download / materialize only, then exit
./serve_nemochonk_8_H100.sh --download-only

# Single-GPU (requires a quantized checkpoint)
QUANTIZATION=nvfp4 ./serve_nemochonk_single_gpu.sh /path/to/quantized/checkpoint
```

## Notes

- **Single-GPU**: 422B total parameters cannot fit on one ≥80GB GPU at full precision — you must
  pass a quantized (FP8 / NVFP4) checkpoint and set `QUANTIZATION` accordingly.
- **8× H100**: this bundle assumes unquantized / FP8 weights distributed across TP=8. Add
  `--quantization nvfp4` to the `vllm serve` line if using an NVFP4 checkpoint.
- Tune `MAX_MODEL_LEN` / `GPU_MEM_UTIL` via environment variables on the single-GPU script if you
  hit OOM.
- Uses the Mistral parsers; check `config.json` for `chat_template` / reasoning support before
  enabling `--enable-auto-tool-choice` on a custom checkpoint.
