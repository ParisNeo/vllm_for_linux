---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: transformers
pipeline_tag: text-generation
tags:
  - quantized
  - w4a16
  - gptq
  - compressed-tensors
  - llmcompressor
  - vllm
  - moe
---

# Qwen4-35B-A3B-W4A16 (ParisNeo quant)

W4A16 GPTQ quantization of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), made by [ParisNeo](https://huggingface.co/ParisNeo). INT4 weights, bf16 activations, about 19 GB instead of about 70 GB in bf16.

> This is a derivative of Qwen4-35B-A3B. All credit for the model goes to the Qwen team. Only the weight precision changed.

## Quantization details

| | |
|---|---|
| Base model | `Qwen/Qwen4-35B-A3B` |
| Method | GPTQ via [llm-compressor](https://github.com/vllm-project/llm-compressor), `GPTQModifier` |
| Scheme | `W4A16` (INT4 weights, grouped scales; bf16 activations) |
| Targets | `Linear` layers, including routed experts (experts linearized before calibration) |
| Kept in bf16 | `lm_head`, routers/gates, embeddings, n-gram embeddings, MTP layers, vision modules |
| Calibration data | `HuggingFaceH4/ultrachat_200k` (`train_sft`), 128 samples |
| Calibration length | 2048 tokens max |
| Dampening | 0.01 |
| Format | `compressed-tensors` (packed) |

## Usage

### vLLM (recommended)

```bash
vllm serve ParisNeo/Qwen4-35B-A3B-W4A16 --tensor-parallel-size 2 --max-model-len 32768
```

Two 40 GB GPUs are enough: roughly 10 GB of weights per GPU, the rest for KV cache. Raise `--max-model-len` as memory allows.

### Transformers

```python
# pip install -U transformers accelerate compressed-tensors
from transformers import AutoTokenizer, AutoModelForCausalLM

repo = "ParisNeo/Qwen4-35B-A3B-W4A16"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto")
```

## Scope and limitations

- **Text only.** This export was produced through the causal-LM path. Image and video inputs of the base model are not validated here.
- **No benchmarks yet.** 4-bit quantization costs some accuracy, and calibration used a modest 128 samples of 2048 tokens. Evaluate on your own workload. Long-context behavior (the base model supports 1M tokens) was not tested.
- MTP layers are copied unchanged, not quantized.

## License and attribution

Released under the **Apache License 2.0**, the same license as the base model. The `LICENSE` (and `NOTICE`, if present) from the original repository are included unchanged.

Modifications: weights were quantized to W4A16 with GPTQ. No fine-tuning and no change to the architecture.

For the original model, benchmarks and citation, see the [base model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).

Quantized by ParisNeo.