#!/usr/bin/env python3
"""
Download Qwen4-35B-A3B, auto-install missing dependencies via pipmaster,
quantize routed MoE experts to W4A16 (INT4 weights / BF16 activations),
and prepare a clean export directory ready to copy to a disk or another machine.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def ensure_dependencies_with_pipmaster():
    """Ensure pipmaster is available, then install any missing required packages."""
    try:
        import pipmaster as pm
    except ImportError:
        print("[BOOTSTRAP] Installing pipmaster...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pipmaster"])
        import pipmaster as pm

    required_packages = [
        "llmcompressor",
        "transformers",
        "accelerate",
        "huggingface_hub",
        "safetensors",
        "datasets",
    ]
    print(f"[PIPMASTER] Verifying packages: {', '.join(required_packages)}...")
    pm.ensure_packages(required_packages)


ensure_dependencies_with_pipmaster()

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from llmcompressor import oneshot  # noqa: E402
from llmcompressor.modifiers.quantization import GPTQModifier  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_source_model(repo_id: str, cache_dir: Path, token: str | None) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Downloading source model '{repo_id}' into '{cache_dir}'...")
    local_snapshot = snapshot_download(
        repo_id=repo_id,
        cache_dir=str(cache_dir),
        token=token if token else False,
        ignore_patterns=["*.msgpack", "*.h5", "*.bin"],
        resume_download=True,
    )
    snapshot_path = Path(local_snapshot)
    print(f"[1/4] Source snapshot ready at: {snapshot_path}")
    return snapshot_path


def build_calibration_dataset(
    tokenizer,
    dataset_name: str,
    split: str,
    num_samples: int,
    max_seq_len: int,
):
    print(f"[2/4] Preparing {num_samples} calibration samples from '{dataset_name}' ({split})...")
    ds = load_dataset(dataset_name, split=f"{split}[:{num_samples}]")

    def to_text(sample):
        if "messages" in sample and sample["messages"]:
            text = tokenizer.apply_chat_template(
                sample["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        elif "text" in sample and sample["text"]:
            text = sample["text"]
        else:
            text = json.dumps(sample, ensure_ascii=False)
        return {"text": text}

    ds = ds.map(to_text, remove_columns=ds.column_names)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            padding=False,
            truncation=True,
            max_length=max_seq_len,
        )

    tokenized = ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    return tokenized


def quantize_model(
    model_source: Path,
    work_dir: Path,
    dataset_name: str,
    split: str,
    num_samples: int,
    max_seq_len: int,
    dampening_frac: float,
    cpu_offload_gb: int,
) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_quant_dir = work_dir / "_quantized_raw"
    if raw_quant_dir.exists():
        shutil.rmtree(raw_quant_dir)

    print(f"[3/4] Loading tokenizer and model from '{model_source}'...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_source), trust_remote_code=True)

    max_memory = {}
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            total_gb = int(torch.cuda.get_device_properties(idx).total_memory / (1024**3))
            max_memory[idx] = f"{max(1, total_gb - 2)}GiB"
    max_memory["cpu"] = f"{cpu_offload_gb}GiB"

    offload_dir = work_dir / "_offload"
    offload_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        str(model_source),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
        offload_folder=str(offload_dir),
        trust_remote_code=True,
    )

    calib_ds = build_calibration_dataset(
        tokenizer=tokenizer,
        dataset_name=dataset_name,
        split=split,
        num_samples=num_samples,
        max_seq_len=max_seq_len,
    )

    ignore_patterns = [
        "lm_head",
        "*gate*",
        "*router*",
        "*embed*",
        "*ngram*",
        "*mtp*",
        "*visual*",
        "*vision*",
    ]

    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=ignore_patterns,
        dampening_frac=dampening_frac,
    )

    print("[3/4] Running W4A16 GPTQ quantization...")
    oneshot(
        model=model,
        dataset=calib_ds,
        recipe=recipe,
        max_seq_length=max_seq_len,
        num_calibration_samples=num_samples,
        save_compressed=True,
    )

    model.save_pretrained(str(raw_quant_dir), save_compressed=True)
    tokenizer.save_pretrained(str(raw_quant_dir))

    shutil.rmtree(offload_dir, ignore_errors=True)
    return raw_quant_dir


def assemble_export_bundle(
    raw_quant_dir: Path,
    source_snapshot: Path,
    export_dir: Path,
    source_repo: str,
    num_samples: int,
    max_seq_len: int,
):
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    print(f"[4/4] Assembling clean export bundle into '{export_dir}'...")

    for item in raw_quant_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, export_dir / item.name)
        elif item.is_dir():
            shutil.copytree(item, export_dir / item.name)

    for py_file in source_snapshot.glob("*.py"):
        dest = export_dir / py_file.name
        if not dest.exists():
            shutil.copy2(py_file, dest)

    readme_path = export_dir / "README.md"
    if not readme_path.exists():
        readme_path.write_text(
            f"# {source_repo} — W4A16 (INT4)\n\n"
            f"- **Source model**: `{source_repo}`\n"
            f"- **Quantization**: W4A16 (INT4 weights, BF16 activations/KV cache), calibrated with {num_samples} samples (max_seq_len={max_seq_len})\n"
            f"- **Target**: vLLM / Ampere (SM80) and newer GPUs\n",
            encoding="utf-8",
        )

    checksums = {}
    total_bytes = 0
    for file_path in sorted(export_dir.rglob("*")):
        if file_path.is_file() and file_path.name != "sha256sums.json":
            rel = file_path.relative_to(export_dir).as_posix()
            checksums[rel] = sha256_file(file_path)
            total_bytes += file_path.stat().st_size

    manifest = {
        "source_repo": source_repo,
        "scheme": "W4A16",
        "calibration_samples": num_samples,
        "calibration_max_seq_len": max_seq_len,
        "total_size_gb": round(total_bytes / (1024**3), 2),
        "files": checksums,
    }
    (export_dir / "sha256sums.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    shutil.rmtree(raw_quant_dir, ignore_errors=True)
    print(f"[4/4] Bundle ready ({manifest['total_size_gb']} GB): {export_dir}")
    print(f"[4/4] Checksums written to: {export_dir / 'sha256sums.json'}")


def main():
    parser = argparse.ArgumentParser(
        description="Download, quantize (W4A16), and package Qwen4-35B-A3B for transfer."
    )
    parser.add_argument(
        "--repo-id",
        default="Qwen/Qwen4-35B-A3B",
        help="Source Hugging Face model repo ID (default: Qwen/Qwen4-35B-A3B)",
    )
    parser.add_argument(
        "--work-dir",
        default="/tmp/qwen4_work",
        help="Temporary working directory for download and intermediate files",
    )
    parser.add_argument(
        "--export-dir",
        default="/tmp/Qwen4-35B-A3B-W4A16-export",
        help="Final clean directory ready to copy to external drive or transfer",
    )
    parser.add_argument(
        "--dataset",
        default="HuggingFaceH4/ultrachat_200k",
        help="Calibration dataset (default: HuggingFaceH4/ultrachat_200k)",
    )
    parser.add_argument(
        "--split",
        default="train_sft",
        help="Dataset split (default: train_sft)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=128,
        help="Number of calibration samples (default: 128)",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="Max sequence length during calibration (default: 2048)",
    )
    parser.add_argument(
        "--dampening-frac",
        type=float,
        default=0.01,
        help="GPTQ Hessian dampening fraction (default: 0.01)",
    )
    parser.add_argument(
        "--cpu-offload-gb",
        type=int,
        default=64,
        help="Max CPU RAM budget (in GB) allowed for device_map offload (default: 64)",
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Optional HF token (leave empty for public models; do not put personal publish token here)",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Keep temporary downloaded source snapshot in work-dir after export",
    )

    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    export_dir = Path(args.export_dir).resolve()
    cache_dir = work_dir / "hf_cache"

    snapshot_path = download_source_model(
        repo_id=args.repo_id,
        cache_dir=cache_dir,
        token=args.hf_token or None,
    )

    quantize_model(
        model_source=snapshot_path,
        work_dir=work_dir,
        dataset_name=args.dataset,
        split=args.split,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_len,
        dampening_frac=args.dampening_frac,
        cpu_offload_gb=args.cpu_offload_gb,
    )

    raw_quant_dir = work_dir / "_quantized_raw"
    assemble_export_bundle(
        raw_quant_dir=raw_quant_dir,
        source_snapshot=snapshot_path,
        export_dir=export_dir,
        source_repo=args.repo_id,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_len,
    )

    if not args.keep_work_dir:
        print("[CLEANUP] Removing temporary work directory...")
        shutil.rmtree(work_dir, ignore_errors=True)

    print("[ALL DONE] Ready to copy export folder:", export_dir)


if __name__ == "__main__":
    main()