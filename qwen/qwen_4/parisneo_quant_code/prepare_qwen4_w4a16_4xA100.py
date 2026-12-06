#!/usr/bin/env python3
"""
Qwen4-35B-A3B -> W4A16 (GPTQ) on 4x A100, distributed with torchrun.

  step 1 (once, plain python):  python prepare_qwen4_w4a16_4xA100.py --prepare
  step 2:  torchrun --nproc_per_node=4 prepare_qwen4_w4a16_4xA100.py

Everything (HF cache, temp, work files) stays under ./models. Place
README_MODEL_CARD.md next to this script to ship it as README.md.
"""

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
BASE_DIR = SCRIPT_DIR / "models"
RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
MAIN = RANK == 0

IGNORE = ["lm_head", "*gate*", "*router*", "*embed*", "*ngram*", "*mtp*", "*visual*", "*vision*"]


def log(msg: str) -> None:
    if MAIN:
        print(msg, flush=True)


def barrier() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def redirect_paths(work_dir: Path) -> None:
    hf_home = work_dir / "_hf_home"
    tmp = work_dir / "_tmp"
    for p in (hf_home / "hub", hf_home / "datasets", tmp):
        p.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_home / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(hf_home / "datasets")
    os.environ["TMPDIR"] = os.environ["TEMP"] = os.environ["TMP"] = str(tmp)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    log(f"[PATHS] work dir -> {work_dir}")


def ensure_deps() -> None:
    try:
        import pipmaster as pm
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pipmaster"])
        import pipmaster as pm
    # distributed GPTQ needs llm-compressor >= 0.10
    pm.ensure_packages(
        ["llmcompressor>=0.10", "compressed-tensors", "transformers", "accelerate",
         "huggingface_hub", "safetensors", "datasets", "tabulate"]
    )


def download_model(repo_id: str, target: Path, token: str | None) -> Path:
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    log(f"[1/4] Downloading '{repo_id}' -> {target}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target),
        token=token if token else False,
        ignore_patterns=["*.msgpack", "*.h5", "*.bin"],
        max_workers=16,
    )
    return target


def build_calibration_dataset(tokenizer, name: str, split: str, n: int, max_len: int):
    from datasets import load_dataset

    if WORLD > 1:
        # each rank gets its own slice of the calibration data
        from llmcompressor.datasets.utils import get_rank_partition

        split_spec = get_rank_partition(split, n)
    else:
        split_spec = f"{split}[:{n}]"
    log(f"[2/4] Calibration: {n} samples from '{name}' ({split}), rank-partitioned={WORLD > 1}")
    ds = load_dataset(name, split=split_spec)

    def to_text(sample):
        if sample.get("messages"):
            text = tokenizer.apply_chat_template(sample["messages"], tokenize=False, add_generation_prompt=False)
        elif sample.get("text"):
            text = sample["text"]
        else:
            text = json.dumps(sample, ensure_ascii=False)
        return {"text": text}

    ds = ds.map(to_text, remove_columns=ds.column_names)
    return ds.map(
        lambda b: tokenizer(b["text"], padding=False, truncation=True, max_length=max_len),
        batched=True,
        remove_columns=["text"],
    )


def quantize_model(src: Path, work_dir: Path, args) -> Path:
    import torch
    from compressed_tensors.offload import init_dist
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from llmcompressor.utils import load_context
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if WORLD > 1:
        init_dist()  # one GPU per rank; must come before loading the model
    log(f"[3/4] world size = {WORLD}, GPUs visible = {torch.cuda.device_count()}")

    raw_dir = work_dir / "_quantized_raw"
    if MAIN and raw_dir.exists():
        shutil.rmtree(raw_dir)
    barrier()

    tokenizer = AutoTokenizer.from_pretrained(str(src), trust_remote_code=True)

    try:
        from llmcompressor.modeling.moe.linearize import load_quantizable_moe

        moe_ctx = load_quantizable_moe()
    except ImportError:
        moe_ctx = contextlib.nullcontext()

    log("[3/4] Loading model on CPU/disk (auto_offload); the pipeline onloads layer by layer...")
    with load_context():
        with moe_ctx:
            model = AutoModelForCausalLM.from_pretrained(
                str(src),
                dtype=torch.bfloat16,
                device_map="auto_offload",
                trust_remote_code=True,
                use_kernels=False,
            )

    calib = build_calibration_dataset(tokenizer, args.dataset, args.split, args.num_samples, args.max_seq_len)

    gptq_kwargs = dict(targets="Linear", scheme="W4A16", ignore=IGNORE, dampening_frac=args.dampening_frac)
    fields = getattr(GPTQModifier, "model_fields", None) or getattr(GPTQModifier, "__fields__", {})
    if args.offload_hessians and "offload_hessians" in fields:
        gptq_kwargs["offload_hessians"] = True  # saves VRAM on 40 GB cards, costs time
    log(f"[3/4] GPTQ recipe: {gptq_kwargs}")

    oneshot(
        model=model,
        processor=tokenizer,
        dataset=calib,
        recipe=GPTQModifier(**gptq_kwargs),
        max_seq_length=args.max_seq_len,
        num_calibration_samples=args.num_samples,
        save_compressed=not args.no_save_compressed,
    )

    log(f"[3/4] Saving to {raw_dir}")
    model.save_pretrained(str(raw_dir), save_compressed=not args.no_save_compressed)  # all ranks; rank 0 writes
    if MAIN:
        tokenizer.save_pretrained(str(raw_dir))
    barrier()
    return raw_dir


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assemble_export(raw_dir: Path, src: Path, export_dir: Path, args) -> None:
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    log(f"[4/4] Assembling export -> {export_dir}")

    for item in raw_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, export_dir / item.name)
        else:
            shutil.copytree(item, export_dir / item.name)

    # processor files, chat template, LICENSE/NOTICE (Apache-2.0), remote code...
    skip = {"config.json", "model.safetensors.index.json", "README.md", ".gitattributes"}
    for f in src.iterdir():
        if f.is_file() and f.suffix not in {".safetensors", ".bin", ".gguf"} and f.name not in skip \
                and not (export_dir / f.name).exists():
            shutil.copy2(f, export_dir / f.name)

    card = SCRIPT_DIR / "README_MODEL_CARD.md"
    if card.exists():
        shutil.copy2(card, export_dir / "README.md")
    elif not (export_dir / "README.md").exists():
        (export_dir / "README.md").write_text(
            f"# {args.repo_id} - W4A16 (INT4)\n\nGPTQ W4A16, {args.num_samples} calibration samples "
            f"(max_seq_len={args.max_seq_len}).\n",
            encoding="utf-8",
        )

    sums, total = {}, 0
    for p in sorted(export_dir.rglob("*")):
        if p.is_file() and p.name != "sha256sums.json":
            sums[p.relative_to(export_dir).as_posix()] = sha256_file(p)
            total += p.stat().st_size
    manifest = {
        "source_repo": args.repo_id,
        "scheme": "W4A16",
        "calibration_samples": args.num_samples,
        "calibration_max_seq_len": args.max_seq_len,
        "total_size_gb": round(total / 1024**3, 2),
        "files": sums,
    }
    (export_dir / "sha256sums.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.rmtree(raw_dir, ignore_errors=True)
    log(f"[4/4] Bundle ready ({manifest['total_size_gb']} GB): {export_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Distributed W4A16 GPTQ of Qwen4-35B-A3B (torchrun).")
    p.add_argument("--repo-id", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--work-dir", default=None)
    p.add_argument("--export-dir", default=None)
    p.add_argument("--dataset", default="HuggingFaceH4/ultrachat_200k")
    p.add_argument("--split", default="train_sft")
    p.add_argument("--num-samples", type=int, default=128, help="total across all ranks")
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--dampening-frac", type=float, default=0.01)
    p.add_argument("--no-offload-hessians", dest="offload_hessians", action="store_false",
                   help="keep Hessians on GPU (faster, needs more VRAM)")
    p.add_argument("--no-save-compressed", action="store_true")
    p.add_argument("--prepare", action="store_true",
                   help="install deps, download model + calibration data, then exit (run without torchrun)")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    p.add_argument("--keep-work-dir", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    work_dir = Path(args.work_dir).resolve() if args.work_dir else (BASE_DIR / "_qwen4_4xa100_work").resolve()
    export_dir = (
        Path(args.export_dir).resolve() if args.export_dir else (BASE_DIR / "Qwen4-35B-A3B-W4A16-export").resolve()
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    redirect_paths(work_dir)
    src = work_dir / args.repo_id.replace("/", "__")

    if args.prepare:
        ensure_deps()
        download_model(args.repo_id, src, args.hf_token or None)
        from datasets import load_dataset

        load_dataset(args.dataset, split=f"{args.split}[:1]")  # fills the cache once, before 4 ranks race for it
        print("[PREPARE] Done. Now: torchrun --nproc_per_node=4 " + Path(__file__).name)
        return

    if WORLD == 1:
        print("[WARN] WORLD_SIZE=1: running on a single GPU. Use torchrun --nproc_per_node=4.")
    if not src.exists():
        sys.exit("Model not downloaded. Run once: python " + Path(__file__).name + " --prepare")

    raw_dir = quantize_model(src, work_dir, args)
    if MAIN:
        assemble_export(raw_dir, src, export_dir, args)
        if not args.keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)
    barrier()

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    log("[ALL DONE] " + str(export_dir))


if __name__ == "__main__":
    main()