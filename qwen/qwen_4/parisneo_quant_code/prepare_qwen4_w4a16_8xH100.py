#!/usr/bin/env python3
"""
Download Qwen4-35B-A3B, auto-install/repair dependencies via pipmaster/pip,
quantize routed MoE experts to W4A16 (INT4 weights / BF16 activations) on 8x H100,
and prepare a clean export directory ready to copy to a disk or another machine.

All downloads, Hugging Face caches, and temporary files are redirected into the
working directory (by default the local 'models' folder next to this script) so
nothing is written to a small '/tmp' partition.
"""

import argparse
import builtins
import functools
import gc
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent.resolve()
DEFAULT_BASE_DIR = SCRIPT_DIR / "models"


def _repair_compressor_packages() -> None:
    print("[REPAIR] Reinstalling llmcompressor, compressed-tensors, transformers, accelerate, tabulate...")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--force-reinstall",
            "llmcompressor",
            "compressed-tensors",
            "transformers",
            "accelerate",
            "tabulate",
        ]
    )


def ensure_dependencies_with_pipmaster(force_reinstall_compressor: bool = False):
    """Ensure pipmaster is available, install missing packages, and repair broken imports."""
    try:
        import pipmaster as pm
    except ImportError:
        print("[BOOTSTRAP] Installing pipmaster...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pipmaster"])
        import pipmaster as pm

    required_packages = [
        "llmcompressor",
        "compressed-tensors",
        "transformers",
        "accelerate",
        "huggingface_hub",
        "safetensors",
        "datasets",
        "tabulate",
    ]
    print(f"[PIPMASTER] Verifying packages: {', '.join(required_packages)}...")
    pm.ensure_packages(required_packages)

    if force_reinstall_compressor:
        _repair_compressor_packages()
        return

    try:
        from compressed_tensors.linear.compressed_linear import CompressedLinear  # noqa: F401
        from llmcompressor.modifiers.quantization import GPTQModifier  # noqa: F401
        from llmcompressor.modifiers.transform import QuIPModifier  # noqa: F401
    except ImportError as exc:
        print(f"[PIPMASTER] Detected broken import ({exc}).")
        _repair_compressor_packages()


def redirect_hf_and_temp_paths(work_dir: Path) -> None:
    """Force HF caches and temp dirs onto the (large) working disk.

    Must be called *before* huggingface_hub / datasets / transformers read their
    environment variables, otherwise partial downloads would still land in
    '/tmp' (or wherever TMPDIR points).
    """
    hf_home = work_dir / "_hf_home"
    hf_hub_cache = hf_home / "hub"
    hf_datasets_cache = hf_home / "datasets"
    tmp_dir = work_dir / "_tmp"

    for path in (hf_home, hf_hub_cache, hf_datasets_cache, tmp_dir):
        path.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_hub_cache)
    os.environ["HF_DATASETS_CACHE"] = str(hf_datasets_cache)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["TMP"] = str(tmp_dir)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Reduce CUDA allocator fragmentation during GPTQ Hessian and activation passes.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print(f"[PATHS] HF_HOME           -> {hf_home}")
    print(f"[PATHS] HF_HUB_CACHE      -> {hf_hub_cache}")
    print(f"[PATHS] HF_DATASETS_CACHE -> {hf_datasets_cache}")
    print(f"[PATHS] TMPDIR/TEMP/TMP   -> {tmp_dir}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_source_model(repo_id: str, target_dir: Path, token: str | None) -> Path:
    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Downloading source model '{repo_id}' into '{target_dir}'...")
    local_snapshot = snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        token=token if token else False,
        ignore_patterns=["*.msgpack", "*.h5", "*.bin"],
        max_workers=16,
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
    from datasets import load_dataset

    print(f"[2/4] Preparing {num_samples} calibration samples from '{dataset_name}' ({split})...")
    ds = load_dataset(dataset_name, split=f"{split}[:{num_samples}]")
    ds.set_format(type=None)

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


def clear_cuda_caches() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            with torch.cuda.device(idx):
                torch.cuda.empty_cache()


def _ensure_forward_has_func(module) -> None:
    fwd = getattr(module, "forward", None)
    if fwd is not None and not hasattr(fwd, "__func__"):
        @functools.wraps(fwd)
        def _bound_forward(self, *f_args, **f_kwargs):
            return fwd(*f_args, **f_kwargs)

        module.forward = types.MethodType(_bound_forward, module)


def _noop_autowrap_forward(self, *args, **kwargs):
    return self(*args, **kwargs)


def patch_llmcompressor_compat() -> None:
    """Patch compressed_tensors hooks, exec 'torch' global, and missing 'forward' key."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not hasattr(builtins, "torch"):
        setattr(builtins, "torch", torch)
    if not hasattr(builtins, "nn"):
        setattr(builtins, "nn", nn)
    if not hasattr(builtins, "F"):
        setattr(builtins, "F", F)

    try:
        import compressed_tensors.linear.compressed_linear as ct_compressed_linear  # noqa: F401
        import compressed_tensors.offload.dispatch as ct_dispatch
        import compressed_tensors.offload.module as ct_offload_mod
        import compressed_tensors.quantization.lifecycle.forward as ct_forward
        import compressed_tensors.quantization.lifecycle.initialize as ct_init

        orig_set_fwd = getattr(ct_forward, "set_forward_quantized", None)
        if orig_set_fwd is not None and not getattr(orig_set_fwd, "_qwen4_partial_patched", False):
            def _safe_set_forward_quantized(module, *args, **kwargs):
                _ensure_forward_has_func(module)
                return orig_set_fwd(module, *args, **kwargs)

            _safe_set_forward_quantized._qwen4_partial_patched = True  # type: ignore[attr-defined]
            ct_forward.set_forward_quantized = _safe_set_forward_quantized
            if hasattr(ct_init, "set_forward_quantized"):
                ct_init.set_forward_quantized = _safe_set_forward_quantized

        orig_offload = getattr(ct_offload_mod, "offload_module", None)
        if orig_offload is not None and not getattr(orig_offload, "_qwen4_partial_patched", False):
            def _safe_offload_module(module, *args, **kwargs):
                _ensure_forward_has_func(module)
                return orig_offload(module, *args, **kwargs)

            _safe_offload_module._qwen4_partial_patched = True  # type: ignore[attr-defined]
            ct_offload_mod.offload_module = _safe_offload_module
            if hasattr(ct_dispatch, "offload_module"):
                ct_dispatch.offload_module = _safe_offload_module
    except ImportError:
        pass

    orig_exec = builtins.exec
    if os.environ.get("QWEN4_EXEC_PATCH") == "1" and not getattr(orig_exec, "_qwen4_torch_ns_patched", False):
        def _exec_with_torch(source, globals_dict=None, locals_dict=None, /):
            ns = locals_dict if isinstance(locals_dict, dict) else globals_dict
            if isinstance(globals_dict, dict) and "torch" not in globals_dict:
                globals_dict = dict(globals_dict)
                globals_dict["torch"] = torch
                globals_dict.setdefault("nn", nn)
                globals_dict.setdefault("F", F)
            result = orig_exec(source, globals_dict, locals_dict)
            if isinstance(ns, dict) and "forward" not in ns:
                ns["forward"] = _noop_autowrap_forward
            return result

        _exec_with_torch._qwen4_torch_ns_patched = True  # type: ignore[attr-defined]
        builtins.exec = _exec_with_torch

        try:
            import llmcompressor.pipelines.sequential.ast_helpers as ast_helpers

            if isinstance(ast_helpers.__dict__.get("exec"), type(orig_exec)):
                ast_helpers.__dict__["exec"] = _exec_with_torch
        except ImportError:
            pass


def build_max_memory(gpu_headroom_gb: int, cpu_offload_gb: int, expected_gpus: int) -> dict[int | str, str]:
    import torch

    max_memory: dict[int | str, str] = {}
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        if gpu_count < expected_gpus:
            print(
                f"[WARN] Expected {expected_gpus} GPUs for this 8x H100 variant, "
                f"but detected {gpu_count}. Proceeding with available GPUs."
            )
        for idx in range(gpu_count):
            total_gb = int(torch.cuda.get_device_properties(idx).total_memory / (1024**3))
            usable_gb = max(8, total_gb - gpu_headroom_gb)
            max_memory[idx] = f"{usable_gb}GiB"
    max_memory["cpu"] = f"{max(32, cpu_offload_gb)}GiB"
    return max_memory


def quantize_model(
    model_source: Path,
    work_dir: Path,
    dataset_name: str,
    split: str,
    num_samples: int,
    max_seq_len: int,
    dampening_frac: float,
    gpu_headroom_gb: int,
    cpu_offload_gb: int,
    expected_gpus: int,
    device_map_mode: str,
    pipeline_mode: str,
    save_compressed: bool,
) -> Path:
    import torch
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work_dir.mkdir(parents=True, exist_ok=True)
    raw_quant_dir = work_dir / "_quantized_raw"
    if raw_quant_dir.exists():
        shutil.rmtree(raw_quant_dir)

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    clear_cuda_caches()

    print(f"[3/4] Loading tokenizer and model from '{model_source}'...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_source), trust_remote_code=True)

    max_memory = build_max_memory(
        gpu_headroom_gb=gpu_headroom_gb,
        cpu_offload_gb=cpu_offload_gb,
        expected_gpus=expected_gpus,
    )
    print(f"[3/4] Target device memory budget: {max_memory}")

    offload_dir = work_dir / "_offload"
    offload_dir.mkdir(parents=True, exist_ok=True)

    # Sequential pipeline owns dispatch: load on CPU, no accelerate sharding.
    load_kwargs = dict(
        dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        use_kernels=False,
    )

    try:
        from llmcompressor.modeling.moe.linearize import load_quantizable_moe

        print(f"[3/4] Loading model with on-load MoE linearization (device_map='{device_map_mode}')...")
        with load_quantizable_moe():
            model = AutoModelForCausalLM.from_pretrained(str(model_source), **load_kwargs)
    except (ImportError, AttributeError, TypeError):
        print(f"[3/4] Loading model normally (device_map='{device_map_mode}')...")
        model = AutoModelForCausalLM.from_pretrained(str(model_source), **load_kwargs)

    clear_cuda_caches()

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

    def make_recipe():
        return GPTQModifier(
            targets="Linear",
            scheme="W4A16",
            ignore=ignore_patterns,
            dampening_frac=dampening_frac,
        )

    patch_llmcompressor_compat()

    import contextlib
    import inspect
    import llmcompressor.pipelines.sequential.ast_helpers as _ah

    _orig_aw = _ah.autowrap_forward

    @contextlib.contextmanager
    def _dbg_autowrap(module, ignore):
        cm = _orig_aw(module, ignore)
        try:
            val = cm.__enter__()
        except KeyError:
            cls = type(module)
            print(f"[DEBUG] autowrap KeyError on {cls.__module__}.{cls.__qualname__}")
            print(f"[DEBUG] instance forward: {module.forward!r}")
            try:
                print(inspect.getsource(module.forward)[:800])
            except Exception as src_exc:
                print(f"[DEBUG] getsource failed: {src_exc!r}")
            print(f"[DEBUG] forward owner: {inspect.getmodule(cls.forward)}")
            raise
        try:
            yield val
        finally:
            cm.__exit__(None, None, None)

    _ah.autowrap_forward = _dbg_autowrap

    oneshot_kwargs = dict(
        model=model,
        processor=tokenizer,
        dataset=calib_ds,
        recipe=make_recipe(),
        max_seq_length=max_seq_len,
        num_calibration_samples=num_samples,
        save_compressed=save_compressed,
    )
    supports_pipeline = "pipeline" in inspect.signature(oneshot).parameters
    if supports_pipeline and pipeline_mode != "auto":
        oneshot_kwargs["pipeline"] = pipeline_mode

    print(f"[3/4] Running W4A16 GPTQ quantization (pipeline='{pipeline_mode}')...")
    try:
        oneshot(**oneshot_kwargs)
    except Exception:
        import traceback

        traceback.print_exc()
        print(
            f"[FATAL] Pipeline '{pipeline_mode}' failed. The model is now polluted by a "
            f"half-initialized recipe; no in-process retry. Rerun with --pipeline basic."
        )
        raise

    clear_cuda_caches()
    print(f"[3/4] Saving quantized model to '{raw_quant_dir}'...")
    model.save_pretrained(str(raw_quant_dir), save_compressed=save_compressed)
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

    skip = {"config.json", "model.safetensors.index.json", "README.md", ".gitattributes"}
    for f in source_snapshot.iterdir():
        if f.is_file() and f.suffix not in {".safetensors", ".bin", ".gguf"} and f.name not in skip \
                and not (export_dir / f.name).exists():
            shutil.copy2(f, export_dir / f.name)

    for legal in [*source_snapshot.glob("LICENSE*"), *source_snapshot.glob("NOTICE*")]:
        shutil.copy2(legal, export_dir / legal.name)

    card_src = SCRIPT_DIR / "README_MODEL_CARD.md"
    if card_src.exists():
        shutil.copy2(card_src, export_dir / "README.md")

    readme_path = export_dir / "README.md"
    if not readme_path.exists():
        readme_path.write_text(
            f"# {source_repo} — W4A16 (INT4)\n\n"
            f"- **Source model**: `{source_repo}`\n"
            f"- **Quantization**: W4A16 (INT4 weights, BF16 activations/KV cache), calibrated with {num_samples} samples (max_seq_len={max_seq_len})\n"
            f"- **Target**: vLLM / Hopper (SM90) and Ampere (SM80)+ GPUs\n",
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download, quantize (W4A16), and package Qwen4-35B-A3B on 8x H100."
    )
    parser.add_argument(
        "--repo-id",
        default="Qwen/Qwen4-35B-A3B",
        help="Source Hugging Face model repo ID (default: Qwen/Qwen4-35B-A3B)",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Working directory for download and intermediate files "
        "(default: <script_dir>/models/_qwen4_8xh100_work)",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Final clean directory ready to copy to external drive or transfer "
        "(default: <script_dir>/models/Qwen4-35B-A3B-W4A16-8xH100-export)",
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
        "--gpu-headroom-gb",
        type=int,
        default=44,
        help="Reserved VRAM headroom per H100 in GiB for Hessians/activations (default: 44)",
    )
    parser.add_argument(
        "--cpu-offload-gb",
        type=int,
        default=192,
        help="Max CPU RAM budget (in GiB) allowed for device_map offload (default: 192)",
    )
    parser.add_argument(
        "--device-map",
        default="balanced",
        choices=["balanced", "auto", "balanced_low_0", "sequential"],
        help="Accelerate device_map strategy (default: balanced)",
    )
    parser.add_argument(
        "--pipeline",
        default="auto",
        choices=["auto", "sequential", "basic"],
        help="llmcompressor calibration pipeline mode (default: auto)",
    )
    parser.add_argument(
        "--expected-gpus",
        type=int,
        default=8,
        help="Expected GPU count for this 8x H100 variant (default: 8)",
    )
    parser.add_argument(
        "--no-save-compressed",
        action="store_true",
        help="Save uncompressed/quantized-config weights instead of packed compressed format",
    )
    parser.add_argument(
        "--force-reinstall-compressor",
        action="store_true",
        help="Force-reinstall llmcompressor, compressed-tensors, transformers, accelerate, tabulate",
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Optional HF token (leave empty for public models; do not put personal publish token here)",
    )
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Keep the downloaded source snapshot and caches in work-dir after export",
    )
    return parser.parse_args()


def sanitize_repo_id(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def main():
    args = parse_args()
    ensure_dependencies_with_pipmaster(
        force_reinstall_compressor=args.force_reinstall_compressor
    )

    work_dir = (
        Path(args.work_dir).resolve()
        if args.work_dir
        else (DEFAULT_BASE_DIR / "_qwen4_8xh100_work").resolve()
    )
    export_dir = (
        Path(args.export_dir).resolve()
        if args.export_dir
        else (DEFAULT_BASE_DIR / "Qwen4-35B-A3B-W4A16-8xH100-export").resolve()
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    export_dir.parent.mkdir(parents=True, exist_ok=True)

    redirect_hf_and_temp_paths(work_dir)

    model_target_dir = work_dir / sanitize_repo_id(args.repo_id)
    snapshot_path = download_source_model(
        repo_id=args.repo_id,
        target_dir=model_target_dir,
        token=args.hf_token or None,
    )

    raw_quant_dir = quantize_model(
        model_source=snapshot_path,
        work_dir=work_dir,
        dataset_name=args.dataset,
        split=args.split,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_len,
        dampening_frac=args.dampening_frac,
        gpu_headroom_gb=args.gpu_headroom_gb,
        cpu_offload_gb=args.cpu_offload_gb,
        expected_gpus=args.expected_gpus,
        device_map_mode=args.device_map,
        pipeline_mode=args.pipeline,
        save_compressed=not args.no_save_compressed,
    )

    assemble_export_bundle(
        raw_quant_dir=raw_quant_dir,
        source_snapshot=snapshot_path,
        export_dir=export_dir,
        source_repo=args.repo_id,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_len,
    )

    if not args.keep_work_dir:
        print("[CLEANUP] Removing temporary work directory (downloads + caches)...")
        shutil.rmtree(work_dir, ignore_errors=True)

    print("[ALL DONE] Ready to copy export folder:", export_dir)


if __name__ == "__main__":
    main()