#!/usr/bin/env python3
"""
Patch an existing Qwen4-35B-A3B W4A16 export in place (no re-quantization):
  - diagnose the export against the base model (config, tensor groups, vision)
  - copy missing metadata files from the base repo (processor, chat template, LICENSE...)
  - optionally add the vision tower tensors from the base checkpoint
  - install README_MODEL_CARD.md (next to this script) as README.md
  - regenerate sha256sums.json
Nothing is written unless --apply is given. Existing files are never overwritten
(the safetensors index is backed up as .orig before --add-vision edits it).
"""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

SKIP = {"config.json", "model.safetensors.index.json", "README.md", ".gitattributes"}
WEIGHT_EXT = {".safetensors", ".bin", ".gguf"}
VIS = ("visual", "vision")


def is_vis(name: str) -> bool:
    return any(v in name.lower() for v in VIS)


def groups(keys, depth=2):
    return Counter(".".join(k.split(".")[:depth]) for k in keys)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_prefix(idx):
    for k in idx:
        if "layers.0." in k and not is_vis(k) and "mtp" not in k.lower():
            return k[: k.index("layers.0.")]
    return None


def report(exp: Path, meta: Path, exp_idx, base_idx):
    cfg = json.loads((exp / "config.json").read_text())
    print("\n== config.json ==")
    print("architectures:", cfg.get("architectures"), "| model_type:", cfg.get("model_type"))
    print("has vision_config:", "vision_config" in cfg)
    ign = (cfg.get("quantization_config") or {}).get("ignore") or []
    print("quantization ignore list:", ign)
    if not any(is_vis(str(i)) for i in ign):
        print("[WARN] ignore list does not mention visual/vision: vision modules may be treated as quantized.")

    print("\n== tensor groups (first 2 name segments): base vs export ==")
    eb, xb = groups(base_idx), groups(exp_idx)
    for g in sorted(set(eb) | set(xb)):
        print(f"{g:<40} base={eb.get(g, 0):<7} export={xb.get(g, 0)}")
    print("text prefix  base:", text_prefix(base_idx), "| export:", text_prefix(exp_idx))
    print("vision tensors  base:", sum(is_vis(k) for k in base_idx), "| export:", sum(is_vis(k) for k in exp_idx))

    missing = sorted(
        f.name for f in meta.iterdir()
        if f.is_file() and f.suffix not in WEIGHT_EXT and f.name not in SKIP and not (exp / f.name).exists()
    )
    print("\nmetadata files missing in export:", missing or "none")
    return missing


def add_vision(exp: Path, meta: Path, repo: str, token, exp_idx, base_idx) -> bool:
    vis = {k: s for k, s in base_idx.items() if is_vis(k)}
    if not vis:
        print("[VISION] base has no vision tensors; nothing to add.")
        return False
    if any(is_vis(k) for k in exp_idx):
        print("[VISION] export already has vision tensors; nothing to add.")
        return False
    pb, px = text_prefix(base_idx), text_prefix(exp_idx)
    if pb is None or pb != px:
        print(f"[VISION] ABORT: tensor naming differs (base text prefix {pb!r}, export {px!r}).")
        print("         Copying vision weights would not fix loading. Send me the report above.")
        return False

    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors = {}
    for shard in sorted(set(vis.values())):
        print(f"[VISION] extracting vision tensors from base shard {shard} ...")
        p = hf_hub_download(repo, shard, local_dir=str(meta / "_shards"), token=token or None)
        with safe_open(p, framework="pt") as f:
            for k in f.keys():
                if k in vis:
                    tensors[k] = f.get_tensor(k)
        Path(p).unlink()
    if len(tensors) != len(vis):
        print(f"[VISION] WARN: expected {len(vis)} tensors, extracted {len(tensors)}.")

    save_file(tensors, str(exp / "model-vision.safetensors"), metadata={"format": "pt"})
    idx_path = exp / "model.safetensors.index.json"
    shutil.copy2(idx_path, exp / "model.safetensors.index.json.orig")
    full = json.loads(idx_path.read_text())
    full["weight_map"].update({k: "model-vision.safetensors" for k in tensors})
    md = full.setdefault("metadata", {})
    md["total_size"] = md.get("total_size", 0) + sum(t.numel() * t.element_size() for t in tensors.values())
    idx_path.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"[VISION] added {len(tensors)} tensors in model-vision.safetensors; index updated (backup: .orig)")
    return True


def regen_checksums(exp: Path):
    print("\n[HASH] regenerating sha256sums.json (reads every file, takes a few minutes)...")
    old = {}
    p = exp / "sha256sums.json"
    if p.exists():
        old = json.loads(p.read_text())
    files, total = {}, 0
    for f in sorted(exp.rglob("*")):
        if f.is_file() and f.name != "sha256sums.json" and f.suffix != ".orig" and ".cache" not in f.parts:
            files[f.relative_to(exp).as_posix()] = sha256(f)
            total += f.stat().st_size
    old.update({"total_size_gb": round(total / 1024**3, 2), "files": files})
    p.write_text(json.dumps(old, indent=2), encoding="utf-8")
    print(f"[HASH] done: {len(files)} files, {old['total_size_gb']} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--repo-id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--meta-dir", default="_qwen4_meta", help="scratch dir for base metadata")
    ap.add_argument("--apply", action="store_true", help="write changes (default: report only)")
    ap.add_argument("--add-vision", action="store_true", help="copy vision tensors from the base checkpoint")
    ap.add_argument("--skip-hash", action="store_true")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    a = ap.parse_args()

    exp, meta = Path(a.export_dir).resolve(), Path(a.meta_dir).resolve()
    if not (exp / "config.json").exists():
        raise SystemExit(f"Not an export dir: {exp}")

    from huggingface_hub import snapshot_download

    snapshot_download(
        a.repo_id, local_dir=str(meta), token=a.hf_token or None,
        allow_patterns=["*.json", "*.jinja", "*.txt", "*.py", "LICENSE*", "NOTICE*"],
    )
    exp_idx = json.loads((exp / "model.safetensors.index.json").read_text())["weight_map"]
    base_idx = json.loads((meta / "model.safetensors.index.json").read_text())["weight_map"]

    missing = report(exp, meta, exp_idx, base_idx)
    if not a.apply:
        print("\nReport only. Re-run with --apply (and --add-vision) to patch.")
        return

    for name in missing:
        shutil.copy2(meta / name, exp / name)
        print("[COPY]", name)

    card = Path(__file__).parent / "README_MODEL_CARD.md"
    if card.exists():
        shutil.copy2(card, exp / "README.md")
        print("[CARD] README.md installed from README_MODEL_CARD.md")

    if a.add_vision:
        add_vision(exp, meta, a.repo_id, a.hf_token, exp_idx, base_idx)

    if not a.skip_hash:
        regen_checksums(exp)
    print("\nDone.")


if __name__ == "__main__":
    main()