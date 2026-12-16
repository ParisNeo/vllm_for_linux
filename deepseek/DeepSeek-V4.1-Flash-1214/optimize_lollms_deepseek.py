
#!/usr/bin/env python3
"""Optimize a LoLLMs (LM Studio-style) DeepSeek-V4.1-Flash-1214 config.

Reads/writes ``config.json`` inside the given model directory to apply
memory-efficient defaults tuned for the 1214 release. Idempotent: safe to run
multiple times.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULTS = {
    "torch_dtype": "bfloat16",
    "attn_implementation": "flash_attention_2",
    "use_cache": True,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir",
        type=Path,
        help="Path to the local model directory containing config.json",
    )
    parser.add_argument(
        "--max-position-embeddings",
        type=int,
        default=None,
        help="Optional override for max_position_embeddings",
    )
    return parser


def optimize_config(model_dir: Path, max_position_embeddings: int | None) -> None:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found at {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    for key, value in DEFAULTS.items():
        cfg[key] = value

    if max_position_embeddings is not None:
        cfg["max_position_embeddings"] = max_position_embeddings

    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print(f"[OK] Optimized {config_path}")


def main() -> None:
    args = build_parser().parse_args()
    optimize_config(args.model_dir, args.max_position_embeddings)


if __name__ == "__main__":
    main()
