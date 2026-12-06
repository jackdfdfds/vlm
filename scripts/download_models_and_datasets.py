#!/usr/bin/env python3
"""Download validation/test splits and missing Qwen-VL models using HF-Mirror or ModelScope.

Follows the Experiment Manual principle: Training-Free -> download ONLY validation/test splits.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def resolve_or_download_model(model_id: str, output_dir: Path, source: str = "modelscope") -> Path:
    short_name = model_id.split("/")[-1]
    for candidate in [
        Path("/model/HuggingFace/Qwen") / short_name,
        Path("/model/ModelScope/Qwen") / short_name,
        output_dir / short_name,
    ]:
        if candidate.exists() and any(candidate.glob("*.safetensors")):
            print(f"[Model] Found existing local weights: {candidate}")
            return candidate

    target = output_dir / short_name
    target.mkdir(parents=True, exist_ok=True)
    if source == "modelscope":
        from modelscope import snapshot_download

        print(f"[Model] Downloading {model_id} via ModelScope -> {target}")
        snapshot_download(model_id, local_dir=str(target))
    else:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from huggingface_hub import snapshot_download

        print(f"[Model] Downloading {model_id} via HF-Mirror -> {target}")
        snapshot_download(repo_id=model_id, local_dir=str(target))
    return target


def download_dataset(name: str, output_dir: Path, max_samples: int | None = None) -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from datasets import load_dataset

    ds_map = {
        "convbench": ("ConvBench/ConvBench", None, "test"),
        "docvqa_val": ("lmms-lab/DocVQA", "DocVQA", "validation"),
        "textvqa_val": ("lmms-lab/textvqa", None, "validation"),
        "gqa_val": ("lmms-lab/GQA", "testdev_balanced_instructions", "testdev"),
        "vqav2_val": ("HuggingFaceM4/VQAv2", None, "validation"),
        "mmdu": ("laolao77/MMDU", None, "train"),
    }
    if name not in ds_map:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(ds_map.keys())}")
    repo, config, split = ds_map[name]
    split_expr = f"{split}[:{max_samples}]" if max_samples else split
    save_path = output_dir / name
    print(f"[Dataset] Loading {repo} ({config}, {split_expr}) -> {save_path}")
    ds = load_dataset(repo, config, split=split_expr)
    ds.save_to_disk(str(save_path))
    print(f"[Dataset] Saved {len(ds)} records to {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download models and val/test splits for Ch3.")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("VLM_DATA_DIR", "/root/vlm_data")))
    parser.add_argument(
        "--models",
        nargs="*",
        default=[],
        help="Model IDs, e.g. Qwen/Qwen2.5-VL-7B-Instruct Qwen/Qwen3-VL-4B-Thinking",
    )
    parser.add_argument("--source", choices=["modelscope", "hf"], default="modelscope")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=[],
        help="Dataset keys: convbench docvqa_val textvqa_val gqa_val vqav2_val mmdu",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    for m in args.models:
        resolve_or_download_model(m, args.data_dir / "models", source=args.source)
    for d in args.datasets:
        download_dataset(d, args.data_dir / "datasets", max_samples=args.max_samples)


if __name__ == "__main__":
    main()
