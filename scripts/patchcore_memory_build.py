#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import EXPERIMENT_LABEL, default_patch_feature_path, load_patch_feature_cache
from freuid.anomaly.patchcore_memory import build_genuine_memory_bank, save_memory_bank


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a genuine-only PatchCore memory bank from train patch features.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/anomaly") / EXPERIMENT_LABEL)
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--max-patches-per-image", type=int, default=64)
    parser.add_argument("--max-memory-patches", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summaries = []
    for fold in args.folds:
        suffix = f"_{args.sample_name}" if args.sample_name else ""
        train_path = args.feature_dir / f"fold{fold}_train{suffix}_patch_features.npz"
        valid_path = args.feature_dir / f"fold{fold}_valid{suffix}_patch_features.npz"
        if not train_path.exists():
            train_path = default_patch_feature_path(int(fold), "train", args.sample_name)
        train_cache = load_patch_feature_cache(train_path)
        validation_ids = load_patch_feature_cache(valid_path)["ids"] if valid_path.exists() else None
        memory = build_genuine_memory_bank(
            train_cache=train_cache,
            validation_ids=validation_ids,
            max_patches_per_image=args.max_patches_per_image,
            max_memory_patches=args.max_memory_patches,
            seed=args.seed,
        )
        output_path = args.feature_dir / f"fold{fold}{suffix}_memory_bank.npz"
        save_memory_bank(output_path, memory)
        summaries.append({"fold": int(fold), "memory_path": str(output_path), **{key: int(memory[key]) for key in ["genuine_image_count", "memory_patch_count", "feature_dim"]}})
    summary_path = args.feature_dir / f"patchcore_memory_summary{('_' + args.sample_name) if args.sample_name else ''}.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()

