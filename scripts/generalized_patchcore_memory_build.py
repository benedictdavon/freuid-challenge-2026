#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import load_patch_feature_cache
from freuid.anomaly.patchcore_category_memory import build_category_memory_bank, save_category_memory_bank


E024A_LABEL = "E024A_vanilla_patchcore_e005d_features"
E024B_LABEL = "E024B_generalized_patchcore_e005d_features"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build category-conditioned genuine-only PatchCore memory banks.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/anomaly") / E024A_LABEL)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/anomaly") / E024B_LABEL)
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--max-memory-patches", type=int, default=100000)
    parser.add_argument("--max-memory-patches-per-category", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    suffix = f"_{args.sample_name}" if args.sample_name else ""
    summaries = []
    for fold in args.folds:
        train_path = args.feature_dir / f"fold{fold}_train{suffix}_patch_features.npz"
        valid_path = args.feature_dir / f"fold{fold}_valid{suffix}_patch_features.npz"
        train_cache = load_patch_feature_cache(train_path)
        validation_ids = load_patch_feature_cache(valid_path)["ids"] if valid_path.exists() else None
        memory = build_category_memory_bank(
            train_cache=train_cache,
            validation_ids=validation_ids,
            max_memory_patches=args.max_memory_patches,
            max_memory_patches_per_category=args.max_memory_patches_per_category,
            seed=args.seed,
        )
        output_path = args.output_dir / f"fold{fold}{suffix}_category_memory_bank.pt"
        save_category_memory_bank(output_path, memory, fold=int(fold))
        summaries.append({"fold": int(fold), "memory_path": str(output_path), **memory["metadata"]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / f"generalized_memory_summary{suffix}.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
