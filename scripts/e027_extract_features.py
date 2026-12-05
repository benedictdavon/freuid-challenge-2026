from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.features.e027_feature_cache import build_cache_from_e014, default_cache_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and convert E014 global pooled features for E027A.")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 4])
    parser.add_argument("--splits", nargs="+", default=["train", "valid"])
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("outputs/features/E027A_e005d_hard_tail_pairwise_residual_head"),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    summaries = []
    for fold in args.folds:
        for split in args.splits:
            summaries.append(
                build_cache_from_e014(
                    fold=fold,
                    split=split,
                    cache_dir=default_cache_dir(args.cache_root, fold, split),
                    force=args.force,
                )
            )
    summary_path = args.cache_root / "cache_conversion_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summaries, handle, indent=2)
        handle.write(chr(10))
    print(summary_path)


if __name__ == "__main__":
    main()
