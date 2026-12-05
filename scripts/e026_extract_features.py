#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.features.e026_feature_cache import EXPERIMENT_ID, default_cache_dir, extract_cache, fold_frame
from freuid.pipeline import RunLogger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract compact frozen E005d text/code token caches for E026.")
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--splits", nargs="+", choices=["train", "valid"], default=["train", "valid"])
    parser.add_argument("--output-root", type=Path, default=Path("outputs/features") / EXPERIMENT_ID)
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-valid-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=3.0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for E026 extraction but unavailable")
    root = args.output_root / str(args.sample_name) if args.sample_name else args.output_root
    root.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(root / "extract_features.log")
    summaries = []
    try:
        for fold in args.folds:
            for split in args.splits:
                max_rows = args.max_train_rows if split == "train" else args.max_valid_rows
                _config, frame = fold_frame(int(fold), split, max_rows=max_rows, seed=42)
                logger.section(f"fold{fold}_{split}")
                logger.item("rows", len(frame))
                cache_dir = default_cache_dir(root, int(fold), split)
                requested_batch = int(args.batch_size)
                candidates = list(dict.fromkeys([requested_batch, min(requested_batch, 64), min(requested_batch, 32)]))
                oom_adjustments = []
                for candidate_batch in candidates:
                    try:
                        summary = extract_cache(
                            fold=int(fold),
                            split=split,
                            cache_dir=cache_dir,
                            frame=frame,
                            batch_size=int(candidate_batch),
                            num_workers=int(args.num_workers),
                            device=device,
                            amp=not args.no_amp,
                            min_free_gb=float(args.min_free_gb),
                            force=bool(args.force or oom_adjustments),
                            logger=logger,
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        oom_adjustments.append({"failed_batch_size": int(candidate_batch), "next_action": "clear_cuda_and_reduce_batch"})
                        torch.cuda.empty_cache()
                else:
                    raise RuntimeError(f"E026 extraction exhausted OOM batch fallbacks: {candidates}")
                summary["requested_batch_size"] = requested_batch
                summary["oom_adjustments"] = oom_adjustments
                summaries.append(summary)
        fold_tag = "_".join(str(int(fold)) for fold in args.folds)
        split_tag = "_".join(str(split) for split in args.splits)
        summary_path = root / f"extraction_summary_folds_{fold_tag}_{split_tag}.json"
        if summary_path.exists() and not args.force:
            revision = 2
            while summary_path.with_name(f"{summary_path.stem}_r{revision}{summary_path.suffix}").exists():
                revision += 1
            summary_path = summary_path.with_name(f"{summary_path.stem}_r{revision}{summary_path.suffix}")
        summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
        print(summary_path)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
