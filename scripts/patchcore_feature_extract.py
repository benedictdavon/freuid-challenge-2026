#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import default_patch_feature_path, extract_patch_features_for_frame, load_fold_frame
from freuid.pipeline import RunLogger


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen E005d spatial patch features for PatchCore.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--splits", nargs="+", default=["train", "valid"], choices=["train", "valid"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/anomaly/E024A_vanilla_patchcore_e005d_features"))
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--train-genuine-only", action="store_true")
    parser.add_argument("--max-train-genuine-rows", type=int, default=None)
    parser.add_argument("--max-valid-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--spatial-size", type=int, default=8)
    parser.add_argument("--max-patches-per-image", type=int, default=64)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--include-visual-stats", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = RunLogger(args.output_dir / f"patch_feature_extract{('_' + args.sample_name) if args.sample_name else ''}.log")
    summaries = []
    for fold in args.folds:
        for split in args.splits:
            max_rows = args.max_train_rows if split == "train" else args.max_valid_rows
            config, frame, config_path, checkpoint_path = load_fold_frame(int(fold), split, max_rows=max_rows)
            if split == "train" and (args.train_genuine_only or args.max_train_genuine_rows is not None):
                frame = frame.loc[frame["label"].astype(int) == 0].copy()
                if args.max_train_genuine_rows is not None:
                    frame = frame.head(int(args.max_train_genuine_rows)).copy()
            output_path = default_patch_feature_path(int(fold), split, args.sample_name)
            if args.output_dir != output_path.parent:
                suffix = f"_{args.sample_name}" if args.sample_name else ""
                output_path = args.output_dir / f"fold{fold}_{split}{suffix}_patch_features.npz"
            if output_path.exists() and not args.force:
                summaries.append({"fold": int(fold), "split": split, "output_path": str(output_path), "skipped_existing": True})
                continue
            log.section(f"fold{fold}_{split}")
            log.item("config", config_path)
            log.item("checkpoint", checkpoint_path)
            log.item("rows", len(frame))
            summary = extract_patch_features_for_frame(
                config=config,
                checkpoint_path=checkpoint_path,
                frame=frame,
                fold=int(fold),
                split=split,
                output_path=output_path,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=device,
                logger=log,
                spatial_size=args.spatial_size,
                max_patches_per_image=args.max_patches_per_image,
                include_visual_stats=bool(args.include_visual_stats),
            )
            summary.update({"fold": int(fold), "split": split, "config_path": str(config_path), "checkpoint_path": str(checkpoint_path)})
            summaries.append(summary)
    if device.type == "cuda":
        summaries.append({"peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated(device) / (1024**3))})
    summary_path = args.output_dir / f"patch_feature_extract_summary{('_' + args.sample_name) if args.sample_name else ''}.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    log.item("summary", summary_path)
    log.close()
    print(summary_path)


if __name__ == "__main__":
    main()
