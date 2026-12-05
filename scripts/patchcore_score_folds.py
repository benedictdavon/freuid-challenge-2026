#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import EXPERIMENT_LABEL, load_patch_feature_cache
from freuid.anomaly.patchcore_memory import load_memory_bank
from freuid.anomaly.patchcore_scoring import score_patch_feature_cache, write_score_frame
from freuid.fields.selective_anchor import metric_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Score validation patch features against a fold-local PatchCore memory bank.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/anomaly") / EXPERIMENT_LABEL)
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / EXPERIMENT_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / EXPERIMENT_LABEL)
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--patch-chunk-size", type=int, default=1024)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    suffix = f"_{args.sample_name}" if args.sample_name else ""
    summaries = []
    all_metrics = []
    for fold in args.folds:
        valid_path = args.feature_dir / f"fold{fold}_valid{suffix}_patch_features.npz"
        memory_path = args.feature_dir / f"fold{fold}{suffix}_memory_bank.npz"
        valid_cache = load_patch_feature_cache(valid_path)
        memory = load_memory_bank(memory_path)
        scores = score_patch_feature_cache(
            valid_cache=valid_cache,
            memory_features=memory["memory_features"],
            fold=int(fold),
            device=device,
            patch_chunk_size=args.patch_chunk_size,
        )
        output_path = args.prediction_dir / f"fold{fold}_patchcore_scores{suffix}.csv"
        write_score_frame(output_path, scores)
        metric_rows = []
        for col in [column for column in scores.columns if column.startswith("patchcore_") and column.endswith("_distance")]:
            row = {"fold": int(fold), "method": col, **metric_bundle(scores["label"].to_numpy(dtype=int), scores[col].to_numpy(dtype=float))}
            metric_rows.append(row)
            all_metrics.append(row)
        args.report_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = args.report_dir / f"fold{fold}_metrics{suffix}.csv"
        import pandas as pd

        pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
        summaries.append(
            {
                "fold": int(fold),
                "scores": str(output_path),
                "metrics": str(metrics_path),
                "rows": int(len(scores)),
                "memory_patch_count": int(memory["memory_patch_count"]),
                "feature_dim": int(memory["feature_dim"]),
                "mean_runtime_ms": float(scores["runtime_ms"].mean()),
            }
        )
    summary_path = args.report_dir / f"patchcore_score_summary{suffix}.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()

