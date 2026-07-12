#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import load_patch_feature_cache
from freuid.anomaly.patchcore_category_memory import load_category_memory_bank
from freuid.anomaly.patchcore_category_scoring import GPC_SCORE_COLUMNS, score_category_patch_feature_cache, write_category_score_frame
from freuid.fields.selective_anchor import metric_bundle


E024A_LABEL = "E024A_vanilla_patchcore_e005d_features"
E024B_LABEL = "E024B_generalized_patchcore_e005d_features"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score validation features with generalized/category-conditioned PatchCore.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/anomaly") / E024A_LABEL)
    parser.add_argument("--memory-dir", type=Path, default=Path("outputs/anomaly") / E024B_LABEL)
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / E024B_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / E024B_LABEL)
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    suffix = f"_{args.sample_name}" if args.sample_name else ""
    summaries = []
    for fold in args.folds:
        valid_cache = load_patch_feature_cache(args.feature_dir / f"fold{fold}_valid{suffix}_patch_features.npz")
        memory = load_category_memory_bank(args.memory_dir / f"fold{fold}{suffix}_category_memory_bank.pt", device=device)
        scores = score_category_patch_feature_cache(valid_cache=valid_cache, memory_bank=memory, fold=int(fold), device=device)
        output_path = args.prediction_dir / f"fold{fold}_generalized_patchcore_scores{suffix}.csv"
        write_category_score_frame(output_path, scores)
        metric_rows = []
        for col in GPC_SCORE_COLUMNS:
            metric_rows.append({"fold": int(fold), "method": col, **metric_bundle(scores["label"].to_numpy(dtype=int), scores[col].to_numpy(dtype=float))})
        args.report_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = args.report_dir / f"fold{fold}_metrics{suffix}.csv"
        pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
        summaries.append(
            {
                "fold": int(fold),
                "scores": str(output_path),
                "metrics": str(metrics_path),
                "rows": int(len(scores)),
                "mean_runtime_ms": float(scores["runtime_ms"].mean()),
                "global_memory_patch_count": int(memory["metadata"]["global_memory_patch_count"]),
                "selected_category_patch_counts": memory["metadata"]["selected_category_patch_counts"],
            }
        )
    summary_path = args.report_dir / f"generalized_score_summary{suffix}.json"
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
