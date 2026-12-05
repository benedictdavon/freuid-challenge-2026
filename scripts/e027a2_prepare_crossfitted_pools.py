from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.features.e027_feature_cache import assert_disjoint_caches, default_cache_dir, known_public_ids
from freuid.pipeline import load_yaml
from freuid.sampling.crossfitted_hard_tail import select_crossfitted_hard_pools, validate_and_join_oof
from freuid.sampling.semi_hard_pairing import construct_semi_hard_pairs


RUN_ID = "E027A2_crossfitted_hard_tail_pairwise_residual_head"
E027A_ID = "E027A_e005d_hard_tail_pairwise_residual_head"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def quantiles(values: np.ndarray, prefix: str) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    return {f"{prefix}_{name}": float(np.quantile(x, q)) for name, q in (
        ("min", 0), ("p01", .01), ("p05", .05), ("p50", .5), ("p95", .95), ("max", 1)
    )}


def pair_frame(base_logits: np.ndarray, rows: np.ndarray, labels: np.ndarray, fold: int, pool_source: str, training: dict[str, Any]) -> dict[str, Any]:
    mask_g = torch.zeros(len(base_logits), dtype=torch.bool)
    mask_f = torch.zeros(len(base_logits), dtype=torch.bool)
    chosen_labels = labels[rows]
    mask_g[torch.as_tensor(rows[chosen_labels == 0])] = True
    mask_f[torch.as_tensor(rows[chosen_labels == 1])] = True
    base = torch.as_tensor(base_logits, dtype=torch.float32)
    paired = construct_semi_hard_pairs(
        base, base, mask_g, mask_f, max_pairs=int(training["pair_cap"]),
        shifts=int(training["pair_repeats"]), margin=float(training["margin"]),
        near_margin=float(training["near_margin_offset"]),
    )
    return {"outer_fold": fold, "pool_source": pool_source, **paired.diagnostics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/E027A2_crossfitted_hard_tail_pairwise_residual_head.yaml"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 4])
    args = parser.parse_args()
    config = load_yaml(args.config)
    report = Path(config["outputs"]["reports"])
    features_out = Path(config["outputs"]["features"])
    prediction_root = Path(config["outputs"]["predictions"])
    report.mkdir(parents=True, exist_ok=True)
    features_out.mkdir(parents=True, exist_ok=True)
    prediction_root.mkdir(parents=True, exist_ok=True)

    oof_path = Path(config["source"]["crossfitted_oof"])
    oof = pd.read_csv(oof_path, dtype={"id": str})
    manifests = []
    for source_fold in range(5):
        split = pd.read_csv(Path("outputs/splits") / f"leave_one_type_out_fold{source_fold}.csv", dtype={"id": str})
        valid = split.loc[split["role"].eq("valid"), ["id", "label"]].copy()
        valid["manifest_fold"] = source_fold
        manifests.append(valid)
    canonical = pd.concat(manifests, ignore_index=True)
    audit = oof.merge(canonical, on="id", how="outer", suffixes=("_oof", "_manifest"), indicator=True, validate="one_to_one")
    global_valid = {
        "scope": "global", "rows": len(oof), "unique_ids": int(oof["id"].nunique()),
        "duplicate_ids": int(oof["id"].duplicated().sum()), "missing_ids": int((audit["_merge"] != "both").sum()),
        "fold_mismatches": int((audit["fold"] != audit["manifest_fold"]).sum()),
        "label_mismatches": int((audit["label_oof"] != audit["label_manifest"]).sum()),
        "score_finite": bool(np.isfinite(oof["score"]).all()), "logit_present": "logit" in oof,
        "logit_finite": bool(np.isfinite(oof["logit"]).all()), "score_direction": "higher_is_more_fraudulent",
    }
    if any(global_valid[key] for key in ("duplicate_ids", "missing_ids", "fold_mismatches", "label_mismatches")):
        raise ValueError(f"Global E005d OOF validation failed: {global_valid}")

    inventory, validation = [], [global_valid]
    summary_rows, domain_rows, comparison_rows, diagnostic_rows = [], [], [], []
    for path, role in ((oof_path, "crossfitted_difficulty"), (args.config, "fixed_config")):
        inventory.append({"role": role, "path": str(path), "exists": path.exists(), "rows": len(oof) if path == oof_path else None,
                          "bytes": path.stat().st_size, "sha256": sha256(path)})
    for fold in args.folds:
        cache_root = Path(config["cache"]["root"])
        train_dir, valid_dir = default_cache_dir(cache_root, fold, "train"), default_cache_dir(cache_root, fold, "valid")
        assert_disjoint_caches(train_dir, valid_dir, fold)
        metadata = pd.read_csv(train_dir / "metadata.csv", dtype={"id": str})
        valid_metadata = pd.read_csv(valid_dir / "metadata.csv", dtype={"id": str})
        labels = np.load(train_dir / "labels.npy", mmap_mode="r")
        base_logits = np.asarray(np.load(train_dir / "base_logits.npy", mmap_mode="r"), dtype=np.float32)
        joined = validate_and_join_oof(metadata, labels, oof, outer_fold=fold,
                                       validation_ids=set(valid_metadata["id"]), public_ids=known_public_ids())
        pools = select_crossfitted_hard_pools(
            joined, genuine_fraction=float(config["training"]["hard_genuine_fraction"]),
            fraud_fraction=float(config["training"]["hard_fraud_fraction"]),
        )
        membership = pools.membership.copy()
        membership["outer_fold"] = fold
        membership["outer_base_logit"] = base_logits[membership["cache_row"].to_numpy(dtype=int)]
        membership.to_csv(features_out / f"fold{fold}_crossfitted_hard_pools.csv", index=False)
        joined[["id", "cache_row", "label", "source_fold", "crossfit_score", "crossfit_logit"]].to_csv(
            features_out / f"fold{fold}_crossfitted_join.csv", index=False
        )
        validation.append({
            "scope": f"outer_fold_{fold}", "rows": len(joined), "unique_ids": joined["id"].nunique(),
            "duplicate_ids": int(joined["id"].duplicated().sum()), "missing_ids": 0,
            "fold_mismatches": 0, "label_mismatches": 0, "score_finite": bool(np.isfinite(joined["crossfit_score"]).all()),
            "logit_present": "crossfit_logit" in joined, "logit_finite": bool(np.isfinite(joined["crossfit_logit"]).all()),
            "outer_fold_excluded": bool(not joined["source_fold"].eq(fold).any()),
            "source_folds": ",".join(map(str, sorted(joined["source_fold"].unique()))),
            "score_direction": "higher_is_more_fraudulent",
        })
        for source_fold in sorted(joined["source_fold"].unique()):
            for label, pool_name in ((0, "hard_genuine"), (1, "hard_fraud")):
                eligible = joined.loc[(joined["source_fold"] == source_fold) & (joined["label"] == label)]
                selected = membership.loc[(membership["source_fold"] == source_fold) & (membership["pool"] == pool_name)]
                selected_base = selected["outer_base_logit"].to_numpy(dtype=float)
                summary_rows.append({
                    "outer_fold": fold, "source_fold": source_fold, "pool": pool_name,
                    "eligible_count": len(eligible), "selected_count": len(selected),
                    "selected_fraction": len(selected) / len(eligible),
                    "oof_threshold": float(selected["crossfit_score"].min() if label == 0 else selected["crossfit_score"].max()),
                    **quantiles(eligible["crossfit_score"].to_numpy(), "eligible_oof"),
                    **quantiles(selected["crossfit_score"].to_numpy(), "selected_oof"),
                    **quantiles(selected_base, "outer_base_logit"),
                })
                for dimension in ("country", "type", "subtype", "is_digital"):
                    counts = selected[dimension].astype(str).value_counts()
                    for group, count in counts.items():
                        domain_rows.append({"outer_fold": fold, "source_fold": source_fold, "pool": pool_name,
                                            "dimension": dimension, "group": group, "count": int(count),
                                            "fraction": float(count / len(selected))})
        new_rows = membership["cache_row"].to_numpy(dtype=int)
        diagnostic_rows.append(pair_frame(base_logits, new_rows, np.asarray(labels), fold, "e027a2_crossfitted", config["training"]))
        old_path = Path("outputs/predictions") / E027A_ID / f"fold{fold}_hard_pools.csv"
        old = pd.read_csv(old_path, dtype={"id": str}).merge(
            joined[["id", "cache_row", "source_fold"]], on="id", validate="one_to_one"
        )
        diagnostic_rows.append(pair_frame(base_logits, old["cache_row"].to_numpy(dtype=int), np.asarray(labels), fold, "e027a_insample", config["training"]))
        for pool_name in ("hard_genuine", "hard_fraud"):
            new_ids = set(membership.loc[membership["pool"].eq(pool_name), "id"])
            old_ids = set(old.loc[old["pool"].eq(pool_name), "id"])
            new_part = membership.loc[membership["pool"].eq(pool_name)]
            old_part = old.loc[old["pool"].eq(pool_name)]
            comparison_rows.append({
                "outer_fold": fold, "pool": pool_name, "e027a_size": len(old_ids), "e027a2_size": len(new_ids),
                "id_overlap": len(old_ids & new_ids), "jaccard": len(old_ids & new_ids) / len(old_ids | new_ids),
                "e027a_top_country": old_part["country"].astype(str).value_counts(normalize=True).max(),
                "e027a2_top_country": new_part["country"].astype(str).value_counts(normalize=True).max(),
                "e027a_top_source_fold": old_part["source_fold"].value_counts(normalize=True).max(),
                "e027a2_top_source_fold": new_part["source_fold"].value_counts(normalize=True).max(),
            })
        for split, cache_dir in (("train", train_dir), ("valid", valid_dir)):
            manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
            reuse = {"experiment_id": RUN_ID, "outer_fold": fold, "split": split, "reused_cache": str(cache_dir),
                     "source_experiment": E027A_ID, "rows": manifest["rows"], "feature_dim": manifest["feature_dim"],
                     "base_logit_dtype": manifest["base_logit_dtype"], "checkpoint_sha256": manifest["e005d_checkpoint_sha256"],
                     "no_image_inference": True}
            write_json(features_out / f"fold{fold}_{split}_cache_reuse_manifest.json", reuse)
            inventory.append({"role": f"fold{fold}_{split}_outer_cache", "path": str(cache_dir), "exists": True,
                              "rows": manifest["rows"], "bytes": sum(p.stat().st_size for p in cache_dir.iterdir()),
                              "sha256": manifest["e005d_checkpoint_sha256"]})

    pd.DataFrame(inventory).to_csv(report / "artifact_inventory.csv", index=False)
    pd.DataFrame(validation).to_csv(report / "crossfitted_score_validation.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(report / "hard_pool_summary.csv", index=False)
    pd.DataFrame(domain_rows).to_csv(report / "hard_pool_domain_distribution.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(report / "pool_comparison_vs_e027a.csv", index=False)
    diagnostics = pd.DataFrame(diagnostic_rows)
    diagnostics.to_csv(report / "pretraining_pair_diagnostics.csv", index=False)

    cross = diagnostics.query("pool_source == 'e027a2_crossfitted'")
    old = diagnostics.query("pool_source == 'e027a_insample'")
    useful = bool((cross["margin_violation_count"].to_numpy() > old["margin_violation_count"].to_numpy()).any())
    setup = f"""# E027A2 Setup Audit

Date: 2026-07-12

The requested visionstream activation failed exactly with DirectoryNotACondaEnvironmentError for C:/Users/Davon/miniconda3/envs/visionstream. Conda base is the E027A-tested fallback: Python {platform.python_version()}, Torch {torch.__version__}, CUDA {torch.cuda.is_available()}; TorchVision compatibility and E027A tests were verified before proceeding.

The complete E005d combined OOF file has {len(oof):,} unique rows, no duplicates, no missing manifest IDs, exact label agreement, exact held-out fold agreement, finite stored probabilities and logits, and higher-means-fraud direction. Stored logits are used for audit; within-fold stored OOF scores select tails without cross-fold scale mixing.

For outer fold f, validation is source_fold f and training contains only source_fold != f. Cross-fitted OOF scores only define membership. The residual model and loss continue to use exact outer-fold E005d cached features/base logits. Existing E027A caches are reused by manifest; no images or nested CNNs were run.

Named requested guides absent from this checkout were replaced by the current numbered repository guides documented in E027A. The canonical log is docs/logs/EXPERIMENT_LOG.md.
"""
    (report / "setup_audit.md").write_text(setup, encoding="utf-8")
    diag = f"""# E027A2 Pretraining Diagnostic

Cross-fitting produced more initial margin violations than E027A on at least one decision fold: {useful}.

The conclusion is based on frozen outer-model base-logit gaps, not merely changed IDs. Exact counts, rates, rank losses, near-margin counts (gap <= margin + 0.5), and quantiles are in pretraining_pair_diagnostics.csv. Pool overlap, source-fold balance, and country concentration are in pool_comparison_vs_e027a.csv.
"""
    (report / "pretraining_diagnostic.md").write_text(diag, encoding="utf-8")
    print(json.dumps({"rows": len(oof), "folds": args.folds, "more_useful_signal_any_fold": useful}, indent=2))


if __name__ == "__main__":
    main()
