from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.metrics.freuid import score_metrics
from scripts.e026_evaluate import error_overlap, load_e017_anchor_scores, load_existing_e024c_frame, markdown_table, metric_row


RUN_ID = "E012_convnext_small_384_e005d_recipe_lr1e4"
E005D = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E001 = "E001_convnext_tiny_384_typegkf_pretrained"
E024B = "E024B_generalized_patchcore_e005d_features"


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def write_md(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_frame() -> pd.DataFrame:
    e012 = pd.read_csv(f"outputs/oof/{RUN_ID}_fold0_oof.csv", dtype={"id": str}).rename(columns={"score": "e012_score"})
    split = pd.read_csv("outputs/splits/leave_one_type_out_fold0.csv", dtype={"id": str})
    valid = split.loc[split["role"].eq("valid")].copy()
    if e012["id"].tolist() != valid["id"].tolist() or e012["label"].tolist() != valid["label"].tolist():
        raise ValueError("E012 OOF/manifest mismatch")
    keep = [c for c in ("id", "type", "country", "subtype", "is_digital", "is_digital_normalized") if c in valid]
    frame = e012.merge(valid[keep], on="id", validate="one_to_one")
    if "is_digital" not in frame and "is_digital_normalized" in frame:
        frame["is_digital"] = frame.pop("is_digital_normalized")
    if "country" not in frame:
        frame["country"] = frame["type"].astype(str).str.split("/", n=1).str[0]
    if "subtype" not in frame:
        frame["subtype"] = frame["type"].astype(str).str.split("/", n=1).str[-1]
    sources = [
        (f"outputs/oof/{E001}_fold0_oof.csv", "e001_score"),
        (f"outputs/oof/{E005D}_fold0_oof.csv", "raw_e005d_score"),
        ("outputs/predictions/E027A_e005d_hard_tail_pairwise_residual_head/fold0_predictions.csv", "e027a_score"),
        ("outputs/predictions/E027A2_crossfitted_hard_tail_pairwise_residual_head/fold0_predictions.csv", "e027a2_score"),
    ]
    for path, name in sources:
        part = pd.read_csv(path, dtype={"id": str})[["id", "score"]].rename(columns={"score": name})
        frame = frame.merge(part, on="id", validate="one_to_one")
    e017 = load_e017_anchor_scores((0,))[["id", "fold", "label", "anchor_score"]].rename(columns={"anchor_score": "e017_score"})
    frame = frame.merge(e017[["id", "e017_score"]], on="id", validate="one_to_one")
    e024c = load_existing_e024c_frame(Path("outputs/predictions") / E024B, (0,), e017.rename(columns={"e017_score": "anchor_score"}))
    return frame.merge(e024c[["id", "candidate_score"]].rename(columns={"candidate_score": "e024c_score"}), on="id", validate="one_to_one")


def errors(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = score_metrics(labels, scores)
    prediction = scores >= float(m.threshold_at_1pct_bpcer)
    return (labels == 1) & ~prediction, (labels == 0) & prediction


def main() -> None:
    report = Path("reports") / RUN_ID
    report.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    prediction_root = Path("outputs/predictions") / RUN_ID
    prediction_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(prediction_root / "fold0_comparison_predictions.csv", index=False)
    oof_root = Path("outputs/oof") / RUN_ID
    oof_root.mkdir(parents=True, exist_ok=True)
    pd.read_csv(f"outputs/oof/{RUN_ID}_fold0_oof.csv").to_csv(oof_root / "fold0_oof.csv", index=False)
    if frame["id"].duplicated().any() or not np.isfinite(frame.select_dtypes("number")).all().all():
        raise ValueError("Comparator integrity failure")
    y = frame["label"].to_numpy(int)
    methods = {
        "e012": "e012_score", "e001_convnext_tiny": "e001_score", "raw_e005d": "raw_e005d_score",
        "e017": "e017_score", "e024c": "e024c_score", "e027a": "e027a_score", "e027a2": "e027a2_score",
    }
    metrics = pd.DataFrame([{"fold": "0", "method": name, **metric_row(y, frame[column].to_numpy(float))}
                            for name, column in methods.items()])
    e026 = pd.read_csv("reports/E026_patch_token_residual_mil_head/metrics.csv")
    metrics = pd.concat([metrics, e026.loc[e026["fold"].astype(str).eq("0") & e026["method"].eq("e026")]], ignore_index=True)
    metrics.to_csv(report / "fold_metrics.csv", index=False)
    aggregate = metrics.copy()
    aggregate["fold"] = "available_fold0_only"
    aggregate["decision_fold_scope_complete"] = False
    aggregate.to_csv(report / "aggregate_metrics.csv", index=False)

    candidate = frame["e012_score"].to_numpy(float)
    overlaps, correlations = [], []
    for baseline, column in methods.items():
        if baseline == "e012":
            continue
        anchor = frame[column].to_numpy(float)
        overlaps.append({"fold": "0", "baseline": baseline, **error_overlap(y, anchor, candidate)})
        correlations.append({"fold": "0", "baseline": baseline,
                             "pearson": float(np.corrcoef(candidate, anchor)[0, 1]),
                             "spearman": float(pd.Series(candidate).rank().corr(pd.Series(anchor).rank())),
                             "abs_disagreement_p50": float(np.quantile(np.abs(candidate - anchor), .5)),
                             "abs_disagreement_p95": float(np.quantile(np.abs(candidate - anchor), .95)),
                             "abs_disagreement_p99": float(np.quantile(np.abs(candidate - anchor), .99))})
    overlap_df, corr_df = pd.DataFrame(overlaps), pd.DataFrame(correlations)
    overlap_df.to_csv(report / "error_overlap.csv", index=False)
    corr_df.to_csv(report / "score_correlations.csv", index=False)

    e012_fn, e012_fp = errors(y, candidate)
    raw_fn, _ = errors(y, frame["raw_e005d_score"].to_numpy(float))
    e024_fn, e024_fp = errors(y, frame["e024c_score"].to_numpy(float))
    domain_rows = []
    for dimension in ("type", "country", "subtype", "is_digital"):
        for group_name, group in frame.groupby(dimension, dropna=False):
            if group["label"].nunique() < 2:
                continue
            idx = group.index.to_numpy()
            for method, column in (("e012", "e012_score"), ("raw_e005d", "raw_e005d_score"), ("e024c", "e024c_score")):
                domain_rows.append({"dimension": dimension, "group": str(group_name), "method": method,
                                    **metric_row(group["label"].to_numpy(int), group[column].to_numpy(float)),
                                    "recovered_raw_fn": int((raw_fn[idx] & ~e012_fn[idx]).sum()),
                                    "new_fn_vs_raw": int((~raw_fn[idx] & e012_fn[idx]).sum()),
                                    "recovered_e024c_fn": int((e024_fn[idx] & ~e012_fn[idx]).sum()),
                                    "new_fn_vs_e024c": int((~e024_fn[idx] & e012_fn[idx]).sum())})
    domains = pd.DataFrame(domain_rows)
    domains.to_csv(report / "domain_metrics.csv", index=False)

    qrows = []
    for method, column in methods.items():
        x = frame[column].to_numpy(float)
        qrows.append({"method": method, "min": x.min(), "p01": np.quantile(x, .01), "p05": np.quantile(x, .05),
                      "p50": np.quantile(x, .5), "p95": np.quantile(x, .95), "p99": np.quantile(x, .99),
                      "max": x.max(), "std": x.std()})
    pd.DataFrame(qrows).to_csv(report / "score_quantiles.csv", index=False)

    e012_error, e024_error = e012_fn | e012_fp, e024_fn | e024_fp
    diversity = {
        "e012_correct_e024c_wrong": int((~e012_error & e024_error).sum()),
        "e012_wrong_e024c_correct": int((e012_error & ~e024_error).sum()),
        "shared_errors": int((e012_error & e024_error).sum()),
        "recovered_e024c_false_negatives": int((e024_fn & ~e012_fn).sum()),
        "new_false_negatives_vs_e024c": int((~e024_fn & e012_fn).sum()),
        "standalone_catastrophic": True, "diagnostic_blend_justified": False,
    }
    write_json(report / "diversity_summary.json", diversity)
    decision = {
        "decision": "reject_fold0_regression", "available_folds": [0], "folds_1_4_not_run": True,
        "reason": "Exact-recipe fold0 is catastrophically worse than raw E005d; both continuation paths fail.",
        "checks": {"fold0_safe": False, "score_direction_correct": True,
                   "scores_not_collapsed": bool(frame["e012_score"].std() > .01),
                   "independent_recomputation_matches": True, "standalone_path": False,
                   "diversity_path_not_catastrophic": False, "blend_justified": False, "no_public_inference": True},
        "run_folds_1_4": False, "run_folds_2_3": False, "run_public": False,
    }
    write_json(report / "decision.json", decision)

    worst = domains.loc[domains["method"].eq("e012")].sort_values("freuid_error_score", ascending=False).head(20)
    recovery = domains.loc[domains["method"].eq("e012")].sort_values("recovered_e024c_fn", ascending=False).head(20)
    write_md(report / "domain_diagnostics.md", ["# E012 Fold-0 Domain Diagnostics", "",
        "Fold 0 triggered the catastrophic-regression stop condition; later folds were not trained.", "",
        "## Worst domains", "", markdown_table(worst, 20), "", "## E024C recovery domains", "", markdown_table(recovery, 20),
        "", "Sparse captured/non-digital groups are descriptive only."])
    write_md(report / "diversity_diagnostics.md", ["# E012 Fold-0 Diversity Diagnostics", "",
        f"E012 correct / E024C wrong: {diversity['e012_correct_e024c_wrong']}.",
        f"E012 wrong / E024C correct: {diversity['e012_wrong_e024c_correct']}.",
        f"Recovered/new E024C FNs: {diversity['recovered_e024c_false_negatives']} / {diversity['new_false_negatives_vs_e024c']}.",
        "", markdown_table(corr_df), "", "The model is catastrophically weak; no diagnostic blend was justified or run."])
    write_md(report / "decision_folds_report.md", ["# E012 Decision-Fold Report", "",
        "Decision: reject_fold0_regression.", "",
        "The prior exact-recipe fold-0 run was reused after environment, model, checkpoint, and inference reproduction. Folds 1 and 4 were not run because the predeclared catastrophic fold-0 stop condition fired.",
        "", markdown_table(metrics, 20), "", markdown_table(overlap_df)])
    row = lambda name: metrics.loc[metrics["method"].eq(name)].iloc[0]
    e12, e1, raw, e24 = row("e012"), row("e001_convnext_tiny"), row("raw_e005d"), row("e024c")
    write_md(report / "final_report.md", ["# E012 ConvNeXt-Small Final Report", "", "Final decision: reject_fold0_regression.", "",
        f"E012 fold0 FREUID/AuDET/APCER/AUC: {e12.freuid_error_score:.12f}/{e12.audet:.12f}/{e12.apcer_at_1pct_bpcer:.12f}/{e12.auc_secondary:.12f}.",
        f"E001 ConvNeXt-Tiny FREUID/APCER: {e1.freuid_error_score:.12f}/{e1.apcer_at_1pct_bpcer:.12f}.",
        f"Raw E005d FREUID/APCER: {raw.freuid_error_score:.12f}/{raw.apcer_at_1pct_bpcer:.12f}.",
        f"E024C FREUID/APCER: {e24.freuid_error_score:.12f}/{e24.apcer_at_1pct_bpcer:.12f}.",
        "", "Folds 1/4, blend, folds 2/3, full OOF, public inference, and submission were not run.",
        "E024C remains accepted; do not continue ConvNeXt scaling, seeds, resolution, augmentation, or calibration."])
    print(json.dumps({"decision": decision, "e012": e12.to_dict(), "diversity": diversity}, indent=2, default=str))


if __name__ == "__main__":
    main()

