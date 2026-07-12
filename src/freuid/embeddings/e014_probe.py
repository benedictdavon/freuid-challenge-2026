from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, OneClassSVM

from freuid.metrics.freuid import bpcer_apcer_at_threshold, score_metrics
from freuid.pipeline import binary_auc


E014_EXPERIMENT_ID = "E014a_e005d_embedding_svm_knn_anomaly_probe"
RANK_FUSION_WEIGHTS = (0.05, 0.10, 0.15, 0.20)


@dataclass
class PreprocessResult:
    train: np.ndarray
    valid: np.ndarray
    info: dict[str, Any]


def l2_normalize(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, eps)


def rank01(scores: np.ndarray) -> np.ndarray:
    ranks = pd.Series(np.asarray(scores, dtype=float)).rank(method="average").to_numpy(dtype=float)
    if len(ranks) <= 1:
        return np.zeros_like(ranks)
    return (ranks - 1.0) / (len(ranks) - 1.0)


def fit_preprocess_variant(train: np.ndarray, valid: np.ndarray, variant: str, *, seed: int = 42) -> PreprocessResult:
    train_x = np.asarray(train, dtype=np.float32)
    valid_x = np.asarray(valid, dtype=np.float32)
    info: dict[str, Any] = {"variant": variant, "fit_rows": int(len(train_x)), "input_dim": int(train_x.shape[1])}

    if variant == "raw_std":
        scaler = StandardScaler()
        train_t = scaler.fit_transform(train_x)
        valid_t = scaler.transform(valid_x)
        info["scaler_mean0"] = float(scaler.mean_[0])
        return PreprocessResult(train_t.astype(np.float32), valid_t.astype(np.float32), info)

    if variant == "l2_std":
        scaler = StandardScaler()
        train_l2 = l2_normalize(train_x)
        valid_l2 = l2_normalize(valid_x)
        train_t = scaler.fit_transform(train_l2)
        valid_t = scaler.transform(valid_l2)
        info["scaler_mean0"] = float(scaler.mean_[0])
        return PreprocessResult(train_t.astype(np.float32), valid_t.astype(np.float32), info)

    if variant == "l2_pca256_std":
        train_l2 = l2_normalize(train_x)
        valid_l2 = l2_normalize(valid_x)
        components = min(256, train_l2.shape[1], max(1, train_l2.shape[0] - 1))
        pca = PCA(n_components=components, random_state=seed)
        scaler = StandardScaler()
        train_pca = pca.fit_transform(train_l2)
        valid_pca = pca.transform(valid_l2)
        train_t = scaler.fit_transform(train_pca)
        valid_t = scaler.transform(valid_pca)
        info.update({"pca_components": int(components), "pca_explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_))})
        return PreprocessResult(train_t.astype(np.float32), valid_t.astype(np.float32), info)

    raise ValueError(f"Unknown preprocessing variant: {variant}")


def knn_pristine_distance_scores(train_x: np.ndarray, train_y: np.ndarray, valid_x: np.ndarray, *, k: int) -> np.ndarray:
    pristine = train_x[np.asarray(train_y).astype(int) == 0]
    if len(pristine) == 0:
        raise ValueError("kNN pristine distance requires at least one genuine training row.")
    neighbors = NearestNeighbors(n_neighbors=min(k, len(pristine)), metric="cosine")
    neighbors.fit(pristine)
    distances, _ = neighbors.kneighbors(valid_x)
    return distances.mean(axis=1).astype(float)


def knn_fraud_probability_scores(train_x: np.ndarray, train_y: np.ndarray, valid_x: np.ndarray, *, k: int) -> np.ndarray:
    labels = np.asarray(train_y).astype(float)
    neighbors = NearestNeighbors(n_neighbors=min(k, len(train_x)), metric="cosine")
    neighbors.fit(train_x)
    distances, indices = neighbors.kneighbors(valid_x)
    weights = 1.0 / np.maximum(distances, 1e-6)
    weighted_labels = labels[indices] * weights
    return (weighted_labels.sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-12)).astype(float)


def mahalanobis_pristine_scores(train_x: np.ndarray, train_y: np.ndarray, valid_x: np.ndarray, *, pca_dim: int, seed: int = 42) -> tuple[np.ndarray, dict[str, Any]]:
    train_l2 = l2_normalize(train_x)
    valid_l2 = l2_normalize(valid_x)
    pristine = train_l2[np.asarray(train_y).astype(int) == 0]
    components = min(pca_dim, train_l2.shape[1], max(1, len(pristine) - 1), max(1, len(train_l2) - 1))
    pca = PCA(n_components=components, random_state=seed)
    train_pca = pca.fit_transform(train_l2)
    valid_pca = pca.transform(valid_l2)
    pristine_pca = train_pca[np.asarray(train_y).astype(int) == 0]
    try:
        cov = LedoitWolf().fit(pristine_pca)
        precision = cov.precision_
        center = cov.location_
        covariance = "LedoitWolf"
    except Exception:
        center = pristine_pca.mean(axis=0)
        var = np.var(pristine_pca, axis=0) + 1e-6
        precision = np.diag(1.0 / var)
        covariance = "diagonal"
    delta = valid_pca - center
    dist2 = np.einsum("ij,jk,ik->i", delta, precision, delta)
    return np.sqrt(np.maximum(dist2, 0.0)).astype(float), {"pca_components": int(components), "covariance": covariance}


def one_class_svm_scores(train_x: np.ndarray, train_y: np.ndarray, valid_x: np.ndarray, *, pca_dim: int, nu: float, seed: int = 42) -> tuple[np.ndarray, dict[str, Any]]:
    train_l2 = l2_normalize(train_x)
    valid_l2 = l2_normalize(valid_x)
    pristine = train_l2[np.asarray(train_y).astype(int) == 0]
    components = min(pca_dim, train_l2.shape[1], max(1, len(pristine) - 1), max(1, len(train_l2) - 1))
    pca = PCA(n_components=components, random_state=seed)
    train_pca = pca.fit_transform(train_l2)
    valid_pca = pca.transform(valid_l2)
    pristine_pca = train_pca[np.asarray(train_y).astype(int) == 0]
    subsampled = False
    if len(pristine_pca) > 10000:
        rng = np.random.default_rng(seed)
        take = rng.choice(len(pristine_pca), size=10000, replace=False)
        pristine_pca = pristine_pca[take]
        subsampled = True
    model = OneClassSVM(nu=nu, gamma="scale")
    model.fit(pristine_pca)
    return (-model.decision_function(valid_pca)).astype(float), {"pca_components": int(components), "nu": float(nu), "subsampled_pristine": subsampled}


def method_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    metrics = score_metrics(labels, scores)
    threshold = metrics.threshold_at_1pct_bpcer
    pred = np.asarray(scores) >= threshold
    return {
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "bpcer_at_threshold": float(metrics.bpcer_at_threshold),
        "threshold_at_1pct_bpcer": float(threshold),
        "auc_secondary": float(binary_auc(np.asarray(labels), np.asarray(scores))),
        "f1_at_threshold": float(f1_score(np.asarray(labels).astype(int), pred.astype(int), zero_division=0)),
    }


def error_overlap(labels: np.ndarray, e005d_scores: np.ndarray, candidate_scores: np.ndarray) -> dict[str, int]:
    labels = np.asarray(labels).astype(int)
    e005d_threshold = score_metrics(labels, e005d_scores).threshold_at_1pct_bpcer
    candidate_threshold = score_metrics(labels, candidate_scores).threshold_at_1pct_bpcer
    e005d_pred = np.asarray(e005d_scores) >= e005d_threshold
    candidate_pred = np.asarray(candidate_scores) >= candidate_threshold
    fraud = labels == 1
    genuine = labels == 0
    e005d_fn = fraud & ~e005d_pred
    candidate_fn = fraud & ~candidate_pred
    e005d_fp = genuine & e005d_pred
    candidate_fp = genuine & candidate_pred
    return {
        "e005d_false_negatives": int(e005d_fn.sum()),
        "method_false_negatives": int(candidate_fn.sum()),
        "recovered_e005d_false_negatives": int((e005d_fn & candidate_pred).sum()),
        "new_false_negatives_vs_e005d": int((~e005d_fn & candidate_fn & fraud).sum()),
        "false_negative_overlap": int((e005d_fn & candidate_fn).sum()),
        "e005d_false_positives": int(e005d_fp.sum()),
        "method_false_positives": int(candidate_fp.sum()),
        "false_positive_overlap": int((e005d_fp & candidate_fp).sum()),
    }


def score_quantiles(frame: pd.DataFrame, score_col: str, by: str) -> pd.DataFrame:
    rows = []
    for group, part in frame.groupby(by, dropna=False):
        scores = part[score_col].to_numpy(dtype=float)
        rows.append(
            {
                by: group,
                "rows": int(len(part)),
                "q01": float(np.quantile(scores, 0.01)),
                "q10": float(np.quantile(scores, 0.10)),
                "q50": float(np.quantile(scores, 0.50)),
                "q90": float(np.quantile(scores, 0.90)),
                "q99": float(np.quantile(scores, 0.99)),
            }
        )
    return pd.DataFrame(rows)


def _load_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def load_fold_embeddings(fold: int, root: Path | None = None) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    base = root or Path("outputs") / "embeddings" / E014_EXPERIMENT_ID
    train = _load_npz(base / f"fold{fold}_train_embeddings.npz")
    valid = _load_npz(base / f"fold{fold}_valid_embeddings.npz")
    manifest_path = base / f"fold{fold}_valid_manifest.csv"
    manifest = pd.read_csv(manifest_path, dtype={"id": str}) if manifest_path.exists() else pd.DataFrame({"id": valid["ids"].astype(str)})
    return train, valid, manifest


def evaluate_fold(fold: int, *, embeddings_root: Path | None = None, report_dir: Path | None = None, seed: int = 42) -> dict[str, Any]:
    start = time.time()
    report_dir = report_dir or Path("reports") / E014_EXPERIMENT_ID
    report_dir.mkdir(parents=True, exist_ok=True)
    train, valid, manifest = load_fold_embeddings(fold, embeddings_root)
    train_x = train["embeddings"].astype(np.float32)
    valid_x = valid["embeddings"].astype(np.float32)
    train_y = train["labels"].astype(int)
    valid_y = valid["labels"].astype(int)
    e005d_score = valid["e005d_score"].astype(float)

    method_rows: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {"E005d": e005d_score}
    diagnostics: list[dict[str, Any]] = []

    baseline = method_metrics(valid_y, e005d_score)
    method_rows.append({"fold": fold, "method": "E005d", "preprocess": "checkpoint_head", "model": "E005d", **baseline})

    for variant in ("raw_std", "l2_std", "l2_pca256_std"):
        prep = fit_preprocess_variant(train_x, valid_x, variant, seed=seed)
        for c in (0.1, 1.0):
            model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=seed)
            model.fit(prep.train, train_y)
            scores = model.predict_proba(prep.valid)[:, 1]
            name = f"logreg_C{c:g}_{variant}"
            predictions[name] = scores
            method_rows.append({"fold": fold, "method": name, "preprocess": variant, "model": "LogisticRegression", "C": c, **method_metrics(valid_y, scores)})

            svm = LinearSVC(C=c, class_weight="balanced", max_iter=2000, random_state=seed, dual="auto")
            svm.fit(prep.train, train_y)
            svm_scores = svm.decision_function(prep.valid)
            name = f"linearsvm_C{c:g}_{variant}"
            predictions[name] = svm_scores
            method_rows.append({"fold": fold, "method": name, "preprocess": variant, "model": "LinearSVM", "C": c, **method_metrics(valid_y, svm_scores)})

        for k in (5, 20, 50):
            scores = knn_fraud_probability_scores(prep.train, train_y, prep.valid, k=k)
            name = f"knn_fraud_k{k}_{variant}"
            predictions[name] = scores
            method_rows.append({"fold": fold, "method": name, "preprocess": variant, "model": "kNN_fraud_probability", "k": k, **method_metrics(valid_y, scores)})

            dist_scores = knn_pristine_distance_scores(prep.train, train_y, prep.valid, k=k)
            name = f"knn_pristine_distance_k{k}_{variant}"
            predictions[name] = dist_scores
            method_rows.append({"fold": fold, "method": name, "preprocess": variant, "model": "kNN_pristine_distance", "k": k, **method_metrics(valid_y, dist_scores)})

    for dim in (64, 128, 256):
        scores, info = mahalanobis_pristine_scores(train_x, train_y, valid_x, pca_dim=dim, seed=seed)
        name = f"mahalanobis_pristine_pca{dim}"
        predictions[name] = scores
        method_rows.append({"fold": fold, "method": name, "preprocess": "l2_pca", "model": "Mahalanobis_pristine", **info, **method_metrics(valid_y, scores)})

    for dim in (64, 128):
        for nu in (0.05, 0.10, 0.20):
            scores, info = one_class_svm_scores(train_x, train_y, valid_x, pca_dim=dim, nu=nu, seed=seed)
            name = f"oneclasssvm_pca{dim}_nu{nu:g}"
            predictions[name] = scores
            method_rows.append({"fold": fold, "method": name, "preprocess": "l2_pca", "model": "OneClassSVM", **info, **method_metrics(valid_y, scores)})

    metrics_df = pd.DataFrame(method_rows).sort_values("freuid_error_score")
    metrics_df.to_csv(report_dir / f"fold{fold}_metrics.csv", index=False)

    pred_frame = manifest.copy()
    pred_frame["id"] = valid["ids"].astype(str)
    pred_frame["label"] = valid_y
    pred_frame["fold"] = fold
    for method, scores in predictions.items():
        pred_frame[_prediction_column(method)] = np.asarray(scores, dtype=float)
    pred_frame.to_csv(report_dir / f"fold{fold}_predictions.csv", index=False)

    fusion_rows: list[dict[str, Any]] = []
    e_rank = rank01(e005d_score)
    for method, scores in predictions.items():
        if method == "E005d":
            continue
        c_rank = rank01(scores)
        for add_weight in RANK_FUSION_WEIGHTS:
            fused = (1.0 - add_weight) * e_rank + add_weight * c_rank
            fusion_name = f"E005d_rank{1.0 - add_weight:.2f}_{method}_rank{add_weight:.2f}"
            fusion_rows.append({"fold": fold, "method": fusion_name, "base_method": method, "e005d_weight": 1.0 - add_weight, "e014_weight": add_weight, **method_metrics(valid_y, fused)})
    fusion_df = pd.DataFrame(fusion_rows).sort_values("freuid_error_score")
    fusion_df.to_csv(report_dir / f"fold{fold}_fusion_metrics.csv", index=False)

    overlap_rows = []
    for method, scores in predictions.items():
        if method == "E005d":
            continue
        overlap_rows.append({"fold": fold, "method": method, **error_overlap(valid_y, e005d_score, scores)})
    overlap_df = pd.DataFrame(overlap_rows)
    overlap_df.to_csv(report_dir / f"fold{fold}_error_overlap.csv", index=False)

    best_method = str(metrics_df.iloc[0]["method"])
    best_fusion = str(fusion_df.iloc[0]["method"]) if len(fusion_df) else "none"
    valid_frame = manifest.copy()
    valid_frame["label"] = valid_y
    valid_frame["e005d_score"] = e005d_score
    valid_frame["best_score"] = predictions[best_method]
    quantiles = [score_quantiles(valid_frame, "best_score", "label")]
    if "type" in valid_frame.columns:
        quantiles.append(score_quantiles(valid_frame, "best_score", "type"))
    pd.concat(quantiles, ignore_index=True).to_csv(report_dir / f"fold{fold}_score_quantiles.csv", index=False)

    summary = {
        "fold": fold,
        "rows": int(len(valid_y)),
        "embedding_dim": int(valid_x.shape[1]),
        "hook_location": str(valid.get("hook_location", ["unknown"])[0]),
        "best_standalone_method": best_method,
        "best_standalone_freuid": float(metrics_df.iloc[0]["freuid_error_score"]),
        "e005d_freuid": float(baseline["freuid_error_score"]),
        "best_fusion_method": best_fusion,
        "best_fusion_freuid": float(fusion_df.iloc[0]["freuid_error_score"]) if len(fusion_df) else math.nan,
        "seconds": float(time.time() - start),
    }
    (report_dir / f"fold{fold}_feature_model_summary.md").write_text(_summary_markdown(summary, metrics_df, fusion_df, overlap_df), encoding="utf-8")
    return summary


def _prediction_column(method: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in method).strip("_")
    return f"score__{safe}"


def _summary_markdown(summary: dict[str, Any], metrics_df: pd.DataFrame, fusion_df: pd.DataFrame, overlap_df: pd.DataFrame) -> str:
    best_overlap = overlap_df.loc[overlap_df["method"] == summary["best_standalone_method"]].head(1)
    overlap_text = "not_available"
    if len(best_overlap):
        row = best_overlap.iloc[0]
        overlap_text = f"recovered {int(row['recovered_e005d_false_negatives'])}, new FN {int(row['new_false_negatives_vs_e005d'])}"
    lines = [
        f"# E014a Fold {summary['fold']} Feature Model Summary",
        "",
        f"- Rows: {summary['rows']}",
        f"- Embedding dimension: {summary['embedding_dim']}",
        f"- Hook location: {summary['hook_location']}",
        f"- E005d FREUID: {summary['e005d_freuid']:.6f}",
        f"- Best standalone: `{summary['best_standalone_method']}` FREUID {summary['best_standalone_freuid']:.6f}",
        f"- Best fusion: `{summary['best_fusion_method']}` FREUID {summary['best_fusion_freuid']:.6f}",
        f"- Best standalone false-negative movement: {overlap_text}",
        f"- Runtime seconds: {summary['seconds']:.2f}",
        "",
        "## Top Standalone",
        "```text",
        metrics_df.head(10).to_string(index=False),
        "```",
        "",
        "## Top Fusion",
        "```text",
        fusion_df.head(10).to_string(index=False),
        "```",
        "",
    ]
    return "\n".join(lines) + "\n"


def decide_fold0_fold4(report_dir: Path | None = None) -> dict[str, Any]:
    report_dir = report_dir or Path("reports") / E014_EXPERIMENT_ID
    fold_summaries = []
    for fold in (0, 4):
        metrics = pd.read_csv(report_dir / f"fold{fold}_metrics.csv")
        fusion = pd.read_csv(report_dir / f"fold{fold}_fusion_metrics.csv")
        e005d = metrics.loc[metrics["method"] == "E005d"].iloc[0]
        best_standalone = metrics.sort_values("freuid_error_score").iloc[0]
        best_fusion = fusion.sort_values("freuid_error_score").iloc[0]
        fold_summaries.append(
            {
                "fold": fold,
                "e005d_freuid": float(e005d["freuid_error_score"]),
                "e005d_apcer": float(e005d["apcer_at_1pct_bpcer"]),
                "best_standalone_method": str(best_standalone["method"]),
                "best_standalone_freuid": float(best_standalone["freuid_error_score"]),
                "best_standalone_apcer": float(best_standalone["apcer_at_1pct_bpcer"]),
                "best_fusion_method": str(best_fusion["method"]),
                "best_fusion_freuid": float(best_fusion["freuid_error_score"]),
                "best_fusion_apcer": float(best_fusion["apcer_at_1pct_bpcer"]),
            }
        )
    promote = any(
        (row["e005d_freuid"] - min(row["best_standalone_freuid"], row["best_fusion_freuid"])) >= 0.005
        and min(row["best_standalone_apcer"], row["best_fusion_apcer"]) <= row["e005d_apcer"] + 0.002
        for row in fold_summaries
    )
    decision = {"promote_to_all_fold_oof": bool(promote), "folds": fold_summaries}
    (report_dir / "fold0_fold4_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    lines = ["# E014a Fold 0 / Fold 4 Decision", "", f"- Promote to all-fold OOF: `{bool(promote)}`", ""]
    for row in fold_summaries:
        lines.extend(
            [
                f"## Fold {row['fold']}",
                f"- E005d FREUID/APCER: {row['e005d_freuid']:.6f} / {row['e005d_apcer']:.6f}",
                f"- Best standalone: `{row['best_standalone_method']}` {row['best_standalone_freuid']:.6f} / {row['best_standalone_apcer']:.6f}",
                f"- Best fusion: `{row['best_fusion_method']}` {row['best_fusion_freuid']:.6f} / {row['best_fusion_apcer']:.6f}",
                "",
            ]
        )
    (report_dir / "fold0_fold4_decision.md").write_text("\n".join(lines), encoding="utf-8")
    return decision


def aggregate_allfold_reports(report_dir: Path | None = None, prediction_dir: Path | None = None) -> dict[str, Any]:
    report_dir = report_dir or Path("reports") / E014_EXPERIMENT_ID
    prediction_dir = prediction_dir or Path("outputs") / "predictions" / E014_EXPERIMENT_ID
    prediction_dir.mkdir(parents=True, exist_ok=True)
    fold_frames = [pd.read_csv(report_dir / f"fold{fold}_predictions.csv", dtype={"id": str}) for fold in range(5)]
    oof = pd.concat(fold_frames, ignore_index=True)
    oof_path = prediction_dir / "oof_predictions.csv"
    oof.to_csv(oof_path, index=False)

    labels = oof["label"].to_numpy(dtype=int)
    score_cols = [col for col in oof.columns if col.startswith("score__")]
    method_rows = []
    for col in score_cols:
        method = col.removeprefix("score__")
        method_rows.append({"method": method, **method_metrics(labels, oof[col].to_numpy(dtype=float))})
    metrics_df = pd.DataFrame(method_rows).sort_values("freuid_error_score")
    metrics_df.to_csv(report_dir / "allfold_oof_metrics.csv", index=False)

    per_fold_rows = []
    for fold, part in oof.groupby("fold"):
        part_labels = part["label"].to_numpy(dtype=int)
        for col in score_cols:
            per_fold_rows.append({"fold": int(fold), "method": col.removeprefix("score__"), **method_metrics(part_labels, part[col].to_numpy(dtype=float))})
    pd.DataFrame(per_fold_rows).to_csv(report_dir / "allfold_oof_per_fold_metrics.csv", index=False)

    e_col = _prediction_column("E005d")
    fusion_rows = []
    for col in score_cols:
        if col == e_col:
            continue
        for add_weight in RANK_FUSION_WEIGHTS:
            fused = np.zeros(len(oof), dtype=float)
            for _fold, index in oof.groupby("fold").groups.items():
                idx = np.asarray(list(index), dtype=int)
                fused[idx] = (1.0 - add_weight) * rank01(oof.loc[idx, e_col].to_numpy(dtype=float)) + add_weight * rank01(oof.loc[idx, col].to_numpy(dtype=float))
            fusion_rows.append(
                {
                    "method": f"E005d_rank{1.0 - add_weight:.2f}_{col.removeprefix('score__')}_rank{add_weight:.2f}",
                    "base_method": col.removeprefix("score__"),
                    "e005d_weight": 1.0 - add_weight,
                    "e014_weight": add_weight,
                    **method_metrics(labels, fused),
                }
            )
    fusion_df = pd.DataFrame(fusion_rows).sort_values("freuid_error_score")
    fusion_df.to_csv(report_dir / "allfold_oof_fusion_metrics.csv", index=False)

    overlap_rows = []
    e005d = oof[e_col].to_numpy(dtype=float)
    for col in score_cols:
        if col == e_col:
            continue
        overlap_rows.append({"method": col.removeprefix("score__"), **error_overlap(labels, e005d, oof[col].to_numpy(dtype=float))})
    overlap_df = pd.DataFrame(overlap_rows)
    overlap_df.to_csv(report_dir / "allfold_oof_error_overlap.csv", index=False)

    best = metrics_df.iloc[0]
    best_fusion = fusion_df.iloc[0]
    report = [
        "# E014a Final Report",
        "",
        "E014a uses only frozen E005d EfficientNetV2-S penultimate embeddings. No neural model was trained or fine-tuned for this diagnostic.",
        "",
        "## All-Fold OOF Results",
        f"- Rows: {len(oof)}",
        f"- Best standalone: `{best['method']}` FREUID {best['freuid_error_score']:.6f}, APCER@1% {best['apcer_at_1pct_bpcer']:.6f}, AUC {best['auc_secondary']:.6f}",
        f"- Best E005d rank fusion: `{best_fusion['method']}` FREUID {best_fusion['freuid_error_score']:.6f}, APCER@1% {best_fusion['apcer_at_1pct_bpcer']:.6f}, AUC {best_fusion['auc_secondary']:.6f}",
        "- Reference E005d calibrated OOF target: FREUID 0.049603, APCER@1% 0.084302, AUC 0.987823.",
        "- Reference E002 + E005d fusion target: FREUID 0.038269, APCER@1% 0.066174, AUC 0.991353.",
        "",
        "## Interpretation",
        "- The embedding space contains useful fold-local geometric signal because fold 0 and fold 4 improved materially in the initial decision check.",
        "- All-fold use should be judged against the calibrated E005d and E002+E005d targets above; raw E005d fold scores are not globally calibrated.",
        "",
        "## Outputs",
        f"- OOF predictions: `{oof_path}`",
        f"- Metrics: `{report_dir / 'allfold_oof_metrics.csv'}`",
        f"- Fusion metrics: `{report_dir / 'allfold_oof_fusion_metrics.csv'}`",
        f"- Per-fold metrics: `{report_dir / 'allfold_oof_per_fold_metrics.csv'}`",
        f"- Error overlap: `{report_dir / 'allfold_oof_error_overlap.csv'}`",
    ]
    (report_dir / "E014a_final_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "oof_predictions": str(oof_path),
        "best_standalone_method": str(best["method"]),
        "best_standalone_freuid": float(best["freuid_error_score"]),
        "best_fusion_method": str(best_fusion["method"]),
        "best_fusion_freuid": float(best_fusion["freuid_error_score"]),
    }
