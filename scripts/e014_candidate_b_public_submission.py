from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


ANCHOR_ID = "E002_E005d_per_fold_platt_average_submission_candidate"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E014_EXPERIMENT_ID = "E014a_e005d_embedding_svm_knn_anomaly_probe"
EXPERIMENT_ID = "E014_candidate_b_public_submission"

E014_REPORT_DIR = Path("reports") / E014_EXPERIMENT_ID
EMBEDDING_DIR = Path("outputs") / "embeddings" / E014_EXPERIMENT_ID
PREDICTION_DIR = Path("outputs") / "predictions" / EXPERIMENT_ID
REPORT_DIR = Path("reports") / EXPERIMENT_ID
SUBMISSION_PATH = Path("outputs") / "submissions" / "E014_candidate_B_E002_E005d_0p95_E014_0p05_public_stub.csv"

AVAILABLE_TEST_STATUSES = {"available_public_test", "available_local_test"}


def rank01(scores: np.ndarray) -> np.ndarray:
    ranks = pd.Series(np.asarray(scores, dtype=float)).rank(method="average").to_numpy(dtype=float)
    if len(ranks) <= 1:
        return np.zeros_like(ranks)
    return (ranks - 1.0) / (len(ranks) - 1.0)


def l2_normalize(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, eps)


def standardize(train: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, keepdims=True)
    scale = train.std(axis=0, keepdims=True)
    scale = np.where(scale < 1e-12, 1.0, scale)
    return ((train - mean) / scale).astype(np.float32), ((valid - mean) / scale).astype(np.float32)


def preprocess_selected_method(train: np.ndarray, valid: np.ndarray, variant: str, *, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    train_x = np.asarray(train, dtype=np.float32)
    valid_x = np.asarray(valid, dtype=np.float32)
    if variant == "raw_std":
        return standardize(train_x, valid_x)
    if variant == "l2_std":
        return standardize(l2_normalize(train_x).astype(np.float32), l2_normalize(valid_x).astype(np.float32))
    if variant == "l2_pca256_std":
        train_l2 = l2_normalize(train_x).astype(np.float32)
        valid_l2 = l2_normalize(valid_x).astype(np.float32)
        components = min(256, train_l2.shape[1], max(1, train_l2.shape[0] - 1))
        torch.manual_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_tensor = torch.from_numpy(train_l2).to(device)
        valid_tensor = torch.from_numpy(valid_l2).to(device)
        mean = train_tensor.mean(dim=0, keepdim=True)
        train_centered = train_tensor - mean
        valid_centered = valid_tensor - mean
        _u, _s, v = torch.pca_lowrank(train_centered, q=components, center=False, niter=2)
        train_pca = (train_centered @ v).detach().cpu().numpy().astype(np.float32)
        valid_pca = (valid_centered @ v).detach().cpu().numpy().astype(np.float32)
        del train_tensor, valid_tensor, mean, train_centered, valid_centered, v
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return standardize(train_pca, valid_pca)
    raise ValueError(f"Unsupported E014 preprocessing variant: {variant}")


def knn_fraud_probability_scores(train_x: np.ndarray, train_y: np.ndarray, valid_x: np.ndarray, *, k: int, chunk_size: int = 512) -> np.ndarray:
    labels = np.asarray(train_y, dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.from_numpy(np.asarray(train_x, dtype=np.float32)).to(device)
    valid = torch.from_numpy(np.asarray(valid_x, dtype=np.float32)).to(device)
    train = torch.nn.functional.normalize(train, dim=1)
    valid = torch.nn.functional.normalize(valid, dim=1)
    label_tensor = torch.from_numpy(labels).to(device)
    k_eff = min(k, train.shape[0])
    outputs: list[np.ndarray] = []
    for start in range(0, valid.shape[0], chunk_size):
        chunk = valid[start : start + chunk_size]
        similarity = chunk @ train.T
        top_similarity, top_index = torch.topk(similarity, k=k_eff, dim=1, largest=True, sorted=False)
        distance = torch.clamp(1.0 - top_similarity, min=1e-6)
        weights = 1.0 / distance
        weighted_labels = label_tensor[top_index] * weights
        scores = weighted_labels.sum(dim=1) / torch.clamp(weights.sum(dim=1), min=1e-12)
        outputs.append(scores.detach().cpu().numpy())
        del similarity, top_similarity, top_index, distance, weights, weighted_labels, scores
    del train, valid, label_tensor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(outputs).astype(float)


def load_npz(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def load_best_e014_fusion() -> dict[str, Any]:
    path = E014_REPORT_DIR / "allfold_oof_fusion_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    fusion = pd.read_csv(path)
    required = {"method", "base_method", "e005d_weight", "e014_weight", "freuid_error_score", "apcer_at_1pct_bpcer", "auc_secondary"}
    missing = required - set(fusion.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    best = fusion.sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "auc_secondary"],
        ascending=[True, True, False],
    ).iloc[0]
    base_method = str(best["base_method"])
    match = re.fullmatch(r"knn_fraud_k(?P<k>\d+)_(?P<variant>.+)", base_method)
    if not match:
        raise ValueError(f"Candidate B public scoring only supports kNN fraud E014 methods, got {base_method!r}.")
    return {
        "method": str(best["method"]),
        "base_method": base_method,
        "k": int(match.group("k")),
        "preprocess": match.group("variant"),
        "e005d_weight": float(best["e005d_weight"]),
        "e014_weight": float(best["e014_weight"]),
        "freuid_error_score": float(best["freuid_error_score"]),
        "apcer_at_1pct_bpcer": float(best["apcer_at_1pct_bpcer"]),
        "auc_secondary": float(best["auc_secondary"]),
    }


def score_public_e014(best: dict[str, Any]) -> pd.DataFrame:
    e005d_public = pd.read_csv(
        Path("outputs") / "predictions" / E005D_ID / "public_test_predictions_with_folds.csv",
        dtype={"id": str},
    )
    if e005d_public["id"].duplicated().any():
        raise ValueError("E005d public predictions contain duplicate ids.")

    fold_scores: list[pd.DataFrame] = []
    for fold in range(5):
        train = load_npz(EMBEDDING_DIR / f"fold{fold}_train_embeddings.npz")
        public = load_npz(EMBEDDING_DIR / f"fold{fold}_public_embeddings.npz")
        ids = public["ids"].astype(str)
        train_x = train["embeddings"].astype(np.float32)
        public_x = public["embeddings"].astype(np.float32)
        train_y = train["labels"].astype(int)
        train_t, public_t = preprocess_selected_method(train_x, public_x, str(best["preprocess"]))
        probe_score = knn_fraud_probability_scores(train_t, train_y, public_t, k=int(best["k"]))
        fold_col = f"score_{fold + 1}"
        if fold_col not in e005d_public.columns:
            raise ValueError(f"Missing E005d public fold column {fold_col}.")
        e005d_fold = e005d_public.set_index("id").loc[ids, fold_col].to_numpy(dtype=float)
        fused = float(best["e005d_weight"]) * rank01(e005d_fold) + float(best["e014_weight"]) * rank01(probe_score)
        if not np.isfinite(fused).all() or not ((fused >= 0.0) & (fused <= 1.0)).all():
            raise ValueError(f"Fold {fold} E014 public fusion scores are not finite [0, 1] values.")
        fold_scores.append(
            pd.DataFrame(
                {
                    "id": ids,
                    f"e014_public_fusion_fold{fold}": fused,
                    f"e014_probe_fold{fold}": probe_score,
                    f"e005d_fold{fold}": e005d_fold,
                }
            )
        )

    merged = fold_scores[0]
    for fold_frame in fold_scores[1:]:
        merged = merged.merge(fold_frame, on="id", how="inner", validate="one_to_one")
    if len(merged) != len(fold_scores[0]):
        raise ValueError("E014 public fold score merge lost rows.")
    fusion_cols = [col for col in merged.columns if col.startswith("e014_public_fusion_fold")]
    merged["e014_public_fusion"] = merged[fusion_cols].mean(axis=1)
    return merged


def load_anchor() -> pd.DataFrame:
    path = Path("outputs") / "predictions" / ANCHOR_ID / "public_test_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    anchor = pd.read_csv(path, dtype={"id": str})
    if set(["id", "score"]) - set(anchor.columns):
        raise ValueError(f"{path} must contain id and score columns.")
    if anchor["id"].duplicated().any():
        raise ValueError("Anchor public predictions contain duplicate ids.")
    anchor["score"] = pd.to_numeric(anchor["score"], errors="raise")
    if not np.isfinite(anchor["score"]).all() or not ((anchor["score"] >= 0.0) & (anchor["score"] <= 1.0)).all():
        raise ValueError("Anchor public scores must be finite [0, 1] values.")
    return anchor


def build_candidate_predictions(e014_public: pd.DataFrame) -> pd.DataFrame:
    anchor = load_anchor()
    merged = anchor.rename(columns={"score": "anchor_score"}).merge(
        e014_public[["id", "e014_public_fusion"]],
        on="id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(anchor):
        raise ValueError(f"Candidate B public ID mismatch: anchor={len(anchor)}, merged={len(merged)}")
    merged["score"] = 0.95 * merged["anchor_score"].to_numpy(dtype=float) + 0.05 * merged["e014_public_fusion"].to_numpy(dtype=float)
    if not np.isfinite(merged["score"]).all() or not ((merged["score"] >= 0.0) & (merged["score"] <= 1.0)).all():
        raise ValueError("Candidate B public scores must be finite [0, 1] values.")
    return merged


def build_submission(candidate: pd.DataFrame, sample_submission: Path, resolution_csv: Path, output_path: Path) -> dict[str, Any]:
    sample = pd.read_csv(sample_submission, dtype={"id": str})
    resolution = pd.read_csv(resolution_csv, dtype={"id": str, "status": str, "image_path": str, "resolved_path": str})
    available_ids = set(resolution.loc[resolution["status"].isin(AVAILABLE_TEST_STATUSES), "id"])
    candidate_ids = set(candidate["id"].astype(str))
    missing = sorted(available_ids - candidate_ids)
    extra = sorted(candidate_ids - available_ids)
    if missing or extra:
        raise ValueError(f"Candidate B ID mismatch: missing={len(missing)}, extra={len(extra)}")
    score_map = dict(zip(candidate["id"].astype(str), candidate["score"].astype(float)))
    output = sample[["id"]].copy()
    output["label"] = output["id"].map(score_map).fillna(0.0).astype(float)
    if output["id"].tolist() != sample["id"].tolist():
        raise RuntimeError("Submission row order differs from sample_submission.csv.")
    if not np.isfinite(output["label"]).all() or not ((output["label"] >= 0.0) & (output["label"] <= 1.0)).all():
        raise RuntimeError("Submission scores must be finite [0, 1] values.")
    private_mask = ~output["id"].isin(available_ids)
    nonzero_private = int((output.loc[private_mask, "label"] != 0.0).sum())
    if nonzero_private:
        raise RuntimeError(f"Private placeholder rows must be zero-filled, found {nonzero_private} nonzero rows.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return {
        "submission_path": str(output_path),
        "rows": int(len(output)),
        "available_public_rows": int(len(available_ids)),
        "private_placeholder_rows": int(private_mask.sum()),
        "nonzero_private_placeholders": nonzero_private,
        "sample_order_preserved": True,
        "score_min": float(output["label"].min()),
        "score_mean": float(output["label"].mean()),
        "score_max": float(output["label"].max()),
    }


def quantile_rows(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        values = frame[col].to_numpy(dtype=float)
        rows.append(
            {
                "score": col,
                "rows": int(len(values)),
                "min": float(np.min(values)),
                "q01": float(np.quantile(values, 0.01)),
                "q10": float(np.quantile(values, 0.10)),
                "q50": float(np.quantile(values, 0.50)),
                "q90": float(np.quantile(values, 0.90)),
                "q99": float(np.quantile(values, 0.99)),
                "max": float(np.max(values)),
            }
        )
    return pd.DataFrame(rows)


def write_reports(candidate: pd.DataFrame, best: dict[str, Any], validation: dict[str, Any], seconds: float) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "candidate_b_public_config.json").write_text(
        json.dumps({"best_e014_fusion": best, "runtime_seconds": seconds, "validation": validation}, indent=2) + "\n",
        encoding="utf-8",
    )
    quantiles = quantile_rows(candidate, ["anchor_score", "e014_public_fusion", "score"])
    quantiles.to_csv(REPORT_DIR / "score_distribution.csv", index=False)
    corr = candidate[["anchor_score", "e014_public_fusion", "score"]].corr(method="spearman")
    corr.to_csv(REPORT_DIR / "rank_correlations.csv")
    pd.DataFrame([validation]).to_csv(REPORT_DIR / "submission_validation.csv", index=False)

    message = "E014 Candidate B 0.95 E002+E005d + 0.05 E014; OOF 0.038117; compact diversity"
    lines = [
        "# E014 Candidate B Public Submission",
        "",
        "## Rationale",
        "",
        "- Candidate B is the documented compact local blend: `0.95 * E002_E005d_per_fold_platt_average + 0.05 * E014_best_fusion`.",
        "- Local OOF FREUID is `0.03811677`, APCER@1% is `0.06579889`, and AUC is `0.99125370`.",
        "- It does not beat the E017 local-OOD best (`0.034101`), but it is a deliberately different calibrated anchor from the already submitted raw E005d and E017 TTA candidates.",
        "- The selected E014 public component reuses frozen E005d embeddings and the all-fold OOF best E014 fusion method.",
        "",
        "## Public Scoring",
        "",
        f"- E014 fusion method: `{best['method']}`",
        f"- Base E014 method: `{best['base_method']}`",
        f"- E005d/E014 rank weights inside E014 fusion: `{best['e005d_weight']:.2f}` / `{best['e014_weight']:.2f}`",
        f"- Candidate B weights: `0.95` anchor / `0.05` E014 fusion",
        "",
        "## Validation",
        "",
        f"- Submission file: `{validation['submission_path']}`",
        f"- Rows: `{validation['rows']}`",
        f"- Available public rows: `{validation['available_public_rows']}`",
        f"- Private placeholder rows: `{validation['private_placeholder_rows']}`",
        f"- Nonzero private placeholders: `{validation['nonzero_private_placeholders']}`",
        f"- Score range: `{validation['score_min']:.8f}` to `{validation['score_max']:.8f}`",
        f"- Runtime seconds: `{seconds:.2f}`",
        "",
        "## Kaggle Command",
        "",
        "```bash",
        f'kaggle competitions submit -c the-freuid-challenge-2026-ijcai-ecai -f {validation["submission_path"]} -m "{message}"',
        "```",
        "",
        "## Artifacts",
        "",
        f"- Public predictions: `{PREDICTION_DIR / 'public_test_predictions.csv'}`",
        f"- Score distribution: `{REPORT_DIR / 'score_distribution.csv'}`",
        f"- Rank correlations: `{REPORT_DIR / 'rank_correlations.csv'}`",
        f"- Validation CSV: `{REPORT_DIR / 'submission_validation.csv'}`",
    ]
    (REPORT_DIR / "submission_rationale.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate Candidate B public submission from E014 public embeddings.")
    parser.add_argument("--sample-submission", default="data/sample_submission.csv")
    parser.add_argument("--test-id-resolution", default="reports/test_id_resolution.csv")
    parser.add_argument("--output", default=str(SUBMISSION_PATH))
    args = parser.parse_args()

    start = time.time()
    best = load_best_e014_fusion()
    e014_public = score_public_e014(best)
    candidate = build_candidate_predictions(e014_public)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    candidate[["id", "score"]].to_csv(PREDICTION_DIR / "public_test_predictions.csv", index=False)
    candidate.to_csv(PREDICTION_DIR / "public_test_predictions_detailed.csv", index=False)
    validation = build_submission(candidate, Path(args.sample_submission), Path(args.test_id_resolution), Path(args.output))
    seconds = time.time() - start
    write_reports(candidate, best, validation, seconds)
    print(json.dumps({"validation": validation, "best_e014_fusion": best, "runtime_seconds": seconds}, indent=2))


if __name__ == "__main__":
    main()
