from __future__ import annotations

import argparse
import hashlib
import io
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.metrics.freuid import score_metrics


REPORT_SUBDIR = Path("reports/jpeg_compression_audit")
TRAIN_CSV = Path("data/train_labels.csv")
TEST_RESOLUTION_CSV = Path("reports/test_id_resolution.csv")
SPLIT_GLOB = "outputs/splits/leave_one_type_out_fold*.csv"
EPS = 1e-8

STD_LUMA_QTABLE = np.array(
    [
        16,
        11,
        10,
        16,
        24,
        40,
        51,
        61,
        12,
        12,
        14,
        19,
        26,
        58,
        60,
        55,
        14,
        13,
        16,
        24,
        40,
        57,
        69,
        56,
        14,
        17,
        22,
        29,
        51,
        87,
        80,
        62,
        18,
        22,
        37,
        56,
        68,
        109,
        103,
        77,
        24,
        35,
        55,
        64,
        81,
        104,
        113,
        92,
        49,
        64,
        78,
        87,
        103,
        121,
        120,
        101,
        72,
        92,
        95,
        98,
        112,
        100,
        103,
        99,
    ],
    dtype=int,
)

STD_CHROMA_QTABLE = np.array(
    [
        17,
        18,
        24,
        47,
        99,
        99,
        99,
        99,
        18,
        21,
        26,
        66,
        99,
        99,
        99,
        99,
        24,
        26,
        56,
        99,
        99,
        99,
        99,
        99,
        47,
        66,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
        99,
    ],
    dtype=int,
)


@dataclass(frozen=True)
class LogisticFit:
    columns: list[str]
    numeric_columns: list[str]
    categorical_levels: dict[str, list[str]]
    numeric_medians: pd.Series
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray


def resolve_image_path(data_root: Path, image_path: str) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path
    candidates = [data_root / path, data_root / path.name]
    if path.parts:
        candidates.append(data_root / path.parts[0] / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def quality_scale(quality: int) -> float:
    if quality < 1 or quality > 100:
        raise ValueError(f"quality must be in [1, 100], got {quality}")
    return 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality


def scaled_quant_table(base_table: np.ndarray, quality: int) -> np.ndarray:
    scale = quality_scale(quality)
    values = np.floor((base_table.astype(float) * scale + 50.0) / 100.0)
    return np.clip(values, 1, 255).astype(int)


def estimate_jpeg_quality(table: list[int] | tuple[int, ...] | None, *, table_kind: str) -> float:
    if not table:
        return math.nan
    values = np.asarray(table, dtype=int).reshape(-1)
    if values.size != 64:
        return math.nan
    base = STD_CHROMA_QTABLE if table_kind == "chroma" else STD_LUMA_QTABLE
    best_quality = 0
    best_error = float("inf")
    for quality in range(1, 101):
        candidate = scaled_quant_table(base, quality)
        error = float(np.mean(np.abs(values - candidate)))
        if error < best_error:
            best_error = error
            best_quality = quality
    return float(best_quality)


def quant_table_hash(table: list[int] | tuple[int, ...] | None) -> str:
    if not table:
        return ""
    values = ",".join(str(int(value)) for value in table)
    return hashlib.sha1(values.encode("utf-8")).hexdigest()[:16]


def jpeg_subsampling(image: Image.Image) -> str:
    layers = getattr(image, "layer", None)
    if not layers:
        return ""
    try:
        sampling = [(int(layer[1]), int(layer[2])) for layer in layers]
    except (IndexError, TypeError, ValueError):
        return "unknown"
    if not sampling:
        return ""
    y = sampling[0]
    chroma = sampling[1:]
    if y == (1, 1) and all(item == (1, 1) for item in chroma):
        return "4:4:4"
    if y == (2, 1) and all(item == (1, 1) for item in chroma):
        return "4:2:2"
    if y == (2, 2) and all(item == (1, 1) for item in chroma):
        return "4:2:0"
    return "Y" + "x".join(map(str, y)) + "_C" + "-".join("x".join(map(str, item)) for item in chroma)


def exif_text(image: Image.Image, tag: int) -> str:
    try:
        value = image.getexif().get(tag, "")
    except Exception:
        return ""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip("\x00 ")
    return str(value).strip()


def downscale_for_residual(image: Image.Image, max_side: int) -> Image.Image:
    rgb = image.convert("RGB")
    width, height = rgb.size
    if max(width, height) <= max_side:
        return rgb.copy()
    scale = max_side / max(width, height)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return rgb.resize(size, Image.Resampling.BILINEAR)


def recompression_residual(image: Image.Image, quality: int, max_side: int) -> float:
    base = downscale_for_residual(image, max_side)
    buffer = io.BytesIO()
    base.save(buffer, format="JPEG", quality=int(np.clip(quality, 1, 100)))
    buffer.seek(0)
    with Image.open(buffer) as recompressed:
        rec = np.asarray(recompressed.convert("RGB"), dtype=np.float32)
    arr = np.asarray(base, dtype=np.float32)
    return float(np.mean(np.abs(arr - rec)) / 255.0)


def inspect_image(row: pd.Series, *, data_root: Path, max_residual_side: int) -> dict[str, Any]:
    path = resolve_image_path(data_root, str(row["image_path"]))
    record: dict[str, Any] = {
        "id": str(row["id"]),
        "path": str(row["image_path"]),
        "resolved_path": str(path),
        "label": row.get("label", np.nan),
        "document_type": row.get("document_type", row.get("type", "")),
        "is_digital": row.get("is_digital", np.nan),
        "fold": row.get("fold", np.nan),
        "split": row.get("split", "train"),
        "format": "",
        "width": np.nan,
        "height": np.nan,
        "aspect_ratio": np.nan,
        "megapixels": np.nan,
        "file_size_bytes": path.stat().st_size if path.exists() else np.nan,
        "bytes_per_megapixel": np.nan,
        "jpeg_has_quant_table": False,
        "jpeg_quality_estimate_luma": np.nan,
        "jpeg_quality_estimate_chroma": np.nan,
        "jpeg_subsampling": "",
        "quant_table_hash_luma": "",
        "quant_table_hash_chroma": "",
        "exif_software": "",
        "exif_make": "",
        "exif_model": "",
        "recompression_residual_q75_mean_abs": np.nan,
        "recompression_residual_q95_mean_abs": np.nan,
        "recompression_residual_q_est_mean_abs": np.nan,
        "error_flag": False,
        "error_message": "",
    }
    if not path.exists():
        record["error_flag"] = True
        record["error_message"] = "missing_file"
        return record
    try:
        with Image.open(path) as image:
            record["format"] = str(image.format or "")
            width, height = image.size
            record["width"] = int(width)
            record["height"] = int(height)
            record["aspect_ratio"] = float(width / height) if height else np.nan
            record["megapixels"] = float(width * height / 1_000_000.0)
            if record["megapixels"] and np.isfinite(record["megapixels"]) and record["megapixels"] > 0:
                record["bytes_per_megapixel"] = float(record["file_size_bytes"] / record["megapixels"])
            quantization = getattr(image, "quantization", None) or {}
            luma = quantization.get(0)
            chroma = quantization.get(1)
            record["jpeg_has_quant_table"] = bool(luma or chroma)
            record["jpeg_quality_estimate_luma"] = estimate_jpeg_quality(luma, table_kind="luma")
            record["jpeg_quality_estimate_chroma"] = estimate_jpeg_quality(chroma, table_kind="chroma")
            record["quant_table_hash_luma"] = quant_table_hash(luma)
            record["quant_table_hash_chroma"] = quant_table_hash(chroma)
            record["jpeg_subsampling"] = jpeg_subsampling(image) if record["format"].upper() == "JPEG" else ""
            record["exif_software"] = exif_text(image, 0x0131)
            record["exif_make"] = exif_text(image, 0x010F)
            record["exif_model"] = exif_text(image, 0x0110)
            record["recompression_residual_q75_mean_abs"] = recompression_residual(image, 75, max_residual_side)
            record["recompression_residual_q95_mean_abs"] = recompression_residual(image, 95, max_residual_side)
            q_est = record["jpeg_quality_estimate_luma"]
            if np.isfinite(q_est):
                record["recompression_residual_q_est_mean_abs"] = recompression_residual(image, int(round(q_est)), max_residual_side)
    except Exception as exc:  # noqa
        record["error_flag"] = True
        record["error_message"] = f"{type(exc).__name__}: {exc}"[:500]
    return record


def build_fold_map(split_paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in split_paths:
        frame = pd.read_csv(path, dtype={"id": str})
        valid = frame.loc[frame["role"].astype(str).str.lower() == "valid", ["id", "fold_id"]].copy()
        rows.append(valid.rename(columns={"fold_id": "fold"}))
    if not rows:
        return pd.DataFrame(columns=["id", "fold"])
    fold_map = pd.concat(rows, ignore_index=True)
    return fold_map.drop_duplicates("id", keep="first")


def load_metadata(data_root: Path, split_paths: list[Path], include_public: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_CSV, dtype={"id": str})
    train = train.rename(columns={"type": "document_type"})
    train["split"] = "train"
    fold_map = build_fold_map(split_paths)
    train = train.merge(fold_map, on="id", how="left", validate="one_to_one")
    train["image_path"] = train["image_path"].astype(str)
    if not include_public:
        return train, pd.DataFrame()

    resolution = pd.read_csv(TEST_RESOLUTION_CSV, dtype={"id": str}, low_memory=False)
    local_test = resolution.loc[resolution["status"] == "available_local_test", ["id", "image_path"]].copy()
    local_test["label"] = np.nan
    local_test["document_type"] = ""
    local_test["is_digital"] = np.nan
    local_test["fold"] = np.nan
    local_test["split"] = "local_test"
    local_test["image_path"] = local_test["image_path"].astype(str)
    return train, local_test


def inspect_all(metadata: pd.DataFrame, *, data_root: Path, max_residual_side: int, progress_every: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    started = time.time()
    total = len(metadata)
    for index, (_, row) in enumerate(metadata.iterrows(), start=1):
        rows.append(inspect_image(row, data_root=data_root, max_residual_side=max_residual_side))
        if progress_every > 0 and index % progress_every == 0:
            elapsed = time.time() - started
            print(f"inspected={index}/{total} elapsed_s={elapsed:.1f}", flush=True)
    return pd.DataFrame(rows)


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(int)
    scores = scores.astype(float)
    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    rank_sum_pos = float(ranks[pos].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def best_direction_auc(labels: np.ndarray, values: np.ndarray) -> tuple[float, str]:
    mask = np.isfinite(values)
    labels = labels[mask].astype(int)
    values = values[mask].astype(float)
    if len(np.unique(labels)) != 2 or len(np.unique(values)) < 2:
        return math.nan, "unavailable"
    auc_pos = binary_auc(labels, values)
    auc_neg = binary_auc(labels, -values)
    if auc_pos >= auc_neg:
        return auc_pos, "higher_feature_means_more_fraud"
    return auc_neg, "lower_feature_means_more_fraud"


def summarize_group(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    numeric_cols = [
        "jpeg_quality_estimate_luma",
        "jpeg_quality_estimate_chroma",
        "bytes_per_megapixel",
        "width",
        "height",
        "aspect_ratio",
        "megapixels",
        "recompression_residual_q75_mean_abs",
        "recompression_residual_q95_mean_abs",
        "recompression_residual_q_est_mean_abs",
    ]
    rows: list[dict[str, Any]] = []
    grouped = frame.groupby(group_cols, dropna=False) if group_cols else [("all", frame)]
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: keys[index] for index, col in enumerate(group_cols)}
        row["rows"] = int(len(group))
        if "label" in group.columns and group["label"].notna().any():
            labels = pd.to_numeric(group["label"], errors="coerce")
            row["fraud_rate"] = float(labels.mean())
            row["fraud_count"] = int(labels.sum())
            row["genuine_count"] = int((labels == 0).sum())
        row["jpeg_quant_table_rate"] = float(group["jpeg_has_quant_table"].astype(bool).mean()) if len(group) else np.nan
        row["unique_luma_quant_hashes"] = int(group["quant_table_hash_luma"].replace("", np.nan).nunique())
        row["top_luma_quant_hash"] = str(group["quant_table_hash_luma"].replace("", np.nan).mode().iloc[0]) if group["quant_table_hash_luma"].replace("", np.nan).notna().any() else ""
        row["top_format"] = str(group["format"].replace("", np.nan).mode().iloc[0]) if group["format"].replace("", np.nan).notna().any() else ""
        row["top_subsampling"] = str(group["jpeg_subsampling"].replace("", np.nan).mode().iloc[0]) if group["jpeg_subsampling"].replace("", np.nan).notna().any() else ""
        for col in numeric_cols:
            values = pd.to_numeric(group[col], errors="coerce").dropna()
            row[f"{col}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{col}_p10"] = float(values.quantile(0.10)) if len(values) else np.nan
            row[f"{col}_p50"] = float(values.quantile(0.50)) if len(values) else np.nan
            row[f"{col}_p90"] = float(values.quantile(0.90)) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fit_numeric_imputer(train: pd.DataFrame, numeric_cols: list[str]) -> pd.Series:
    medians = train[numeric_cols].apply(pd.to_numeric, errors="coerce").median()
    return medians.fillna(0.0)


def bucket_levels(train: pd.DataFrame, col: str, *, min_count: int = 20, max_levels: int = 50) -> list[str]:
    values = train[col].fillna("").astype(str).replace("", "__missing__")
    counts = values.value_counts()
    return counts.loc[counts >= min_count].head(max_levels).index.tolist()


def build_design(
    frame: pd.DataFrame,
    *,
    numeric_cols: list[str],
    categorical_levels: dict[str, list[str]],
    numeric_medians: pd.Series,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    columns: list[str] = []
    numeric = frame[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(numeric_medians).to_numpy(dtype=float)
    columns.extend(numeric_cols)
    parts = [numeric]
    for col, levels in categorical_levels.items():
        values = frame[col].fillna("").astype(str).replace("", "__missing__")
        bucketed = values.where(values.isin(levels), "__other__")
        for level in [*levels, "__other__"]:
            parts.append((bucketed == level).to_numpy(dtype=float)[:, None])
            columns.append(f"{col}={level}")
    design = np.hstack(parts).astype(float)
    if mean is None:
        mean = design.mean(axis=0)
    if std is None:
        std = design.std(axis=0)
        std[std < EPS] = 1.0
    design = (design - mean) / std
    design = np.column_stack([np.ones(len(design)), design])
    return design, mean, std, ["intercept", *columns]


def fit_logistic(train: pd.DataFrame, *, numeric_cols: list[str], categorical_cols: list[str]) -> LogisticFit:
    from scipy.optimize import minimize

    medians = fit_numeric_imputer(train, numeric_cols)
    levels = {col: bucket_levels(train, col) for col in categorical_cols}
    design, mean, std, columns = build_design(
        train,
        numeric_cols=numeric_cols,
        categorical_levels=levels,
        numeric_medians=medians,
    )
    labels = train["label"].to_numpy(dtype=float)

    def objective(weights: np.ndarray) -> float:
        z = design @ weights
        bce = np.maximum(z, 0.0) - labels * z + np.log1p(np.exp(-np.abs(z)))
        return float(np.mean(bce) + 1e-3 * np.sum(weights[1:] ** 2))

    result = minimize(objective, np.zeros(design.shape[1], dtype=float), method="BFGS", options={"maxiter": 200})
    if not result.success:
        result = minimize(objective, np.zeros(design.shape[1], dtype=float), method="Nelder-Mead", options={"maxiter": 600})
    if not result.success:
        raise RuntimeError(f"metadata logistic regression failed: {result.message}")
    return LogisticFit(
        columns=columns,
        numeric_columns=numeric_cols,
        categorical_levels=levels,
        numeric_medians=medians,
        mean=mean,
        std=std,
        weights=result.x,
    )


def predict_logistic(fit: LogisticFit, frame: pd.DataFrame) -> np.ndarray:
    design, _, _, _ = build_design(
        frame,
        numeric_cols=fit.numeric_columns,
        categorical_levels=fit.categorical_levels,
        numeric_medians=fit.numeric_medians,
        mean=fit.mean,
        std=fit.std,
    )
    scores = 1.0 / (1.0 + np.exp(-(design @ fit.weights)))
    return np.clip(scores, 0.0, 1.0)


def leakage_probe(train: pd.DataFrame, split_paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_numeric = [
        "jpeg_quality_estimate_luma",
        "jpeg_quality_estimate_chroma",
        "bytes_per_megapixel",
        "width",
        "height",
        "aspect_ratio",
        "recompression_residual_q75_mean_abs",
        "recompression_residual_q_est_mean_abs",
    ]
    feature_categorical = ["format", "jpeg_subsampling", "quant_table_hash_luma", "quant_table_hash_chroma"]
    rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    for feature in feature_numeric:
        auc, direction = best_direction_auc(train["label"].to_numpy(dtype=int), train[feature].to_numpy(dtype=float))
        rows.append({"probe": f"single_feature:{feature}", "fold": "all_train", "rows": len(train), "auc": auc, "direction": direction})

    for path in split_paths:
        split = pd.read_csv(path, dtype={"id": str})
        fold = int(split["fold_id"].iloc[0])
        train_ids = set(split.loc[split["role"].astype(str).str.lower() == "train", "id"])
        valid_ids = set(split.loc[split["role"].astype(str).str.lower() == "valid", "id"])
        train_fold = train.loc[train["id"].isin(train_ids)].copy()
        valid_fold = train.loc[train["id"].isin(valid_ids)].copy()
        if valid_fold.empty:
            continue
        fit = fit_logistic(train_fold, numeric_cols=feature_numeric, categorical_cols=feature_categorical)
        scores = predict_logistic(fit, valid_fold)
        labels = valid_fold["label"].to_numpy(dtype=int)
        auc = binary_auc(labels, scores)
        metrics = score_metrics(labels, scores)
        rows.append(
            {
                "probe": "metadata_logistic",
                "fold": fold,
                "rows": len(valid_fold),
                "auc": auc,
                "freuid_error_score": float(metrics.freuid_error_score),
                "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
                "direction": "higher_score_means_more_fraud",
            }
        )
        predictions.append(pd.DataFrame({"id": valid_fold["id"].to_numpy(), "label": labels, "fold": fold, "metadata_leakage_score": scores}))

    if predictions:
        oof = pd.concat(predictions, ignore_index=True)
        labels = oof["label"].to_numpy(dtype=int)
        scores = oof["metadata_leakage_score"].to_numpy(dtype=float)
        metrics = score_metrics(labels, scores)
        rows.append(
            {
                "probe": "metadata_logistic_oof",
                "fold": "all",
                "rows": len(oof),
                "auc": binary_auc(labels, scores),
                "freuid_error_score": float(metrics.freuid_error_score),
                "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
                "direction": "higher_score_means_more_fraud",
            }
        )
        pred_frame = oof
    else:
        pred_frame = pd.DataFrame(columns=["id", "label", "fold", "metadata_leakage_score"])
    return pd.DataFrame(rows), pred_frame


def js_divergence_from_counts(a: pd.Series, b: pd.Series) -> float:
    keys = sorted(set(a.dropna().astype(str)) | set(b.dropna().astype(str)))
    if not keys:
        return math.nan
    pa = np.array([(a.astype(str) == key).mean() for key in keys], dtype=float)
    pb = np.array([(b.astype(str) == key).mean() for key in keys], dtype=float)
    m = 0.5 * (pa + pb)

    def kl(p: np.ndarray, q: np.ndarray) -> float:
        mask = p > 0
        return float(np.sum(p[mask] * np.log2(p[mask] / np.clip(q[mask], EPS, None))))

    return 0.5 * kl(pa, m) + 0.5 * kl(pb, m)


def public_resemblance(train: pd.DataFrame, public: pd.DataFrame) -> pd.DataFrame:
    if public.empty:
        return pd.DataFrame()
    rows = []
    for fold, group in train.groupby("fold", dropna=False):
        row: dict[str, Any] = {"fold": fold, "train_rows": len(group), "public_rows": len(public)}
        for col in ["jpeg_quality_estimate_luma", "bytes_per_megapixel", "width", "height", "recompression_residual_q75_mean_abs"]:
            a = pd.to_numeric(group[col], errors="coerce").dropna()
            b = pd.to_numeric(public[col], errors="coerce").dropna()
            if len(a) and len(b):
                scale = float(train[col].std()) if float(train[col].std()) > EPS else 1.0
                row[f"{col}_mean_delta_in_train_std"] = float(abs(a.mean() - b.mean()) / scale)
                row[f"{col}_public_mean"] = float(b.mean())
                row[f"{col}_train_mean"] = float(a.mean())
        for col in ["format", "jpeg_subsampling", "quant_table_hash_luma"]:
            row[f"{col}_js_divergence"] = js_divergence_from_counts(group[col], public[col])
        rows.append(row)
    result = pd.DataFrame(rows)
    distance_cols = [col for col in result.columns if col.endswith("_delta_in_train_std") or col.endswith("_js_divergence")]
    result["aggregate_distance"] = result[distance_cols].mean(axis=1)
    return result.sort_values("aggregate_distance", na_position="last")


def model_compression_correlations(train: pd.DataFrame) -> pd.DataFrame:
    paths = {
        "safe augmentation LR=1e-4": Path("outputs/oof/efficientnetv2s_384_safe_aug_lr1e4_oof.csv"),
        "clean capture/JPEG LR=1e-4": Path("outputs/oof/efficientnetv2s_384_clean_capture_jpeg_aug_lr1e4_oof.csv"),
    }
    base = train[["id", "label", "fold", "jpeg_quality_estimate_luma", "bytes_per_megapixel", "quant_table_hash_luma", "recompression_residual_q75_mean_abs"]].copy()
    rows = []
    for name, path in paths.items():
        if not path.exists():
            continue
        oof = pd.read_csv(path, dtype={"id": str})
        if "score" not in oof.columns:
            continue
        merged = base.merge(oof[["id", "score"]].rename(columns={"score": f"{name}_score"}), on="id", how="inner")
        for fold_label, group in [("all", merged), *[(fold, g) for fold, g in merged.groupby("fold", dropna=False)]]:
            for feature in ["jpeg_quality_estimate_luma", "bytes_per_megapixel", "recompression_residual_q75_mean_abs"]:
                if len(group) < 3:
                    continue
                rows.append(
                    {
                        "model": name,
                        "fold": fold_label,
                        "feature": feature,
                        "rows": len(group),
                        "pearson_score_corr": float(group[f"{name}_score"].corr(group[feature], method="pearson")),
                        "spearman_score_corr": float(group[f"{name}_score"].corr(group[feature], method="spearman")),
                    }
                )
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{value:.6f}")
    view = view.fillna("").astype(str)
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator, *rows])


def fold_equals(series: pd.Series, fold: int) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").eq(float(fold))


def write_markdown_report(
    report_dir: Path,
    *,
    train: pd.DataFrame,
    public: pd.DataFrame,
    by_label: pd.DataFrame,
    by_fold: pd.DataFrame,
    leakage: pd.DataFrame,
    resemblance: pd.DataFrame,
    correlations: pd.DataFrame,
) -> None:
    q_auc = leakage.loc[leakage["probe"].eq("single_feature:jpeg_quality_estimate_luma"), "auc"]
    metadata_oof = leakage.loc[leakage["probe"].eq("metadata_logistic_oof")]
    fold0 = by_fold.loc[fold_equals(by_fold["fold"], 0)]
    fold4 = by_fold.loc[fold_equals(by_fold["fold"], 4)]
    public_best = resemblance.head(1)
    strongest_single = leakage.loc[leakage["probe"].str.startswith("single_feature:")].sort_values("auc", ascending=False).head(1)

    lines = [
        "# JPEG Compression Audit",
        "",
        "This audit uses image container metadata, JPEG quantization tables, low-resolution recompression residuals, and existing validation splits. It does not export raw images, crops, masks, heatmaps, or submissions.",
        "",
        "## Key Answers",
        "",
    ]
    if not by_label.empty:
        label_summary = by_label[["label", "rows", "jpeg_quality_estimate_luma_mean", "jpeg_quality_estimate_luma_p50", "bytes_per_megapixel_mean", "recompression_residual_q75_mean_abs_mean"]].copy()
        lines.extend(["### Do fraud and genuine images have different QF distributions?", "", markdown_table(label_summary), ""])
    if not q_auc.empty:
        lines.append(f"- QF-luma-alone best-direction train AUC: `{float(q_auc.iloc[0]):.6f}`.")
    if not metadata_oof.empty:
        row = metadata_oof.iloc[0]
        lines.append(f"- Metadata-only logistic OOF AUC: `{float(row['auc']):.6f}`; FREUID: `{float(row['freuid_error_score']):.6f}`.")
    lines.append("")
    lines.extend(["### Is fold 0/fold 4 different?", ""])
    if not fold0.empty or not fold4.empty:
        view = pd.concat([fold0, fold4], ignore_index=True)
        cols = [
            "fold",
            "rows",
            "fraud_rate",
            "jpeg_quality_estimate_luma_mean",
            "jpeg_quality_estimate_luma_p50",
            "bytes_per_megapixel_mean",
            "width_mean",
            "height_mean",
            "recompression_residual_q75_mean_abs_mean",
            "unique_luma_quant_hashes",
        ]
        lines.extend([markdown_table(view[cols]), ""])
    lines.extend(["### Does QF alone predict fraud?", ""])
    q_rows = leakage[leakage["probe"].str.startswith("single_feature:jpeg_quality")][["probe", "auc", "direction"]]
    lines.extend([markdown_table(q_rows), ""])
    lines.extend(["### How does QF relate to safe augmentation and capture/JPEG augmentation on fold 4?", ""])
    if correlations.empty:
        lines.append("Existing safe augmentation LR=1e-4/clean capture/JPEG LR=1e-4 OOF files were unavailable for score-correlation diagnostics.")
    else:
        corr_fold = correlations["fold"].astype(str)
        corr_fold4 = fold_equals(correlations["fold"], 4)
        view = correlations[(corr_fold.eq("all") | corr_fold4) & (correlations["feature"].isin(["jpeg_quality_estimate_luma", "recompression_residual_q75_mean_abs"]))]
        lines.extend([markdown_table(view), ""])
        lines.append("Interpretation: QF is only explanatory if it both predicts fraud and correlates with the affected model scores on fold 4. The residual rows are included as a stronger compression/artifact diagnostic.")
    lines.extend(["", "### Does local test QF distribution resemble any train fold?", ""])
    if not public_best.empty:
        row = public_best.iloc[0]
        lines.append(f"- Closest train fold by aggregate metadata distance: `{row['fold']}` with distance `{float(row['aggregate_distance']):.6f}`.")
        lines.extend(["", markdown_table(resemblance.head(5)), ""])
    else:
        lines.append("No local test rows were available for resemblance analysis.")
    lines.extend(["", "### Strongest diagnostic", ""])
    if not strongest_single.empty:
        row = strongest_single.iloc[0]
        lines.append(f"- Strongest single metadata feature: `{row['probe']}` with AUC `{float(row['auc']):.6f}`.")
    if not metadata_oof.empty:
        row = metadata_oof.iloc[0]
        lines.append(f"- Full metadata OOF probe: AUC `{float(row['auc']):.6f}`, FREUID `{float(row['freuid_error_score']):.6f}`, APCER@1% BPCER `{float(row['apcer_at_1pct_bpcer']):.6f}`.")
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- `jpeg_compression_per_image.csv`",
            "- `jpeg_compression_public_test.csv`",
            "- `jpeg_compression_by_label.csv`",
            "- `jpeg_compression_by_type.csv`",
            "- `jpeg_compression_by_is_digital.csv`",
            "- `jpeg_compression_by_fold.csv`",
            "- `jpeg_compression_leakage_probe.csv`",
            "- `jpeg_compression_public_train_fold_resemblance.csv`",
            "- `jpeg_compression_model_score_correlations.csv`",
            "",
            "## Decision Guidance",
            "",
        ]
    )
    if not metadata_oof.empty and float(metadata_oof.iloc[0]["auc"]) >= 0.75:
        lines.append("Metadata-only AUC is high enough that compression/source artifacts are a major signal; add augmentation/fusion only with fold-specific safeguards and verify fold 4 explicitly.")
    else:
        lines.append("Metadata-only AUC is not high enough by itself to justify more compression augmentation or Sunlight fusion; require full fold diagnostics before changing the recipe.")
    report_dir.joinpath("jpeg_compression_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit JPEG/compression metadata leakage for FREUID.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--report-dir", default=str(REPORT_SUBDIR))
    parser.add_argument("--include-public", action="store_true", default=True)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-residual-side", type=int, default=256)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--reuse-existing", action="store_true", help="Regenerate Markdown from existing audit CSV files without reading images.")
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse_existing:
        train = pd.read_csv(report_dir / "jpeg_compression_per_image.csv", dtype={"id": str}, low_memory=False)
        public = pd.read_csv(report_dir / "jpeg_compression_public_test.csv", dtype={"id": str}, low_memory=False)
        by_label = pd.read_csv(report_dir / "jpeg_compression_by_label.csv", low_memory=False)
        by_fold = pd.read_csv(report_dir / "jpeg_compression_by_fold.csv", low_memory=False)
        leakage = pd.read_csv(report_dir / "jpeg_compression_leakage_probe.csv", low_memory=False)
        resemblance = pd.read_csv(report_dir / "jpeg_compression_public_train_fold_resemblance.csv", low_memory=False)
        correlations_path = report_dir / "jpeg_compression_model_score_correlations.csv"
        correlations = pd.read_csv(correlations_path, low_memory=False) if correlations_path.exists() else pd.DataFrame()
        write_markdown_report(
            report_dir,
            train=train,
            public=public,
            by_label=by_label,
            by_fold=by_fold,
            leakage=leakage,
            resemblance=resemblance,
            correlations=correlations,
        )
        print(f"audit_report={report_dir / 'jpeg_compression_audit.md'}", flush=True)
        return

    data_root = Path(args.data_root)
    split_paths = sorted(Path(".").glob(SPLIT_GLOB))
    train_meta, public_meta = load_metadata(data_root, split_paths, include_public=args.include_public)
    all_meta = pd.concat([train_meta, public_meta], ignore_index=True)
    if args.max_rows is not None:
        all_meta = all_meta.head(args.max_rows).copy()

    inspected = inspect_all(all_meta, data_root=data_root, max_residual_side=args.max_residual_side, progress_every=args.progress_every)
    train = inspected.loc[inspected["split"] == "train"].copy()
    public = inspected.loc[inspected["split"] == "local_test"].copy()

    per_image_cols = [
        "id",
        "path",
        "label",
        "document_type",
        "is_digital",
        "fold",
        "format",
        "width",
        "height",
        "megapixels",
        "file_size_bytes",
        "bytes_per_megapixel",
        "jpeg_has_quant_table",
        "jpeg_quality_estimate_luma",
        "jpeg_quality_estimate_chroma",
        "jpeg_subsampling",
        "quant_table_hash_luma",
        "quant_table_hash_chroma",
        "exif_software",
        "exif_make",
        "exif_model",
        "recompression_residual_q75_mean_abs",
        "recompression_residual_q95_mean_abs",
        "recompression_residual_q_est_mean_abs",
        "error_flag",
        "error_message",
    ]
    train[per_image_cols].to_csv(report_dir / "jpeg_compression_per_image.csv", index=False)
    if not public.empty:
        public[per_image_cols].to_csv(report_dir / "jpeg_compression_public_test.csv", index=False)

    by_label = summarize_group(train, ["label"]).sort_values("label")
    by_type = summarize_group(train, ["document_type"]).sort_values("rows", ascending=False)
    by_is_digital = summarize_group(train, ["is_digital"]).sort_values("is_digital")
    by_fold = summarize_group(train, ["fold"]).sort_values("fold")
    leakage, leakage_predictions = leakage_probe(train, split_paths)
    resemblance = public_resemblance(train, public)
    correlations = model_compression_correlations(train)

    by_label.to_csv(report_dir / "jpeg_compression_by_label.csv", index=False)
    by_type.to_csv(report_dir / "jpeg_compression_by_type.csv", index=False)
    by_is_digital.to_csv(report_dir / "jpeg_compression_by_is_digital.csv", index=False)
    by_fold.to_csv(report_dir / "jpeg_compression_by_fold.csv", index=False)
    leakage.to_csv(report_dir / "jpeg_compression_leakage_probe.csv", index=False)
    leakage_predictions.to_csv(report_dir / "jpeg_compression_leakage_oof_predictions.csv", index=False)
    resemblance.to_csv(report_dir / "jpeg_compression_public_train_fold_resemblance.csv", index=False)
    correlations.to_csv(report_dir / "jpeg_compression_model_score_correlations.csv", index=False)
    write_markdown_report(
        report_dir,
        train=train,
        public=public,
        by_label=by_label,
        by_fold=by_fold,
        leakage=leakage,
        resemblance=resemblance,
        correlations=correlations,
    )
    print(f"report_dir={report_dir}")
    print(f"train_rows={len(train)} public_rows={len(public)}")
    print(f"audit_report={report_dir / 'jpeg_compression_audit.md'}")


if __name__ == "__main__":
    main()
