"""Validation split utilities for FREUID metadata."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitIndices:
    """Train/validation row indices plus lightweight metadata."""

    name: str
    train_idx: np.ndarray
    valid_idx: np.ndarray
    metadata: dict[str, object]


def parse_country(type_value: object) -> str:
    text = "" if pd.isna(type_value) else str(type_value)
    return text.split("/", 1)[0] if "/" in text else text


def parse_subtype(type_value: object) -> str:
    text = "" if pd.isna(type_value) else str(type_value)
    return text.split("/", 1)[1] if "/" in text else text


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Metadata is missing required column(s): {missing}.")


def _labels_have_both_classes(labels: pd.Series) -> bool:
    return set(labels.dropna().astype(int).unique().tolist()) == {0, 1}


def _as_indices(mask: pd.Series | np.ndarray, index: pd.Index) -> np.ndarray:
    positions = np.flatnonzero(np.asarray(mask, dtype=bool))
    return index[positions].to_numpy(dtype=int) if np.issubdtype(index.dtype, np.integer) else positions.astype(int)


def assert_no_group_leakage(train_idx: Iterable[int], valid_idx: Iterable[int], groups: Sequence[object]) -> None:
    """Raise if a grouping key appears in both train and validation."""

    group_array = np.asarray(groups, dtype=object)
    train_groups = set(group_array[list(train_idx)].tolist())
    valid_groups = set(group_array[list(valid_idx)].tolist())
    overlap = train_groups & valid_groups
    if overlap:
        preview = sorted(map(str, list(overlap)))[:5]
        raise ValueError(f"Group leakage detected between train and validation: {preview}.")


def build_duplicate_safe_groups(
    df: pd.DataFrame,
    *,
    primary_group_col: str | None = None,
    duplicate_group_cols: Sequence[str] | None = None,
) -> pd.Series:
    """Build grouping keys that can be passed to split functions.

    ``primary_group_col`` is usually ``type`` for OOD folds. Duplicate grouping
    columns can be hashes, perceptual hashes, source ids, or curated duplicate
    cluster ids. Rows sharing the same returned key should not be split apart.
    """

    duplicate_group_cols = list(duplicate_group_cols or [])
    for col in ([primary_group_col] if primary_group_col else []) + duplicate_group_cols:
        if col is not None and col not in df.columns:
            raise ValueError(f"Metadata is missing grouping column '{col}'.")

    keys = pd.Series("", index=df.index, dtype=object)
    if primary_group_col:
        keys = df[primary_group_col].astype(str)
    else:
        keys = pd.Series([f"row:{idx}" for idx in range(len(df))], index=df.index, dtype=object)

    for col in duplicate_group_cols:
        values = df[col]
        has_value = values.notna() & (values.astype(str) != "")
        keys.loc[has_value] = col + ":" + values.loc[has_value].astype(str)

    return keys


def random_stratified_split(
    df: pd.DataFrame,
    *,
    label_col: str = "label",
    valid_size: float = 0.2,
    seed: int = 42,
    group_col: str | None = None,
) -> SplitIndices:
    """Create a random stratified smoke split.

    This is intentionally for pipeline smoke tests only; it is not an OOD model
    selection split.
    """

    _require_columns(df, [label_col])
    if not 0.0 < valid_size < 1.0:
        raise ValueError(f"valid_size must be between 0 and 1; got {valid_size}.")

    rng = np.random.default_rng(seed)
    if group_col is None:
        valid_positions: list[int] = []
        for _, label_frame in df.groupby(label_col, sort=True):
            positions = label_frame.index.to_numpy(copy=True)
            rng.shuffle(positions)
            n_valid = max(1, int(round(len(positions) * valid_size)))
            valid_positions.extend(positions[:n_valid].tolist())
    else:
        _require_columns(df, [group_col])
        group_summary = df.groupby(group_col)[label_col].agg(["count", "mean"]).reset_index()
        group_summary = group_summary.sample(frac=1.0, random_state=seed).sort_values(["mean", "count"], ascending=[True, False])
        target = max(1, int(round(len(df) * valid_size)))
        valid_groups: list[object] = []
        valid_count = 0
        for _, row in group_summary.iterrows():
            valid_groups.append(row[group_col])
            valid_count += int(row["count"])
            if valid_count >= target:
                break
        valid_positions = df.index[df[group_col].isin(valid_groups)].tolist()

    valid_idx = np.array(sorted(set(valid_positions)), dtype=int)
    train_idx = np.array([idx for idx in df.index if idx not in set(valid_idx)], dtype=int)
    return SplitIndices(
        name="random_stratified_smoke",
        train_idx=train_idx,
        valid_idx=valid_idx,
        metadata={"valid_size": valid_size, "seed": seed, "group_col": group_col},
    )


def group_kfold_by_type(
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
    type_col: str = "type",
    label_col: str = "label",
) -> list[SplitIndices]:
    """Greedy GroupKFold split where complete ``type`` groups are held out."""

    _require_columns(df, [type_col, label_col])
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    groups = df.groupby(type_col)[label_col].agg(["count", "sum"]).reset_index()
    if len(groups) < n_splits:
        raise ValueError(f"Need at least {n_splits} unique {type_col} groups; got {len(groups)}.")

    total_count = len(df)
    total_pos_rate = float(df[label_col].mean())
    fold_groups: list[list[object]] = [[] for _ in range(n_splits)]
    fold_counts = np.zeros(n_splits, dtype=float)
    fold_pos = np.zeros(n_splits, dtype=float)

    groups = groups.sort_values(["count", "sum", type_col], ascending=[False, False, True])
    for _, row in groups.iterrows():
        best_fold = min(
            range(n_splits),
            key=lambda fold: (
                fold_counts[fold],
                abs(((fold_pos[fold] + row["sum"]) / max(1.0, fold_counts[fold] + row["count"])) - total_pos_rate),
                abs((fold_counts[fold] + row["count"]) - total_count / n_splits),
            ),
        )
        fold_groups[best_fold].append(row[type_col])
        fold_counts[best_fold] += float(row["count"])
        fold_pos[best_fold] += float(row["sum"])

    splits: list[SplitIndices] = []
    for fold, heldout_groups in enumerate(fold_groups):
        valid_mask = df[type_col].isin(heldout_groups)
        valid_idx = np.flatnonzero(valid_mask.to_numpy())
        train_idx = np.flatnonzero((~valid_mask).to_numpy())
        splits.append(
            SplitIndices(
                name=f"type_group_kfold_{fold}",
                train_idx=train_idx.astype(int),
                valid_idx=valid_idx.astype(int),
                metadata={"fold": fold, "heldout_types": list(map(str, heldout_groups))},
            )
        )
    return splits


def leave_one_type_out(
    df: pd.DataFrame,
    *,
    type_col: str = "type",
    label_col: str = "label",
    min_count: int = 20,
    require_both_labels: bool = True,
) -> list[SplitIndices]:
    _require_columns(df, [type_col, label_col])
    splits: list[SplitIndices] = []
    for type_value, group in df.groupby(type_col, sort=True):
        if len(group) < min_count:
            continue
        if require_both_labels and not _labels_have_both_classes(group[label_col]):
            continue
        valid_mask = df[type_col] == type_value
        splits.append(
            SplitIndices(
                name=f"leave_one_type_out:{type_value}",
                train_idx=np.flatnonzero((~valid_mask).to_numpy()).astype(int),
                valid_idx=np.flatnonzero(valid_mask.to_numpy()).astype(int),
                metadata={"heldout_type": str(type_value), "min_count": min_count},
            )
        )
    return splits


def pseudo_private_two_type_holdout(
    df: pd.DataFrame,
    *,
    type_col: str = "type",
    label_col: str = "label",
    min_count: int = 20,
    max_splits: int = 10,
    seed: int = 42,
    require_both_labels: bool = True,
) -> list[SplitIndices]:
    _require_columns(df, [type_col, label_col])
    candidates: list[object] = []
    for type_value, group in df.groupby(type_col, sort=True):
        if len(group) < min_count:
            continue
        if require_both_labels and not _labels_have_both_classes(group[label_col]):
            continue
        candidates.append(type_value)

    pairs = list(combinations(candidates, 2))
    rng = np.random.default_rng(seed)
    rng.shuffle(pairs)
    splits: list[SplitIndices] = []
    for pair in pairs[:max_splits]:
        valid_mask = df[type_col].isin(pair)
        splits.append(
            SplitIndices(
                name="pseudo_private_two_type_holdout",
                train_idx=np.flatnonzero((~valid_mask).to_numpy()).astype(int),
                valid_idx=np.flatnonzero(valid_mask.to_numpy()).astype(int),
                metadata={"heldout_types": list(map(str, pair)), "seed": seed},
            )
        )
    return splits


def country_holdout(
    df: pd.DataFrame,
    *,
    country: str,
    country_col: str | None = None,
    type_col: str = "type",
) -> SplitIndices:
    if country_col is not None:
        _require_columns(df, [country_col])
        countries = df[country_col].astype(str)
    else:
        _require_columns(df, [type_col])
        countries = df[type_col].map(parse_country)
    valid_mask = countries == country
    if not valid_mask.any():
        raise ValueError(f"No rows found for country holdout '{country}'.")
    return SplitIndices(
        name=f"country_holdout:{country}",
        train_idx=np.flatnonzero((~valid_mask).to_numpy()).astype(int),
        valid_idx=np.flatnonzero(valid_mask.to_numpy()).astype(int),
        metadata={"heldout_country": country},
    )


def subtype_holdout(
    df: pd.DataFrame,
    *,
    subtype: str,
    subtype_col: str | None = None,
    type_col: str = "type",
) -> SplitIndices:
    if subtype_col is not None:
        _require_columns(df, [subtype_col])
        subtypes = df[subtype_col].astype(str)
    else:
        _require_columns(df, [type_col])
        subtypes = df[type_col].map(parse_subtype)
    valid_mask = subtypes == subtype
    if not valid_mask.any():
        raise ValueError(f"No rows found for subtype holdout '{subtype}'.")
    return SplitIndices(
        name=f"subtype_holdout:{subtype}",
        train_idx=np.flatnonzero((~valid_mask).to_numpy()).astype(int),
        valid_idx=np.flatnonzero(valid_mask.to_numpy()).astype(int),
        metadata={"heldout_subtype": subtype},
    )
