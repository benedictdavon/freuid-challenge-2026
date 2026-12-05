from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from torch.utils.data import Sampler


@dataclass(frozen=True)
class CrossfittedHardPools:
    genuine_indices: np.ndarray
    fraud_indices: np.ndarray
    source_folds: np.ndarray
    membership: pd.DataFrame

    def indices(self, label: int, source_fold: int) -> np.ndarray:
        candidates = self.genuine_indices if int(label) == 0 else self.fraud_indices
        return candidates[self.source_folds[candidates] == int(source_fold)]


def validate_and_join_oof(
    metadata: pd.DataFrame,
    labels: Sequence[int],
    oof: pd.DataFrame,
    *,
    outer_fold: int,
    validation_ids: set[str] | None = None,
    public_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Join one genuinely held-out E005d prediction to every outer-training row."""
    required = {"id", "fold", "label", "score"}
    missing = required.difference(oof.columns)
    if missing:
        raise ValueError(f"Cross-fitted OOF columns missing: {sorted(missing)}")
    source = oof.copy()
    source["id"] = source["id"].astype(str)
    if source["id"].duplicated().any():
        raise ValueError("Duplicate cross-fitted OOF IDs")
    if not np.isfinite(source["score"].to_numpy(dtype=float)).all():
        raise ValueError("Cross-fitted OOF scores must be finite")
    if "logit" in source and not np.isfinite(source["logit"].to_numpy(dtype=float)).all():
        raise ValueError("Cross-fitted OOF logits must be finite")

    frame = metadata.copy().reset_index(drop=True)
    frame["id"] = frame["id"].astype(str)
    frame["cache_row"] = np.arange(len(frame), dtype=np.int64)
    y = np.asarray(labels, dtype=np.int8)
    if len(frame) != len(y) or frame["id"].duplicated().any():
        raise ValueError("Outer-training metadata/label alignment failure")
    frame["cache_label"] = y
    frame = frame.drop(columns=["label", "fold", "split"], errors="ignore")
    forbidden = set(validation_ids or ()) | set(public_ids or ())
    overlap = forbidden.intersection(frame["id"])
    if overlap:
        raise ValueError(f"Outer-validation/public rows cannot enter hard pools: {sorted(overlap)[:5]}")

    keep = ["id", "fold", "label", "score"] + (["logit"] if "logit" in source else [])
    joined = frame.merge(source[keep], on="id", how="left", validate="one_to_one", sort=False)
    if len(joined) != len(frame) or joined["fold"].isna().any():
        raise ValueError("Missing cross-fitted OOF IDs")
    if not np.array_equal(joined["cache_row"].to_numpy(), np.arange(len(frame))):
        raise ValueError("Cross-fitted join changed cache row order")
    if not np.array_equal(joined["cache_label"].to_numpy(dtype=np.int8), joined["label"].to_numpy(dtype=np.int8)):
        raise ValueError("Cross-fitted OOF labels disagree with cache labels")
    joined = joined.rename(columns={"fold": "source_fold", "score": "crossfit_score", "logit": "crossfit_logit"})
    if (joined["source_fold"].astype(int) == int(outer_fold)).any():
        raise ValueError(f"Source fold {outer_fold} cannot enter outer fold {outer_fold} training")
    joined["source_fold"] = joined["source_fold"].astype(int)
    joined["label"] = joined["label"].astype(int)
    return joined


def select_crossfitted_hard_pools(
    joined: pd.DataFrame,
    *,
    genuine_fraction: float = 0.05,
    fraud_fraction: float = 0.10,
) -> CrossfittedHardPools:
    """Select tails independently within source fold and class with ID tie-breaking."""
    required = {"id", "cache_row", "source_fold", "label", "crossfit_score"}
    if required.difference(joined.columns):
        raise ValueError("Joined cross-fitted frame is incomplete")
    if joined["cache_row"].duplicated().any() or joined["id"].duplicated().any():
        raise ValueError("Joined cross-fitted rows must be unique")
    selected: list[pd.DataFrame] = []
    for source_fold in sorted(joined["source_fold"].unique()):
        for label, fraction, ascending, name in (
            (0, genuine_fraction, False, "hard_genuine"),
            (1, fraud_fraction, True, "hard_fraud"),
        ):
            eligible = joined.loc[(joined["source_fold"] == source_fold) & (joined["label"] == label)].copy()
            if eligible.empty:
                raise ValueError(f"Empty source-fold/class pool: fold={source_fold}, label={label}")
            count = max(1, int(math.ceil(len(eligible) * float(fraction))))
            eligible = eligible.sort_values(
                ["crossfit_score", "id"], ascending=[ascending, True], kind="stable"
            ).head(count)
            eligible["pool"] = name
            eligible["eligible_count"] = len(joined.loc[(joined["source_fold"] == source_fold) & (joined["label"] == label)])
            eligible["selected_count"] = count
            selected.append(eligible)
    membership = pd.concat(selected, ignore_index=True)
    genuine = membership.loc[membership["pool"].eq("hard_genuine"), "cache_row"].to_numpy(dtype=np.int64)
    fraud = membership.loc[membership["pool"].eq("hard_fraud"), "cache_row"].to_numpy(dtype=np.int64)
    max_row = int(joined["cache_row"].max())
    source_folds = np.full(max_row + 1, -1, dtype=np.int16)
    source_folds[joined["cache_row"].to_numpy(dtype=np.int64)] = joined["source_fold"].to_numpy(dtype=np.int16)
    return CrossfittedHardPools(genuine, fraud, source_folds, membership)


class SourceFoldBalancedBatchSampler(Sampler[list[int]]):
    """Fixed 25/25/50 batches with uniform source-fold hard positions."""

    def __init__(
        self,
        labels: Sequence[int],
        pools: CrossfittedHardPools,
        batch_size: int,
        *,
        seed: int = 42,
        steps: int | None = None,
    ) -> None:
        self.labels = np.asarray(labels, dtype=np.int8)
        self.pools = pools
        self.batch_size = int(batch_size)
        if self.batch_size < 8:
            raise ValueError("batch_size must be at least 8")
        self.seed = int(seed)
        self.steps = int(steps or math.ceil(len(self.labels) / self.batch_size))
        self.epoch = 0
        self.genuine = np.flatnonzero(self.labels == 0)
        self.fraud = np.flatnonzero(self.labels == 1)
        self.available_folds = np.asarray(sorted(set(pools.source_folds[pools.genuine_indices]) & set(pools.source_folds[pools.fraud_indices])), dtype=int)
        if len(self.available_folds) == 0:
            raise ValueError("No source fold has both hard classes")
        self.last_trace = pd.DataFrame()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.steps

    def _uniform_folds(self, count: int, offset: int, rng: np.random.Generator) -> np.ndarray:
        repeats = int(math.ceil(count / len(self.available_folds)))
        values = np.tile(np.roll(self.available_folds, offset % len(self.available_folds)), repeats)[:count]
        rng.shuffle(values)
        return values

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        hard_g = self.batch_size // 4
        hard_f = self.batch_size // 4
        random_count = self.batch_size - hard_g - hard_f
        random_g = random_count // 2
        random_f = random_count - random_g
        trace: list[dict[str, int | str]] = []
        for step in range(self.steps):
            g_folds = self._uniform_folds(hard_g, step, rng)
            f_folds = self._uniform_folds(hard_f, step + 1, rng)
            hard_g_rows = np.asarray([rng.choice(self.pools.indices(0, fold)) for fold in g_folds], dtype=np.int64)
            hard_f_rows = np.asarray([rng.choice(self.pools.indices(1, fold)) for fold in f_folds], dtype=np.int64)
            random_g_rows = rng.choice(self.genuine, random_g, replace=len(self.genuine) < random_g)
            random_f_rows = rng.choice(self.fraud, random_f, replace=len(self.fraud) < random_f)
            batch = np.concatenate([hard_g_rows, hard_f_rows, random_g_rows, random_f_rows]).astype(np.int64)
            components = np.asarray(["hard_genuine"] * hard_g + ["hard_fraud"] * hard_f + ["random"] * random_count)
            source = np.concatenate([g_folds, f_folds, np.full(random_count, -1, dtype=int)])
            order = rng.permutation(len(batch))
            batch, components, source = batch[order], components[order], source[order]
            trace.extend({"epoch": self.epoch, "step": step, "position": pos, "cache_row": int(row), "component": str(component), "source_fold": int(fold)} for pos, (row, component, fold) in enumerate(zip(batch, components, source)))
            yield batch.tolist()
        self.last_trace = pd.DataFrame(trace)
