from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
from torch.utils.data import Sampler


@dataclass(frozen=True)
class HardPools:
    genuine_indices: np.ndarray
    fraud_indices: np.ndarray
    genuine_threshold: float
    fraud_threshold: float


def select_hard_pools(
    labels: Sequence[int],
    logits: Sequence[float],
    *,
    ids: Sequence[str] | None = None,
    validation_ids: set[str] | None = None,
    public_ids: set[str] | None = None,
    genuine_fraction: float = 0.05,
    fraud_fraction: float = 0.10,
) -> HardPools:
    y = np.asarray(labels, dtype=np.int8)
    z = np.asarray(logits, dtype=np.float64)
    if y.ndim != 1 or z.shape != y.shape or not np.isfinite(z).all() or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("labels/logits must be aligned finite binary one-dimensional arrays")
    names = np.asarray(ids if ids is not None else [str(i) for i in range(len(y))], dtype=str)
    if len(names) != len(y) or len(set(names.tolist())) != len(names):
        raise ValueError("Hard-pool IDs must be aligned and unique")
    forbidden = set(validation_ids or ()) | set(public_ids or ())
    overlap = forbidden.intersection(names.tolist())
    if overlap:
        raise ValueError(f"Hard-pool source contains forbidden validation/public IDs: {sorted(overlap)[:5]}")
    genuine = np.flatnonzero(y == 0)
    fraud = np.flatnonzero(y == 1)
    if len(genuine) == 0 or len(fraud) == 0:
        raise ValueError("Hard-pool selection requires both labels")
    g_count = max(1, int(math.ceil(len(genuine) * float(genuine_fraction))))
    f_count = max(1, int(math.ceil(len(fraud) * float(fraud_fraction))))
    g_order = genuine[np.argsort(-z[genuine], kind="stable")[:g_count]]
    f_order = fraud[np.argsort(z[fraud], kind="stable")[:f_count]]
    return HardPools(g_order.astype(np.int64), f_order.astype(np.int64), float(z[g_order].min()), float(z[f_order].max()))


class MixedHardTailBatchSampler(Sampler[list[int]]):
    """25% hard genuine, 25% hard fraud, 50% full-set random with both labels."""

    def __init__(self, labels: Sequence[int], pools: HardPools, batch_size: int, *, seed: int = 42, steps: int | None = None) -> None:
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

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        hard_g = self.batch_size // 4
        hard_f = self.batch_size // 4
        random_count = self.batch_size - hard_g - hard_f
        random_g = random_count // 2
        random_f = random_count - random_g
        for _ in range(self.steps):
            batch = np.concatenate(
                [
                    rng.choice(self.pools.genuine_indices, hard_g, replace=True),
                    rng.choice(self.pools.fraud_indices, hard_f, replace=True),
                    rng.choice(self.genuine, random_g, replace=len(self.genuine) < random_g),
                    rng.choice(self.fraud, random_f, replace=len(self.fraud) < random_f),
                ]
            ).astype(np.int64)
            rng.shuffle(batch)
            yield batch.tolist()
