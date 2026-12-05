from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from freuid.embeddings.e014_probe import rank01
from freuid.metrics.freuid import score_metrics


GATE_NAMES: tuple[str, ...] = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")


@dataclass(frozen=True)
class GateConfig:
    primary_gate: str = "G6"
    fallback_gate: str = "G2"
    hard_cap: int = 2000
    seed: int = 42


def fold_thresholds(frame: pd.DataFrame, score_col: str = "primary_anchor_score") -> dict[int, float]:
    thresholds: dict[int, float] = {}
    for fold, group in frame.groupby("fold", sort=True):
        metrics = score_metrics(group["label"].to_numpy(dtype=int), group[score_col].to_numpy(dtype=float))
        thresholds[int(fold)] = float(metrics.threshold_at_1pct_bpcer)
    return thresholds


def add_gate_inputs(frame: pd.DataFrame, thresholds: dict[int, float], score_col: str = "primary_anchor_score") -> pd.DataFrame:
    out = frame.copy()
    out["fold_threshold_at_1pct_bpcer"] = out["fold"].astype(int).map(thresholds).astype(float)
    out["anchor_margin_to_threshold"] = out[score_col].astype(float) - out["fold_threshold_at_1pct_bpcer"].astype(float)
    out["score_e002_rank01_by_fold"] = np.nan
    out["score_e005d_rank01_by_fold"] = np.nan
    out["anchor_rank01_by_fold"] = np.nan
    for _, group in out.groupby("fold", sort=True):
        idx = group.index.to_numpy()
        out.loc[idx, "score_e002_rank01_by_fold"] = rank01(group["score_e002"].to_numpy(dtype=float))
        out.loc[idx, "score_e005d_rank01_by_fold"] = rank01(group["score_e005d"].to_numpy(dtype=float))
        out.loc[idx, "anchor_rank01_by_fold"] = rank01(group[score_col].to_numpy(dtype=float))
    out["e002_e005d_rank_disagreement"] = (
        out["score_e002_rank01_by_fold"].astype(float) - out["score_e005d_rank01_by_fold"].astype(float)
    ).abs()
    out["anchor_uncertainty"] = 1.0 - (out["primary_anchor_score"].astype(float) - 0.5).abs().clip(upper=0.5) * 2.0
    return out


def assign_gate_flags(frame: pd.DataFrame, thresholds: dict[int, float], score_col: str = "primary_anchor_score") -> pd.DataFrame:
    out = add_gate_inputs(frame, thresholds, score_col=score_col)
    margin = out["anchor_margin_to_threshold"].astype(float)
    out["gate_G1"] = margin.between(-0.05, 0.05, inclusive="both")
    out["gate_G2"] = margin.between(-0.10, 0.05, inclusive="both")
    out["gate_G3"] = margin.between(-0.20, 0.10, inclusive="both")
    out["gate_G4"] = False
    out["gate_G5"] = False
    for _, group in out.groupby("fold", sort=True):
        idx = group.index
        n_top3 = max(1, int(np.ceil(len(group) * 0.03)))
        n_top10 = max(1, int(np.ceil(len(group) * 0.10)))
        top_score_ids = group.sort_values(score_col, ascending=False).head(n_top3).index
        top_disagreement_ids = group.sort_values("e002_e005d_rank_disagreement", ascending=False).head(n_top10).index
        out.loc[idx.intersection(top_score_ids), "gate_G4"] = True
        out.loc[idx.intersection(top_disagreement_ids), "gate_G5"] = True
    out["gate_G6"] = out["gate_G2"].astype(bool) | out["gate_G5"].astype(bool)
    out["gate_G7"] = out["gate_G3"].astype(bool) | out["gate_G5"].astype(bool)
    return out


def long_gate_manifest(gated: pd.DataFrame, config: GateConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for gate in GATE_NAMES:
        mask = gated[f"gate_{gate}"].astype(bool)
        for _, row in gated.loc[mask].iterrows():
            rows.append(
                {
                    "id": str(row["id"]),
                    "fold": int(row["fold"]),
                    "label": int(row["label"]),
                    "gate_name": gate,
                    "primary_anchor_score": float(row["primary_anchor_score"]),
                    "fold_threshold_at_1pct_bpcer": float(row["fold_threshold_at_1pct_bpcer"]),
                    "anchor_margin_to_threshold": float(row["anchor_margin_to_threshold"]),
                    "e002_e005d_rank_disagreement": float(row["e002_e005d_rank_disagreement"]),
                    "anchor_uncertainty": float(row["anchor_uncertainty"]),
                    "selected_for_sam3": False,
                    "gate_cap_rank": np.nan,
                }
            )
    manifest = pd.DataFrame(rows)
    if manifest.empty:
        return pd.DataFrame(
            columns=[
                "id",
                "fold",
                "label",
                "gate_name",
                "primary_anchor_score",
                "fold_threshold_at_1pct_bpcer",
                "anchor_margin_to_threshold",
                "e002_e005d_rank_disagreement",
                "anchor_uncertainty",
                "selected_for_sam3",
                "gate_cap_rank",
            ]
        )
    return select_sam3_gate_rows(manifest, config)


def select_sam3_gate_rows(manifest: pd.DataFrame, config: GateConfig) -> pd.DataFrame:
    out = manifest.copy()
    selected_gate = config.primary_gate
    primary_rows = out.loc[out["gate_name"] == selected_gate].copy()
    if primary_rows.empty and config.fallback_gate:
        selected_gate = config.fallback_gate
        primary_rows = out.loc[out["gate_name"] == selected_gate].copy()
    selected_ids = capped_ids(primary_rows, config.hard_cap, seed=config.seed)
    selected_mask = (out["gate_name"] == selected_gate) & out["id"].isin(selected_ids)
    out.loc[selected_mask, "selected_for_sam3"] = True
    if len(selected_ids):
        rank = {image_id: i + 1 for i, image_id in enumerate(selected_ids)}
        out.loc[selected_mask, "gate_cap_rank"] = out.loc[selected_mask, "id"].map(rank).astype(float)
    out["selected_gate_name"] = selected_gate
    out["hard_cap"] = int(config.hard_cap)
    return out.sort_values(["gate_name", "fold", "gate_cap_rank", "id"]).reset_index(drop=True)


def capped_ids(gate_rows: pd.DataFrame, hard_cap: int, *, seed: int = 42) -> list[str]:
    if gate_rows.empty:
        return []
    work = gate_rows.drop_duplicates("id").copy()
    work["_abs_margin"] = work["anchor_margin_to_threshold"].astype(float).abs()
    rng = np.random.default_rng(seed)
    work["_tie"] = rng.random(len(work))
    work = work.sort_values(
        ["_abs_margin", "e002_e005d_rank_disagreement", "anchor_uncertainty", "_tie"],
        ascending=[True, False, False, True],
    )
    return work.head(max(0, int(hard_cap)))["id"].astype(str).tolist()


def gate_summary(gated: pd.DataFrame, manifest: pd.DataFrame, estimated_seconds_per_image: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for gate in GATE_NAMES:
        gate_manifest = manifest.loc[manifest["gate_name"] == gate] if not manifest.empty else pd.DataFrame()
        selected = gate_manifest.loc[gate_manifest["selected_for_sam3"].astype(bool)] if len(gate_manifest) else pd.DataFrame()
        for fold, fold_rows in gated.groupby("fold", sort=True):
            fold_mask = fold_rows[f"gate_{gate}"].astype(bool)
            part = fold_rows.loc[fold_mask]
            total_fraud = int((fold_rows["label"].astype(int) == 1).sum())
            total_genuine = int((fold_rows["label"].astype(int) == 0).sum())
            gate_fraud = int((part["label"].astype(int) == 1).sum())
            gate_genuine = int((part["label"].astype(int) == 0).sum())
            pred_fraud = fold_rows["primary_anchor_score"].astype(float) >= fold_rows["fold_threshold_at_1pct_bpcer"].astype(float)
            anchor_fn = (fold_rows["label"].astype(int) == 1) & ~pred_fraud
            anchor_fp = (fold_rows["label"].astype(int) == 0) & pred_fraud
            selected_fold = selected.loc[selected["fold"].astype(int) == int(fold)] if len(selected) else pd.DataFrame()
            rows.append(
                {
                    "gate_name": gate,
                    "fold": int(fold),
                    "rows": int(len(part)),
                    "label_fraud": gate_fraud,
                    "label_genuine": gate_genuine,
                    "fraud_capture_rate": float(gate_fraud / total_fraud) if total_fraud else 0.0,
                    "genuine_capture_rate": float(gate_genuine / total_genuine) if total_genuine else 0.0,
                    "anchor_false_negatives_in_gate": int(anchor_fn.loc[fold_mask].sum()),
                    "anchor_false_positives_in_gate": int(anchor_fp.loc[fold_mask].sum()),
                    "anchor_false_negatives_total": int(anchor_fn.sum()),
                    "anchor_false_positives_total": int(anchor_fp.sum()),
                    "selected_for_sam3_rows": int(len(selected_fold)),
                    "estimated_runtime_minutes": float(len(selected_fold) * estimated_seconds_per_image / 60.0),
                }
            )
        all_mask = gated[f"gate_{gate}"].astype(bool)
        all_part = gated.loc[all_mask]
        all_selected = selected if len(selected) else pd.DataFrame()
        rows.append(
            {
                "gate_name": gate,
                "fold": "fold0_fold4",
                "rows": int(len(all_part)),
                "label_fraud": int((all_part["label"].astype(int) == 1).sum()) if len(all_part) else 0,
                "label_genuine": int((all_part["label"].astype(int) == 0).sum()) if len(all_part) else 0,
                "fraud_capture_rate": float((all_part["label"].astype(int) == 1).sum() / max(1, (gated["label"].astype(int) == 1).sum())),
                "genuine_capture_rate": float((all_part["label"].astype(int) == 0).sum() / max(1, (gated["label"].astype(int) == 0).sum())),
                "anchor_false_negatives_in_gate": int(((all_part["label"].astype(int) == 1) & (all_part["primary_anchor_score"].astype(float) < all_part["fold_threshold_at_1pct_bpcer"].astype(float))).sum()) if len(all_part) else 0,
                "anchor_false_positives_in_gate": int(((all_part["label"].astype(int) == 0) & (all_part["primary_anchor_score"].astype(float) >= all_part["fold_threshold_at_1pct_bpcer"].astype(float))).sum()) if len(all_part) else 0,
                "anchor_false_negatives_total": int(((gated["label"].astype(int) == 1) & (gated["primary_anchor_score"].astype(float) < gated["fold_threshold_at_1pct_bpcer"].astype(float))).sum()),
                "anchor_false_positives_total": int(((gated["label"].astype(int) == 0) & (gated["primary_anchor_score"].astype(float) >= gated["fold_threshold_at_1pct_bpcer"].astype(float))).sum()),
                "selected_for_sam3_rows": int(len(all_selected)),
                "estimated_runtime_minutes": float(len(all_selected) * estimated_seconds_per_image / 60.0),
            }
        )
    return pd.DataFrame(rows)
