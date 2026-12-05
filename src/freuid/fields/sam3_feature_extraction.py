from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from freuid.fields.field_features import Box, box_area, box_area_ratio, box_aspect_ratio, box_center, box_contains_ratio, box_iou
from freuid.fields.sam3_prompt_policy import CONCEPT_GROUPS, FAST_GROUP_CAPS, FAST_PROMPTS, group_for_prompt, is_near_full_allowed


GROUP_PRIORITY = {
    "portrait_identity": 0,
    "signature_handwritten": 1,
    "machine_readable_codes": 2,
    "text_header": 3,
    "official_symbols": 4,
    "security_background": 5,
}
PORTRAIT_ALIASES = {"headshot", "ID photo", "passport photo", "portrait photo", "profile photo"}
STAMP_SEAL_ALIASES = {"official seal", "stamp"}
BARCODE_ALIASES = {"barcode", "PDF417 barcode", "machine readable code", "MRZ"}
QR_ALIASES = {"QR code"}


def raw_columns() -> list[str]:
    return [
        "raw_box_id",
        "id",
        "fold",
        "label",
        "gate_name",
        "width",
        "height",
        "concept_group",
        "group_display_name",
        "diagnostic_only",
        "prompt",
        "alias_rank",
        "region_type",
        "box_x1",
        "box_y1",
        "box_x2",
        "box_y2",
        "box_confidence",
        "region_area_ratio",
        "region_aspect_ratio",
        "center_x_norm",
        "center_y_norm",
        "tiny_box_flag",
        "near_full_image_flag",
        "duplicate_suppressed",
        "selected",
        "filtered_reason",
        "runtime_ms",
        "error_flag",
        "error_message",
    ]


def timing_columns() -> list[str]:
    return ["id", "fold", "label", "gate_name", "concept_group", "prompt", "runtime_ms", "raw_boxes", "error_flag", "error_message"]


def make_raw_box_row(
    *,
    raw_box_id: int,
    record: dict[str, Any],
    width: int,
    height: int,
    prompt: str,
    alias_rank: int,
    score: float,
    box: Box,
    runtime_ms: float,
) -> dict[str, Any]:
    group = group_for_prompt(prompt)
    cx, cy = box_center(box)
    return {
        "raw_box_id": int(raw_box_id),
        "id": str(record["id"]),
        "fold": int(record["fold"]),
        "label": int(record["label"]),
        "gate_name": str(record.get("gate_name", "")),
        "width": int(width),
        "height": int(height),
        "concept_group": group.name,
        "group_display_name": group.display_name,
        "diagnostic_only": bool(group.diagnostic_only),
        "prompt": prompt,
        "alias_rank": int(alias_rank),
        "region_type": group.region_type,
        "box_x1": float(box.x1),
        "box_y1": float(box.y1),
        "box_x2": float(box.x2),
        "box_y2": float(box.y2),
        "box_confidence": float(score),
        "region_area_ratio": float(box_area_ratio(box, width, height)),
        "region_aspect_ratio": float(box_aspect_ratio(box)),
        "center_x_norm": float(cx / max(1, width)),
        "center_y_norm": float(cy / max(1, height)),
        "tiny_box_flag": False,
        "near_full_image_flag": False,
        "duplicate_suppressed": False,
        "selected": False,
        "filtered_reason": "",
        "runtime_ms": float(runtime_ms),
        "error_flag": False,
        "error_message": "",
    }


def make_timing_row(record: dict[str, Any], prompt: str, runtime_ms: float, raw_boxes: int, error_message: str = "") -> dict[str, Any]:
    group = group_for_prompt(prompt)
    return {
        "id": str(record["id"]),
        "fold": int(record["fold"]),
        "label": int(record["label"]),
        "gate_name": str(record.get("gate_name", "")),
        "concept_group": group.name,
        "prompt": prompt,
        "runtime_ms": float(runtime_ms),
        "raw_boxes": int(raw_boxes),
        "error_flag": bool(error_message),
        "error_message": str(error_message),
    }


def select_group_boxes(
    raw_frame: pd.DataFrame,
    *,
    min_area_ratio: float,
    near_full_area_ratio: float,
    nms_iou: float,
    max_total_selected: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw_frame.empty:
        empty = pd.DataFrame(columns=raw_columns())
        return empty, pd.DataFrame(columns=[*raw_columns(), "selected_rank", "group_rank"])

    raw_frame = raw_frame.copy()
    raw_frame["raw_box_id"] = raw_frame["raw_box_id"].astype(int)
    float_cols = ["box_x1", "box_y1", "box_x2", "box_y2", "box_confidence", "region_area_ratio", "region_aspect_ratio", "center_x_norm", "center_y_norm"]
    for column in float_cols:
        raw_frame[column] = raw_frame[column].astype(float)
    raw_frame["duplicate_suppressed"] = False
    raw_frame["selected"] = False
    raw_frame["filtered_reason"] = ""
    raw_frame["tiny_box_flag"] = raw_frame["region_area_ratio"].astype(float) < min_area_ratio
    raw_frame["near_full_image_flag"] = raw_frame["region_area_ratio"].astype(float) > near_full_area_ratio
    raw_frame.loc[raw_frame["tiny_box_flag"], "filtered_reason"] = "tiny"
    near_full_blocked = raw_frame["near_full_image_flag"] & ~raw_frame["prompt"].map(is_near_full_allowed)
    raw_frame.loc[near_full_blocked, "filtered_reason"] = "near_full"

    selected_ids: list[int] = []
    for (_image_id, concept_group), part in raw_frame.groupby(["id", "concept_group"], sort=True):
        candidates = part.loc[part["filtered_reason"] == ""].sort_values("box_confidence", ascending=False)
        group_selected: list[int] = []
        for _, row in candidates.iterrows():
            box = row_to_box(row)
            duplicate = False
            for selected_id in group_selected:
                previous = row_to_box(raw_frame.loc[raw_frame["raw_box_id"] == selected_id].iloc[0])
                if box_iou(box, previous) >= nms_iou:
                    duplicate = True
                    raw_frame.loc[raw_frame["raw_box_id"] == row["raw_box_id"], "duplicate_suppressed"] = True
                    raw_frame.loc[raw_frame["raw_box_id"] == row["raw_box_id"], "filtered_reason"] = "duplicate_nms"
                    break
            if duplicate:
                continue
            group_selected.append(int(row["raw_box_id"]))
            if len(group_selected) >= FAST_GROUP_CAPS[str(concept_group)]:
                break
        selected_ids.extend(group_selected)
        selected_set = set(group_selected)
        for _, row in candidates.iterrows():
            raw_id = int(row["raw_box_id"])
            if raw_id not in selected_set and str(raw_frame.loc[raw_frame["raw_box_id"] == raw_id, "filtered_reason"].iloc[0]) == "":
                raw_frame.loc[raw_frame["raw_box_id"] == raw_id, "filtered_reason"] = "group_cap"

    selected = raw_frame.loc[raw_frame["raw_box_id"].isin(selected_ids)].copy()
    if selected.empty:
        raw_frame["selected"] = False
        return raw_frame, pd.DataFrame(columns=[*raw_columns(), "selected_rank", "group_rank"])

    global_selected_ids: list[int] = []
    for _image_id, part in selected.groupby("id", sort=True):
        ranked = part.copy()
        ranked["group_priority"] = ranked["concept_group"].map(GROUP_PRIORITY).astype(int)
        ranked = ranked.sort_values(["group_priority", "box_confidence"], ascending=[True, False]).head(max_total_selected)
        global_selected_ids.extend(ranked["raw_box_id"].astype(int).tolist())
        dropped = set(part["raw_box_id"].astype(int)) - set(ranked["raw_box_id"].astype(int))
        if dropped:
            raw_frame.loc[raw_frame["raw_box_id"].isin(dropped), "filtered_reason"] = "global_cap"

    raw_frame["selected"] = raw_frame["raw_box_id"].isin(global_selected_ids)
    selected = raw_frame.loc[raw_frame["selected"]].copy()
    selected["group_priority"] = selected["concept_group"].map(GROUP_PRIORITY).astype(int)
    selected = selected.sort_values(["id", "group_priority", "box_confidence"], ascending=[True, True, False])
    selected["selected_rank"] = selected.groupby("id").cumcount() + 1
    selected["group_rank"] = selected.groupby(["id", "concept_group"]).cumcount() + 1
    selected = selected.drop(columns=["group_priority"])
    return raw_frame, selected


def row_to_box(row: pd.Series) -> Box:
    return Box(float(row["box_x1"]), float(row["box_y1"]), float(row["box_x2"]), float(row["box_y2"]))


def derive_image_features(sample: pd.DataFrame, raw_frame: pd.DataFrame, selected_frame: pd.DataFrame, timing_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, image in sample.iterrows():
        image_id = str(image["id"])
        raw = raw_frame.loc[raw_frame["id"] == image_id] if not raw_frame.empty else pd.DataFrame()
        selected = selected_frame.loc[selected_frame["id"] == image_id] if not selected_frame.empty else pd.DataFrame()
        timing = timing_frame.loc[timing_frame["id"] == image_id] if not timing_frame.empty else pd.DataFrame()
        feature: dict[str, Any] = {
            "id": image_id,
            "fold": int(image["fold"]),
            "label": int(image["label"]),
            "gate_name": str(image.get("gate_name", "")),
            "raw_box_count": int(len(raw)),
            "selected_box_count": int(len(selected)),
            "sam3_runtime_ms": float(timing["runtime_ms"].astype(float).sum()) if len(timing) else 0.0,
            "sam3_error_count": int(timing["error_flag"].astype(bool).sum()) if len(timing) else 0,
        }
        for group in CONCEPT_GROUPS:
            group_raw = raw.loc[raw["concept_group"] == group.name] if len(raw) else pd.DataFrame()
            group_rows = selected.loc[selected["concept_group"] == group.name] if len(selected) else pd.DataFrame()
            feature[f"{group.name}_raw_count"] = int(len(group_raw))
            feature[f"{group.name}_present"] = int(len(group_rows) > 0)
            feature[f"{group.name}_count"] = int(len(group_rows))
            feature[f"{group.name}_area_ratio"] = float(group_rows["region_area_ratio"].astype(float).sum()) if len(group_rows) else 0.0
            feature[f"{group.name}_center_x_mean"] = float(group_rows["center_x_norm"].astype(float).mean()) if len(group_rows) else 0.0
            feature[f"{group.name}_center_y_mean"] = float(group_rows["center_y_norm"].astype(float).mean()) if len(group_rows) else 0.0
            feature[f"{group.name}_max_confidence"] = float(group_rows["box_confidence"].astype(float).max()) if len(group_rows) else 0.0
            feature[f"{group.name}_mean_confidence"] = float(group_rows["box_confidence"].astype(float).mean()) if len(group_rows) else 0.0
        add_portrait_features(feature, raw, selected)
        add_signature_features(feature, selected)
        add_text_code_symbol_features(feature, selected)
        rows.append(feature)
    out = pd.DataFrame(rows)
    numeric = out.select_dtypes(include=[np.number]).columns
    out[numeric] = out[numeric].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return out


def add_portrait_features(feature: dict[str, Any], raw: pd.DataFrame, selected: pd.DataFrame) -> None:
    usable = raw.loc[(~raw["tiny_box_flag"].astype(bool)) & (~raw["near_full_image_flag"].astype(bool))] if len(raw) else pd.DataFrame()
    face_rows_all = usable.loc[usable["prompt"] == "face"].sort_values("box_confidence", ascending=False) if len(usable) else pd.DataFrame()
    face_rows = face_rows_all.loc[face_rows_all["box_confidence"].astype(float) >= 0.75] if len(face_rows_all) else pd.DataFrame()
    portrait_rows = usable.loc[usable["prompt"].isin(PORTRAIT_ALIASES)].sort_values("box_confidence", ascending=False) if len(usable) else pd.DataFrame()
    main_face = face_rows.iloc[0] if len(face_rows) else None
    main_portrait = portrait_rows.iloc[0] if len(portrait_rows) else None
    feature["main_face_score"] = float(main_face["box_confidence"]) if main_face is not None else 0.0
    feature["main_portrait_score"] = float(main_portrait["box_confidence"]) if main_portrait is not None else 0.0
    feature["num_face_instances"] = int(len(face_rows))
    feature["secondary_face_count"] = max(0, int(len(face_rows)) - 1)
    feature["portrait_box_area_ratio"] = float(main_portrait["region_area_ratio"]) if main_portrait is not None else 0.0
    feature["face_area_over_portrait_area"] = 0.0
    feature["face_inside_portrait_ratio"] = 0.0
    feature["face_center_offset_from_portrait_center"] = 0.0
    if main_face is not None and main_portrait is not None:
        face_box = row_to_box(main_face)
        portrait_box = row_to_box(main_portrait)
        portrait_area = max(1e-9, box_area(portrait_box))
        feature["face_area_over_portrait_area"] = float(box_area(face_box) / portrait_area)
        feature["face_inside_portrait_ratio"] = float(box_contains_ratio(portrait_box, face_box))
        face_center = box_center(face_box)
        portrait_center = box_center(portrait_box)
        width = max(1.0, float(main_face.get("width", 1.0)))
        height = max(1.0, float(main_face.get("height", 1.0)))
        feature["face_center_offset_from_portrait_center"] = float(
            math.sqrt(((face_center[0] - portrait_center[0]) / width) ** 2 + ((face_center[1] - portrait_center[1]) / height) ** 2)
        )


def add_signature_features(feature: dict[str, Any], selected: pd.DataFrame) -> None:
    signatures = selected.loc[selected["concept_group"] == "signature_handwritten"] if len(selected) else pd.DataFrame()
    texts = selected.loc[selected["concept_group"] == "text_header"] if len(selected) else pd.DataFrame()
    feature["signature_present"] = int(len(signatures) > 0)
    feature["signature_area_ratio"] = float(signatures["region_area_ratio"].astype(float).sum()) if len(signatures) else 0.0
    feature["signature_region_crop_score"] = float(signatures["box_confidence"].astype(float).max()) if len(signatures) else 0.0
    feature["signature_position_x"] = float(signatures.iloc[0]["center_x_norm"]) if len(signatures) else 0.0
    feature["signature_position_y"] = float(signatures.iloc[0]["center_y_norm"]) if len(signatures) else 0.0
    max_overlap = 0.0
    for _, signature in signatures.iterrows():
        signature_box = row_to_box(signature)
        for _, text in texts.iterrows():
            max_overlap = max(max_overlap, box_iou(signature_box, row_to_box(text)))
    feature["signature_overlap_with_text"] = float(max_overlap)


def add_text_code_symbol_features(feature: dict[str, Any], selected: pd.DataFrame) -> None:
    text_rows = selected.loc[selected["concept_group"] == "text_header"] if len(selected) else pd.DataFrame()
    symbol_rows = selected.loc[selected["concept_group"] == "official_symbols"] if len(selected) else pd.DataFrame()
    code_rows = selected.loc[selected["concept_group"] == "machine_readable_codes"] if len(selected) else pd.DataFrame()
    title_rows = text_rows.loc[text_rows["prompt"].isin({"document title", "document header"})] if len(text_rows) else pd.DataFrame()
    bottom_text_or_mrz = pd.concat(
        [
            text_rows.loc[text_rows["center_y_norm"].astype(float) >= 0.66] if len(text_rows) else pd.DataFrame(),
            code_rows.loc[(code_rows["prompt"] == "MRZ") | (code_rows["center_y_norm"].astype(float) >= 0.66)] if len(code_rows) else pd.DataFrame(),
        ],
        ignore_index=True,
    )
    feature["title_present"] = int(len(title_rows) > 0)
    feature["title_box_position_x"] = float(title_rows.iloc[0]["center_x_norm"]) if len(title_rows) else 0.0
    feature["title_box_position_y"] = float(title_rows.iloc[0]["center_y_norm"]) if len(title_rows) else 0.0
    feature["text_area_ratio"] = float(text_rows["region_area_ratio"].astype(float).sum()) if len(text_rows) else 0.0
    feature["num_text_boxes"] = int(len(text_rows))
    feature["largest_text_group_area"] = float(text_rows["region_area_ratio"].astype(float).max()) if len(text_rows) else 0.0
    feature["top_text_group_crop_score"] = float(text_rows["box_confidence"].astype(float).max()) if len(text_rows) else 0.0
    feature["bottom_text_or_MRZ_crop_score"] = float(bottom_text_or_mrz["box_confidence"].astype(float).max()) if len(bottom_text_or_mrz) else 0.0
    feature["symbol_count"] = int(len(symbol_rows))
    feature["symbol_area_ratio"] = float(symbol_rows["region_area_ratio"].astype(float).sum()) if len(symbol_rows) else 0.0
    feature["stamp_or_seal_present"] = int(len(symbol_rows.loc[symbol_rows["prompt"].isin(STAMP_SEAL_ALIASES)]) > 0) if len(symbol_rows) else 0
    feature["largest_symbol_crop_score"] = float(symbol_rows["box_confidence"].astype(float).max()) if len(symbol_rows) else 0.0
    feature["barcode_present"] = int(len(code_rows.loc[code_rows["prompt"].isin(BARCODE_ALIASES)]) > 0) if len(code_rows) else 0
    feature["qr_present"] = int(len(code_rows.loc[code_rows["prompt"].isin(QR_ALIASES)]) > 0) if len(code_rows) else 0
    feature["bottom_code_present"] = int(len(code_rows.loc[code_rows["center_y_norm"].astype(float) >= 0.5]) > 0) if len(code_rows) else 0
    feature["code_area_ratio"] = float(code_rows["region_area_ratio"].astype(float).sum()) if len(code_rows) else 0.0
    feature["bottom_code_area_ratio"] = float(code_rows.loc[code_rows["center_y_norm"].astype(float) >= 0.5, "region_area_ratio"].astype(float).sum()) if len(code_rows) else 0.0
    feature["code_crop_score"] = float(code_rows["box_confidence"].astype(float).max()) if len(code_rows) else 0.0
    feature["code_position_x"] = float(code_rows.iloc[0]["center_x_norm"]) if len(code_rows) else 0.0
    feature["code_position_y"] = float(code_rows.iloc[0]["center_y_norm"]) if len(code_rows) else 0.0


def fast_prompt_policy_summary() -> str:
    return ", ".join(f"`{prompt}`" for prompt in FAST_PROMPTS)
