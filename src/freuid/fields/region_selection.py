from __future__ import annotations

from freuid.fields.detectors import RegionProposal
from freuid.fields.field_features import box_area_ratio


def keep_valid_regions(
    proposals: list[RegionProposal],
    *,
    width: int,
    height: int,
    min_area_ratio: float = 0.001,
    max_area_ratio: float = 0.95,
) -> list[RegionProposal]:
    kept: list[RegionProposal] = []
    for proposal in proposals:
        area_ratio = box_area_ratio(proposal.box, width, height)
        if min_area_ratio <= area_ratio <= max_area_ratio:
            kept.append(proposal)
    return kept
