from __future__ import annotations

import numpy as np
import torch

from freuid.anomaly.patch_features import VISUAL_STAT_NAMES, compute_patch_visual_stats


def test_compute_patch_visual_stats_shape_and_range() -> None:
    image = torch.zeros((1, 3, 16, 16), dtype=torch.float32)
    image[:, :, :, 8:] = 1.0
    mean = torch.zeros((1, 3, 1, 1), dtype=torch.float32)
    std = torch.ones((1, 3, 1, 1), dtype=torch.float32)

    stats = compute_patch_visual_stats(image, spatial_size=4, mean=mean, std=std)
    values = stats.detach().cpu().numpy()

    assert values.shape == (1, 16, len(VISUAL_STAT_NAMES))
    assert np.isfinite(values).all()
    assert float(values[..., VISUAL_STAT_NAMES.index("edge_density")].max()) > 0.0
    assert np.all(values >= 0.0)
