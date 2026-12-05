from __future__ import annotations

import numpy as np
import pytest

from freuid.anomaly.patchcore_memory import assert_no_id_overlap, build_genuine_memory_bank


def test_genuine_only_memory_construction() -> None:
    cache = {
        "ids": np.array(["g0", "f1", "g2"]),
        "labels": np.array([0, 1, 0]),
        "patch_features": np.arange(3 * 4 * 2, dtype=np.float32).reshape(3, 4, 2),
    }

    memory = build_genuine_memory_bank(train_cache=cache, max_patches_per_image=2, max_memory_patches=10, seed=1)

    assert memory["genuine_image_count"] == 2
    assert memory["memory_features"].shape == (4, 2)
    assert set(memory["source_ids"].astype(str)) == {"g0", "g2"}


def test_no_validation_ids_in_memory() -> None:
    with pytest.raises(ValueError, match="leaks validation ids"):
        assert_no_id_overlap(np.array(["train_a", "leak"]), np.array(["valid_b", "leak"]))

