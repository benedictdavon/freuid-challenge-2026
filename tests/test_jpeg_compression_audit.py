from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image

from scripts import jpeg_compression_audit as audit


def test_standard_quantization_quality_round_trip() -> None:
    luma = audit.scaled_quant_table(audit.STD_LUMA_QTABLE, 75)
    chroma = audit.scaled_quant_table(audit.STD_CHROMA_QTABLE, 75)

    assert audit.estimate_jpeg_quality(luma.tolist(), table_kind="luma") == 75.0
    assert audit.estimate_jpeg_quality(chroma.tolist(), table_kind="chroma") == 75.0
    assert audit.quant_table_hash(luma.tolist()) == audit.quant_table_hash([int(value) for value in luma])


def test_pillow_jpeg_metadata_detection() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), color=(120, 80, 40)).save(buffer, format="JPEG", quality=75, subsampling=0)
    buffer.seek(0)

    with Image.open(buffer) as image:
        q_luma = audit.estimate_jpeg_quality(image.quantization.get(0), table_kind="luma")
        q_chroma = audit.estimate_jpeg_quality(image.quantization.get(1), table_kind="chroma")
        subsampling = audit.jpeg_subsampling(image)

    assert q_luma == 75.0
    assert q_chroma == 75.0
    assert subsampling == "4:4:4"


def test_fold_equals_handles_serialized_numeric_folds() -> None:
    values = pd.Series(["4", "4.0", 4, 0, np.nan, "all"])

    assert audit.fold_equals(values, 4).tolist() == [True, True, True, False, False, False]
