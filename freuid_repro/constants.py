"""Frozen constants for the E024C inference-only package."""

from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSETS_DIR = PACKAGE_ROOT / "assets"
DEFAULT_DATA_DIR = Path("/data")
DEFAULT_SUBMISSION_PATH = Path("/submissions/submission.csv")

SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {".jpeg", ".jpg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)

FOLDS = (0, 1, 2, 3, 4)
IMAGE_SIZE = 384
PATCH_GRID_SIZE = 8
PATCHES_PER_IMAGE = PATCH_GRID_SIZE * PATCH_GRID_SIZE
FEATURE_DIM = 1280
DEFAULT_BATCH_SIZE = 16

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CENTER_CROP_FRACTION = 0.95
SAFE_LOGIT_EPSILON = 1e-6

E024C_ANCHOR_WEIGHT = 0.95
E024C_PATCHCORE_WEIGHT = 0.05
TOP_PATCH_FRACTION = 0.05

E002_CHECKPOINT_PATTERN = "checkpoints/e002/fold{fold}_best.pt"
E005D_CHECKPOINT_PATTERN = "checkpoints/e005d/fold{fold}_best.pt"
TEXT_CODE_MEMORY_PATTERN = "memories/fold{fold}_text_code.pt"
CALIBRATION_PATH = "calibration/e017_tta_calibration.json"
MANIFEST_FILENAME = "manifest.json"

CATEGORY_NAMES = (
    "text_like",
    "photo_like",
    "border_corner",
    "background_texture",
    "code_like",
    "symbol_like",
    "other",
)
CATEGORY_TO_INDEX = {name: index for index, name in enumerate(CATEGORY_NAMES)}
RUNTIME_CATEGORIES = ("text_like", "code_like")

SCORE_DIRECTION = "higher_score_means_more_fraudulent"
METHOD_NAME = "E024C_text_code_patchcore"
