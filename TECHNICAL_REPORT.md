# FREUID Technical Report

## Repository Scope

This repository contains training, validation, inference, audit, and submission
tooling for FREUID Challenge 2026. It does not contain competition data,
generated predictions, model checkpoints, or external source trees.

## Data

| Resource | Use | Source | License | Included |
| --- | --- | --- | --- | --- |
| FREUID Challenge dataset | Training, validation, and submission format | Kaggle competition page | FREUID Dataset License and Data Access Terms | No |
| Additional training datasets | None | Not used | Not applicable | No |

## Pretrained Models and External Resources

| Resource | Use | Source | License | Included |
| --- | --- | --- | --- | --- |
| PyTorch | Tensor operations and training runtime | PyTorch project | BSD-3-Clause | No |
| NumPy | Metrics and numerical processing | NumPy project | BSD-3-Clause | No |
| pandas | CSV and tabular processing | pandas project | BSD-3-Clause | No |
| Pillow | Image decoding and transforms | Pillow project | MIT-CMU | No |
| PyYAML | Configuration loading | PyYAML project | MIT | No |
| pytest | Test runner | pytest project | MIT | No |
| torchvision | Image transforms and model definitions | PyTorch torchvision project | BSD-3-Clause | No |
| torchvision ConvNeXt-Tiny weights | Optional image backbone initialization | torchvision model weights | Upstream model-weight terms from PyTorch | No |
| torchvision ConvNeXt-Small weights | Optional image backbone initialization | torchvision model weights | Upstream model-weight terms from PyTorch | No |
| torchvision EfficientNetV2-S weights | Optional image backbone initialization | torchvision model weights | Upstream model-weight terms from PyTorch | No |
| timm | Optional model definitions and pretrained weights | timm model registry | Apache-2.0 for timm code; upstream model-card terms for weights | No |
| timm ConvNeXt-Tiny weights | Optional image backbone initialization | timm model registry | Upstream model-card terms | No |
| timm ConvNeXt-Small weights | Optional image backbone initialization | timm model registry | Upstream model-card terms | No |
| timm EfficientNetV2-S weights | Optional image backbone initialization | timm model registry | Upstream model-card terms | No |
| timm EfficientNetV2-M IN21K/IN1K weights | Optional image backbone initialization | timm model registry | Upstream model-card terms | No |
| DINOv2 ViT-S/14 weights | Optional image backbone initialization | timm or upstream DINOv2 release | Apache-2.0 | No |
| Sunlight CueNet checkpoints | Optional external checkpoint ensemble for final submission experiments | `[CHECKPOINT_LINK_PLACEHOLDER]` | Pending source license entry | No |

## External Checkpoint Setup

External checkpoint files are expected under:

```text
external/ICCV-DeepID2025-Sunlight-main/CueNet-docker/src/Cue_Net/checkpoint/
```

Checkpoint download link:

```text
[CHECKPOINT_LINK_PLACEHOLDER]
```

Expected checkpoint filenames:

```text
ICCV2025_DeepID_Localization_1st_Sunlight.pt
ICCV2025_DeepID_Detection_1st_Sunlight-002.pt
Re-MTKD_Official_AAAI2025-001.pt
```

Sunlight CueNet checkpoint use is blocked until the source URL, license, and
checksum are recorded.

## Submission Placeholder Workflow

The submission helper reads `sample_submission.csv`, resolves IDs that have
local image files, and keeps the original row order. IDs without local image
files can be filled with `0.0` only for placeholder-format files.

This workflow is pending organizer confirmation and should not be used for a
final submission until the organizer confirms it.
