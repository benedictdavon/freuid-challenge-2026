# Third-Party Notices and Asset Provenance

This notice describes the selected E024C lineage and the intended
reproducibility package. It does not replace the license text of any dependency
and is not a legal opinion. The package must not be published until every
distributed asset has been reviewed and its license/provenance recorded in the
final immutable manifest.

## FREUID repository source

Original repository code is licensed under the Apache License, Version 2.0. See
`LICENSE` and `NOTICE`. That license applies only to code owned by the repository
authors. It does not grant rights in competition data, third-party libraries,
pretrained weights, fine-tuned weights whose upstream terms impose additional
conditions, or derived dataset artifacts.

## Selected runtime lineage

| Project/resource | Use in E024C lineage | Upstream license/provenance |
|---|---|---|
| PyTorch | Tensor execution and checkpoint loading | BSD 3-Clause; https://github.com/pytorch/pytorch |
| TorchVision | EfficientNetV2-S architecture, image transforms, and pretrained-weight definition | BSD 3-Clause; https://github.com/pytorch/vision |
| EfficientNetV2-S | E002/E005d backbone | Architecture described by Tan and Le (2021); selected implementation is TorchVision |
| `EfficientNet_V2_S_Weights.IMAGENET1K_V1` | Initialization before local fine-tuning | Distributed by TorchVision; trained from ImageNet-1K. Weight-specific terms and ImageNet provenance must be reviewed before redistribution |
| ImageNet | Upstream pretraining dataset for the initialization | ImageNet dataset terms are separate from TorchVision's source-code license; no ImageNet images are included here |
| NumPy | Numeric arrays and validation | BSD 3-Clause; https://github.com/numpy/numpy |
| pandas | Cohort ranking and CSV processing in the historical implementation | BSD 3-Clause; https://github.com/pandas-dev/pandas |
| Pillow | Image decoding and RGB conversion | HPND/MIT-CMU style license; https://github.com/python-pillow/Pillow |
| SciPy | Historical evaluation/calibration support | BSD 3-Clause; https://github.com/scipy/scipy |
| PyYAML | Effective configuration parsing | MIT; https://github.com/yaml/pyyaml |
| pytest | Test-only dependency | MIT; https://github.com/pytest-dev/pytest |

The final CPU image contains the following exact Python distributions. Full
license texts shipped in each wheel's `.dist-info` directory remain part of the
image; the table is a concise index, not a replacement for those texts.

| Runtime distribution | Version | Declared license |
|---|---:|---|
| filelock | 3.29.0 | MIT |
| fsspec | 2026.4.0 | BSD-3-Clause |
| Jinja2 | 3.1.6 | BSD-3-Clause |
| MarkupSafe | 3.0.3 | BSD-3-Clause |
| mpmath | 1.3.0 | BSD |
| networkx | 3.4.2 | BSD-3-Clause |
| NumPy | 2.0.1 | BSD-3-Clause (wheel also discloses bundled numeric libraries) |
| pandas | 2.3.2 | BSD-3-Clause |
| Pillow | 10.4.0 | HPND |
| python-dateutil | 2.9.0.post0 | dual Apache-2.0/BSD-3-Clause |
| pytz | 2026.2 | MIT |
| six | 1.17.0 | MIT |
| SymPy | 1.13.1 | BSD-3-Clause |
| PyTorch CPU | 2.5.1+cpu | BSD-3-Clause |
| TorchVision CPU | 0.20.1+cpu | BSD-3-Clause |
| typing-extensions | 4.15.0 | PSF-2.0 |
| tzdata | 2026.3 | Apache-2.0 |

The separate hashed test lock adds pytest 8.3.5, exceptiongroup 1.3.1,
iniconfig 2.3.0, pluggy 1.6.0, and tomli 2.4.1 under MIT-family licenses,
plus packaging 24.1 under its upstream BSD license. These test packages are not
copied into the organizer image.

## Historical dependencies not selected for final scoring

- `timm` (Apache License 2.0) was used in experiments and backend probing. The
  selected E002/E005d checkpoints resolved to TorchVision EfficientNetV2-S, so
  `timm` should not be included in the final runtime unless a verified code path
  requires it.
- scikit-learn (BSD 3-Clause) was used by some historical analysis
  environments. The frozen E017 Platt parameters are already numeric constants;
  scikit-learn should not be a runtime dependency unless the final package
  demonstrates a genuine need.
- External Sunlight/CueNet code and checkpoints, SAM/SAM3 resources, and other
  experiment-specific external trees are not part of E024C and must not be
  copied into the public package. Their redistribution status is unresolved.
- The selected method is inspired by patch-memory anomaly detection and uses a
  repository-specific category scorer. No claim is made that third-party
  PatchCore source code was copied. If later audit finds copied/adapted code, its
  exact origin and license must be added here.

## Official organizer material

The official reproducibility contract is published at:

`https://freuid2026.microblink.com/reproducibility.html`

The organizer's conceptual starter uses a default filesystem entrypoint and a
`python:3.11-slim-bookworm` base example. The report structure was adapted from
the organizer-provided LaTeX skeleton, which was supplied under CC0 1.0; the
runtime entrypoint was independently implemented to the published filesystem
contract. The source URL and retrieval date (2026-07-13 local) are recorded in
`reproducibility/OFFICIAL_REQUIREMENTS.md`.

## Locally trained checkpoints

The required ten E002/E005d checkpoint files were trained locally using
competition training data and TorchVision ImageNet-1K initialization. Their
exact local hashes are in
`reproducibility/e024c_asset_manifest.json`. Repository authors may own the
fine-tuning work, but that alone does not establish permission to redistribute
the resulting files. Review must cover:

1. competition rules governing derived models;
2. TorchVision pretrained-weight terms and attribution;
3. ImageNet provenance/terms;
4. any checkpoint-embedded metadata or third-party content.

Current distribution status: **unresolved - do not publish the checkpoint
assets until cleared**.

## Genuine-only category memories

The five original E024B memory files are derived numeric features from genuine
competition training images. E024C selects the `text_like` and `code_like`
tensors, each `[16666, 1280]` float32 per fold. The exact text/code-only files
have now been generated and verified with `torch.equal` round trips, but the
values may constitute derived competition data. Local numerical verification
does not grant publication rights.

Current distribution status: **unresolved competition-derived data - do not
publish until the challenge terms or organizer authorization clearly permit
it**.

## Competition data

FREUID competition images, labels, manifests containing protected data, and
sample/private files are not licensed by this repository. They must not be
redistributed in Git, release assets, Docker layers, CI fixtures, the technical
report, or documentation. Only synthetic fixtures may be published for tests.
The development checkout contains local ignored competition data; a clean
publication tree and built-image layer inspection are required before release.

## Release gate

Before publication:

- resolve both checkpoint and memory distribution;
- retain the exact dependency versions above and the license texts bundled in
  the pinned wheels;
- verify that excluded experiment resources are absent from Git and Docker
  layers;
- verify no competition image, label, secret, or absolute workstation path is
  present;
- update this notice to match the final clean commit and image exactly.

The primary package decision is `blocked_prediction_parity_failure` because the
complete public Docker output failed the declared numerical and rank-parity
gates. License/distribution remains an additional mandatory unresolved gate;
neither issue may be bypassed by publication.
