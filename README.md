# FREUID Challenge 2026 - E024C Reproducibility Package

This repository contains the experimental lineage and in-progress organizer
package for `E029_final_e024c_reproducibility_freeze`. The selected method is
`E024C_text_code_patchcore`.

> **Not release-ready.** The current decision is
> `blocked_prediction_parity_failure`. The complete 7,821-image final-image run
> produced every required ID, but differs from the frozen selected prediction
> by up to `0.023724760749184504` and does not preserve ranks; it therefore
> fails both allowed parity conditions. The configured GitHub repository is
> also not anonymously readable, required assets are not publicly distributed,
> and redistribution permission is unresolved. Do not tag, push, publish
> assets, or post the Kaggle reply.

## Release status

| Item | Current evidence |
|---|---|
| Operational mode | `STRICT_BEHAVIOR_FREEZE` |
| Private-test release | Confirmed by the organizer discussion/user on July 13; model/training changes are now forbidden |
| Audited baseline HEAD | `f1f28f185a43f5e4716dc12811688b67d1733022` (does not contain the E024C package) |
| Frozen runtime-input commit | `51c3595307cb1ab827c8934f5dbc77be55f786a3` |
| Model-freeze manifest | `reproducibility/MODEL_FREEZE_MANIFEST.json`, SHA-256 `b09b662d576d0080e008bfc8864c60056433e6c4f829d4874e0ee53501a846db` |
| Freeze tag | Unresolved; no tag exists |
| Remote | `https://github.com/benedictdavon/freuid-challenge-2026.git`, currently private/not anonymously readable |
| Docker verification | PASS for build, offline/read-only synthetic contract, failure paths, determinism, and clean clone |
| Public score parity | FAIL: max absolute difference `0.023724760749184504`; ranks not equal |
| Technical-report PDF | Exists locally; 8 A4 pages, 142,978 bytes, SHA-256 `406da64d4dcb45039cc96818fc3fcbbe6ea1f4da4d8199a5b27c435ebc30d0bf` |
| Final decision | `blocked_prediction_parity_failure` |

The authoritative status is
`reproducibility/REPRODUCIBILITY_CHECKLIST.md`.

## Method

E024C combines a calibrated five-fold E017 classification anchor with a small
genuine-only text/code patch-memory correction:

```text
E024C = 0.95 * E017_anchor
        + 0.05 * mean_fold_rank(
            max(text_like_top5_distance, code_like_top5_distance)
          )
```

The anchor averages fold-matched calibrated E002 original-view predictions and
E005d original-plus-center-crop-0.95 predictions. E002 and E005d use
TorchVision EfficientNetV2-S at 384 by 384 with ImageNet normalization.

The patch branch hooks the E005d final feature map
`[B,1280,12,12]`, pools it to an 8 by 8 grid, and compares float32 text-like
and code-like patches with fold-local genuine memories using nearest cosine
distance. Historical "top5" naming means the mean of the largest 5 percent of
category patch distances (`ceil(n * 0.05)`), not exactly five patches. The
category maximum is average-ranked within each complete inference cohort using
`pandas.Series.rank(method="average")` and normalized as
`(rank - 1) / (n - 1)`. The five fold ranks are averaged. There is no final
post-blend clipping. Higher is more fraud-like.

Full behavioral lineage, calibration, metrics, and caveats are in
`reproducibility/E024C_DEPENDENCY_AUDIT.md`.

## Organizer filesystem contract

The interface is the container default executable, not an HTTP service.

Input:

```text
/data/
  image_a.jpg
  image_b.PNG
```

- `/data` is a read-only flat directory.
- Supported extensions, case-insensitive: `.jpeg`, `.jpg`, `.png`, `.webp`,
  `.bmp`, `.tif`, `.tiff`.
- The ID is the filename stem.
- Unsupported regular files are ignored.
- Subdirectories are not scanned.
- Empty input, duplicate stems, and corrupt supported images must fail nonzero.

Output:

```text
/submissions/submission.csv
```

```csv
id,label
example_id,0.99
```

The output must contain exactly one unique finite score for every supported
input image, sorted deterministically, with no missing or extra IDs. The final
CSV is written atomically under `/submissions`. No file may be written outside
`/submissions`.

## Intended release layout

```text
Dockerfile
prepare_submission.py
requirements.lock
freuid_repro/
assets/
  checkpoints/e002/fold0_best.pt ... fold4_best.pt
  checkpoints/e005d/fold0_best.pt ... fold4_best.pt
  memories/fold0_text_code.pt ... fold4_text_code.pt
  calibration/e017_tta_calibration.json
  manifest.json
scripts/
  package_repro_assets.py
  verify_assets.py
  verify_frozen_manifest.py
  reproduce_public_predictions.py
  merge_private_predictions.py
  validate_submission.py
technical_report/
reproducibility/
```

The frozen runtime-input commit contains this release surface. Use the checklist
and manifests for the verified scope; the public comparison and publication
steps remain incomplete.

## Model assets and hashes

Target checkpoint locations and audited original SHA-256 values:

| Target path | SHA-256 |
|---|---|
| `assets/checkpoints/e002/fold0_best.pt` | `6d7bd7081d6dfd642ba15fa39bd07bc827ad207e4d96985a40bc3a2cc766097b` |
| `assets/checkpoints/e002/fold1_best.pt` | `5017351433cab146116b5fc82e4ad1b7409a8c824c21bfeaad0df3b482e01c2a` |
| `assets/checkpoints/e002/fold2_best.pt` | `b9ca09f0975cd17ccc39a9a51f7e8cae60d8b4b8f9c55f0e70e2fe2ea54d6687` |
| `assets/checkpoints/e002/fold3_best.pt` | `9a2470a2a6bb5d9c3e777657ce296e7b4035b828df06be057ccfb6e0d6651d9c` |
| `assets/checkpoints/e002/fold4_best.pt` | `142abc85729fcd3cb0ac069671abd96bed77c0f3409e8e7eeffd04b230dc4cf7` |
| `assets/checkpoints/e005d/fold0_best.pt` | `00f5d24c11ee2a78afd4a965d45d7d13358d4279d260f037298bf31fc058cb77` |
| `assets/checkpoints/e005d/fold1_best.pt` | `d0324aa32babeee6f5765f1e524a5b659a56479849ab3d193cc54fa03c9c63d0` |
| `assets/checkpoints/e005d/fold2_best.pt` | `defa818149407591cb2f04a1aa8e1c3c6afc7f137f54e398767715f17478c682` |
| `assets/checkpoints/e005d/fold3_best.pt` | `ece0fc4ab83df6143174785a2acdaeea7102dd80ed7d6ff3f403e359fc0a3256` |
| `assets/checkpoints/e005d/fold4_best.pt` | `345277796f595aff4d4263c0b265fb222c34c00d1ee60e76072b168aa34952a0` |

The original five full category-memory hashes are:

| Fold | Original full-memory SHA-256 |
|---:|---|
| 0 | `f84889333f381d7eac8f01e354b490581385ebd91ba4af92ce4f38ea168791f2` |
| 1 | `3d0d6d8ecf684eabdbbba3f9f4547b839e57b315853ac682cef60c8b22d5d6a0` |
| 2 | `890b8e56b3b91e8fc2e99bd3325cbf0d1a017f49fcf8e4377e9f3357c6c66648` |
| 3 | `1d3842a383cc103cf53c236f8fab0fb4dc5b006bf10d92ebda458f09e9a7abbe` |
| 4 | `b1f5c1e9ea088017b912267198453bf2ac7e56aca309a59450b903dfb1999ff0` |

The full memories are not release assets. Exact text/code tensors were copied,
without quantization, pruning, reordering, or dtype conversion, to:

| Target path | Bytes | SHA-256 |
|---|---:|---|
| `assets/memories/fold0_text_code.pt` | 170,662,605 | `9857f4816fc98de5b05a07a84ec8c9a05f5e2f6a8c9031dbeccf1e13963225c2` |
| `assets/memories/fold1_text_code.pt` | 170,662,605 | `ac760cf247081240cc9d3fd11f71b6c0a656ab47694c7d8338f5174d28987ec6` |
| `assets/memories/fold2_text_code.pt` | 170,662,605 | `1769f12fcb249233c130493cc4a04218f253de192d7c744ddf203f4bf1e62698` |
| `assets/memories/fold3_text_code.pt` | 170,662,605 | `48aab9ef40ec58859d126504ea1523bd81802e4a7ad37d7a96b6a572f27a2f7b` |
| `assets/memories/fold4_text_code.pt` | 170,662,605 | `d1ee87eaede20e996ca1044523b2e8ce088da88c8c2c05dab10029180180eea5` |

All selected tensors passed `torch.equal` round-trip verification. The trimmed
`assets/calibration/e017_tta_calibration.json` is 1,649 bytes with SHA-256
`ac403db4452cc6f3ad4569d78a7be793cf8deddbe4697d76e5ebb24567555763`;
its 9,629-byte source JSON has SHA-256
`8edb94c6e961370eab7cda6810a6e548108698c8bbcf38dc26396c4e227e0dd7`.
The verified local package contains 16 assets totaling 1,669,510,714 bytes.

Original asset sizes and every source/reference hash are recorded in
`reproducibility/e024c_asset_manifest.json`. Checkpoint and competition-derived
memory redistribution are not yet cleared.

## Build and run

These commands were exercised locally against the frozen runtime-input commit,
including a fresh clone with Git LFS materialization.

Verify packaged assets:

```bash
python scripts/verify_assets.py
python scripts/verify_frozen_manifest.py
```

Build without pulling a newer base:

```bash
docker build --pull=false -t freuid-repro:local .
```

The selected base is pinned to
`python:3.10.18-slim-bookworm@sha256:445b9efb2c047a7ccdb30d293fd6b1aa0f62a55062dc2b69051df91e10848749`
(Linux/amd64 manifest
`sha256:b4d66d07136c546f1765eae2bfcce9a64fa95f37c717c02bedd06d0476d1dbbd`).

Run the exact organizer contract:

```bash
docker run --rm \
  --network none \
  -v /path/to/flat/test/images:/data:ro \
  -v "$(pwd)/out:/submissions" \
  freuid-repro:local
```

Run the strengthened no-write contract:

```bash
docker run --rm \
  --read-only \
  --network none \
  -v /path/to/flat/test/images:/data:ro \
  -v "$(pwd)/out:/submissions" \
  freuid-repro:local
```

The entrypoint is `python /app/prepare_submission.py` with default
`/data -> /submissions/submission.csv`. Optional direct CLI arguments are
`--data-dir`, `--output`, `--assets-dir`, `--batch-size`, and
`--device {auto,cpu,cuda}`. The organizer invocation needs none of them. Inside
the packaged release image, `FREUID_OUTPUT_ROOT=/submissions` confines even explicit
`--output` paths to that directory; an attempted `/app/escape.csv` failed
nonzero without creating the file.

The packaged release image is deliberately CPU-only (`torch==2.5.1+cpu` and
`torchvision==0.20.1+cpu`); attaching a GPU does not enable CUDA. A separately
provisioned host CUDA environment was measured on the seven-image synthetic
cohort: maximum CPU/GPU score difference `0.002063014414263209`, mean
`0.0006037420579539297`, Pearson `0.99863166`, Spearman `1.0`, and identical
ranks. This does not satisfy the package's score-parity tolerance, so the
published contract remains CPU-only. Offline Docker runs with `--network none`
passed and attempted no model downloads.

## Reproduce and compare public predictions

Mount or point to a flat directory containing exactly the 7,821 public images:

```bash
python scripts/reproduce_public_predictions.py \
  --images /absolute/path/to/flat/public/images \
  --output public_reproduced.csv \
  --reference outputs/predictions/E024C_text_code_only_patchcore/E024C_text_code_patchcore_public_predictions.csv \
  --report public_parity.json \
  --device cpu
```

The required target is maximum absolute difference at most 1e-6. If explained
platform differences prevent it, exact ranks and maximum absolute difference
below 1e-5 are still mandatory. See
`reproducibility/PUBLIC_PARITY_REPORT.md`. The final-image CPU run produced all
7,821 rows with no missing, extra, or duplicate IDs, but failed parity:
maximum absolute difference `0.023724760749184504`, mean
`0.0006974270955201064`, p50 `7.176544859732736e-05`, p95
`0.00381341092828702`, p99 `0.010537807392626677`, Pearson
`0.9999906160703589`, Spearman `0.9986281433169278`, and unequal ranks. There
were 7,739 differences above 1e-6 and 6,892 above 1e-5. Do not relax the
tolerance or treat high correlation as reproduction.

Validate any organizer-style output:

```bash
python scripts/validate_submission.py \
  --images /absolute/path/to/flat/images \
  --submission /absolute/path/to/output/submission.csv
```

## Private inference and Kaggle merge

Run Docker over all and only the complete released private cohort. Then merge
its output with the official sample and frozen public scores:

```bash
python scripts/merge_private_predictions.py \
  --sample-submission /path/to/sample_submission.csv \
  --frozen-public outputs/predictions/E024C_text_code_only_patchcore/E024C_text_code_patchcore_public_predictions.csv \
  --private-predictions out/submission.csv \
  --output final_kaggle_submission.csv \
  --manifest final_kaggle_submission.manifest.json
```

The merge must preserve official row order, retain every selected public score
exactly, replace only private IDs, and reject missing, unexpected, duplicate, or
non-finite rows. It never uses labels and never submits automatically.

## Cohort-level rank semantics

E024C is a two-pass method:

1. compute compact anchor and text/code components for every image and fold;
2. rank each fold's patch component across the complete mounted cohort, average
   fold ranks, blend with E017, validate, and write the final CSV.

Ranks must never be computed per batch. Discovery order and batch size must not
change the result beyond the accepted numerical tolerance. The selected 7,821
public rows were ranked as their own public cohort. Private rows must be ranked
as the complete private cohort, then merged while public values remain
unchanged. Do not rerank a mixed public/private population.

## Hardware and measured resources

Historical training and selected-public inference used:

- AMD Ryzen 9 6900HS, 8 cores / 16 threads;
- 31.24 GiB host RAM;
- NVIDIA GeForce RTX 3070 Ti Laptop GPU, 8,192 MiB;
- driver 581.15, CUDA driver capability reported as 13, compute capability 8.6.

The verified image contains Python 3.10.18, PyTorch 2.5.1+cpu, TorchVision
0.20.1+cpu, Pillow 10.4.0, NumPy 2.0.1, and pandas 2.3.2. All 17 runtime
packages are exact and hash-locked in `requirements.lock`; the separate test
lock is constrained to the same runtime versions.

A historical E024C public feature run recorded about 1.9201 GiB peak GPU
allocation; this is not a container measurement. The final local image is
`sha256:75e42030a1bfb7d6cd289048330ff01108e8c7294c6b9b3b8e51ef03e3b48b2f`
at 1,646,740,868 bytes. The clean-clone image is
`sha256:eca5c4d4b69a4b4ab6cdc7ce332092582a0501524e66d15e933cc35cd3a1a1ce`
at 1,646,740,776 bytes. On seven images the measured child peak RSS was
984,384 KiB, wrapper elapsed time 26.600 seconds, internal inference time 22.9
seconds, output size 192 bytes, and no temporary component files were created.
No-op container startup was 1.051886 seconds. The complete 7,821-image run took
18,553.3 seconds, produced a 417,446-byte CSV with SHA-256
`8b780c8c0f392ea61335d7eedbc2c613b3680051ddf4cdb7e00db4c617814dd5`,
and reached 1,020 MiB observed peak container memory and 801.03% observed peak
CPU. A second full run was not authorized by the local execution gate, so
full-cohort byte determinism is not claimed. The official page states no time
or memory limit, so none is invented here.

## Troubleshooting

- **Checksum failure:** stop. Do not regenerate or download a substitute at
  runtime. Restore the exact immutable asset and verify its published hash.
- **No images / duplicate stems / corrupt supported image:** fix the mounted
  cohort. The container must fail nonzero and must not leave a partial final
  CSV.
- **Docker daemon unavailable:** start Docker Desktop/`desktop-linux` before
  build verification.
- **Out of memory:** reduce `--batch-size` only after confirming batch-size
  parity. Never rank batches independently.
- **Public parity above tolerance:** do not loosen the threshold silently and do
  not freeze. Investigate preprocessing, dtype, calibration, asset, device, and
  cohort differences.
- **Read-only failure:** all caches, temporary component files, and atomic CSV
  staging must be under `/submissions`; no `/tmp` or home-directory write is
  allowed.

## Data, license, and report

Training data and competition images are not redistributed and must not be
copied into Git, Docker layers, CI, fixtures, or the report. The development
checkout contains local ignored competition data. The frozen clean clone and
both image inventories were inspected and contain no competition images or
prediction CSVs; repeat that audit before any later publication.

Repository-owned source is Apache-2.0; see `LICENSE` and `NOTICE`. Dependency,
pretrained-weight, checkpoint, and derived-memory provenance is documented in
`THIRD_PARTY_NOTICES.md`. Distribution clearance is still required.

Technical-report source:
`technical_report/freuid_technical_report.tex`. The local PDF is
`technical_report/freuid_technical_report.pdf` (8 A4 pages, 142,978 bytes,
SHA-256
`406da64d4dcb45039cc96818fc3fcbbe6ea1f4da4d8199a5b27c435ebc30d0bf`);
it was rendered and visually inspected, but no public URL exists. Official
requirements were retrieved from
`https://freuid2026.microblink.com/reproducibility.html` on 2026-07-13 local
(2026-07-12 UTC).
