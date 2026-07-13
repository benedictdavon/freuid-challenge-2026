# Official FREUID Challenge 2026 Reproducibility Requirements

Status: requirements captured; implementation and verification are not yet complete.

Source: `https://freuid2026.microblink.com/reproducibility.html`
Retrieved: 2026-07-13 (Asia/Taipei), 2026-07-12 UTC

This file preserves the organizer contract as read from the official page. It is
not a substitute for that page, and it does not weaken any requirement.

## Deliverables and dates

The organizer requires all of the following:

1. Open-source code under an OSI-approved license at a frozen public Git commit.
2. A technical report PDF.
3. A runnable Docker artifact for a no-network sandbox.
4. Exactly one structured reply on the pinned Kaggle discussion thread.
5. The final Kaggle submission and discussion reply by 2026-07-15 23:59 AoE.

The page states that the private test set is released and the model/code freeze
applies "by July 13th, 2026." It does not give an hour or timezone for that
release statement. After release, model weights, model architecture, and
training code may not change. Only inference for the released private rows and
packaging/documentation work that preserves model behavior are allowed.

## Filesystem inference contract

The required interface is the container's default executable. It is not an HTTP
service and requires no command-line arguments.

- Input is a read-only, flat `/data` directory.
- Every supported regular image directly under `/data` is an inference input.
- Supported extensions, case-insensitive, are `.jpeg`, `.jpg`, `.png`,
  `.webp`, `.bmp`, `.tif`, and `.tiff`.
- The prediction ID is the filename stem.
- The container writes exactly `/submissions/submission.csv`.
- The CSV header is exactly `id,label`.
- There must be one and only one row per supported input image, with no missing,
  extra, or duplicate IDs.
- `label` is a finite floating-point fraud score; higher means more confidently
  fraudulent.
- Output must be deterministic.
- The process must not write outside `/submissions`.
- A failure must exit nonzero rather than leave a partial final CSV.
- No runtime network access is permitted.

The organizer's standard invocation is:

```bash
docker run --rm \
  --network none \
  -v /path/to/flat/test/images:/data:ro \
  -v "$(pwd)/out:/submissions" \
  freuid-repro:local
```

The command does not request a GPU, so CPU execution is mandatory. Optional GPU
execution may be supported, but it must not be required. CPU/GPU numerical
differences must be measured and disclosed.

## Frozen-behavior implications

After the release boundary, packaging may not alter any behavior that determines
scores. This includes preprocessing, calibration, the E017 formula, fold
handling, PatchCore memories, region definitions, distances, aggregation,
cohort ranking, blend weights, clipping, and score direction. A portability
repair is acceptable only with a parity test against the frozen selected
artifact.

E024C uses cohort-level ranks. Ranks must therefore be computed over the complete
mounted cohort, never independently per batch. Public and private rank
populations must not be mixed unless that was the frozen submitted procedure.

## Required publication evidence

A compliant release must identify a public repository URL, exact 40-character
commit, immutable model assets, dependency lock, Docker image/build
instructions, report PDF, and final selected Kaggle submission. Clean-clone,
offline, read-only, CPU, deterministic, and public-parity checks must be
recorded. Required assets cannot exist only on a contributor workstation.

The current checkout does not yet satisfy those publication and execution
requirements. See `FREEZE_STATUS.md` and `REPRODUCIBILITY_CHECKLIST.md`.
