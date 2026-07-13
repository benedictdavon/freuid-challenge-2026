# E024C Selected-Method Dependency Audit

Audit status: exact local lineage reconstructed, 16 local assets packaged with
deep verification, and the CPU-only portable runtime verified by offline,
read-only, and fresh-clone Docker tests. The full 7,821-image run completed but
failed frozen prediction parity. Public distribution is also incomplete.
Missing or ambiguous package assets must fail closed.

## Final score

For image `i` and fold `f`, the frozen selected score is:

```text
E024C(i) = 0.95 * E017_anchor(i)
          + 0.05 * mean_f(
                cohort_average_rank_f(
                    max(text_score_f(i), code_score_f(i))
                )
            )
```

The implementation uses all five folds (0 through 4), `pandas.Series.rank` with
`method="average"`, and normalization `(rank - 1) / (n - 1)` over the complete
cohort for each fold. The five normalized fold ranks are averaged. Ties receive
their average rank. The selected code does not clip the result after the 0.95 /
0.05 blend. Both components are already in [0, 1]. Higher scores mean more
fraudulent.

## E017 anchor

The exact anchor artifact is
`outputs/predictions/E017_tta_probe/E002_original_E005d_tta_center_crop_0p95_public_predictions.csv`.
For each fold:

1. score the E002 checkpoint on the original RGB image;
2. apply the stored fold-specific E002 Platt transform;
3. score the E005d checkpoint on the original image;
4. center-crop 95 percent of width and height using rounded dimensions and
   integer-centered offsets, then score E005d again;
5. average the original and center-crop E005d probabilities;
6. apply the stored fold-specific E005d-TTA Platt transform;
7. average the calibrated E002 and E005d values;
8. average the resulting anchor across the five folds for test inference.

In notation, with `P_{m,f}` the stored fold-specific Platt transform:

```text
A_f(i) = 0.5 * [
    P_E002,f(E002_original_f(i))
    + P_E005d_TTA,f(0.5 * (
        E005d_original_f(i) + E005d_center_crop_0p95_f(i)
      ))
]
E017_anchor(i) = mean_f A_f(i)
```

Only E005d receives the selected center-crop TTA. Letterbox and horizontal-flip
views were probes, not dependencies of this selected anchor. Platt parameters
are frozen in `reports/E017_tta_probe/tta_params.json`.

## Backbone and preprocessing

Both model families resolve to TorchVision EfficientNetV2-S with
`EfficientNet_V2_S_Weights.IMAGENET1K_V1` initialization. Runtime packaging must
instantiate with no pretrained download and then load the strict fine-tuned
checkpoint state. Any attempted network fallback is a packaging failure.

- Decode with Pillow and convert to RGB.
- E002/E005d original view: direct square resize to 384 by 384.
- E005d TTA view: center crop 0.95, followed by the same 384 by 384 resize.
- Resize interpolation: bilinear.
- Normalize with ImageNet RGB mean `[0.485, 0.456, 0.406]` and standard deviation
  `[0.229, 0.224, 0.225]`.
- Classification checkpoint output is the single fraud logit transformed to a
  probability.

The original effective configurations for all five folds are required evidence.
The checkpoints contain `model_state_dict`, config, metrics, fold, epoch, and
model metadata; they do not contain an optimizer.

## Patch feature and memory lineage

Patch features come from the fold-matched E005d checkpoint, hooked at
`model.features` before global average pooling. The native tensor is
`[B, 1280, 12, 12]` for 384 by 384 input. Adaptive average pooling produces an
8 by 8 grid, hence 64 patches of dimension 1,280 per image. Scoring uses
float32.

Category assignment is the deterministic `position_grid_v1` definition.
E024C uses only the 12 `text_like` and 4 `code_like` grid positions. The
original E024B memories also contain unused categories. The portable package
contains only exact `text_like` and `code_like` tensors; no unused category is
loaded at runtime.

Each fold memory was constructed only from genuine examples in that fold's
training partition, with seed 42. In each original memory file, each selected
category tensor has shape `[16666, 1280]` and dtype float32.

For query patches `q` and memory rows `m`, both are L2-normalized with epsilon
`1e-12` and the nearest cosine distance is:

```text
d(q) = 1 - max_m(q dot m)
```

Despite historical "top5" naming, the selected aggregator is not a fixed five
patches. It is `top_pct_mean(0.05)`: for each category, select
`k = max(1, ceil(number_of_category_patches * 0.05))` largest nearest-memory
distances and average them. The per-image fold component is the maximum of the
text-like and code-like category aggregates.

## Cohort semantics

Ranking is a two-pass, cohort-dependent operation. Image batches may be used for
feature extraction, but ranks must be computed only after all compact fold
components for the complete mounted cohort exist. Batch-local ranks are wrong.
Discovery order must not affect ranks or output order.

Public rows were ranked across the 7,821 available public images. A future
private run must rank the complete released private cohort on its own and merge
only those private rows into the selected frozen public stub. Combining public
and private images into one rank population would change the selected public
scores and is not the declared frozen procedure.

The historical scorer defaulted to batch size 32. In the portable CPU Docker
synthetic test, batch size 1 versus the default differed by at most
`1.9037545317956983e-08` (mean `9.802549256437182e-09`) and preserved exact
ordering. Complete-public batch-size evidence remains pending.

## Required original assets

| Role | Count | Exact bytes |
|---|---:|---:|
| E002 best checkpoints | 5 | 408,086,090 |
| E005d best checkpoints | 5 | 408,109,950 |
| Full E024B category memory files | 5 | 5,119,917,800 |
| Ten effective configs | 10 | 49,345 |
| E017 Platt/TTA parameters | 1 | 9,629 |

The original local core above totals 5,936,172,814 bytes. The ten checkpoints
alone total 816,196,040 bytes. The packaging step copied only the exact
text/code tensors: 853,299,200 raw tensor bytes, serialized as five
170,662,605-byte files. All fold tensors passed `torch.equal` round-trip checks.
Together with the ten byte-copied checkpoints and 1,649-byte trimmed calibration
JSON, the verified local package contains 16 assets totaling 1,669,510,714
bytes.

Exact original and packaged hashes and paths are in
`e024c_asset_manifest.json` and `../assets/manifest.json`. Original full
memories are audited but not packaged. The selected reduced memories are
verified locally but are not approved for publication.

## Frozen source files

The selected lineage is defined by:

- `scripts/e017_tta_probe.py`;
- `scripts/e024c_public_inference.py`;
- `scripts/e024c_text_code_only_patchcore.py`;
- `src/freuid/anomaly/patch_features.py`;
- `src/freuid/anomaly/patchcore_category_memory.py`;
- `src/freuid/anomaly/patchcore_category_scoring.py`;
- `src/freuid/anomaly/patchcore_categories.py`;
- `src/freuid/anomaly/patchcore_fusion.py`;
- `src/freuid/embeddings/e005d_embeddings.py`;
- `src/freuid/pipeline.py`.

These historical paths and the portable runtime inputs are frozen at commit
`51c3595307cb1ab827c8934f5dbc77be55f786a3`. Their exact audit hashes are in
the manifests. `MODEL_FREEZE_MANIFEST.json` has SHA-256
`b2e33c14e4e03d519f446c167bfd4118a991f75620c0ac89cd0a2bb8afb2cd01`.

## Selected artifacts and metrics

Selected public prediction:
`outputs/predictions/E024C_text_code_only_patchcore/E024C_text_code_patchcore_public_predictions.csv`
(7,821 rows, SHA-256
`53e8d24f0d7c89a4ce32c7d9223993143cf1221e9b909bc10c4fa58c2323b535`).

Selected Kaggle stub:
`outputs/submissions/E024C_text_code_patchcore_public_stub.csv`
(142,818 rows, SHA-256
`d6fc506e223b1759ada785bd52d27b213956fb553fa6ee427951e0258e4a79dc`).
It contains 7,821 selected public scores and 134,997 zero placeholders for
then-unavailable rows. It is not a complete final private submission.

Selected submission metadata, as shown by the Kaggle CLI:

- submission reference: `54337521`;
- file/label: `E024C_text_code_patchcore_public_stub.csv`;
- submitted: `2026-07-04 17:16:02.173000`;
- public score: `0.16613`.

Nested OOF selected metrics over 69,352 rows (29,347 fraudulent, 40,005 genuine):

| Metric | Value |
|---|---:|
| FREUID error | 0.03281090682004606 |
| AuDET | 0.0070753891307253685 |
| APCER at 1% BPCER | 0.057246055814904384 |
| realized BPCER | 0.009998750156230472 |
| threshold | 0.4362310474500543 |
| AUC (secondary) | 0.9929226296537447 |

The E017 anchor FREUID error was 0.03410138654934791 and APCER was
0.05935870787474018. E024C improved FREUID error by
0.0012904797293018522 and changed APCER by -0.0021126520598357956.

The public set is unlabeled, so only distribution diagnostics are valid:
mean 0.47304879149120704, standard deviation 0.45753397908072013, minimum
0.0071071363864038005, median 0.26192547221630375, maximum
0.9965921245652748. Pearson correlation with the E017 public anchor is
0.9998631819439937 and Spearman correlation is 0.9140351680203177. No public
labels, public metric, or private metric are inferred from these values.

## Portable-runtime verification

The packaged release image is deliberately CPU-only. Standard and strengthened
read-only Docker runs passed with `--network none`; seven supported formats,
uppercase handling, flat discovery, output confinement, corrupt/empty failure,
repeat determinism, and batch-size comparison were verified. Two independent
synthetic outputs were byte-identical with SHA-256
`1b9952abd98d778c263eb76558adc82d65a7ffb8ddae9580500d71d0a1ab39c5`.
A fresh clone with explicit Git LFS materialization built a second image and
produced the same bytes.

Docker CPU versus host CPU differed by at most
`2.974783043230289e-07` (mean `8.088688730716648e-08`) with exact ranks. A
separately provisioned host CUDA run differed from host CPU by at most
`0.002063014414263209` (mean `0.0006037420579539297`) while retaining exact
ranks. The historical CUDA autocast path is therefore disclosed but is not the
published execution contract.

The final-image complete-public run produced all 7,821 expected IDs with zero
missing, extra, or duplicate rows. It took 18,553.3 seconds and wrote a
417,446-byte CSV with SHA-256
`8b780c8c0f392ea61335d7eedbc2c613b3680051ddf4cdb7e00db4c617814dd5`.
Its score range was `0.007086813593513963` to `0.9965392172426376`.
Against the frozen selected prediction, maximum/mean absolute differences were
`0.023724760749184504` / `0.0006974270955201064`; p50/p95/p99 were
`7.176544859732736e-05`, `0.00381341092828702`, and
`0.010537807392626677`. Pearson was `0.9999906160703589`, Spearman was
`0.9986281433169278`, ranks were unequal, 7,739 rows exceeded 1e-6, and 6,892
exceeded 1e-5. This fails both declared acceptance paths. A second full-public
run was not authorized; repeated byte identity is proven only for the
seven-image synthetic cohort.

## Fail-closed gaps

- No public immutable asset location exists.
- Checkpoint/memory redistribution permission is unresolved.
- The full 7,821-image final-image output fails frozen prediction parity; the
  primary release decision is `blocked_prediction_parity_failure`.
- Two independent complete-public Docker outputs have not been compared because
  the second launch was not authorized.
- The remote is not anonymously readable; no tag, push, public report URL, or
  Kaggle discussion reply exists.
