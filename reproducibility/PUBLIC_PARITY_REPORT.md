# E024C Public Prediction Parity Report

Status: **FAIL**
Decision impact: **mandatory blocker — `blocked_prediction_parity_failure`**
Selected reference rows: 7,821

## Reference and generated output

| Field | Frozen reference | Final Docker CPU output |
|---|---|---|
| Path | `outputs/predictions/E024C_text_code_only_patchcore/E024C_text_code_patchcore_public_predictions.csv` | `tmp/repro_docker/public_full/submission.csv` (local verification evidence; not distributed) |
| SHA-256 | `53e8d24f0d7c89a4ce32c7d9223993143cf1221e9b909bc10c4fa58c2323b535` | `8b780c8c0f392ea61335d7eedbc2c613b3680051ddf4cdb7e00db4c617814dd5` |
| Bytes | 717,567 | 417,446 |
| IDs / rows | 7,821 unique public-test IDs | 7,821 unique prediction rows plus header |
| Score direction | Higher means more fraudulent | Higher means more fraudulent |

The unlabeled public set supports score parity checks only; no public
FREUID/AuDET/APCER metric is inferred.

## Exact execution

The final development image
`sha256:75e42030a1bfb7d6cd289048330ff01108e8c7294c6b9b3b8e51ef03e3b48b2f`
was run over exactly the flat 7,821-image public directory:

```bash
docker run --rm \
  --read-only \
  --network none \
  -v /absolute/path/to/data/public_test:/data:ro \
  -v /absolute/path/to/tmp/repro_docker/public_full:/submissions \
  freuid-repro:local
```

Container start was `2026-07-12T23:10:04.498765835Z`. The entrypoint completed
normally and printed:

```text
E024C_text_code_patchcore: wrote 7821 rows to /submissions/submission.csv using cpu in 18553.3s
```

The generated CSV passed `scripts/validate_submission.py`: exact supported
image cohort, sorted rows, finite scores, no missing/extra/duplicate IDs, and
score range `[0.007086813593513963, 0.9965392172426376]`.

## Comparison by ID

The generated and frozen files were parsed independently, joined by ID, and
compared in float64. Average ranks use the same stable tie-aware diagnostic
implemented by `scripts/reproduce_public_predictions.py`.

| Measure | Result |
|---|---:|
| IDs compared | 7,821 |
| Missing IDs | 0 |
| Extra IDs | 0 |
| Duplicate IDs | 0 |
| Maximum absolute difference | `0.023724760749184504` |
| Mean absolute difference | `0.0006974270955201064` |
| p50 absolute difference | `0.00007176544859732736` |
| p95 absolute difference | `0.00381341092828702` |
| p99 absolute difference | `0.010537807392626677` |
| Pearson correlation | `0.9999906160703589` |
| Spearman correlation | `0.9986281433169278` |
| Exact rank equality | **No** |
| Rows with absolute difference > `1e-6` | 7,739 |
| Rows with absolute difference > `1e-5` | 6,892 |
| CSV row ordering deterministic | Yes (sorted by ID) |
| Two independent full-public Docker outputs byte-identical | **Not established** |

The required target was maximum absolute difference at most `1e-6`. Even the
fallback condition—exact ranks and maximum difference below `1e-5`—failed.
Correlation does not override either acceptance rule.

## Investigation

The package preserves the audited scoring formula and assets, and independent
checks narrow the discrepancy to execution numerics rather than Docker file
discovery or CSV assembly:

- lossless memory reduction reproduced original/reduced PatchCore tensors and
  fold-0 scores exactly, with frozen-replay rank equality;
- on a seven-image synthetic cohort, Docker CPU versus the packaged host CPU
  path had maximum difference `2.974783043230289e-7`, mean difference
  `8.088688730716648e-8`, and identical ranks;
- on that same cohort, host CPU versus the historical CUDA/autocast path had
  maximum difference `0.002063014414263209`, mean difference
  `0.0006037420579539297`, Pearson `0.99863166`, Spearman `1.0`, and identical
  seven-row ranks;
- the frozen public artifact was generated through the historical CUDA path,
  while the organizer-compatible locked image intentionally contains CPU-only
  PyTorch/TorchVision wheels.

The full-public failure is therefore consistent with CPU-versus-CUDA/autocast
numeric differences, amplified when small PatchCore differences alter ranks in
the 7,821-row cohort. This is an evidence-backed explanation, not permission to
relax the declared tolerance: full-public ranks are demonstrably different.
Changing preprocessing, arithmetic, dependencies, assets, or rank semantics
now to chase the historical GPU artifact would alter frozen behavior and is not
permitted in strict freeze mode.

## Determinism limitation

Two independent synthetic Docker outputs were byte-identical (192 bytes,
SHA-256 `1b9952abd98d778c263eb76558adc82d65a7ffb8ddae9580500d71d0a1ab39c5`).
A second full-public Docker launch was attempted after the first result, but the
desktop approval review rejected the elevated Docker execution before a
container was created. No second full-public CSV exists, so byte identity for
the complete cohort is correctly reported as unverified rather than inferred
from the synthetic test.

## Resource evidence

The first full run took `18,553.3` seconds (5 h 09 m 13.3 s), or approximately
`2.372` seconds per image including startup and all fold passes. Sampled Docker
peaks were 801.03% CPU and 1,020 MiB memory. Network I/O remained 0 B / 0 B;
block I/O peaked at 1.38 MB / 0 B. The output directory contained no component
shards or temporary residue after completion, only the 417,446-byte final CSV.

## Conclusion

The filesystem and offline Docker contract passed, but the mandatory frozen
public prediction parity gate failed by a wide margin and exact ranks were not
preserved. The package must not be tagged, pushed as a compliant release, or
described as reproducibility-ready. Final decision:
`blocked_prediction_parity_failure`.
