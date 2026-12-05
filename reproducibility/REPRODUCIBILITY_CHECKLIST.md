# FREUID 2026 Reproducibility Checklist

Package: `E029_final_e024c_reproducibility_freeze`
Selected method: `E024C_text_code_patchcore`
Operational mode: `STRICT_BEHAVIOR_FREEZE`
Current decision: `blocked_prediction_parity_failure`

Status meanings:

- **PASS**: directly verified in the current audit.
- **PARTIAL**: verified only for a narrower scope than the mandatory row.
- **FAIL**: a mandatory requirement is absent or contradicted.
- **PENDING**: requires a running result, external decision, or manual action.

Any status other than PASS on a mandatory row blocks readiness.

| Mandatory item | Status | Evidence / required action |
|---|---|---|
| Official requirements preserved | PASS | `OFFICIAL_REQUIREMENTS.md` cites the official URL and retrieval date. |
| Public Git repository | FAIL | Configured GitHub remote is private/not anonymously readable. |
| OSI-approved source license | PASS | Root `LICENSE` is Apache License 2.0. |
| Frozen 40-character runtime-input commit | PASS | `51c3595307cb1ab827c8934f5dbc77be55f786a3`; created without rewriting the earlier package commit. |
| Immutable freeze tag | FAIL | No local or remote tag exists; do not create one while blockers remain. |
| Model-freeze manifest | PASS | `MODEL_FREEZE_MANIFEST.json` pins the frozen commit; SHA-256 `0bc7475904147452306e6516bb0eb9d4e1dd0a0b081b1552c2904bab9fc4a039`, 72 files, 68 grouped references, 1,671,074,100 verified bytes. |
| Original and packaged asset hashes | PASS | `e024c_asset_manifest.json` records lineage; `assets/manifest.json` deep-verifies 16 packaged assets totaling 1,669,510,714 bytes. |
| Required assets publicly retrievable | FAIL | Git LFS objects are local and verified, but no anonymous public distribution has been established. |
| Asset redistribution permission | PENDING | Fine-tuned checkpoints and competition-derived genuine memories require clearance. |
| Exact text/code-only packaged memories | PASS | Five 170,662,605-byte files passed `torch.equal` against source tensors. |
| Exact runtime and test dependency locks | PASS | Hash-locked Python 3.10.18 CPU stack installed in both completed images; test lock is constrained to runtime versions. |
| Dockerfile and default entrypoint | PASS | Final image built; default `/data -> /submissions/submission.csv` contract passed. |
| Clean-clone Docker build | PASS | Fresh clone at the frozen commit, explicit `git lfs pull`, `git lfs fsck`, deep verification, build, focused tests, and synthetic run passed. |
| Docker `--network none` execution | PASS | Standard and read-only synthetic runs completed without runtime downloads. |
| Docker `--read-only` execution | PASS | Read-only root filesystem passed with only `/submissions` writable. |
| CPU execution | PASS | Packaged release image uses PyTorch/TorchVision CPU wheels and eight CPU threads. |
| Optional GPU parity | PASS for declared scope | Packaged release image is explicitly CPU-only. Separate host CUDA comparison is disclosed and is not claimed as package parity. |
| Flat `/data` discovery | PASS | Unsupported files and nested files ignored; supported flat files discovered deterministically. |
| Supported extension coverage | PASS | `.jpeg`, `.jpg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff` plus uppercase handling verified. |
| Duplicate stems rejected | PASS | Failure-path test passed nonzero. |
| Empty/corrupt input fails nonzero | PASS | Both container cases exited 1 and left no final CSV. |
| No recursive scan | PASS | Nested supported image ignored. |
| Exact `/submissions/submission.csv` | PASS | Exact path and `id,label` header verified. |
| No missing, extra, duplicate IDs | PASS | Complete-public output has 7,821 valid rows with zero missing, extra, or duplicate IDs. |
| Finite fraud-direction scores | PASS | Complete-public scores are finite and range from `0.007086813593513963` to `0.9965392172426376`. |
| Atomic output/no partial CSV | PASS | Failure paths left no partial final output. |
| No writes outside `/submissions` | PASS | `--read-only` passed; explicit `/app/escape.csv` override rejected. |
| No runtime downloads or network | PASS | Embedded assets and CPU wheels; offline container runs passed with `--network none`. |
| Complete 7,821-image public score parity | FAIL | Against reference SHA-256 `53e8d24f0d7c89a4ce32c7d9223993143cf1221e9b909bc10c4fa58c2323b535`: max difference `0.023724760749184504`, ranks unequal, 6,892 rows above 1e-5. |
| Deterministic repeated output | PARTIAL | Two independent seven-image Docker runs are byte-identical. A second full-public launch was not authorized, so full-cohort byte identity is unverified. |
| Batch-size invariance | PARTIAL | Seven-image batch-1 maximum difference `1.9037545317956983e-08` with identical order; no complete-public alternate-batch run was made. |
| Cohort rank semantics | PASS | Two-pass complete-cohort ranking, average ties, and batch-independent ranks are implemented and tested. |
| Final Kaggle merge utility | PARTIAL | Fail-closed merge utility and tests exist; no released-private end-to-end merge has been executed. |
| Frozen public rows preserved | PASS in merge tests | Utility preserves official order and public decimals; final private merge remains manual/pending. |
| Technical report source | PASS | LaTeX/BibTeX source exists. |
| Technical report PDF | PASS locally | 8 A4 pages, 142,978 bytes, SHA-256 `406da64d4dcb45039cc96818fc3fcbbe6ea1f4da4d8199a5b27c435ebc30d0bf`; all pages rendered and visually inspected. Public URL unresolved. |
| README organizer instructions | PASS for current verified state | Commands, contract, hashes, CPU-only scope, public parity failure, and blockers documented. |
| External-resource disclosure | PARTIAL | Exact runtime/test packages and provenance are listed; checkpoint/memory redistribution review remains pending. |
| Filled discussion reply | PARTIAL | Known team/submission metadata and frozen commit are filled; public repo/PDF URLs, captain signature, and UTC date remain unresolved. Do not post. |
| Exactly one pinned-thread reply | PENDING | Manual captain action only after every blocker clears. |
| No competition data published | PASS for frozen commit and built images | Fresh clone and image audit contain no dataset images; remote publication has not occurred. |
| No dataset images in Docker context/image | PASS | Narrow context and image-file audit found no competition images or local prediction CSVs. |
| No secrets in repository/image | PENDING | No public push occurred; final dedicated publication-history/secret review is still required. |
| No absolute workstation paths in runtime image | PASS | Image inventory contains only declared runtime files and assets. |
| CI synthetic offline smoke | PARTIAL | Workflow is configured with exact locks and offline runtime tests; no public CI run is available while the repository is private/unpublished. |
| Resource measurements | PASS for declared CPU image | Image/startup/synthetic measures plus 18,553.3-second complete run, 417,446-byte output, 1,020 MiB peak memory, and 801.03% peak CPU recorded. |

## Verified execution summary

- Full repository tests: 278 passed, 2 skipped, 1 warning.
- Latest focused suite: 35 passed; fresh-clone focused suite: 35 passed.
- Offline Docker integration: 2 passed.
- Compile-all, deep asset verification, manifest verification, `git diff
  --cached --check`, and `git lfs fsck` passed.
- Final development image:
  `sha256:75e42030a1bfb7d6cd289048330ff01108e8c7294c6b9b3b8e51ef03e3b48b2f`,
  1,646,740,868 bytes.
- Fresh-clone image:
  `sha256:eca5c4d4b69a4b4ab6cdc7ce332092582a0501524e66d15e933cc35cd3a1a1ce`,
  1,646,740,776 bytes.
- Seven-image output: 192 bytes, SHA-256
  `1b9952abd98d778c263eb76558adc82d65a7ffb8ddae9580500d71d0a1ab39c5`.
- Complete-public output: 7,821 valid rows, 417,446 bytes, SHA-256
  `8b780c8c0f392ea61335d7eedbc2c613b3680051ddf4cdb7e00db4c617814dd5`.
- Public parity failed: maximum/mean absolute differences
  `0.023724760749184504` / `0.0006974270955201064`, Pearson
  `0.9999906160703589`, Spearman `0.9986281433169278`, ranks unequal, 7,739
  rows above 1e-6 and 6,892 above 1e-5.

## Unresolved reply fields

- anonymously readable public repository URL;
- public technical-report PDF URL;
- explicit team-captain signature;
- UTC signing date.

The frozen runtime-input commit is known, but it must not be represented as a
publicly retrievable package until the remote and asset blockers are cleared.
Known submission metadata are team `Davon Martono 周恭麟`, Kaggle username
`davonmartono`, submission reference `54337521`, label
`E024C_text_code_patchcore_public_stub.csv`, submitted
`2026-07-04 17:16:02.173000`, public score `0.16613`.

## Decision

`blocked_prediction_parity_failure`

This is not a readiness declaration. The complete-public parity failure is the
primary blocker. The private remote, missing public asset distribution,
unresolved redistribution permission, missing tag/public URLs/captain/date,
and unposted reply remain additional mandatory blockers.
