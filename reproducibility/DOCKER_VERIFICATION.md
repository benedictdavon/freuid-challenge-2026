# Docker and Clean-Clone Verification

Status: **PASS for build/contracts/clean clone; FAIL for frozen public prediction parity**
Decision impact: `blocked_prediction_parity_failure`

## Verified images and build records

The CPU base is pinned to:

```text
python:3.10.18-slim-bookworm@sha256:445b9efb2c047a7ccdb30d293fd6b1aa0f62a55062dc2b69051df91e10848749
```

Its Linux/amd64 manifest digest is
`sha256:b4d66d07136c546f1765eae2bfcce9a64fa95f37c717c02bedd06d0476d1dbbd`.

| Field | Development-tree image | Fresh-clone image |
|---|---|---|
| Frozen runtime-input commit | `51c3595307cb1ab827c8934f5dbc77be55f786a3` | `51c3595307cb1ab827c8934f5dbc77be55f786a3` |
| Image ID | `sha256:75e42030a1bfb7d6cd289048330ff01108e8c7294c6b9b3b8e51ef03e3b48b2f` | `sha256:eca5c4d4b69a4b4ab6cdc7ce332092582a0501524e66d15e933cc35cd3a1a1ce` |
| Image size | 1,646,740,868 bytes | 1,646,740,776 bytes |
| Build record | `u1fwmuik8pypw7xb5trsn0wi2` | `mynyu7efwisr4nv5acc0ge2hk` |
| Build start | 2026-07-13 06:48:28 Asia/Taipei | recorded after fresh clone/LFS pull |
| Build duration | approximately 9 minutes 3 seconds | approximately 2 minutes 34 seconds |
| Build steps | 13/13 complete | 13/13 complete; 23% cached |
| Base digest | verified | verified |
| Assets during build | all 16 deep-verified | all 16 deep-verified after explicit `git lfs pull`; `git lfs fsck` passed |

The fresh clone used checkout-safe LF normalization, explicit Git LFS object
materialization, deep asset verification, and the manifest verifier. The
generated runtime input manifest contains 74 files, 70 grouped references,
1,671,134,381 verified bytes, and pins the full commit above. Its SHA-256 is
`b2e33c14e4e03d519f446c167bfd4118a991f75620c0ac89cd0a2bb8afb2cd01`.

The image reports Python 3.10.18, PyTorch 2.5.1+cpu, TorchVision 0.20.1+cpu,
Pillow 10.4.0, NumPy 2.0.1, and pandas 2.3.2. Both runtime and test installs use
exact, hash-locked requirements. Layer/file inspection found only the intended
runtime Python files, entrypoint, lock, and assets; it found no competition
images, CSV artifacts, host bytecode, or undeclared workstation paths.

## Runtime contract record

| Check | Result |
|---|---|
| Default executable, no arguments | PASS |
| Flat read-only `/data` | PASS |
| Supported extensions and uppercase handling | PASS for `.jpeg`, `.jpg`, `.png`, `.webp`, `.bmp`, `.tif`, `.tiff` |
| Unsupported files ignored / nested files ignored | PASS |
| Exact `/submissions/submission.csv` and `id,label` header | PASS |
| Complete unique finite sorted output | PASS |
| Duplicate stems rejected | PASS |
| Empty and corrupt supported input fail nonzero | PASS; no final CSV left behind |
| Atomic final write | PASS |
| `--network none` | PASS |
| `--read-only` root filesystem | PASS |
| No writes outside `/submissions` | PASS; `/app/escape.csv` override rejected nonzero |
| CPU inference | PASS; packaged release image is CPU-only |
| GPU inference in packaged release image | Not applicable; CPU wheels intentionally prevent CUDA activation |
| Separate host CPU/GPU comparison | Measured; see below |
| Two independent synthetic Docker runs byte-identical | PASS |
| Synthetic batch-size invariance | PASS |
| Complete 7,821-image public run | PASS for execution and output contract; FAIL for prediction parity |
| Two complete public runs byte-identical | NOT RUN; second launch was not authorized, so no claim is made |

The seven-image standard and strengthened read-only runs both produced a
192-byte CSV with SHA-256
`1b9952abd98d778c263eb76558adc82d65a7ffb8ddae9580500d71d0a1ab39c5`.
Two independent default runs were byte-identical. Batch size 1 versus the
default differed by at most `1.9037545317956983e-08` (mean
`9.802549256437182e-09`) with identical ordering. The clean-clone image
produced the same bytes and SHA-256.

Corrupt and empty-input container runs exited 1 without producing a final CSV.
An attempted explicit output outside `/submissions` also exited 1 with a clear
confinement error. The offline Docker integration test passed 2/2; the broader
latest focused suite passed 35 tests in the development tree and 35 in the
fresh clone.

## Exact organizer invocations

Standard organizer contract:

```bash
docker run --rm \
  --network none \
  -v /absolute/path/to/flat/images:/data:ro \
  -v /absolute/path/to/output:/submissions \
  freuid-repro:local
```

Strengthened no-write contract:

```bash
docker run --rm \
  --read-only \
  --network none \
  -v /absolute/path/to/flat/images:/data:ro \
  -v /absolute/path/to/output:/submissions \
  freuid-repro:local
```

The successful checks used no repository bind mount and no additional writable
mount. The container intentionally runs as root because arbitrary organizer
bind mounts may otherwise produce host-ownership failures; `--read-only`,
`--network none`, input `:ro`, and output-path confinement provide the verified
write and network boundaries.

## CPU/GPU scope

The packaged release image is CPU-only and uses eight CPU threads. A separate host
CUDA environment was compared on the seven-image synthetic cohort. Its maximum
absolute CPU/GPU score difference was `0.002063014414263209`, mean difference
`0.0006037420579539297`, Pearson correlation `0.99863166`, Spearman correlation
`1.0`, and ranks were identical. All seven scores differed by more than 1e-5,
consistent with the historical CUDA autocast path. This is not package parity;
it is why the distributable Docker contract is explicitly CPU-only.

Docker CPU versus host CPU differed by at most
`2.974783043230289e-07` (mean `8.088688730716648e-08`) with identical ranks.

## Resource measurements

| Measurement | Result |
|---|---:|
| No-op startup | 1.051886 seconds |
| Seven-image child peak RSS | 984,384 KiB |
| Seven-image wrapper elapsed | 26.600 seconds |
| Seven-image entrypoint internal time | 22.9 seconds |
| Seven-image output | 192 bytes |
| Temporary component files | none |
| Final development image | 1,646,740,868 bytes |
| Clean-clone image | 1,646,740,776 bytes |
| Full 7,821-image entrypoint time | 18,553.3 seconds |
| Full 7,821-image output | 417,446 bytes; SHA-256 `8b780c8c0f392ea61335d7eedbc2c613b3680051ddf4cdb7e00db4c617814dd5` |
| Full-run observed peak container memory | 1,020 MiB |
| Full-run observed peak CPU | 801.03% |
| Container GPU peak | not applicable to the CPU-only image |

The host is an AMD Ryzen 9 6900HS (8 cores/16 threads), with 31.24 GiB RAM and
an NVIDIA GeForce RTX 3070 Ti Laptop GPU (8,192 MiB). A historical E024C public
feature run recorded approximately 1.9201 GiB peak GPU allocation; it is not a
Docker measurement. The official page states no time or memory limit, so none
is invented.

## Complete-public execution and parity result

The final-image container ran the complete 7,821-image public cohort with
`/data:ro`, `--network none`, and a separate output mount. It returned 7,821
valid rows with zero missing, extra, or duplicate IDs. Score range was
`0.007086813593513963` to `0.9965392172426376`. The entrypoint took 18,553.3
seconds and wrote 417,446 bytes with SHA-256
`8b780c8c0f392ea61335d7eedbc2c613b3680051ddf4cdb7e00db4c617814dd5`.
Observed peaks were 1,020 MiB container memory and 801.03% CPU. Network I/O was
0 B / 0 B; sampled block I/O was 1.38 MB read / 0 B write.

Comparison with the frozen 7,821-row reference SHA-256
`53e8d24f0d7c89a4ce32c7d9223993143cf1221e9b909bc10c4fa58c2323b535`
failed the declared acceptance rule:

| Metric | Result |
|---|---:|
| Maximum absolute difference | `0.023724760749184504` |
| Mean absolute difference | `0.0006974270955201064` |
| p50 absolute difference | `7.176544859732736e-05` |
| p95 absolute difference | `0.00381341092828702` |
| p99 absolute difference | `0.010537807392626677` |
| Pearson correlation | `0.9999906160703589` |
| Spearman correlation | `0.9986281433169278` |
| Exact rank equality | false |
| Differences greater than 1e-6 | 7,739 |
| Differences greater than 1e-5 | 6,892 |

The maximum difference exceeds 1e-5 and ranks are not equal. High correlation
does not satisfy reproduction. A second complete run was requested but the
local execution-approval gate did not permit launch; only the already verified
synthetic repeated-output evidence may be described as byte-identical.

Conclusion: Docker packaging, offline execution, failure behavior, and
clean-clone reproduction are verified, but selected-public prediction parity
fails. The primary decision is `blocked_prediction_parity_failure`. The private
remote, asset redistribution, tag, push, public-URL, and Kaggle posting issues
remain additional independent blockers.
