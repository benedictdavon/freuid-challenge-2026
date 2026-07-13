# E029 Freeze Status

Experiment/package: `E029_final_e024c_reproducibility_freeze`
Selected method: `E024C_text_code_patchcore`
Operational mode: `STRICT_BEHAVIOR_FREEZE`
Current decision: `blocked_prediction_parity_failure`

## Audit timestamp

| Field | Recorded value |
|---|---|
| Local time | `2026-07-13T01:25:52.3179701+08:00` |
| Local zone | Asia/Taipei (Windows: Taipei Standard Time) |
| UTC time | `2026-07-12T17:25:52.3339686Z` |
| Official private-release wording | By July 13, 2026; no release hour/timezone stated |
| Official final deadline | 2026-07-15 23:59 AoE |

The local calendar was already July 13 while UTC was still July 12. The official
page does not resolve this boundary to an hour. No private-test directory was
observed locally. A read-only authenticated Kaggle file query returned public
test paths on the inspected page but did not establish absence across the full
remote dataset. Consequently, this audit does not claim that private files had
or had not been released.

## Release confirmation update

Later on July 13, the user supplied the live Kaggle host clarification: the
freeze begins when the private test upload becomes available, model-weight or
retraining changes are forbidden from that point, and non-model code changes
needed to run and reproduce a solution remain allowed. The user then confirmed
that the test set had gone live. This removes the earlier timing ambiguity and
makes the current state unambiguously post-release `STRICT_BEHAVIOR_FREEZE`.

At the time of this update, the local `data/` directory still contained only
the 7,821-image `public_test` directory plus an incomplete browser
`.crdownload` file; no complete private image directory was available for
inference. The incomplete download was not opened, moved, or modified.

The conservative safe action is `STRICT_BEHAVIOR_FREEZE`: do not change model
behavior regardless of release ambiguity. This applies the behavioral
restrictions of post-freeze work without making an unsupported release-status
claim.

## Git evidence at audit start

| Field | Evidence |
|---|---|
| Git repository | Yes |
| Branch | `master` |
| HEAD | `f1f28f185a43f5e4716dc12811688b67d1733022` |
| HEAD subject | `docs: switch source license to Apache 2.0` |
| HEAD authored | 2026-06-29T00:52:54+08:00 |
| Upstream | `origin/master` at the same SHA |
| Configured remote | `https://github.com/benedictdavon/freuid-challenge-2026.git` |
| Remote visibility | Private/not anonymously readable; unauthenticated GitHub API returned 404 |
| Local tags | None |
| Remote tags | None |
| E024C in HEAD/history | No |

The configured remote was reachable with existing authentication. An anonymous,
credential-disabled `git ls-remote` failed for lack of credentials, and the
unauthenticated repository API returned 404. It must therefore not be represented
as a public remote until anonymous access is positively verified.

At audit start, the working tree was not clean: five tracked files were modified
and approximately 170 experiment/package paths were untracked. The tracked
changes included training-related changes in `src/freuid/pipeline.py`. These
changes predated this documentation task and were preserved. E024C source and
assets are currently ignored or untracked and are absent from the public
baseline commit.

## Data visibility evidence

The local `data` tree contained:

- 69,352 training images;
- 13 sample training images;
- 7,821 public-test images;
- no directory identified as private test.

These files are local competition data and must not be published. The absence of
an observed local private directory is not proof of the organizer's global
release state.

## Freeze boundary

Until a pre-release timestamp is authoritatively established, the following are
frozen:

- E002 and E005d checkpoint bytes;
- E017 calibration, original/TTA views, and anchor formula;
- E024 category definitions and fold-local memory bytes;
- image decoding, RGB conversion, square resize, and normalization;
- final-layer hook, 8x8 patch grid, cosine distance, and top-percent aggregation;
- fold/cohort rank semantics and average-rank tie handling;
- E024C weight 0.05 and score direction.

Allowed work is limited to read-only audit, asset copying without transformation,
filesystem/container wrappers, documentation, report preparation, and tests that
demonstrate unchanged behavior. No post-audit behavior change was authorized by
this documentation work.

## Blocking findings at audit start

1. The repository is not publicly readable.
2. The current HEAD does not contain E024C or its assets.
3. No frozen package commit or tag exists.
4. No `MODEL_FREEZE_MANIFEST.json` exists.
5. Runtime assets are only local; no Git LFS objects or immutable public release
   assets are configured.
6. Redistribution permission for fine-tuned checkpoints and competition-derived
   genuine PatchCore memories has not been resolved.
7. The runtime package, dependency lock, Dockerfile, entrypoint, contract tests,
   parity run, clean-clone verification, and report PDF were absent at audit.
8. Docker Desktop's client was installed, but the daemon was stopped.

At audit start, the decision was `blocked_git_publication_issue`. The
distribution review remains an additional mandatory unresolved item; any
release decision must fail closed if it cannot be cleared.

## Subsequent verified packaging state

After the initial snapshot, the exact runtime assets were packaged locally:
ten byte-copied checkpoints, five lossless text/code-only memories, and one
trimmed calibration JSON. All 16 assets passed hash/schema validation, and every
fold's reduced tensors passed `torch.equal` against the originals. Total
serialized size is 1,669,510,714 bytes.

The package inputs were then committed without rewriting history. Commit
`c0661b517c3b6c588f03b3f284f97c8e613ba9bf` added the first frozen input set;
commit `51c3595307cb1ab827c8934f5dbc77be55f786a3` added the portable LF checkout
rule required for calibration-hash stability. The latter is the frozen
runtime-input commit. Its `MODEL_FREEZE_MANIFEST.json` has SHA-256
`b09b662d576d0080e008bfc8864c60056433e6c4f829d4874e0ee53501a846db`,
enumerates 72 files and 68 grouped references, and accounts for
1,671,074,038 verified bytes. No tag was created and nothing was pushed.

Docker build, exact hash-locked dependency installation, offline standard and
read-only synthetic execution, failure paths, output confinement, repeat
determinism, batch-size comparison, file-layer inspection, and a fresh-clone
Git LFS build/run all passed. The development image is
`sha256:75e42030a1bfb7d6cd289048330ff01108e8c7294c6b9b3b8e51ef03e3b48b2f`
(1,646,740,868 bytes); the fresh-clone image is
`sha256:eca5c4d4b69a4b4ab6cdc7ce332092582a0501524e66d15e933cc35cd3a1a1ce`
(1,646,740,776 bytes). The local seven-page report PDF was generated, rendered,
and visually inspected; its SHA-256 is
`406da64d4dcb45039cc96818fc3fcbbe6ea1f4da4d8199a5b27c435ebc30d0bf`
(8 A4 pages, 142,978 bytes, visually inspected after the public-parity update).

The complete 7,821-image final-image run subsequently completed with every ID
present and no duplicates, but it failed the frozen prediction comparison. The
maximum absolute difference was `0.023724760749184504`, the mean was
`0.0006974270955201064`, ranks were not equal, 7,739 rows exceeded 1e-6, and
6,892 exceeded 1e-5. The output was 417,446 bytes with SHA-256
`8b780c8c0f392ea61335d7eedbc2c613b3680051ddf4cdb7e00db4c617814dd5`.
High Pearson (`0.9999906160703589`) and Spearman (`0.9986281433169278`)
correlations do not satisfy the declared rule because the maximum exceeds
1e-5 and ranks differ. A second full-public launch was not authorized, so only
the synthetic repeated-run result is known to be byte-identical.

The assets remain unpublished, redistribution review is unresolved, the remote
remains private, no freeze tag/public PDF URL exists, the captain/date fields
are unresolved, and no Kaggle reply was posted. The primary decision is now
`blocked_prediction_parity_failure`.

## Required proof before changing the decision

- verify anonymous public repository access;
- create the intended immutable tag only after all blockers clear, without
  rewriting history;
- establish lawful, immutable distribution for every required checkpoint and
  memory tensor;
- diagnose and resolve the public prediction mismatch only within the permitted
  freeze rules, then reproduce all 7,821 scores at the declared tolerance;
- publish the already inspected report PDF at an immutable public URL;
- complete every mandatory checklist item.
