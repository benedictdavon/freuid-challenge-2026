# Experiment Log Pointer

This guidance pack stores the canonical experiment log at `docs/logs/EXPERIMENT_LOG.md`.

## Latest Entry

- Run ID: R0068
- Date/time: 2026-07-10
- Experiment: E026_patch_token_residual_mil_head_decision_folds
- Scope: full fold-local caches and fixed-config residual-head training for mandatory folds 0, 1, and 4. No folds 2/3, full five-fold OOF, public inference, submission, or Kaggle run.
- E026 fold FREUID/APCER: fold0 `0.183667/0.251863`; fold1 `0.058992/0.097750`; fold4 `0.051367/0.089858`.
- Aggregate E026 FREUID/AuDET/APCER/AUC: `0.224656/0.122167/0.305715/0.877820`; E024C: `0.058758/0.017205/0.096941/0.982790`.
- Gate: fold0 passed, folds1/4 failed FREUID and APCER safety; E026 recovered 55 E024C false negatives and introduced 3,938. Residual bound, score direction, leakage, and fixed-configuration checks passed.
- Runtime: extraction fold0/fold1/fold4 `3331.38/1118.54/1045.87s`; head training `260.71/135.19/144.71s`. Batch256/workers2 raised observed total GPU use to about 6.84/8.19 GiB without OOM.
- Checks: repository-wide compile passed; focused E026 tests passed 17/17.
- Decision: `reject_excess_new_false_negatives`; stop E026, do not run folds2/3 or public inference.
- Artifact: `reports/E026_patch_token_residual_mil_head/final_report.md`.

## Previous Entry

- Run ID: R0067
- Date/time: 2026-07-10
- Experiment: E026_patch_token_residual_mil_head_fold0_cache_and_smoke
- Cache: full fold0 fold-local frozen-E005d cache, 55,983 train and 13,369 validation rows; no overlap; peak torch GPU allocation 1.571 GiB; no image-derived exports.
- Smoke: hardest balanced 128 train rows, balanced 512 validation rows, two epochs, batch 16. Identity error 0; residual abs mean/max 0.001055/0.001548; finite predictions; epoch loss decreased 0.003458958 to 0.003454220.
- Caveat: the deterministic post-step objective remained 0.000002582 above initialization because the declared sparsity term activated; this is recorded rather than treated as model-quality evidence.
- Checks: compile passed; focused E026 tests passed 16/16. Fixed AMP masked-attention overflow and eager optional scikit-learn import in the evaluator.
- Decision: smoke plumbing passed with the regularization caveat; proceed to fixed-config folds 0/1/4. No public inference or submission.
- Artifact: `reports/E026_patch_token_residual_mil_head/smoke_report.md`.

## Previous Entry

- Run ID: R0066
- Date/time: 2026-07-10
- Experiment: E026_patch_token_residual_mil_head_implementation
- Implemented: bounded gated-attention residual MIL model, memory-mapped quantized cache, frozen extraction CLI, cached-head trainer, decision evaluator, config, and 14 focused tests.
- Identity/safety: zero-initialized residual exactly reproduces E005d; beta hard bound; frozen backbone helper; mask/category/empty-token handling; fold cache leakage assertions; OOM batch retries without architecture changes.
- Checks: compile passed; `tests/test_e026_patch_token_residual_mil.py` passed 14/14 including synthetic overfit and score-direction checks.
- Decision: implementation passed; proceed to capped fold-0 smoke. No public inference or submission.

## Previous Entry

- Run ID: R0065
- Date/time: 2026-07-10
- Experiment: E026_patch_token_residual_mil_head_setup_audit
- Scope: repository/artifact/environment audit for a frozen E005d final-layer patch-token residual MIL head. No training, public inference, or submission.
- Confirmed architecture source: native E005d feature map `[B,1280,12,12]`, adaptive 8x8 grid, 16 deterministic text/code tokens, exact original E005d global logit.
- Cache decision: existing E024A train caches are genuine-only, monolithic, and omit exact train logits; E024F temporary fraud caches are absent. Build E026-specific memory-mapped int8 token caches with float16 scales and exact base logits.
- Environment/storage: visionstream Python 3.10.18, Torch 2.5.1, TorchVision 0.20.1, CUDA available, RTX 3070 Ti Laptop 8 GB, 10.08 GiB free; estimated decision-fold cache about 3.97 GiB.
- Decision: proceed to implementation, tests, smoke, then fixed-config folds 0/1/4. No folds 2/3 or public inference unless the promotion gate passes.
- Artifact: `reports/E026_patch_token_residual_mil_head/setup_audit.md`.

## Previous Entry

- Run ID: R0064
- Date/time: 2026-07-06 12:04 +08:00
- Experiment: E024F2_fold_safe_fraudproto_gating_public
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: generated and submitted the E024F2 public submission stub from existing public E024A patch caches, recreated fold-train fraud-only feature fallback, and existing E024B genuine text/code memories. No neural training, fine-tuning, checkpoint modification, public-label feedback, raw image/crop/mask/heatmap export, or public-LB tuning was run.
- Script: `scripts/e024f2_public_submission.py`.
- Method: fixed OOF winner `fraudproto_top1000_w0p07_agree_rank_side`; use `0.93 * E017_public + 0.07 * mean_fold_rank(top1000 fraud-prototype text/code score)` only when E024C text/code rank and E024F fraud-prototype rank are on the same side of `0.50`, otherwise keep E024C public score.
- OOF reference: fixed FREUID/APCER `0.032067`/`0.055985`; nested FREUID/AuDET/APCER/AUC `0.032152`/`0.006932`/`0.056122`/`0.993066`; nested new false negatives versus E024C `0`.
- Public validation: submission has `142,818` rows, sample order preserved, `7,821` available public rows, `134,997` zero private placeholders, finite scores in `[0, 0.994308]`.
- Public sanity: E024F2 mean/std/min/p50/p99/max `0.473713`/`0.452903`/`0.011556`/`0.270336`/`0.990981`/`0.994308`; Spearman with E024C `0.975808`, Pearson `0.999962`; max absolute shift versus E024C `0.015405`; fraud-prototype branch used on `7,547`/`7,821` public rows.
- Runtime/GPU: `3,220.27` seconds; peak torch GPU memory `0.843 GB` after feature caches.
- Kaggle submission: ref `54387509`, public LB `0.17307`.
- Decision: public-rejected versus E024C public LB `0.16613`; keep E024C as current public-best.
- Artifacts: `outputs/submissions/E024F2_fold_safe_fraudproto_gating_public_stub.csv`, `outputs/predictions/E024F2_fold_safe_fraudproto_gating/E024F2_fold_safe_fraudproto_gating_public_predictions.csv`, `reports/E024_patchcore_overnight_goal/e024f2_public_inference_summary.json`, `reports/E024_patchcore_overnight_goal/e024f2_public_distribution_sanity.md`.

## Previous Entry

- Run ID: R0062
- Date/time: 2026-07-05 19:47 +08:00
- Experiment: E024E_multiscale_text_code_patchcore
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: extracted new mid-level E005d feature caches and evaluated multiscale text/code PatchCore on OOF validation folds. No neural training, fine-tuning, checkpoint modification, public inference, submission generation, raw image/crop/mask/heatmap export, or public-LB tuning was run.
- Script: `scripts/e024e_multiscale_text_code_patchcore.py`.
- Method: mid-level EfficientNetV2-S `features[0:5]` cache at `12x12` with 128-d patch vectors plus existing E024B final `8x8` text/code score CSVs.
- Candidate grid: multiscale components `0.70 * mid + 0.30 * final`, `0.50/0.50`, and `0.30/0.70`; anchor weights `0.05` and `0.07`.
- Best fixed/nested candidate: `anchor_plus_0.07_multiscale_mid30_final70`.
- Nested result: FREUID/AuDET/APCER/AUC `0.032832`/`0.007120`/`0.057246`/`0.992878`, worse than E024C `0.032811`/`0.007075`/`0.057246`/`0.992923` by `0.000021`.
- Fold behavior: fold4 improved versus E024C to `0.019336`/`0.035048`, but folds `0/1/2/3` regressed; fold1 worsened to `0.016766`/`0.030380` versus E024C `0.016502`/`0.029872`.
- Diagnostic: mid and final text/code ranks are nearly uncorrelated (Spearman `-0.052`), and larger mid weights monotonically worsened all-fold fixed OOF.
- Decision: reject E024E; do not generate public output. Keep E024C as the accepted PatchCore/public-best candidate.
- Artifacts: `reports/E024_patchcore_overnight_goal/e024e_multiscale_text_code_patchcore.md`, `reports/E024_patchcore_overnight_goal/e024e_decision.json`, `reports/E024_patchcore_overnight_goal/e024e_nested_summary.csv`, `reports/E024_patchcore_overnight_goal/e024e_nested_selection.csv`, `reports/E024_patchcore_overnight_goal/e024e_component_correlations.csv`, `outputs/anomaly/E024E_multiscale_text_code_patchcore/`, `outputs/predictions/E024E_multiscale_text_code_patchcore/`.

## Earlier Entry

- Run ID: R0061
- Date/time: 2026-07-05 14:02 +08:00
- Experiment: E024CD2_memory_quality_probe
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: rebuilt E024C text/code PatchCore memory variants from existing E024A/E024B patch feature caches and scored OOF validation folds. No feature extraction, neural training, fine-tuning, checkpoint modification, public inference, submission generation, raw image/crop/mask/heatmap export, or public-LB tuning was run.
- Scripts: `scripts/e024cd2_memory_quality_probe.py`.
- Formula: exact E024C score, `0.95 * E017_anchor + 0.05 * fold_rank(max(text_like_top5_distance, code_like_top5_distance))`.
- Variants: all genuine baseline, confident genuine lower-half by all-fold E017 OOF anchor score, type-balanced genuine, and type-balanced confident genuine.
- Fixed all-fold results: all-genuine reproduced E024C exactly at FREUID/AuDET/APCER/AUC `0.032811`/`0.007075`/`0.057246`/`0.992923`; type-balanced genuine was `0.032833`/`0.007047`/`0.057314`/`0.992951`; confident genuine was `0.032866`/`0.007078`/`0.057348`/`0.992920`; type-balanced confident was `0.032890`/`0.007090`/`0.057382`/`0.992908`.
- Nested result: selected type-balanced genuine on folds `0/1/4` and all-genuine on folds `2/3`, but worsened to FREUID/AuDET/APCER/AUC `0.032836`/`0.007053`/`0.057314`/`0.992945` versus E024C `0.032811`/`0.057246`.
- Fold behavior: fold1 improved slightly versus E024C, but fold4 regressed to `0.020117`/`0.036353` versus E024C `0.020000`/`0.036167`, with `1` new false negative.
- Decision: reject E024C-D2; do not generate public output. Keep E024C as the accepted PatchCore candidate.
- Artifacts: `reports/E024_patchcore_overnight_goal/e024cd2_memory_quality_probe.md`, `reports/E024_patchcore_overnight_goal/e024cd2_nested_summary.csv`, `reports/E024_patchcore_overnight_goal/e024cd2_nested_selection.csv`, `reports/E024_patchcore_overnight_goal/e024cd2_memory_selection_summary.csv`, `outputs/predictions/E024CD2_memory_quality_probe/`.

## Earlier Entry

- Run ID: R0050
- Date/time: 2026-07-03 09:58 +08:00
- Experiment: E014_candidate_b_public_submission
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: generated E014 public embeddings from existing E005d checkpoints, built Candidate B public blend, validated submission format, and submitted to Kaggle. No neural training, checkpoint modification, validation split change, image export, or public weight sweep was run.
- Scripts: `scripts/e014_extract_e005d_embeddings.py`; `scripts/e014_candidate_b_public_submission.py`.
- Method: frozen E005d EfficientNetV2-S penultimate public embeddings, selected all-fold E014 fusion `E005d_rank0.80_knn_fraud_k50_l2_pca256_std_rank0.20`, then Candidate B `0.95 * E002_E005d_per_fold_platt_average + 0.05 * E014_public_fusion`.
- Local OOF evidence: Candidate B FREUID/AUDET/APCER/AUC `0.038117`/`0.008744`/`0.065799`/`0.991254`; it does not beat E017 local-best `0.034101`.
- Public validation: submission has `142,818` rows, sample order preserved, `7,821` available public rows, `134,997` zero private placeholders, finite scores in `[0, 0.98938489]`, higher score = more fraudulent.
- Runtime/GPU: public embedding extraction took about `419` seconds total across five folds; each fold used peak GPU memory `0.456 GB`. Candidate blend/validation took `10.53` seconds.
- Tests/checks: `python -m compileall src scripts tests` passed; `python -m pytest tests/test_e014_candidate_b_public_submission.py -q --basetemp .pytest_tmp_e014_candidate -p no:cacheprovider` passed 1/1. Attempted legacy `tests/test_e014_embedding_probe.py` collection is blocked in the current `visionstream` environment because `scikit-learn` is not installed.
- Kaggle submission: ref `54282867`, message `E014 Candidate B 0.95 E002+E005d + 0.05 E014; OOF 0.038117; compact diversity`, public LB `0.19769`.
- Decision: Candidate B is submitted and public-rejected relative to raw E005d. Raw E005d remains best public candidate (`0.16649`); E017 TTA remains best local OOF candidate (`0.034101`). Stop additional modeling and freeze final candidates.
- Artifacts: `outputs/embeddings/E014a_e005d_embedding_svm_knn_anomaly_probe/fold*_public_embeddings.npz`, `outputs/predictions/E014_candidate_b_public_submission/public_test_predictions.csv`, `outputs/submissions/E014_candidate_B_E002_E005d_0p95_E014_0p05_public_stub.csv`, `reports/E014_candidate_b_public_submission/submission_rationale.md`, `reports/E014_candidate_b_public_submission/submission_validation.csv`, `reports/E014_candidate_b_public_submission/score_distribution.csv`, `reports/E014_candidate_b_public_submission/rank_correlations.csv`.

## Previous Entry

- Run ID: R0047
- Date/time: 2026-07-02 16:41 +08:00
- Experiment: E020_final_candidate_hardening_and_bounded_blend_probe
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: final candidate validation plus bounded no-training continuation search using existing OOF/public artifacts only. No public inference, Kaggle submission, neural training, raw image export, or public-LB tuning was run.
- Script: `scripts/e020_final_hardening.py`.
- Frozen candidates:
  - A raw E005d public-safe candidate: public prediction and submission validation passed; public LB remains 0.16649.
  - B compact `E002+E005d+0.05E014`: full OOF FREUID 0.038117/APCER 0.065799/AUC 0.991254; marked local-only because no validated public E014 inference artifact exists.
  - C `E002_original_E005d_tta_center_crop_0p95`: full OOF FREUID 0.034101/AUDET 0.007450/APCER 0.059359/AUC 0.992548; public prediction and submission validation passed, but public LB is 0.20039.
- Submission validation: raw E005d and E017 TTA stubs preserve the 142,818-row sample order, contain 7,821 available public predictions, fill 134,997 unavailable/private placeholders with 0.0, and keep scores finite in [0, 1]. Compact E014 is not public-ready.
- Public/local mismatch diagnostic: E017 TTA has much better local OOF than raw E005d but worse public LB; public rank agreement between raw E005d and E017 TTA is high but not identical (Spearman 0.870027, Pearson 0.985940). The mismatch is not a row-order or placeholder bug; likely cause is calibration/operating-point transfer on the available public slice.
- Bounded TTA safety probe: padded resize variant was rejected because it worsened both decision folds (fold0 FREUID/APCER 0.216168/0.301602; fold4 0.069585/0.115958). Center crop remained stable on fold0/fold4 but is already the frozen E017 full-OOF local-best candidate and does not constitute a new improvement beyond 0.034101.
- E019 no-training blend probe: fixed 95/5 logit/rank blends of local-best TTA with raw E005d or compact E014 did not beat the frozen local best. Best blend was local-best plus compact E014 logit 5%, FREUID 0.034220/APCER 0.059563, worse than 0.034101/0.059359. Rank blends were much worse.
- Runtime: report regeneration was approximately 43 seconds on CPU/OOF artifacts; no GPU inference was used.
- Tests/checks: `python -m compileall src scripts tests` passed; `python -m pytest tests/test_e017_tta_probe.py tests/test_e020_final_hardening.py -q --basetemp .pytest_tmp_e020_final -p no:cacheprovider` passed 9/9.
- Decision: preserve `E002_original_E005d_tta_center_crop_0p95` as best local OOF candidate, preserve raw E005d as best public candidate, reject padded TTA and E019 blends, and do not submit.
- Artifacts: `reports/E020_final_candidate_selection.md`, `reports/E020_public_local_mismatch_diagnostic.md`, `reports/E020_submission_validation.csv`, `reports/E017_tta_variant_safety_probe.md`, `reports/E019_checkpoint_logit_blend_probe.md`, `outputs/predictions/E020_final_candidate_hardening/summary.json`, `outputs/predictions/E020_final_candidate_hardening/candidate_oof_metrics.csv`, `outputs/predictions/E020_final_candidate_hardening/e019_blend_oof_metrics.csv`, `outputs/predictions/E020_final_candidate_hardening/e017_tta_variant_fold0_fold4_metrics.csv`.

## Previous Entry

- Run ID: R0046
- Date/time: 2026-07-02 13:23 +08:00
- Experiment: E017_tta_probe_full_oof_public_submission
- Summary: deterministic TTA on existing E002/E005d checkpoints produced the frozen best local OOF candidate `E002_original_E005d_tta_center_crop_0p95` with FREUID 0.034101, AUDET 0.007450, APCER@1% BPCER 0.059359, and AUC 0.992548. One justified Kaggle submission scored public LB 0.20039, so raw E005d remained the best public candidate at 0.16649. See canonical log row R0046 for full details.

## Earlier Entry

- Run ID: R0045
- Date/time: 2026-07-02 03:31 +08:00
- Experiment: E017_e005d_seed_bagging_probe_seed202_fold4_decision
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: uncapped fold4 safety/OOD training for the E005d seed-202 bagging probe plus corrected fold0/fold4 seed-bagging fusion diagnostic.
- Config: `configs/E017_e005d_seed_bagging_probe_seed202.yaml`.
- Command: `cmd /c "call C:\Users\Davon\miniconda3\Scripts\activate.bat visionstream && python -m freuid.train --config configs/E017_e005d_seed_bagging_probe_seed202.yaml --fold 4 --num-workers 4"`.
- Model: EfficientNetV2-S 384, E005d safe augmentation recipe, seed 202, TorchVision fallback from requested timm `efficientnet_v2_s`.
- Fold run: fold4 full validation rows, 13,365 rows.
- Best seed202 standalone fold4: epoch 3, FREUID 0.218837, AUDET 0.116740, APCER@1% BPCER 0.299776, AUC 0.883254.
- Comparator: original E005d seed42 fold4 FREUID 0.051265, APCER 0.089672, AUC 0.990511. Seed202 standalone is much worse on fold4.
- Corrected diagnostic: `scripts/e017_seed_bagging_diagnostic.py --folds 0 4`, using per-fold OOF files instead of the last overwritten combined OOF file.
- Main fold0/fold4 fusion candidate: `E002_E005d_seed42_seed202_per_fold_platt_average`, FREUID 0.114973 vs current fold0/fold4 anchor 0.109121, APCER 0.176575 vs 0.168934, AUC 0.956582 vs 0.959960.
- Fold0 behavior: main candidate improved current fold0 anchor FREUID 0.193249 to 0.184854 and APCER 0.266766 to 0.260246, recovering 114 anchor false negatives and introducing 79 new false negatives.
- Fold4 behavior: main candidate worsened current fold4 anchor FREUID 0.041910 to 0.054016 and APCER 0.073453 to 0.090977, recovering only 2 anchor false negatives and introducing 96 new false negatives.
- Runtime/GPU: fold4 training 4,769.76 seconds, peak GPU memory 3.946 GB.
- Tests/checks: `python -m compileall src scripts tests` passed; `python -m pytest tests/test_e017_seed_bagging.py -q --basetemp .pytest_tmp_e017_seed -p no:cacheprovider` passed 3/3 after the diagnostic was made dependency-light and per-fold-file aware.
- Decision: reject/deprioritize E017 seed bagging. The fold0 gain did not survive the fold4 safety gate and the combined fold0/fold4 candidate was worse than the current anchor. No full 5-fold OOF, public inference, submission generation, or Kaggle submission was run.
- Artifacts: `outputs/oof/E017_e005d_seed_bagging_probe_seed202_fold0_oof.csv`, `outputs/oof/E017_e005d_seed_bagging_probe_seed202_fold4_oof.csv`, `outputs/checkpoints/E017_e005d_seed_bagging_probe_seed202/E017_e005d_seed_bagging_probe_seed202_fold4_best.pt`, `outputs/predictions/E017_e005d_seed_bagging_probe_seed202/seed_bagging_metrics.csv`, `outputs/predictions/E017_e005d_seed_bagging_probe_seed202/seed_bagging_error_overlap.csv`, `reports/E017_e005d_seed_bagging_probe_seed202/seed_bagging_decision.md`, `reports/goal_mode_improvement_summary.md`.

## Previous Entry

- Run ID: R0044
- Date/time: 2026-07-02 02:06 +08:00
- Experiment: E017_e005d_seed_bagging_probe_seed202_fold0_decision
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: uncapped fold0 decision training for the E005d seed-202 bagging probe plus fold0 seed-bagging fusion diagnostic.
- Config: `configs/E017_e005d_seed_bagging_probe_seed202.yaml`.
- Command: `cmd /c "call C:\Users\Davon\miniconda3\Scripts\activate.bat visionstream && python -m freuid.train --config configs/E017_e005d_seed_bagging_probe_seed202.yaml --fold 0 --num-workers 4"`.
- Model: EfficientNetV2-S 384, E005d safe augmentation recipe, seed 202, TorchVision fallback from requested timm `efficientnet_v2_s`.
- Fold run: fold0 full validation rows, 13,369 rows.
- Best seed202 standalone fold0: epoch 2, FREUID 0.191268, AUDET 0.101238, APCER@1% BPCER 0.264903, AUC 0.898753.
- Comparator: original E005d seed42 fold0 FREUID 0.183787, APCER 0.252049, AUC 0.898178. Seed202 standalone is slightly worse on FREUID/APCER.
- Diagnostic: `scripts/e017_seed_bagging_diagnostic.py --folds 0`.
- Best fold0 seed-only bag: `E005d_seed42_seed202_per_fold_platt_average`, FREUID 0.170957, AUDET 0.089004, APCER 0.239382, AUC 0.910973.
- Main fold0 fusion candidate: `E002_E005d_seed42_seed202_per_fold_platt_average`, FREUID 0.184854 vs current fold0 anchor 0.193249, delta 0.008394, APCER 0.260246 vs 0.266766.
- False-negative movement for main fusion: baseline 1,432 false negatives; candidate 1,397; recovered 114 baseline false negatives and introduced 79 new false negatives.
- Runtime/GPU: 3,989.32 seconds, peak GPU memory 3.945 GB.
- Tests/checks: `python -m pytest tests/test_e017_seed_bagging.py -q --basetemp .pytest_tmp_e017_seed -p no:cacheprovider` passed 3/3 after replacing Pandas markdown rendering with a local dependency-free formatter.
- Decision: promote to fold4 safety/OOD gate. No full OOF, public inference, submission generation, or Kaggle submission was run.
- Artifacts: `outputs/oof/E017_e005d_seed_bagging_probe_seed202_fold0_oof.csv`, `outputs/checkpoints/E017_e005d_seed_bagging_probe_seed202/E017_e005d_seed_bagging_probe_seed202_fold0_best.pt`, `outputs/predictions/E017_e005d_seed_bagging_probe_seed202/seed_bagging_metrics.csv`, `outputs/predictions/E017_e005d_seed_bagging_probe_seed202/seed_bagging_error_overlap.csv`, `reports/E017_e005d_seed_bagging_probe_seed202/seed_bagging_decision.md`.

## Previous Entry

- Run ID: R0043
- Date/time: 2026-07-02 00:58 +08:00
- Experiment: E017_e005d_seed_bagging_probe_seed202_smoke
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: goal-mode setup, required improvement plan, seed-202 E005d config, seed-bagging diagnostic script/tests, and a tiny capped fold0 training smoke.
- Config: `configs/E017_e005d_seed_bagging_probe_seed202.yaml`.
- Command: `cmd /c "call C:\Users\Davon\miniconda3\Scripts\activate.bat visionstream && python -m freuid.train --config configs/E017_e005d_seed_bagging_probe_seed202.yaml --fold 0 --epochs 1 --max-train-batches 1 --max-valid-batches 1 --num-workers 0"`.
- Model: EfficientNetV2-S 384, E005d safe augmentation recipe, seed 202, TorchVision fallback from requested timm `efficientnet_v2_s`.
- Fold/sample: fold0, 1 train batch and 1 validation batch only; train rows available 55,983 and validation rows available 13,369.
- Smoke metrics: FREUID 1.000000, AUDET 0.436508, APCER@1% BPCER 1.000000, AUC 0.523810 on 16 capped validation rows. These are not model-quality metrics.
- Runtime/GPU: 8.18 seconds fold runtime, peak GPU memory 3.651 GB.
- Tests/checks: `python -m compileall src scripts tests` passed; `python -m pytest tests/test_e017_seed_bagging.py -q --basetemp .pytest_tmp_e017_seed -p no:cacheprovider` passed 3/3 after removing an accidental sklearn dependency from the new diagnostic.
- Decision: smoke passed; promote to uncapped fold0 decision training. No public inference, submission, full OOF, or Kaggle submission was run.
- Artifacts: `reports/goal_mode_improvement_plan.md`, `configs/E017_e005d_seed_bagging_probe_seed202.yaml`, `scripts/e017_seed_bagging_diagnostic.py`, `tests/test_e017_seed_bagging.py`, `outputs/checkpoints/E017_e005d_seed_bagging_probe_seed202/E017_e005d_seed_bagging_probe_seed202_fold0_best.pt`, `outputs/oof/E017_e005d_seed_bagging_probe_seed202_fold0_oof.csv`.

- Run ID: R0042
- Date/time: 2026-07-01
- Experiment: E013aL_fold4_localization_min_transform_validation
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: full fold4 validation scoring with the Sunlight/CueNet localization checkpoint and locked E013aL min-transform validation only.
- Checkpoint: `ICCV2025_DeepID_Localization_1st_Sunlight.pt`.
- Fold run: fold4 validation rows only, 13,365 rows, 0 score errors.
- Baseline comparator: E005d fold4 OOF, FREUID 0.051265, AUDET 0.009474, APCER@1% BPCER 0.089672, AUC 0.990511.
- Locked primary transform: `E005d + 0.20 * (1 - localization_map_min)`, implemented as `0.80 * rank(E005d_score) + 0.20 * minmax(1 - localization_map_min)`.
- Primary fold4 result: FREUID 0.069777, AUDET 0.011281, APCER@1% BPCER 0.121738, AUC 0.988703.
- Primary delta vs E005d: FREUID worsened by +0.018512 and APCER worsened by +0.032066.
- False-negative movement: E005d 481 false negatives; primary 653 false negatives; recovered 44 E005d false negatives but introduced 216 new false negatives.
- Sensitivity rows also worsened fold4: 0.15 weight FREUID 0.057770, 0.10 weight FREUID 0.054766, right-third secondary FREUID 0.053906.
- Runtime from per-row scorer timings: 9,780.09 seconds summed model/runtime, mean 731.77 ms/image.
- Decision: reject/deprioritize E013aL for promotion. The fold0 gain did not survive fold4.
- Artifacts: `outputs/predictions/E013aL_fold4_localization_min_transform_validation/fold4_scores.csv`, `reports/E013aL_fold4_localization_min_transform_validation/validation.md`, `reports/E013aL_fold4_localization_min_transform_validation/metrics.csv`, `reports/E013aL_fold4_localization_min_transform_validation/error_overlap.csv`.
- No neural training, fine-tuning, detection checkpoint full-fold scoring, public-test inference, submission generation, raw crop/image/mask export, or heatmap export was run.

## Previous Entry

- Run ID: R0041
- Date/time: 2026-06-30
- Experiment: E016_segment_border_source_probe
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: Stage 0 setup, Stage 1 document/border/source region audit, Stage 2 frozen E005d in-memory crop scoring, and Stage 4 fold0/fold4 fusion diagnostic.
- Anchor used: `anchor_B_if_available = 0.95 * E002_E005d_per_fold_platt_average + 0.05 * E014_best_fusion`.
- Folds run: fold0 and fold4 validation only.
- Document detection: connected edge components with `full_frame_edge_document` classification for dense full-frame document renders.
- Fallback rate: fold0 0.000000, fold4 0.000000.
- Mean document area ratio: fold0 1.000000, fold4 0.417721.
- Region types scored: document crop, top/bottom/left/right borders, four corners, center texture patch, and inner document without border.
- Frozen E005d crop scoring: fold0 13,369 images / 147,059 region rows / 2,469.45s / 0 errors; fold4 13,365 images / 147,015 region rows / 1,400.50s / 0 errors.
- Embeddings/anomaly probes: skipped because crop-score fusion was sufficient for the fold gate and region embeddings would be large.
- Best fold0 fusion: `anchor_0.85_doc_crop_score_rank_0.15`, FREUID 0.192288 vs anchor 0.193249, delta 0.000960, APCER 0.265835 vs 0.266766, recovered 7 anchor false negatives, introduced 2 new false negatives.
- Best fold4 fusion: `anchor_0.90_inner_doc_score_rank_0.10`, FREUID 0.040123 vs anchor 0.041910, delta 0.001787, APCER 0.070283 vs 0.073453, recovered 20 anchor false negatives, introduced 3 new false negatives.
- Decision: diagnostic only / reject for promotion. No fold improved by the required 0.005 FREUID gate; best crop signals remained highly correlated with the anchor.
- All-fold OOF: not run.
- Artifacts: `reports/E016_segment_border_source_probe/final_report.md`, `reports/E016_segment_border_source_probe/document_region_audit.md`, `reports/E016_segment_border_source_probe/fold0_fold4_decision.md`, `outputs/regions/E016_segment_border_source_probe/`, `outputs/predictions/E016_segment_border_source_probe/`.
- No neural training, fine-tuning, public-test inference, submission generation, raw crop/image/mask export, or heatmap export was run.

## Previous Entry

- Run ID: R0039
- Date/time: 2026-06-29
- Experiment: E015_field_aware_detector_sam_crop_embedding_probe_phase0_phase1
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: Stage 0 setup inventory and Stage 1 bounded detector/SAM smoke test only.
- Sample: 10 train validation images from fold0 and 10 train validation images from fold4.
- Selected text detector: classical text-density fallback because PaddleOCR/Paddle are not installed.
- Selected face/photo detector: layout/photo fallback boxes because no dedicated face detector package/weights are installed.
- SAM status: skipped because `segment_anything`/`mobile_sam` and weights are not available.
- Device inventory: CUDA available, NVIDIA GeForce RTX 3070 Ti Laptop GPU.
- Smoke result: 20/20 images produced region rows, 180 region rows total, 0 error rows.
- Region types emitted: `text_box` 60, `photo_fallback_box` 40, `document_panel_box` 20, `text_group_box` 20, `stamp_candidate_box` 20, `border_candidate_box` 20.
- Mean smoke runtime: 33.89 ms/image.
- No neural training, fine-tuning, detector training, SAM training, public-test inference, submission generation, raw crop export, raw mask export, raw image export, or heatmap export was run.
- Artifacts: `reports/E015_field_aware_detector_sam_crop_embedding_probe/setup_report.md`, `reports/E015_field_aware_detector_sam_crop_embedding_probe/smoke_test.md`, `outputs/fields/E015_field_aware_detector_sam_crop_embedding_probe/smoke_regions.csv`.
- Tests/checks: `python -m compileall src scripts tests` passed.
- Decision: Stage 1 completed as detector-only fallback smoke; later phases were not run per user instruction.

## Previous Entry

- Run ID: R0038
- Date/time: 2026-06-29
- Experiment: E014a_calibrated_fusion_diagnostic
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: experiment notes update for existing OOF-only follow-up diagnostic; no new inference, embedding extraction, training, public scoring, or submission generation was run.
- Parent experiment: `E014a_e005d_embedding_svm_knn_anomaly_probe`.
- Follow-up diagnostic: `E014a_calibrated_fusion_diagnostic`.
- Existing best baseline: `E002_E005d_per_fold_platt_average`, FREUID 0.038269, APCER@1% 0.066174, AUC 0.991353.
- Best fixed blend: `0.95 * E002_E005d_per_fold_platt_average + 0.05 * E014_best_fusion`, FREUID 0.038117, APCER@1% 0.065799, AUC 0.991254.
- Improvement is tiny: FREUID improves by 0.000152.
- `E005d_per_fold_platt + E014` did not improve.
- Fold-aware logistic meta-fusion was worse: FREUID 0.084516.
- Decision: reclassify E014a from diagnostic-only to tiny optional final-blend candidate.
- Freeze E014a. Do not tune SVM/kNN/anomaly methods further.
- Keep only the 5% `E014_best_fusion` blend as a possible final candidate.
- Main priority remains E013aL localization validation or final E002/E005d calibration/submission cleanup.
- Artifacts: `reports/E014a_calibrated_fusion_diagnostic/E014a_calibrated_fusion_diagnostic.md`, `reports/E014a_calibrated_fusion_diagnostic/fixed_weight_metrics.csv`, `reports/E014a_calibrated_fusion_diagnostic/meta_fusion_metrics.csv`.

## Earlier Entry

- Run ID: R0037
- Date/time: 2026-06-29
- Experiment: E014a_e005d_embedding_svm_knn_anomaly_probe
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Scope: frozen E005d checkpoint inference only, sklearn-style probes on fold-train embeddings only, no neural training/fine-tuning, no public-test inference, no submission generation, no checkpoint modification, and no raw image/crop/mask/heatmap export.
- Checkpoints discovered/used: all five `outputs/checkpoints/E005d_effv2s_384_e002_safe_aug_lr1e4/*_fold{0..4}_best.pt`.
- Embedding hook: TorchVision EfficientNetV2-S `features -> avgpool -> flatten`, before `classifier[1]`; embedding dimension 1280.
- Stage 1 folds 0 and 4 passed the promotion gate. Fold 0 best standalone `mahalanobis_pristine_pca64` FREUID 0.162459 vs raw E005d 0.183789. Fold 4 best standalone `knn_fraud_k50_l2_pca256_std` FREUID 0.017101 vs raw E005d 0.051264.
- All-fold OOF best standalone: `knn_pristine_distance_k20_raw_std`, FREUID 0.114516, APCER@1% 0.154633, AUC 0.929594.
- All-fold best E005d rank fusion: `E005d_rank0.80_knn_fraud_k50_l2_pca256_std_rank0.20`, FREUID 0.078753, APCER@1% 0.125055, AUC 0.972719.
- Comparison anchors remain better: E005d calibrated OOF FREUID 0.049603; E002+E005d fusion FREUID 0.038269.
- False-negative movement for best standalone: recovered 1,881 raw E005d false negatives, introduced 1 new false negative, false-negative overlap 4,537.
- Decision: keep E014a as diagnostic/error-mining signal only; do not add to the final ensemble yet.
- Artifacts: `outputs/embeddings/E014a_e005d_embedding_svm_knn_anomaly_probe/`, `outputs/predictions/E014a_e005d_embedding_svm_knn_anomaly_probe/oof_predictions.csv`, `reports/E014a_e005d_embedding_svm_knn_anomaly_probe/E014a_final_report.md`.

## Earlier Entry

- Run ID: R0036
- Date/time: 2026-06-28
- Experiment: E013_sunlight_sanity_direction_transform_overlap
- Git commit: not_available_not_git_repo
- Dataset path: `data`
- Commands: `scripts/e013_sanity_checks.py` over external official examples and existing 1,200-row fold0 probe score CSVs.
- Scope: no training, fine-tuning, public inference, submission generation, checkpoint modification, or raw visual exports.
- Sanity A: official external API-test pair passes for both checkpoints.
- Detection official pair: `pristine1.jpg` fraud score 0.059542 vs `tampered1.png` fraud score 0.999939.
- Localization official pair: `pristine1.jpg` fraud score 0.308150 vs `tampered1.png` fraud score 0.999913.
- Localization concentration sanity: tampered1 has nonzero concentrated map area and connected component; pristine1 has zero area above 0.5.
- Note: extra `pristine2/tampered2` files are inconsistent and are not used as the primary wrapper-direction check.
- Sanity B/C: top-feature flip/transform checks found `E005d + localization_map_min:one_minus_raw:0.20`.
- Result: fixed-probe FREUID improved from E005d-only 0.247769 to 0.229393; APCER@1% improved from 0.345661 to 0.325747; AUC improved from 0.884269 to 0.898638.
- Sanity D: best transform recovered 16 E005d false negatives and introduced 2 new false negatives; false-negative overlap 227.
- Decision: wrapper direction is not globally wrong; E013 is now a partial-use localization-transform candidate. Next justified step is full fold0 localization-only scoring if ~297 minutes runtime is acceptable.
- Diagnostic artifacts: `reports/E013_sanity_checks.md`, `reports/E013_external_example_scores.csv`, `reports/E013_direction_flip_probe.csv`, `reports/E013_score_transform_probe.csv`, `reports/E013_top_error_overlap.csv`, updated `reports/E013_sunlight_final_report.md`.

## Latest E000 Sanity Entry

- Run ID: R0013
- Date/time: 2026-06-24 00:04
- Experiment: E000_sanity_entrypoint_check
- Command: `python -m freuid.train --config configs/E000_sanity_convnext_tiny_384.yaml --force --max-train-batches 64 --max-valid-batches 64 --num-workers 0`
- GPU/runtime: NVIDIA GeForce RTX 3070 Ti Laptop GPU, peak allocated 3.252 GB, runtime 81.95s.
- Validation metrics: AuDET 0.457494, APCER@1%BPCER 0.988764, FREUID error score 0.977984.
- Outputs: checkpoint, validation metrics/report, OOF predictions, public-test predictions, and placeholder-safe submission were written under the configured E000 paths.
- Submission handling: 142,818 rows, 7,821 available public-test predictions, 134,997 private placeholders filled with 0.0.
- Tests/checks: artifact existence and submission integrity passed; `conda run -n visionstream python -m pytest tests --basetemp .pytest_tmp_check_e000 -p no:cacheprovider` passed 19/19 after an initial stale `.pytest_tmp` permission-lock failure.
- Deviations: used TorchVision ConvNeXt-Tiny because `timm` is not installed; used `weights=None` to avoid external pretrained downloads; used `--force` because YAML had `training.enabled: false`; limited train/validation to 64 batches each for plumbing.
- Decision: E000 plumbing passes; no tuning started.
- Next action: prepare E001 only after deciding the intended real split/checkpoint policy.

## Latest E001 Preparation Entry

- Run ID: R0014
- Date/time: 2026-06-24
- Experiment: E001_preparation
- Config: `configs/E001_convnext_tiny_384_typegkf_pretrained.yaml`
- Split: leave-one-type-out by exact `type`; all five validation folds contain both labels.
- Pipeline: reusable `freuid.train`, `freuid.validate`, `freuid.infer`, and `freuid.submit` entrypoints are available.
- Validation policy: every epoch computes validation loss, FREUID, AuDET, APCER@1%BPCER, and AUC secondary.
- Checkpoint policy: save best checkpoint per fold by lower FREUID, with APCER@1%BPCER as tie-break.
- Detailed reports: by-type, by-country, by-subtype, by-is_digital, worst-type, and threshold tables only for best and final epochs.
- Public-test policy: no public-test inference per epoch; run public inference only after fold training is complete.
- Checks: `visionstream` pytest passed 19/19 and `src/freuid/pipeline.py` compiled.
- Decision: preparation complete; per user follow-up, E001 training starts next and OOM/bugs should be fixed if encountered.

## Latest E001 Full Training Entry

- Run ID: R0015
- Date/time: 2026-06-24 05:25
- Experiment: E001_full_training
- Command: `cmd /c "call C:\Users\Davon\miniconda3\Scripts\activate.bat visionstream && python -m freuid.train --config configs/E001_convnext_tiny_384_typegkf_pretrained.yaml --all-folds --num-workers 4"`
- Split/model: five leave-one-type-out folds, ConvNeXt-Tiny 384, TorchVision ImageNet pretrained fallback because `timm` is unavailable.
- Fold results by best checkpoint:
  - fold0 epoch1: FREUID 0.390659, AuDET 0.245428, APCER@1%BPCER 0.489009, AUC 0.754572.
  - fold1 epoch1: FREUID 0.288011, AuDET 0.170234, APCER@1%BPCER 0.376509, AUC 0.829763.
  - fold2 epoch2: FREUID 0.016748, AuDET 0.001879, APCER@1%BPCER 0.031180, AUC 0.998114.
  - fold3 epoch1: FREUID 0.000671, AuDET 0.000223, APCER@1%BPCER 0.001119, AUC 0.999777.
  - fold4 epoch2: FREUID 0.401218, AuDET 0.252127, APCER@1%BPCER 0.500746, AUC 0.747870.
- Mean best-fold metrics: FREUID 0.219461, AuDET 0.133978, APCER@1%BPCER 0.279713, AUC secondary 0.866019.
- Runtime/GPU: total fold runtime 16144.27s; max peak allocated GPU memory 3.477 GB.
- Outputs: training summary, five best checkpoints, five final checkpoints, five OOF files, and best/final domain reports under configured E001 paths.
- Public-test policy: no public-test inference or submission was run for E001.
- Decision: E001 completed; pipeline is working for fold training, checkpointing, metrics, OOF, and reports.

## Latest E002 Activation Entry

- Run ID: R0016
- Date/time: 2026-06-24
- Experiment: E002_activation_check
- Config prepared: `configs/E002_effv2s_384_typegkf_pretrained.yaml`
- Pipeline prepared: TorchVision EfficientNetV2-S fallback, fold-averaged public inference via `--checkpoints`, and combined OOF aggregation.
- Stop condition: PowerShell `conda activate visionstream` did not activate the environment. Plain activation left `CONDA_DEFAULT_ENV=None` and `PYTHON=C:\Users\Davon\miniconda3\python.exe`; the Conda PowerShell hook failed because `Conda.psm1` cannot be loaded while running scripts are disabled.
- Decision: E002 training was not started to avoid running in the wrong environment.
- Next action: enable/repair PowerShell Conda activation for `visionstream`, or explicitly approve the previously working `cmd /c call activate.bat visionstream && ...` activation path for E002.

## Latest E002 Finalization Entry

- Run ID: R0017
- Date/time: 2026-06-24 19:17
- Experiment: E002_finalized
- Config: `configs/E002_effv2s_384_typegkf_pretrained.yaml`
- Model/split: EfficientNetV2-S 384, TorchVision ImageNet pretrained fallback, five leave-one-type-out folds.
- Training status: already complete; no retraining or tuning performed during finalization.
- Mean best-fold metrics: FREUID 0.082562, AuDET 0.034552, APCER@1%BPCER 0.121848, AUC secondary 0.965445.
- Best-fold metrics:
  - fold0 epoch2: FREUID 0.266756, AuDET 0.147168, APCER@1%BPCER 0.356930, AUC 0.852827.
  - fold1 epoch3: FREUID 0.082009, AuDET 0.007064, APCER@1%BPCER 0.146434, AUC 0.992936.
  - fold2 epoch1: FREUID 0.001965, AuDET 0.000211, APCER@1%BPCER 0.003712, AUC 0.999786.
  - fold3 epoch3: FREUID 0.000795, AuDET 0.000471, APCER@1%BPCER 0.001119, AUC 0.999529.
  - fold4 epoch1: FREUID 0.061284, AuDET 0.017845, APCER@1%BPCER 0.101044, AUC 0.982147.
- Combined OOF metrics: FREUID 0.232428, AuDET 0.090356, APCER@1%BPCER 0.336116, AUC 0.909644; global OOF threshold is affected by fold calibration and is not the checkpoint-selection metric.
- Reports: `reports/E002_summary.md`, `reports/E002_metrics.csv`, `reports/E002_per_fold_metrics.csv`, `reports/E002_per_type_metrics.csv`, `reports/E002_per_is_digital_metrics.csv`, `reports/E002_score_distribution.csv`, `reports/E002_top_false_positives.csv`, `reports/E002_top_false_negatives.csv`, `reports/E002_disagreement_vs_E001.csv`, `reports/E001_E002_comparison.md`.
- Public inference: fold-averaged five best checkpoints to `outputs/predictions/E002_effv2s_384_typegkf_pretrained/public_test_predictions.csv`.
- Submission: `outputs/submissions/E002_effv2s_384_typegkf_pretrained_public_stub.csv`; 142,818 rows, 7,821 available public-test predictions, 134,997 private placeholders filled with 0.0, sample order preserved, no NaN/inf, scores in [0,1].
- Public LB: 0.20259 from the submitted E002 placeholder-safe public submission.
- Tests: `cmd /c "call C:\Users\Davon\miniconda3\Scripts\activate.bat visionstream && python -m pytest tests --basetemp .pytest_tmp_e002_finalize -p no:cacheprovider"` passed 19/19.
- Decision: E002 is an `ENSEMBLE_CANDIDATE`; proceed to E003 next. Fold 0 remains the weakest E002 fold and should be reviewed in error analysis before relying on E002 alone.

## Latest E002C Calibration Entry

- Run ID: R0018
- Date/time: 2026-06-24 22:43
- Experiment: E002C_calibration_diagnostic
- Status: Done
- Config: `configs/E002_effv2s_384_typegkf_pretrained.yaml`
- Training status: no retraining; E002 checkpoints were not modified.
- Selection rule: combined OOF labels only; public LB was not used.
- Key public result: raw E002 public LB 0.20259; per-fold Platt calibrated public LB 0.20421.
- Decision: useful for local OOF/ensemble calibration, not useful for public LB.
- Baseline raw combined OOF: FREUID 0.232428, AuDET 0.090356, APCER@1%BPCER 0.336116, AUC 0.909644.
- OOF calibration results:
  - per-fold Platt scaling: FREUID 0.055562, AuDET 0.012933, APCER@1%BPCER 0.094660, AUC 0.987030. Selected.
  - per-fold logit z-score: FREUID 0.061716, AuDET 0.021428, APCER@1%BPCER 0.098818, AUC 0.978523.
  - per-fold rank normalization: FREUID 0.119124, AuDET 0.033342, APCER@1%BPCER 0.190922, AUC 0.966637.
  - isotonic regression: FREUID 0.229102, AuDET 0.080958, APCER@1%BPCER 0.336116, AUC 0.919042.
  - global Platt scaling: FREUID 0.232428, AuDET 0.090356, APCER@1%BPCER 0.336116, AUC 0.909644.
- Interpretation: fold calibration was a real local issue; raw fold outputs were not comparable across folds.
- Public interpretation: public LB changed from 0.20259 to 0.20421, essentially no improvement, so do not public-LB tune calibration.
- Likely public gap drivers: public slice domain mismatch, hard fraud types not captured by full-image EfficientNetV2, localized artifacts missed by 384 full-image resizing, public subset distribution unlike fold OOF, and public-LB small-sample noise.
- E002 role: best current full-image baseline, ensemble candidate, local calibrated OOF candidate, not public-LB competitive alone.
- Keep for later: `outputs/oof/E002_effv2s_384_typegkf_pretrained_oof.csv`, `reports/E002_calibration_metrics.csv`, `outputs/predictions/E002_effv2s_384_typegkf_pretrained/public_test_predictions_with_folds.csv`, `outputs/predictions/E002_effv2s_384_typegkf_pretrained/public_test_predictions_calibrated.csv`.
- Public inference utility change: `freuid.infer` now supports opt-in `--save-fold-columns`, `--device`, and inference-only `--batch-size`.
- Per-fold public predictions: `outputs/predictions/E002_effv2s_384_typegkf_pretrained/public_test_predictions_with_folds.csv`.
- Calibrated public predictions: `outputs/predictions/E002_effv2s_384_typegkf_pretrained/public_test_predictions_calibrated.csv`.
- Calibrated submission: `outputs/submissions/E002_effv2s_384_typegkf_pretrained_public_stub_calibrated.csv`.
- Submission validation: 142,818 rows, 7,821 available public-test predictions, 134,997 private placeholders filled with 0.0, sample order preserved, no NaN/inf, scores in [0,1].
- Reports: `reports/E002_calibration_diagnostic.md`, `reports/E002_calibration_metrics.csv`, `reports/E002_calibration_score_distribution.csv`.
- Tests: `cmd /c "call C:\Users\Davon\miniconda3\Scripts\activate.bat visionstream && python -m pytest tests --basetemp .pytest_tmp_e002_calibration_final2 -p no:cacheprovider"` passed 19/19.
- Next action: finish E003; keep per-fold Platt for local ensemble work, but do not keep uploading calibration variants.

## Latest E004a Letterbox CLS Entry

- Run ID: R0019
- Date/time: 2026-06-25
- Experiment: E004a_letterbox_cls_mlp
- Status: stopped early / failed
- Config: `configs/E004a_dinov2_vits14_frozen_518_letterbox_typegkf_mlp.yaml`
- Alias: `E004a_dinov2_vits14_frozen_518_letterbox_cls_mlp`
- Model: frozen DINOv2 ViT-S/14, 518px, letterbox, CLS pooling, MLP head.
- Failure signal: fold 0 reached FREUID 1.0 and APCER@1%BPCER 1.0, with AUC degraded to about 0.50 by epoch 2; fold 1 epoch 1 also produced FREUID 1.0.
- Decision: failed; do not use as an ensemble candidate.
- Console log: `outputs/logs/E004a_dinov2_vits14_frozen_518_letterbox_typegkf_mlp/E004a_dinov2_vits14_frozen_518_letterbox_typegkf_mlp_console_log.txt`.

## Latest E006 Fixed Multi-Crop Pilot Entry

- Run ID: R0020
- Date/time: 2026-06-25 18:33 +08:00
- Experiment: E006_fixed_multicrop_pilot
- Status: stopped after fold 0.
- Decision: reject/deprioritize current fixed late-fusion design.
- Reason:
  - fold 0 worse than E002.
  - final/full/crop components all weak.
  - final highly correlated with E002.
  - crops recover only 25 / 1916 E002 false negatives.
  - runtime too expensive for weak gain.
- Config: `configs/E006_fixed_multicrop_effv2s_384_letterbox_typegkf_latefusion.yaml`
- Split/model: leave-one-type-out fold0 only, EfficientNetV2-S 384 shared encoder, eight views, fixed late fusion.
- Views: `full`, `top_band`, `middle_band`, `bottom_band`, `upper_left`, `upper_right`, `text_density_patch`, `edge_density_patch`.
- Preprocessing: aspect-ratio-preserving letterbox with model-mean padding before normalization; no raw crop image exports.
- Aggregation: `0.50 * full + 0.25 * mean(crops) + 0.25 * max(crops)`.
- Backend/provenance: requested `timm` `efficientnet_v2_s`, but installed `timm` did not recognize that architecture; explicit fallback used TorchVision EfficientNetV2-S with `EfficientNet_V2_S_Weights.IMAGENET1K_V1`.
- Crop audit: `python scripts/audit_e006_crops.py --config configs\E006_fixed_multicrop_effv2s_384_letterbox_typegkf_latefusion.yaml`; 69,352 images, 554,816 view rows, exact configured view count true, dynamic fallback rate 0.0 for both dynamic selectors, no raw crop files written.
- Batch benchmark: batch size 2 kept; 16 rows in 3.44s, 4.651 rows/s, 3.713 GB peak. Batch size 4 used 7.135 GB and was slower at 3.054 rows/s.
- Fold0 pilot command: `python -m freuid.train --config configs\E006_fixed_multicrop_effv2s_384_letterbox_typegkf_latefusion.yaml --fold 0 --epochs 1 --num-workers 0`.
- Runtime/GPU: 10,192.68s total, 3.868 GB peak allocation.
- Fold0 metrics: FREUID 0.391374, AuDET 0.247617, APCER@1%BPCER 0.489009, AUC secondary 0.752382.
- E002 fold0 comparison: E002 remains better at FREUID 0.266756, APCER@1%BPCER 0.356930, AUC 0.852827.
- Disagreement check: E006/E002 fold0 score correlation 0.955962, mean absolute score delta 0.163221, p95 absolute delta 0.255396. At each model's 1% BPCER threshold, E006 recovered 25 E002 false negatives, while E002 recovered 734 E006 false negatives.
- View-effect diagnostic: final-vs-full score correlation 0.985811, final-vs-full logit correlation 0.979281, mean-crop-vs-full logit correlation 0.904739, max-crop-vs-full logit correlation 0.925535. Final late fusion flipped 17 rows where both E002 and full-only were correct into wrong final predictions, flipped 24 full-only-correct rows total, recovered 25 E002 false negatives, and recovered 6 full-only false negatives.
- Component metrics on fold0 overlap: E006 final FREUID/AUC 0.391374/0.752382; E006 full-only 0.392179/0.749524; E006 mean-crop-only 0.393427/0.748537; E006 max-crop-only 0.358148/0.787767; E002 fold0 overlap 0.266756/0.852827.
- Reports: `reports/E006_pilot_summary.md`, `reports/E006_view_effect_diagnostic.md`, `reports/E006_view_component_metrics.csv`, `reports/E006_view_component_correlations.csv`, `reports/E006_view_effect_counts.csv`, `reports/E006_cases_crops_flip_e002_full_correct_to_final_wrong.csv`, `reports/E006_cases_crops_flip_full_correct_to_final_wrong.csv`, `reports/E006_cases_crops_recover_e002_false_negatives.csv`, `reports/E006_cases_crops_recover_full_false_negatives.csv`, `reports/E006_metrics.csv`, `reports/E006_per_fold_metrics.csv`, `reports/E006_per_type_metrics.csv`, `reports/E006_per_is_digital_metrics.csv`, `reports/E006_score_distribution.csv`, `reports/E006_top_false_positives.csv`, `reports/E006_top_false_negatives.csv`, `reports/E006_view_logit_summary.csv`, `reports/E006_disagreement_vs_E002.csv`, `reports/E001_E002_E003_E006_comparison.md`.
- Artifacts: checkpoint `outputs/checkpoints/E006_fixed_multicrop_effv2s_384_letterbox_typegkf_latefusion/E006_fixed_multicrop_effv2s_384_letterbox_typegkf_latefusion_fold0_best.pt`; OOF `outputs/oof/E006_fixed_multicrop_effv2s_384_letterbox_typegkf_latefusion_fold0_oof.csv`.
- Tests: `cmd /c "call C:\Users\Davon\miniconda3\Scripts\activate.bat visionstream && python -m pytest tests --basetemp .pytest_tmp_e006 -p no:cacheprovider"` passed 23/23 earlier; diagnostic/finalizer scripts compiled and ran.
- Do not run folds 1-4 for this fixed late-fusion version. No public inference or submission was produced for E006.

## Latest E009a Residual Pilot Entry

- Run ID: R0021
- Date/time: 2026-06-25 23:24 +08:00
- Experiment: E009a_residual3ch_effv2s_384_letterbox_typegkf
- Status: stopped / failed pilot.
- Decision: reject residual-only EfficientNetV2-S branch.
- Reason:
  - epoch 3 FREUID 0.988239.
  - APCER@1% 0.994039.
  - AUC 0.434188.
  - training loss kept improving, validation failed.
  - stopped mid epoch 4; not worth resuming.
- Config: `configs/E009a_residual3ch_effv2s_384_letterbox_typegkf.yaml`
- Split/model: leave-one-type-out fold0 pilot, residual-only EfficientNetV2-S 384.
- Residual channels: `laplacian_abs`, `highpass_abs`, `jpeg_q75_absdiff`.
- Preprocessing: aspect-ratio-preserving letterbox with model-mean padding; residuals computed on the fly in memory only; no residual images exported.
- Backend/provenance: requested `timm` `efficientnet_v2_s`, but installed `timm` did not recognize that architecture; explicit fallback used TorchVision EfficientNetV2-S with `EfficientNet_V2_S_Weights.IMAGENET1K_V1`.
- Training command: `cmd /c "call C:\Users\Davon\miniconda3\Scripts\activate.bat visionstream && python -m freuid.train --config configs\E009a_residual3ch_effv2s_384_letterbox_typegkf.yaml --fold 0 --num-workers 4"`.
- Last completed validation: epoch 3, validation_loss 0.707471, FREUID 0.988239, AuDET 0.565812, APCER@1%BPCER 0.994039, AUC secondary 0.434188.
- Stop state: process stopped during epoch 4 at batch 2942/6998; no active Python/CUDA process remained.
- Artifacts: best checkpoint `outputs/checkpoints/E009a_residual3ch_effv2s_384_letterbox_typegkf/E009a_residual3ch_effv2s_384_letterbox_typegkf_fold0_best.pt`; console log `outputs/logs/E009a_residual3ch_effv2s_384_letterbox_typegkf/E009a_residual3ch_effv2s_384_letterbox_typegkf_fold0_console_log.txt`.
- Missing by design/failure state: no final checkpoint, no OOF, no public inference, no submission, no calibration, no final report, no comparison report.

## E005aR2_effv2s_384_capture_jpeg_aug_clean_lr1e4

Status: Done / Fusion Candidate

Result:
- 5-fold training completed before this finalization task; no training or checkpoint changes were performed here.
- Backend resolved to TorchVision EfficientNetV2-S with `EfficientNet_V2_S_Weights.IMAGENET1K_V1`; `fallback_used=true`.
- Preprocessing remained `direct_square_resize_no_padding`; training used E002 mild ColorJitter plus conservative capture/JPEG augmentation.
- Improved folds 0, 1, 2, and 3 vs E002 by best-fold FREUID.
- Degraded fold 4 vs E002: E005aR2 fold4 FREUID 0.189813 vs E002 fold4 FREUID 0.061284.
- Mean best-fold metrics: FREUID 0.085318, AuDET 0.027956, APCER@1%BPCER 0.130122, AUC 0.972037.
- Rebuilt stale E005aR2 combined OOF from the five per-fold OOF files; corrected combined rows to 69,352.
- E005aR2 raw combined OOF: FREUID 0.145849, AuDET 0.081158, APCER@1%BPCER 0.202031, AUC 0.918842.
- Fusion diagnostic completed against E002. Best OOF method was `per_fold_platt_average_0p5`: FREUID 0.040889, AuDET 0.008941, APCER@1%BPCER 0.070842, AUC 0.991056.
- Fold 4 diagnostic: E005aR2 created 1,050 new fold-4 false negatives vs E002; E002 alone remains best on fold 4.
- Public inference was run because OOF fusion improved raw E002 FREUID/APCER. One fusion submission was generated: `outputs/submissions/E002_E005aR2_per_fold_platt_average_public_stub.csv`.
- Fixed an inference-only merge bug in `freuid.infer` where auxiliary `logit` columns from multiple checkpoints caused duplicate-column merge failure; fold inference now merges only `id` and per-fold `score`.
- Tests: `cmd /c "call C:\Users\Davon\miniconda3\Scripts\activate.bat visionstream && python -m pytest tests --basetemp .pytest_tmp_e005ar2_finalize -p no:cacheprovider"` passed 28/28.

Decision:
- Standalone: do not replace E002 with E005aR2.
- Fusion: keep `E002_E005aR2_per_fold_platt_average` as the current OOF-selected fusion candidate.
- Public-stage anchor: E002 remains the best public-stage standalone anchor.
- Public caution: E005aR2 remains a local OOF/fusion candidate only. OOF fusion improved strongly, but public fusion worsened to 0.21030.
- Distribution diagnostic: public fusion globally lowers fraud scores versus E002, but does not collapse score spread.
- Main failure case: fold 4 / MOZAMBIQUE / DL.
- Follow-up: run E005d LR-only control on folds 0 and 4 before further augmentation-component ablations.

## E005d_effv2s_384_e002_safe_aug_lr1e4

Status: completed / LR-only control.

Purpose:
- Isolate whether E005aR2 behavior is driven by LR=1e-4 instead of capture/JPEG augmentation.
- Compare E002 exact recipe plus LR=1e-4 and safe ColorJitter only, without capture/JPEG augmentation.

Config:
- `configs/E005d_effv2s_384_e002_safe_aug_lr1e4.yaml`

Planned recipe:
- E002 exact full-image EfficientNetV2-S 384 pipeline.
- Preprocessing: `direct_square_resize_no_padding`, target size 384, no letterbox or padding.
- Training: LR 0.0001, epochs/max_epochs 6, early stopping patience 2.
- Augmentation: `safe_only: true`, E002 mild ColorJitter only.
- Capture/JPEG augmentation: disabled.

Result:
- All five folds completed.
- Best fold metrics:
  - fold 0: FREUID 0.183787, AuDET 0.101813, APCER@1%BPCER 0.252049, AUC 0.898178, best epoch 6.
  - fold 1: FREUID 0.063587, AuDET 0.017242, APCER@1%BPCER 0.105758, AUC 0.982758, best epoch 1.
  - fold 2: FREUID 0.000905, AuDET 0.000138, APCER@1%BPCER 0.001670, AUC 0.999860, best epoch 1.
  - fold 3: FREUID 0.001995, AuDET 0.001189, APCER@1%BPCER 0.002799, AUC 0.998811, best epoch 6.
  - fold 4: FREUID 0.051265, AuDET 0.009474, APCER@1%BPCER 0.089672, AUC 0.990511, best epoch 3.
- Mean best-fold metrics: FREUID 0.060308, AuDET 0.025971, APCER@1%BPCER 0.090390, AUC 0.974024.
- Rebuilt combined OOF from all five per-fold OOF files; rows corrected to 69,352.
- Combined OOF metrics: FREUID 0.161903, AuDET 0.086916, APCER@1%BPCER 0.225509, AUC 0.913084.
- Artifacts: `reports/E005d_full_result.md`, `reports/E005d_per_fold_metrics.csv`, `outputs/oof/E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv`, `outputs/runs/E005d_effv2s_384_e002_safe_aug_lr1e4/aggregate_oof_metrics.csv`.

Calibration/fusion follow-up:
- Diagnostic: `scripts/e005d_calibration_and_fusion_diagnostic.py`.
- Best E005d calibration: `per_fold_platt_scaling`.
- E005d calibrated combined OOF: FREUID 0.049603, AuDET 0.012171, APCER@1%BPCER 0.084302, AUC 0.987823.
- E005d calibrated beats E002 per-fold Platt on local combined OOF FREUID: 0.049603 vs 0.055562.
- E002 + E005d best OOF fusion: `per_fold_platt_average_0p5`, FREUID 0.038269, AuDET 0.008645, APCER@1%BPCER 0.066174, AUC 0.991353.
- Public inference was run for one E005d raw fold-averaged sanity stub only after the local calibration diagnostic cleared the E002 calibrated reference.
- Public artifacts: `outputs/predictions/E005d_effv2s_384_e002_safe_aug_lr1e4/public_test_predictions_with_folds.csv`, `outputs/predictions/E005d_effv2s_384_e002_safe_aug_lr1e4/public_test_predictions.csv`, `outputs/submissions/E005d_effv2s_384_e002_safe_aug_lr1e4_public_stub.csv`.
- Submission stub validation: 7,821 public-test IDs, 134,997 private placeholders filled with 0.0, 142,818 rows, sample order preserved by `freuid.submit`.

Public sanity submission:
- Submitted file: `outputs/submissions/E005d_effv2s_384_e002_safe_aug_lr1e4_public_stub.csv`.
- Kaggle status: complete.
- Public LB: 0.16649.

Decision:
- Promote E005d to the best local single-model anchor.
- Submit E005d standalone as one public sanity check only.
- Keep E002 + E005d per-fold Platt average as the best local fusion candidate.
- Next experiment: EfficientNetV2-S 512 using the E005d recipe, starting with folds 0 and 4.

## E005T_effv2s_timm_in21kftin1k_384_typegkf_safeaug_lr1e4

Status: stopped / rejected.

Purpose:
- Run the E005d safe-augmentation LR=1e-4 recipe with a valid native `timm` EfficientNetV2 checkpoint and no TorchVision fallback.
- Start with folds 0 and 4 because those are the decision folds.

Config:
- `configs/E005T_effv2s_timm_in21kftin1k_384_typegkf_safeaug_lr1e4.yaml`

Planned recipe:
- Preprocessing: `direct_square_resize_no_padding`, target size 384, no letterbox or padding.
- Augmentation: `safe_only: true`, E002 mild ColorJitter only.
- Capture/JPEG augmentation: disabled.
- Training: LR 0.0001, epochs/max_epochs 6, EMA enabled, same leave-one-type-out splits and FREUID/APCER/AuDET/AUC metrics.
- Batch/accumulation: batch size 8, grad accumulation 2, chosen for the larger M-size timm backbone while preserving effective batch 16.

Model/backend:
- `model.library: timm`
- `model.name: tf_efficientnetv2_m.in21k_ft_in1k`
- `model.allow_fallback: false`
- Note: the experiment id keeps the requested `effv2s` token, but the actual configured backbone is EfficientNetV2-M.

Decision:
- Reject / stop.
- Reason:
  - valid timm preprocessing after pipeline fix.
  - valid timm pretrained model.
  - fold 0 and fold 4 were both much worse than E002/E005d.
  - runtime was higher.
  - no reason to run remaining folds.
- No public inference, submission, calibration, or comparison report should be run for E005T.

## E011_effv2s_512_e002_safe_aug_lr1e4

Status: rejected / resolution ablation failed.

Purpose:
- Test whether increasing the E005d EfficientNetV2-S recipe from 384 to 512 improves decision folds 0 and 4.

Recipe:
- EfficientNetV2-S with TorchVision fallback.
- Preprocessing: `direct_square_resize_no_padding`, target size 512.
- Augmentation: E005d safe-only E002 mild ColorJitter; no capture/JPEG augmentation.
- Training: LR 0.0001, epochs/max_epochs 6, early stopping patience 2, EMA enabled, AMP enabled.
- Batch/accumulation: batch size 8, grad accumulation 2.

Model/backend:
- Requested `timm` `efficientnet_v2_s`.
- Resolved to TorchVision `efficientnet_v2_s`.
- Weights: `EfficientNet_V2_S_Weights.IMAGENET1K_V1`.
- `fallback_used=true`.

Decision-fold results:
- fold 0 best epoch 1: FREUID 0.328306, APCER@1%BPCER 0.422131, AUC 0.801889.
- fold 4 best epoch 2: FREUID 0.261672, APCER@1%BPCER 0.358315, AUC 0.869230.

Comparison vs E005d:
- E005d fold 0: FREUID 0.183787, APCER@1%BPCER 0.252049, AUC 0.898178.
- E005d fold 4: FREUID 0.051265, APCER@1%BPCER 0.089672, AUC 0.990511.
- E011 is materially worse on both decision folds and has higher runtime.

Decision:
- Reject/deprioritize E011.
- Do not run folds 1-3.
- Do not run public inference, submission, calibration, or comparison reports for E011.

## E012_convnext_small_384_e005d_recipe_lr1e4

Status: prepared / pending user-run.

Purpose:
- Test ConvNeXt-Small 384 as a stronger ConvNeXt-family backbone using the current E005d safe-augmentation LR=1e-4 recipe.

Config:
- `configs/E012_convnext_small_384_e005d_recipe_lr1e4.yaml`

Recipe:
- ConvNeXt-Small, target size 384.
- Preprocessing: `direct_square_resize_no_padding`; no letterbox or padding.
- Augmentation: safe-only E002 mild ColorJitter; no capture/JPEG augmentation.
- Training: LR 0.0001, epochs/max_epochs 6, early stopping patience 2, EMA enabled, AMP enabled.
- Batch/accumulation: batch size 8, grad accumulation 2.
- Run scope: decision folds 0 and 4 only.

Implementation note:
- Added TorchVision ConvNeXt-Small support to `src/freuid/pipeline.py` so E012 resolves as `convnext_small`, not ConvNeXt-Tiny.

Decision:
- No training command was run during preparation.
- User will run the fold 0 + fold 4 command manually.

## E002_E005d_E005aR2_submission_candidate_ensemble

Status: completed / submission-candidate shortlist.

Purpose:
- Build conservative public submission candidates from existing E002, E005d, and E005aR2 assets.
- Use OOF labels only for selection; do not tune on public LB.

Inputs:
- `outputs/oof/E002_effv2s_384_typegkf_pretrained_oof.csv`
- `outputs/oof/E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv`
- `outputs/oof/E005aR2_effv2s_384_capture_jpeg_aug_clean_lr1e4_oof.csv`
- Existing public fold prediction files for the same three experiments.

Method:
- Fit per-fold Platt calibration on each model's OOF fold.
- Apply matching fold Platt parameters to each public fold-score column.
- Test requested OOF candidates:
  - E005d standalone calibrated.
  - E002 + E005d calibrated fusion.
  - E002 + E005d + E005aR2 calibrated fusion.
  - E005d + E005aR2 calibrated fusion.
  - robust rank-normalized + Platt-calibrated blend.

OOF results:
- `E002_E005d_E005aR2_per_fold_platt_average`: FREUID 0.037987, APCER@1%BPCER 0.066446, AUC 0.992260.
- `E002_E005d_per_fold_platt_average`: FREUID 0.038269, APCER@1%BPCER 0.066174, AUC 0.991353.
- `E002_E005d_E005aR2_robust_rank_platt_blend`: FREUID 0.042768, APCER@1%BPCER 0.071115, AUC 0.987361.
- `E005d_E005aR2_per_fold_platt_average`: FREUID 0.044736, APCER@1%BPCER 0.077555, AUC 0.990502.
- `E005d_per_fold_platt`: FREUID 0.049603, APCER@1%BPCER 0.084302, AUC 0.987823.

Decision:
- Recommended submit set, capped at four:
  - `outputs/submissions/E002_E005d_per_fold_platt_average_submission_candidate_public_stub.csv`
  - `outputs/submissions/E002_E005d_E005aR2_per_fold_platt_average_submission_candidate_public_stub.csv`
  - `outputs/submissions/E005d_per_fold_platt_submission_candidate_public_stub.csv`
  - optional diversity candidate: `outputs/submissions/E002_E005d_E005aR2_robust_rank_platt_blend_submission_candidate_public_stub.csv`
- Do not submit `E005d_E005aR2_per_fold_platt_average_submission_candidate_public_stub.csv` unless there is a specific reason to test E005aR2 without E002; it lacks E002's fold-4 stabilizing behavior.

Artifacts:
- Report: `reports/E002_E005d_E005aR2_submission_candidates/submission_candidate_ensemble.md`
- Metrics: `reports/E002_E005d_E005aR2_submission_candidates/submission_candidate_oof_metrics.csv`
- Fold metrics: `reports/E002_E005d_E005aR2_submission_candidates/submission_candidate_fold_metrics.csv`
- Public score distributions: `reports/E002_E005d_E005aR2_submission_candidates/submission_candidate_public_score_distribution.csv`
- Submission validation: `reports/E002_E005d_E005aR2_submission_candidates/submission_candidate_submission_validation.csv`
- Per-fold Platt parameters: `reports/E002_E005d_E005aR2_submission_candidates/submission_candidate_per_fold_platt_params.json`

Checks:
- All generated stubs preserve sample order, contain 142,818 rows, include 7,821 public-test predictions, fill 134,997 private placeholders with 0.0, and keep scores finite in [0, 1].
- No Kaggle submission was performed.

Public LB follow-up:
- `E005d_per_fold_platt_submission_candidate_public_stub.csv`: 0.20242.
- `E005d_E005aR2_per_fold_platt_average_submission_candidate_public_stub.csv`: 0.20487.
- `E002_E005d_E005aR2_per_fold_platt_average_submission_candidate_public_stub.csv`: 0.20553.

Public-stage decision:
- Raw E005d public sanity remains the best public-stage standalone result at 0.16649.
- Per-fold Platt calibration is strong locally but transfers poorly to the public slice.
- Do not replace raw E005d with the calibrated E005d or calibrated fusion stubs.
- Do not keep submitting calibrated variants unless a new non-public-LB hypothesis explains the public mismatch.

## E015B_selective_sam3_rescoring_probe

Status: completed / rejected for promotion.

Purpose:
- Test whether SAM3 text-prompt field detections can selectively rescore difficult fold0/fold4 rows around the E002+E005d(+E014) anchor operating point.
- Avoid layout fallback detector boxes and use SAM3 as the proposal source for selected concept groups only.

Inputs:
- Anchor OOF assets:
  - `outputs/oof/E002_effv2s_384_typegkf_pretrained_oof.csv`
  - `outputs/oof/E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv`
  - `outputs/predictions/E014a_e005d_embedding_svm_knn_anomaly_probe/oof_predictions.csv`
- SAM3 model: `facebook/sam3` from the `sam3` conda environment.
- Folds: fold0 and fold4 validation rows only.

Method:
- Built `anchor_A = 0.5 * E002_per_fold_platt + 0.5 * E005d_per_fold_platt`.
- Built primary `anchor_B = 0.95 * anchor_A + 0.05 * E014_best_fusion`.
- Built label-free gates from per-fold 1% BPCER thresholds and E002/E005d rank disagreement.
- Primary G6 selected 3,348 rows before cap and was hard-capped to 2,000 rows for SAM3.
- SAM3 fast prompts only:
  - `face`, `headshot`, `signature`, `document title`, `logo`, `barcode`, `QR code`, `PDF417 barcode`, `guilloche pattern`.
- No raw images, crops, masks, heatmaps, visualizations, public-test inference, submissions, or neural training were produced.

SAM3 extraction:
- Images: 2,000.
- Raw boxes: 23,299.
- Selected boxes after filters/NMS/caps: 14,853.
- Feature rows: 2,000.
- Prompt errors: 0.
- Runtime after model load: 244.25 minutes.
- Note: the first full run used `conda run` with captured stdout, so live progress was buffered. The extractor was patched afterward to write `gated_sam3_progress.log` and accept `--prompt-batch-size` for future benchmarked runs.

Results:
- Fold0 baseline primary-anchor FREUID/APCER: 0.193249 / 0.266766.
- Fold0 best selective blend: `anchor_0.95_symbol_field_anomaly_0.05`, FREUID/APCER 0.190925 / 0.263227.
- Fold0 delta: +0.002324 FREUID improvement, below the +0.005 promotion threshold, with 2 new false negatives versus anchor.
- Fold4 baseline primary-anchor FREUID/APCER: 0.041910 / 0.073453.
- Fold4 best selective blend: `anchor_0.85_code_field_anomaly_0.15`, FREUID/APCER 0.039704 / 0.069351.
- Fold4 delta: +0.002206 FREUID improvement, below the +0.005 promotion threshold, with 12 new false negatives versus anchor.
- Fold-swap logistic field probe was run but was not viable; it introduced many false negatives on fold0.

Decision:
- Reject/deprioritize E015B as a promoted rescoring path.
- SAM3 field prompts are useful diagnostic/proposal signals, but the selective weak blends did not improve enough and introduced too many new false negatives.
- Do not run public inference or all-train SAM3 from this experiment.
- If revisited, benchmark batched SAM3 prompt extraction first and use the features for diagnostic error mining rather than immediate score fusion.

Artifacts:
- Setup report: `reports/E015B_selective_sam3_rescoring_probe/setup_report.md`
- Anchor summary: `reports/E015B_selective_sam3_rescoring_probe/anchor_summary.md`
- Gate summary: `reports/E015B_selective_sam3_rescoring_probe/gate_summary.md`
- SAM3 feature report: `reports/E015B_selective_sam3_rescoring_probe/gated_sam3_feature_report.md`
- Decision report: `reports/E015B_selective_sam3_rescoring_probe/selective_rescore_decision.md`
- Anchor scores: `outputs/predictions/E015B_selective_sam3_rescoring_probe/fold0_fold4_anchor_scores.csv`
- Gate manifest: `outputs/fields/E015B_selective_sam3_rescoring_probe/gated_manifest_fold0_fold4.csv`
- SAM3 numeric features: `outputs/fields/E015B_selective_sam3_rescoring_probe/gated_sam3_image_features.csv`
- Rescore scores: `outputs/predictions/E015B_selective_sam3_rescoring_probe/fold0_fold4_selective_rescore_scores.csv`

Checks:
- `python -m compileall src scripts tests` passed before the run.
- Focused tests for selective gating, SAM3 fast-prompt policy, and selective rescoring passed before the run; rerun after the progress-log patch was started and recorded separately.

## E018_low_bpcer_loss_probe

Status: completed / rejected at fold0 gate.

Purpose:
- Make the E005d training loss configurable without changing existing config behavior.
- Test whether low-BPCER-oriented BCE variants improve FREUID/APCER before any fold4 or all-fold promotion.

Implementation:
- Added loss support in `src/freuid/pipeline.py`:
  - `bce`: default `BCEWithLogitsLoss`, preserving legacy `training.loss: BCEWithLogitsLoss`.
  - `bce_pos_weight`: `BCEWithLogitsLoss(pos_weight=...)`; `pos_weight: auto` resolves from the training fold only.
  - `bce_focal_mix`: logits-stable BCE/focal mixture with configurable `focal_alpha`, `focal_gamma`, `focal_weight`, and `bce_weight`.
- Added focused tests in `tests/test_training_losses.py`.
- Added E005d-derived configs:
  - `configs/E018a_effv2s_384_safeaug_posweight_lr1e4.yaml`
  - `configs/E018b_effv2s_384_safeaug_focalmix_lr1e4.yaml`
- Added diagnostic/report script: `scripts/e018_low_bpcer_loss_diagnostic.py`.

Fold0 gate:
- Baseline E005d fold0: FREUID `0.183787`, AuDET `0.101813`, APCER `0.252049`, AUC `0.898178`.
- E018a `bce_pos_weight` best checkpoint epoch1: FREUID `0.299471`, AuDET `0.162546`, APCER `0.397914`, AUC `0.837448`.
- E018a epoch2 worsened to FREUID/APCER `0.321491` / `0.417660`; run was stopped after the failed gate.
- E018b `bce_focal_mix` best checkpoint epoch1: FREUID `0.271384`, AuDET `0.155091`, APCER `0.359538`, AUC `0.844904`.
- E018b epoch2 worsened to FREUID/APCER `0.301092` / `0.392325`; run was stopped after the failed gate.

Diagnostics:
- Score direction preserved: higher score means more fraudulent.
- E018a false-negative overlap vs E005d: recovered `64` baseline FNs, introduced `845` new FNs, candidate FNs `2,136` vs E005d `1,355`.
- E018b false-negative overlap vs E005d: recovered `125` baseline FNs, introduced `700` new FNs, candidate FNs `1,930` vs E005d `1,355`.
- Score distributions did not hard-collapse, but both variants moved the low-BPCER operating threshold and worsened APCER heavily.
- Full training runs were manually stopped after epoch2 gate failure; because they were interrupted they did not emit final `run_summary.json`. Smoke checks logged peak GPU memory `3.651 GB`; regenerated local validation prediction passes used about `0.272 GB` peak allocation and took `170.6s`/`178.9s`.

Decision:
- Reject E018 at fold0.
- Do not run fold4 or full 5-fold OOF.
- Do not run public inference or generate submissions.
- Freeze final E017/E020 candidates: local-best `E002_original_E005d_tta_center_crop_0p95` and public-best raw `E005d_effv2s_384_e002_safe_aug_lr1e4`.

Artifacts:
- `reports/E018_low_bpcer_loss_probe/fold0_decision.md`
- `reports/E018_low_bpcer_loss_probe/final_report.md`
- `reports/E018_low_bpcer_loss_probe/fold0_metrics.csv`
- `reports/E018_low_bpcer_loss_probe/fold0_score_distributions.csv`
- `reports/E018_low_bpcer_loss_probe/fold0_false_negative_overlap.csv`
- `reports/E018_low_bpcer_loss_probe/E018a_fold0_best_predictions.csv`
- `reports/E018_low_bpcer_loss_probe/E018b_fold0_best_predictions.csv`

Checks:
- Pre-run: `python -m compileall src scripts tests` passed.
- Pre-run focused tests: `tests/test_training_losses.py tests/test_pipeline_entrypoints.py` passed `18/18`.
- Final verification: `python -m compileall src scripts tests` passed; `python -m pytest tests/test_training_losses.py tests/test_pipeline_entrypoints.py -q` passed `18/18`.

## E020_final_candidate_hardening

Status: completed / final package freeze.

Scope:
- Finalization only.
- No training, fine-tuning, public inference, new submission generation, Kaggle submission, checkpoint modification, or public-LB tuning.
- Used existing OOF, public prediction, and submission CSV artifacts.

Candidate inventory:
- Candidate A `raw E005d_effv2s_384_e002_safe_aug_lr1e4`: public-safe fallback; local OOF FREUID/APCER/AUC `0.161903`/`0.225509`/`0.913084`; public LB `0.16649`.
- Candidate B `E002 + E005d + 0.05 * E014_best_fusion`: compact local candidate; local OOF FREUID/APCER/AUC `0.038117`/`0.065799`/`0.991254`; no public submission because no validated public E014 artifact exists.
- Candidate C `E002_original_E005d_tta_center_crop_0p95`: strongest local/OOD candidate; local OOF FREUID/APCER/AUC `0.034101`/`0.059359`/`0.992548`; public LB `0.20039`.

Validation:
- Candidate A and C submission stubs both pass final validation: `142,818` rows, sample order preserved, `7,821` public-test IDs filled, `134,997` private placeholders zero-filled, finite scores in `[0,1]`, and score direction documented as higher score = more fraudulent.
- Candidate B is intentionally marked missing/local-only, not regenerated.

Decision:
- Primary private-OOD/scientific final: Candidate C.
- Public-safe fallback: Candidate A.
- Compact local fallback/evidence point: Candidate B only.
- Public/local mismatch is not a submission-format or score-direction bug; likely calibration/operating-point transfer or domain mismatch.
- Stop modeling unless a packaging or reproducibility bug is found.

Artifacts:
- `reports/E020_final_candidate_hardening/candidate_inventory.md`
- `reports/E020_final_candidate_hardening/submission_validation.md`
- `reports/E020_final_candidate_hardening/local_oof_comparison.md`
- `reports/E020_final_candidate_hardening/public_local_mismatch_diagnostic.md`
- `reports/E020_final_candidate_hardening/final_candidate_selection.md`
- `reports/E020_final_candidate_hardening/reproducibility_checklist.md`
- `reports/E020_final_candidate_hardening/final_commands.md`
- `reports/E020_final_candidate_hardening/E020_final_summary.md`

Checks:
- `python -m compileall src scripts tests` passed.

## R0053 E022R Sunlight Fix Sweep

Status: rejected / stop Sunlight.

Tried the requested Sunlight fixes on bounded fold0 probes: smoother top5/top10/logsumexp pooling, spike control, multi-pool stat head, frozen-map heads, E005d hybrid, official Re-MTKD frozen probe, pseudo-mask constraints, hard-fraud oversampling, ranking/tail loss, last-stage unfreeze, and type-aware gate check.

Batch size was increased: 768px frozen extraction at batch 32 saturated the RTX 3070 near 7.8GB/8GB in `nvidia-smi`; 512px fine-tune batch 32 ran with about 5.22GB peak torch allocation. Pseudo-mask and last-stage probes used batch 16/24 because they add a frozen teacher or more trainable activations.

Key results:
- Frozen Sunlight 512px best map-only method: FREUID/APCER/AUC `0.894945`/`0.941748`/`0.531252`.
- Frozen E005d+Sunlight stat-head hybrid: `0.327773`/`0.407767`/`0.775811`, worse than E005d reference `0.180595`/`0.242718`/`0.891776`.
- Official Re-MTKD was worse: best map-only `0.981056`/`0.990291`/`0.385431`.
- Best fine-tuned Sunlight variant was logsumexp + hard-fraud oversampling + pseudo-mask: FREUID/APCER/AUC `0.833421`/`0.901961`/`0.547746`.
- E005d on the same 128 BENIN/DL valid rows: FREUID `0.143316`, AUC `0.915966`.
- Type-aware gating has no fold0 support: the capped validation rows are all BENIN/DL and Sunlight is much worse on that group.

Decision: do not continue Sunlight as a standalone model or auxiliary blend. Hard-fraud oversampling and pseudo-mask ideas may be worth transferring to the strong E005d/E017 model family, but Sunlight itself lacks the required fold0 ranking signal.

Artifacts:
- `reports/E022_sunlight_cuenet_weak_supervised_finetune/fix_probe/fix_sweep_summary.md`
- `reports/E022_sunlight_cuenet_weak_supervised_finetune/fix_probe/*_train512_valid256_side512_fix_probe_metrics.csv`
- `outputs/sunlight_finetune/E022_sunlight_cuenet_weak_supervised_finetune/fold0_E022R1_s512*/`

Checks:
- `python -m compileall src\freuid\external\sunlight_training.py scripts\sunlight_weak_finetune.py tests\test_sunlight_weak_training.py` passed.
- `python -m pytest tests/test_sunlight_weak_training.py tests/test_sunlight_cuenet.py -q` passed `13/13`.

## R0055 E024B Generalized PatchCore on E005d Feature Maps

Status: completed / cautious local diagnostic candidate.

Implemented Method B only: generalized/category-conditioned PatchCore over frozen E005d EfficientNetV2-S `model.features` patch maps from E024A. The root `model.py` was read as a reference for category names, per-category memory, global fallback, and robust pooling, but the repo implementation was split into focused modules and did not use the standalone dataset/model runner.

Category assignment:
- Deterministic from cached 8x8 patch-grid position because E024A caches intentionally do not contain RGB patch statistics.
- Categories: `text_like`, `photo_like`, `border_corner`, `background_texture`, `code_like`, `symbol_like`, and `other`.

Memory construction:
- Fold-local train split only.
- Genuine rows only.
- No validation IDs in memory.
- Global fallback memory capped at `100000` patches/fold.
- Full category banks balanced to `16666` patches for each nonempty category.

Key results:
- Smoke fold0/fold4 passed and promoted to full fold0/fold4.
- Full fold0 E017 anchor FREUID/APCER was `0.191315`/`0.266580`; best E024B standalone `gpc_top10pct_mean_distance` scored `0.151047`/`0.206595`, recovered `364` anchor false negatives, and introduced `42`.
- Full fold4 E017 anchor was `0.021553`/`0.038404`; best E024B standalone `gpc_max_distance` scored `0.014115`/`0.023490`, recovered `137` false negatives, and introduced `57`.
- Best fold4 fusion `anchor_plus_0.15_gpc_p99_distance_fold_rank` scored `0.017077`/`0.031134`, recovered `39` false negatives, and introduced `0`.
- Direct comparison vs E024A: fold0 was slightly weaker than E024A standalone `0.149418`/`0.204918`, but fold4 fixed the E024A collapse from `0.734260`/`0.841909` and `4310` new false negatives to `0.014115`/`0.023490`.
- Full 5-fold fixed best candidate was `anchor_plus_0.10_gpc_p99_distance_fold_rank`: FREUID/AuDET/APCER/AUC `0.033610`/`0.007399`/`0.058473`/`0.992599`, versus frozen E017 local best `0.034101`/`0.007450`/`0.059359`/`0.992548`.
- All-fold fixed candidate recovered `45` anchor false negatives and introduced `19`.
- Fold1 is the caveat: the fixed all-fold candidate worsened fold1, and the strict per-fold diagnostic verdict is `reject_or_deprioritize`.

Runtime/memory:
- Scoring averaged `13.89` ms/image fold0 and `15.28` ms/image fold4.
- Each full category-memory file is about `0.954 GB`.

Decision:
- Promote E024B only as a cautious local OOF diagnostic candidate.
- Do not run public inference or submission from E024B without resolving fold1 safety.
- No training, fine-tuning, public inference, submission generation, Kaggle submission, raw image/crop/mask/heatmap export, checkpoint modification, public-LB tuning, or validation leakage was run.

Artifacts:
- `reports/E024B_generalized_patchcore_e005d_features/fold0_fold1_fold2_fold3_fold4_decision.md`
- `reports/E024B_generalized_patchcore_e005d_features/comparison_vs_E024A.md`
- `reports/E024B_generalized_patchcore_e005d_features/allfold_combined_metrics.csv`
- `reports/E024B_generalized_patchcore_e005d_features/allfold_best_fixed_candidate_overlap.csv`
- `outputs/anomaly/E024B_generalized_patchcore_e005d_features/`
- `outputs/predictions/E024B_generalized_patchcore_e005d_features/`

Checks:
- `python -m compileall src scripts tests` passed.
- Focused PatchCore pytest passed `12/12`.

## R0056 E024B Fold1 Failure And Nested Blend Diagnostic

Status: completed / overfit local diagnostic.

Scope:
- Existing OOF predictions only.
- No feature extraction, training, fine-tuning, checkpoint modification, public inference, submission generation, Kaggle submission, raw image/crop/mask/heatmap export, public-LB tuning, or validation leakage.

Fold1 diagnosis:
- Fold1 E017 anchor FREUID/APCER/AUC: `0.025541`/`0.046905`/`0.996788`.
- The prior all-fold fixed `anchor_plus_0.10_gpc_p99_fold_rank` worsens fold1 to `0.027726`/`0.050591`/`0.996255`.
- Fold1 damage is primarily a global blend/operating-point issue. Standalone E024B components are unusable on fold1, and p99/max/top1/top5/robust rank blends all add fold1 false negatives as weight increases.
- Category distributions show `code_like` and `text_like` have the clearest fraud/genuine separation, while `photo_like`, `background_texture`, and `border_corner` have tiny p99 gaps and many EGYPT/DL genuine high-score outliers.
- Memory coverage is not the immediate failure: fold1 has `100000` global patches and `16666` selected patches for each nonempty category; `other=0` by design.
- Fold1 is EGYPT/DL with `15867` rows, `49.6%` positives, and `1.213 MP` images, compared with about `1.58 MP` on folds 0/2/3 and `0.63 MP` on fold4.

Safer fixed blends:
- Tested weights `0.03`, `0.05`, `0.07`, `0.10` and gates `p99_ge_0p50` plus `protect_anchor_low20_p99_ge_0p50`.
- Best fixed OOF was `anchor_plus_0.10_gpc_p99_fold_rank_p99_ge_0p50`: FREUID/AuDET/APCER/AUC `0.033497`/`0.007463`/`0.058200`/`0.992535`.
- This fixed candidate recovered `40` anchor false negatives and introduced `6` all-fold, but fold1 still worsened to FREUID/APCER `0.027235`/`0.049701` with `33` new false negatives.

Nested validation:
- Nested weight selection used folds != heldout and evaluated the held-out fold.
- Nested OOF FREUID/AuDET/APCER/AUC: `0.034316`/`0.007940`/`0.059325`/`0.992058`.
- Nested OOF does not beat frozen E017 FREUID `0.034101`.

Decision:
- Mark E024B as an overfit local diagnostic, not a final candidate.
- Do not generate public E024B predictions or submissions unless a fold1-safe variant is found and nested OOF beats E017.

Artifacts:
- `reports/E024B_generalized_patchcore_e005d_features/fold1_failure_diagnostic.md`
- `reports/E024B_generalized_patchcore_e005d_features/safe_blend_oof_diagnostic.md`
- `reports/E024B_generalized_patchcore_e005d_features/nested_blend_validation.md`
- `reports/E024B_generalized_patchcore_e005d_features/safe_blend_oof_metrics.csv`
- `reports/E024B_generalized_patchcore_e005d_features/nested_blend_summary.csv`

Checks:
- `python -m compileall scripts/e024b_fold1_diagnostic.py tests/test_e024b_fold1_diagnostic.py` passed.
- `python -m pytest tests/test_e024b_fold1_diagnostic.py -q` passed `3/3`.

## R0057 E024C Text/Code-Only PatchCore

Status: completed / promoted local OOF candidate; public stub generated in R0058.

Scope:
- Existing E024B category-level OOF predictions only.
- No feature extraction, training, fine-tuning, checkpoint modification, public inference, submission generation, Kaggle submission, raw image/crop/mask/heatmap export, public-LB tuning, or validation leakage.

Design:
- Used only `text_like_top5_distance` and `code_like_top5_distance`.
- Added derived `max(text_like, code_like)`.
- Excluded global `gpc_p99` and noisy `photo_like`, `background_texture`, `border_corner`, `symbol_like`, and `other` components.
- Candidate grid: weights `0.03` and `0.05`; components `text_like`, `code_like`, `text_code_max`; gates `none` and `text_or_code_rank >= 0.50`.

Nested validation:
- For each held-out fold, selected the best candidate on the other four folds and evaluated on the held-out fold.
- Every held-out fold selected the same candidate: `anchor_plus_0.05_text_code_max_fold_rank`.
- Nested OOF FREUID/AuDET/APCER/AUC: `0.032811`/`0.007075`/`0.057246`/`0.992923`.
- Frozen E017 reference: `0.034101`/`0.007450`/`0.059359`/`0.992548`.
- All-fold false negatives: anchor `1742`, E024C `1680`, recovered `66`, new `4`.

Promotion checks:
- Nested OOF beats E017: yes.
- Fold1 does not worsen: yes; fold1 improves from FREUID/APCER `0.025541`/`0.046905` to `0.016502`/`0.029872`, with `134` recovered false negatives and `0` new false negatives.
- Fold4 stays improved/neutral: yes; fold4 improves from `0.021553`/`0.038404` to `0.020000`/`0.036167`, with `12` recovered false negatives and `0` new false negatives.
- APCER does not worsen: yes; all-fold APCER improves, and no held-out fold APCER worsens.
- Note: fold2 FREUID worsens slightly from `0.000886` to `0.000964`, but APCER improves and no new false negatives are introduced.

Decision:
- Promote E024C as a local OOF candidate.
- Public E024C is tracked in R0058; generation and distribution sanity are now complete.

Artifacts:
- `reports/E024C_text_code_only_patchcore/E024C_text_code_only_patchcore_decision.md`
- `reports/E024C_text_code_only_patchcore/fixed_candidate_metrics.csv`
- `reports/E024C_text_code_only_patchcore/fixed_candidate_overlap.csv`
- `reports/E024C_text_code_only_patchcore/nested_selection.csv`
- `reports/E024C_text_code_only_patchcore/nested_summary.csv`

Checks:
- `python -m compileall scripts/e024c_text_code_only_patchcore.py tests/test_e024c_text_code_only_patchcore.py` passed.
- `python -m pytest tests/test_e024c_text_code_only_patchcore.py -q` passed `3/3`.

## R0058 E024C Public Text/Code PatchCore Stub

Status: completed / submitted / current public-best.

Scope:
- Public-test inference only from existing E005d fold checkpoints and existing E024B category memory banks.
- No training, fine-tuning, checkpoint modification, alternate-weight sweep, public-LB tuning, raw image/crop/mask/heatmap export, or workaround submission was run.

Design:
- Used the validated E024C candidate: `score = 0.95 * E017_public + 0.05 * mean_fold_rank(max(text_like_top5_distance, code_like_top5_distance))`.
- Anchor was `outputs/predictions/E017_tta_probe/E002_original_E005d_tta_center_crop_0p95_public_predictions.csv`, the E017 local-best public prediction file associated with public LB `0.20039`.
- Final blend used only `text_like` and `code_like`; global `gpc_p99` and noisy category components were excluded from the public score.

Public sanity:
- Submission stub: `outputs/submissions/E024C_text_code_patchcore_public_stub.csv`; `142818` rows, `7821` public rows, `134997` zero private placeholders, finite labels in `[0, 0.996592]`.
- E024C available-public score mean/std/min/p50/p99/max: `0.473049`/`0.457534`/`0.007107`/`0.261925`/`0.992546`/`0.996592`.
- Correlation with E017 public: Pearson `0.999863`, Spearman `0.914035`.
- Largest absolute shift versus E017 was `+0.038363`; high tail is compressed rather than creating new extreme high outliers.
- Report: `reports/E024C_text_code_only_patchcore/public_distribution_sanity.md`.

Submission:
- Prepared Kaggle message: `E024C text/code PatchCore; nested OOF 0.032811; fold1/fold4 improved; private-OOD candidate`.
- User reported Kaggle submission complete with public LB `0.16613`.
- This is slightly better than raw E005d public LB `0.16649`, and much better than E017 TTA `0.20039` and Candidate B `0.19769`.
- Decision: E024C is now the current public-best stub, while retaining private/OOD caution because the public gain over raw E005d is small.

Checks:
- `python -m compileall src scripts tests` passed.
- Focused PatchCore/E024C pytest passed `21/21`.
## R0069-R0074 E027A Hard-Tail Pairwise Residual Head

Status: completed; final decision reject_fold4_regression.

- Audit: required named guidance paths and visionstream environment were absent. Current equivalents and actual E005d/E017/E018/E024C/C2/E025A/B/E026 artifacts were read. Conda base (Python 3.12.9, Torch 2.7.1, TorchVision 0.22.1, CUDA) was used as the documented fallback.
- Cache: reused exact E014 E005d global pooled features and fold-specific logits; converted to float16 memmaps for folds 0/1/4 train/valid. No image inference or public rows were used. Float16 logit drift was zero; cached probabilities matched logits within 9e-8.
- Implementation: one zero-initialized Linear(1280,1), bounded by beta 0.5; ordinary BCE plus rank/anchor/sparse weights 0.25/0.10/0.01; margin 0.10; 25/25/50 deterministic sampler; 4,096 pair cap; fixed AdamW 1e-4/1e-4.
- Tests: repository compile passed. Focused/relevant suites passed 39/39 and additional metric/pipeline/checkpoint suites passed 29/29.
- Smoke: 2,048 train/2,048 valid, identity error 0, pools 52/103, 12,840 pairs, loss 0.000170777 to 0.000156468, residual abs mean/max 0.001014/0.002449, 3.59s, 0.0644 GiB peak.
- Fold0: FREUID/AuDET/APCER/AUC 0.183763/0.101755/0.252049/0.898223; raw FREUID 0.183787. Pools 1,601/2,398; runtime 238.44s.
- Fold1: 0.057790/0.016241/0.095971/0.983742 versus raw 0.063587/0.017242/0.105758/0.982758. Pools 1,601/2,148; residual max 0.247070; runtime 122.48s.
- Fold4: 0.051469/0.009478/0.090045/0.990505 versus raw 0.051265/0.009474/0.089672/0.990511. Pools 1,601/2,399; two new fold-threshold FNs exceeded the one-sample APCER tolerance; runtime 73.15s.
- Aggregate decision folds: E027A 0.224512/0.122400/0.305339/0.877592 FREUID/AuDET/APCER/AUC versus raw E005d 0.229142/0.122097/0.312920/0.877902, E026 0.224656/0.122167/0.305715/0.877820, and E024C 0.058758/0.017205/0.096941/0.982790.
- Ranking: train violations decreased only on fold1, were unchanged on folds0/4; held-out fold4 worsened. Fold1 hard genuine scores moved upward rather than downward. Aggregate residual mean/std/min/max 0.020196/0.045207/-0.072205/0.247070.
- Decision: reject_fold4_regression. E027B, folds2/3, full five-fold OOF, public inference, Kaggle submission, and public-LB tuning were not run.
- Reports: reports/E027A_e005d_hard_tail_pairwise_residual_head/.



## R0075-R0084 E027A2 Cross-Fitted Hard-Tail Pairwise Residual Head

Status: completed; final decision reject_no_crossfitted_hard_signal; E027 family stopped.

- Setup/environment: visionstream failed exactly with DirectoryNotACondaEnvironmentError for `%USERPROFILE%/miniconda3/envs/visionstream`. The verified E027A fallback was Conda base, Python 3.12.9, Torch 2.7.1+cu118, TorchVision 0.22.1+cu118, CUDA true, RTX 3070 Ti Laptop 8,192 MiB, driver 581.15. E027A tests passed 15/15 before use.
- OOF provenance: outputs/oof/E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv contains 69,352 unique canonical training IDs with stored score/logit/label/held-out fold. Duplicate, missing, label, and fold-manifest mismatches are all zero. Higher score means more fraud.
- Outer/source logic: for outer fold f, validation rows are source_fold f and outer training is source_fold != f. Cross-fitted OOF scores only select hard membership within source fold/class. Exact outer-fold cached features/base logits drive the residual head and all losses.
- Cache: exact E027A/E014 1,280-D pools and float32 outer logits reused via E027A2 manifests. No image extraction, nested EfficientNet, public row, public inference, or submission.
- Pools: top 5% genuine and bottom 10% fraud independently per source fold. Fold0 1,603/2,399; fold1 1,604/2,149; fold4 1,603/2,399. Country concentration fell sharply; sampler hard positions were uniform by source fold while keeping random 50% from complete outer training.
- Pretraining: E027A2 versus E027A violations/4096 were fold0 0/0, fold1 7/9, fold4 0/2; near-margin 0/0, 8/11, 0/2. Cross-fitting changed IDs but made pair supervision no harder.
- Implementation: exact E027A zero-init Linear(1280,1), beta 0.5, unweighted BCE + 0.25 rank + 0.10 anchor + 0.01 sparse, margin 0.10, AdamW 1e-4/1e-4, fixed early stopping, 25/25/50 batches, deterministic base-logit rank pairing with cyclic shifts and cap 4,096.
- Bugs fixed: fail-closed Pandas metadata label/fold suffix collision; Torch 2.7 compatibility by replacing unavailable torch.flatnonzero with torch.nonzero(...).flatten().
- Tests: python -m compileall src scripts tests passed. E027A2/E027A/E026/metrics/splits/pipeline pytest passed 83/83.
- Smoke: fold0 capped 2,048/2,048 for three epochs; identity 0; pools 53/104; pairs every step; loss 0.000185040 to 0.000148918; residual abs mean/max 0.001006/0.002155; 3.59s; 0.0662 GiB.
- Fold0: FREUID/AuDET/APCER/AUC 0.183760/0.101749/0.252049/0.898229; best epoch2; 0 train violations before/after; 78.88s.
- Fold1: 0.058240/0.016321/0.096733/0.983662; best epoch14; train 7 to 7 violations, held-out 3,261 to 3,253. Residual mean/std/min/max 0.083902/0.085128/-0.080688/0.348633; abs >0.05 fraction 0.545157; 202.60s.
- Fold4: 0.051367/0.009476/0.089858/0.990507; best epoch1; train 0 to 0, held-out 2,862 to 2,863. One new raw FN but within established one-sample tolerance; 64.70s.
- Aggregate: E027A2 FREUID/AuDET/APCER/AUC 0.225051/0.122665/0.306038/0.877326 versus raw E005d 0.229142/0.122097/0.312920/0.877902, E027A 0.224512/0.122400/0.305339/0.877592, E026 0.224656/0.122167/0.305715/0.877820, E024C 0.058758/0.017205/0.096941/0.982790.
- Error overlap: versus raw E005d, recovered 128 FNs and introduced 0 at decision threshold. Versus E027A, recovered 0 and introduced 13. Independent metric recomputation matched exactly.
- Decision: reject_no_crossfitted_hard_signal. Gate also failed consistent training/held-out ranking improvement, movement direction, easy-sample stability, and broad-residual checks. E027B and folds2/3/full OOF were not run. Public inference/submission were not run.
- Next: preserve E024C and proceed to the E012 ConvNeXt-Small decision-fold probe.

Commands:
- python scripts/e027a2_prepare_crossfitted_pools.py --folds 0 1 4
- python -m pytest tests/test_e027a2_crossfitted_hard_tail.py -q
- python scripts/e027a2_train_head.py --folds 0 --max-train-rows 2048 --max-valid-rows 2048 --max-epochs 3 --run-name E027A2_smoke --batch-size 256
- python scripts/e027a2_train_head.py --folds 0 1 4
- python scripts/e027a2_evaluate.py --mode decision --folds 0 1 4
- python -m compileall src scripts tests
- python -m pytest tests/test_e027a2_crossfitted_hard_tail.py tests/test_e027_hard_tail_pairwise.py tests/test_e026_patch_token_residual_mil.py tests/test_metrics.py tests/test_splits.py tests/test_pipeline_entrypoints.py -q

Artifacts: reports/E027A2_crossfitted_hard_tail_pairwise_residual_head/, outputs/features/E027A2_crossfitted_hard_tail_pairwise_residual_head/, outputs/checkpoints/E027A2_crossfitted_hard_tail_pairwise_residual_head/, outputs/predictions/E027A2_crossfitted_hard_tail_pairwise_residual_head/, outputs/oof/E027A2_crossfitted_hard_tail_pairwise_residual_head/.


## R0085-R0089 E012 ConvNeXt-Small 384 E005d-Recipe Probe

Status: completed; final decision `reject_fold0_regression`; E024C remains accepted.

- Environment: the requested `visionstream` directory was not a valid Conda environment (missing `conda-meta/history` and `python.exe`) and raised `DirectoryNotACondaEnvironmentError`. It was moved intact below `%USERPROFILE%/miniconda3/envs/` with a dated `.corrupt` suffix. A fresh named environment was created with Python 3.12.13; `where python` resolves the environment interpreter first. Torch 2.7.1+cu118, TorchVision 0.22.1+cu118, CUDA 11.8, timm 1.0.28, NumPy 2.5.0, pandas 3.0.3, PyYAML 6.0.3, pytest 9.0.3, SciPy 1.18.0, and scikit-learn 1.9.0 were installed. CUDA detected the NVIDIA GeForce RTX 3070 Ti Laptop GPU. Base Python was inspected but never used to execute E012.
- Audit/config: the requested E012 config was absent and was reconstructed from the complete prior fold0 `effective_config.yaml`. The generic similarly named config was rejected because it declares LR 2e-4 despite its lr1e4 filename. E012 is TorchVision ConvNeXt-Small, official ImageNet V1 weights, one fraud logit, 49,455,457 trainable parameters, direct-square bilinear 384 resize, ImageNet normalization, E005d-safe mild ColorJitter only, no capture/JPEG or residual input, BCE, AdamW 1e-4, batch 8, accumulation 2, EMA/AMP, max 6, patience 2, seed 42.
- Construction: real CUDA construction used `ConvNeXt_Small_Weights.IMAGENET1K_V1` with no fallback. Finite AMP forward, EMA initialization, and checkpoint round-trip passed. Construction peak memory was 0.689592 GiB; single forward 0.206177s. An E005d fold0 checkpoint one-row inference reproduced the official score with absolute error 8.59e-18.
- Tests: `python -m compileall -q src scripts tests` passed. E012 scoped pytest passed 11/11. Repository-wide pytest initially exposed missing SciPy/scikit-learn, then a Pandas 3 read-only index incompatibility in `random_stratified_split`; installing the established dependencies and using `to_numpy(copy=True)` repaired it. Final full suite passed 223/223 with one unrelated non-fatal sampler-array warning.
- Smoke: isolated fold0 smoke ran 2 train and 2 validation batches, batch 8/accumulation 2/effective 16, workers 0, AMP/EMA, no fallback. Train/validation loss 0.720071912/0.677818477 were finite; 16 validation rows were written. Runtime 7.633734s; peak GPU 2.881291 GiB. Smoke FREUID/AuDET/APCER/AUC 0.432143/0.158730/0.571429/0.809524 are plumbing-only.
- Exact fold0: complete historical run used workers 4 and the exact fixed recipe. Best epoch 2, completed epoch 4 by early stopping, runtime 5,720.6254s, peak GPU 3.648663 GiB. OOF has 13,369 unique manifest-aligned rows, finite/non-collapsed scores, correct higher-is-fraud direction, and independent metric agreement.
- Fold0 metrics: E012 FREUID/AuDET/APCER/AUC 0.390914505/0.245804502/0.489195231/0.754195498, threshold 0.238647461, 2,626 FN and 79 FP. Raw E005d was 0.183786975/0.101813407/0.252049180/0.898177861 with 1,353 FN and 80 FP. E001 ConvNeXt-Tiny was 0.390659311/0.245428058/0.489008942/0.754571779. E024C was 0.184776784/0.096332989/0.257451565/0.903642005.
- Other references: E017 FREUID/APCER 0.191315078/0.2665797; E026 0.183667411/0.251862891; E027A 0.183762692/0.252049180; E027A2 0.183760390/0.252049180. E012 recovered 12 raw-E005d FNs but introduced 1,285; versus E024C it recovered 13 FNs and introduced 1,257.
- Diversity: E012 correct/E024C wrong 87, E012 wrong/E024C correct 1,330, shared errors 1,375. E024C score correlation Pearson/Spearman 0.839478/0.624418; raw E005d 0.980811/0.557106; E001 0.992695/0.653619. The lower E024C correlation does not compensate for catastrophic standalone quality, so no blend was justified.
- Domain: fold0 validation is BENIN/DL and 13,368/13,369 rows are digital. Domain conclusions are therefore intentionally limited to this concentrated held-out slice.
- Stop decision: catastrophic fold0 failure activates the explicit fail-fast rule and overrides continued decision-fold execution. Fold1 and fold4 were not run; an existing fold4-best checkpoint lacks a run summary/final checkpoint/OOF and is excluded. Folds2/3, aggregate decision-fold scoring, full OOF, blends, public inference, submission generation, and Kaggle submission were not run.
- Final action: preserve E024C, stop ConvNeXt capacity scaling under this recipe, and prioritize orthogonal evidence only.

Commands:
- `conda create -n visionstream python=3.12 pip -y`
- `conda run -n visionstream python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118 --timeout 300 --retries 20`
- `conda install -n visionstream pandas pyyaml pytest scipy scikit-learn -y`
- `conda run -n visionstream python -m pip install timm --timeout 300 --retries 10`
- `conda run -n visionstream python scripts/e012_validate_setup.py`
- `conda run -n visionstream python -m compileall -q src scripts tests`
- `conda run -n visionstream python -m pytest tests/test_e012_convnext_small.py -q --basetemp .pytest_tmp_e012_scoped -p no:cacheprovider`
- `conda run -n visionstream python -m pytest tests -q --basetemp .pytest_tmp_e012 -p no:cacheprovider`
- `conda run -n visionstream python scripts/e012_smoke.py`
- `conda run -n visionstream python scripts/e012_evaluate.py`

Artifacts: `configs/E012_convnext_small_384_e005d_recipe_lr1e4.yaml`, `reports/E012_convnext_small_384_e005d_recipe_lr1e4/`, `outputs/runs/E012_convnext_small_384_e005d_recipe_lr1e4/`, `outputs/checkpoints/E012_convnext_small_384_e005d_recipe_lr1e4/`, `outputs/predictions/E012_convnext_small_384_e005d_recipe_lr1e4/`, and `outputs/oof/E012_convnext_small_384_e005d_recipe_lr1e4/`.

## R0090-R0096 E028A Localized Forensic/Frequency Anomaly Probe

Status: completed bounded diagnostic; final decision `reject_no_forensic_signal`; E024C remains accepted.

- Environment/setup: activated the repaired independent `visionstream` environment below `%USERPROFILE%/miniconda3/envs/`; Python 3.12.13, Torch 2.7.1+cu118, TorchVision 0.22.1+cu118, CUDA true, RTX 3070 Ti verified. The initial PowerShell command had a shell-quoting error, not an environment activation failure; the exact batch activation then passed and Conda base was never used. E028A was CPU-only after verification. The requested `AGENTS.md` and docs/03, docs/04, docs/06 filenames are absent; current repository equivalents and all required historical implementations/reports were audited.
- Features/cache: deterministic normalized-coordinate non-overlapping complete 8x8 grid; in-memory minimum-side-64 numeric resize; 55 float32 patch features (12 high-pass/noise, 5 JPEG boundary, 9 DCT/frequency, 15 Q75/Q90 recompression, 14 local controls). DCT uses fixed 32x32 luminance; each analysis image is recompressed once per quality, never saved. Cache schema is `ids`, `labels`, `fold`, `row_index`, metadata, `feature_names`, and `[N,64,55]` float32 `patch_features`, loadable with `allow_pickle=False`.
- Normalization/memory: fold-training genuine only; median/IQR, training p0.5/p99.5 clipping, constant-feature removal, finite fail-closed. Deterministic memory cap 20,000 patches/fold/family. Methods fixed to kNN-5, kNN-20, PCA-95%-max32 plus Ledoit-Wolf Mahalanobis, and nearest-memory. Exact E024 position categories were reused; primary score is top-5 mean of max(text_like, code_like).
- Tests: compile passed; focused E028A tests passed 20/20; relevant metrics/splits/JPEG/PatchCore/category/E024C tests passed 35/35. Assertions cover all 30 requested behaviors. Fixed object-string cache arrays, empty diagnostic-category NaNs, compact score pivoting, evaluator import path, missing optional tabulate dependency, constant-field correlation warnings, and aggregate categorical confounds.
- Smoke: 200 genuine train plus 200 validation images on each fold 0/1/4 completed with finite features and zero errors. Original single-worker extraction totaled 786.56s. After the required stable single-worker smoke, ordered four-process extraction reproduced identical cache byte sizes for fold0 and reduced that fold rerun from 291.51s to 89.70s. Smoke metrics remain diagnostic only.
- Bounded extraction: exactly 2,000 genuine training and 2,000 label-proportional validation rows per fold 0/1/4; 12,000 images and 768,000 patches. Fold train/valid runtimes in seconds: fold0 410.638/559.067, fold1 501.947/445.984, fold4 524.336/279.494; total 2,721.465s (45.358m). Cache bytes: 22,190,800; 17,185,227; 21,649,358; 20,225,802; 21,962,444; 18,585,566. No extraction errors. Four CPU workers; GPU use 0. Peak CPU RAM was not instrumented and is recorded as a deviation.
- Selected diagnostic only: `combined__knn_k20__text_code_max__top5_mean`. Fold0 FREUID/AuDET/APCER/AUC `0.837645303/0.584221554/0.899128269/0.415388825`; fold1 `0.424540108/0.200809352/0.550403226/0.798868628`; fold4 `0.904208649/0.431709723/0.947696139/0.567885051`. Aggregate bounded FREUID/AuDET/APCER/AUC `0.938748995/0.419938075/0.967667436/0.579916367`.
- Family-best aggregate AUCs: combined kNN-20 0.579916; high-pass PCA-Mahalanobis 0.570476; recompression kNN-20 0.545936; local-controls nearest-memory 0.540992; JPEG-boundary nearest-memory 0.518662; DCT PCA-Mahalanobis 0.503499. No standalone family is safe.
- Confounds/error overlap: selected aggregate country/type association ratio 0.983267, resolution Spearman 0.542353, JPEG-quality 0 (constant QF75 in these slices), bytes-per-megapixel 0.263176; fold4 bytes-per-megapixel 0.638093. E024C Pearson/Spearman aggregate 0.081763/-0.013949. E024C FN recoveries/new FNs by fold: fold0 32/570, fold1 5/522, fold4 0/740; aggregate 37/1,832.
- Decision: the predeclared confound cap, new-FN cap, and recovery ratio all failed; fold0 also reversed score direction. `reject_no_forensic_signal`. Fusion weights were not evaluated, full decision-fold extraction was not run, folds2/3 and full five-fold OOF were not run, E028B is not justified, and no public inference/submission/Kaggle action occurred.

Commands:
- `call %USERPROFILE%/miniconda3/Scripts/activate.bat visionstream` plus Python/Torch/CUDA verification
- `python -m compileall -q src scripts tests`
- `python -m pytest tests/test_e028a_forensic_features.py tests/test_e028a_anomaly_probe.py -q`
- relevant 35-test metric/split/JPEG/PatchCore/E024C pytest selection
- `python scripts/e028a_extract_features.py --stage smoke --folds 0 1 4 --force`
- `python scripts/e028a_score_folds.py --stage smoke --folds 0 1 4`
- `python scripts/e028a_evaluate.py --stage smoke`
- `python scripts/e028a_extract_features.py --stage bounded --folds 0 1 4 --workers 4 --force`
- `python scripts/e028a_score_folds.py --stage bounded --folds 0 1 4`
- `python scripts/e028a_evaluate.py --stage bounded`

Artifacts: `configs/E028A_localized_forensic_frequency_anomaly_probe.yaml`, `reports/E028A_localized_forensic_frequency_anomaly_probe/`, `outputs/features/E028A_localized_forensic_frequency_anomaly_probe/`, `outputs/anomaly/E028A_localized_forensic_frequency_anomaly_probe/`, `outputs/oof/E028A_localized_forensic_frequency_anomaly_probe/`, `outputs/predictions/E028A_localized_forensic_frequency_anomaly_probe/`, and `outputs/logs/E028A_localized_forensic_frequency_anomaly_probe/`.

## R0097 E029 Final E024C Reproducibility Freeze - Public Parity Blocked

Status: `STRICT_BEHAVIOR_FREEZE`; local package and verification complete;
decision `blocked_prediction_parity_failure`. No model, preprocessing, memory
value, rank rule, calibration, or blend behavior was changed.

- Selected method: `E024C_text_code_patchcore` =
  `0.95 * E017_anchor + 0.05 * mean_fold_rank(max(text_like, code_like))`.
  Nested OOF FREUID/AuDET/APCER/AUC are
  `0.03281090682004606/0.0070753891307253685/0.057246055814904384/0.9929226296537447`.
- Exact local package: 10 byte-copied checkpoints, 5 lossless text/code-only
  memories, and 1 trimmed calibration JSON; 16 assets and 1,669,510,714 bytes.
  Hash/schema verification and `torch.equal` memory round trips passed all
  folds.
- Submission evidence: Kaggle ref `54337521`,
  `E024C_text_code_patchcore_public_stub.csv`, submitted
  `2026-07-04 17:16:02.173000`, public score `0.16613`. The stub has 7,821
  selected public rows and 134,997 zero placeholders; it is not final private
  inference.
- Frozen behavior/input commit:
  `51c3595307cb1ab827c8934f5dbc77be55f786a3`; model-freeze manifest verifies 74
  files and 1,671,074,038 bytes. Git LFS retrieval and deep checks passed in a
  fresh clone.
- Development and clean-clone Docker builds passed. The final development
  image is
  `sha256:75e42030a1bfb7d6cd289048330ff01108e8c7294c6b9b3b8e51ef03e3b48b2f`
  (1,646,740,868 bytes). Offline, read-only, CPU, failure-path, confinement,
  synthetic determinism, and batch-size tests passed; repository tests were
  278 passed, 2 skipped.
- The full CPU Docker run wrote 7,821 valid public rows in 18,553.3 seconds.
  Against the selected frozen public artifact: max/mean absolute difference
  `0.023724760749184504`/`0.0006974270955201064`, p95
  `0.00381341092828702`, Pearson/Spearman
  `0.9999906160703589`/`0.9986281433169278`, 6,892 rows above `1e-5`, and
  non-identical ranks. This fails both the `1e-6` target and the exact-rank plus
  `<1e-5` fallback; the tolerance was not relaxed.
- The discrepancy is consistent with measured historical CUDA/autocast versus
  CPU numerics and their effect on full-cohort PatchCore ranks. Correcting it
  after freeze would require a behavior change, so no correction was made.
- The report PDF and merge/reply utilities were produced locally. Additional
  blockers remain: the GitHub remote is private, no tag/push was made, and
  checkpoint/genuine-memory redistribution permission is unresolved. A second
  full-public run was not created after desktop approval review rejected the
  launch; only the two independent synthetic outputs are byte-identical.

Commands run included asset/frozen-manifest verification, compile and pytest
suites, development and clean-clone Docker builds, synthetic standard and
strengthened runs, full-public validation, and frozen-reference comparison. No
Kaggle submission, discussion post, Git push, visibility change, or tag was
performed.

Artifacts: `assets/manifest.json`, `reproducibility/`,
`technical_report/freuid_technical_report.tex`,
`technical_report/references.bib`, `technical_report/freuid_technical_report.pdf`, `README.md`, and
`THIRD_PARTY_NOTICES.md`.
