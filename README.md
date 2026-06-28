# FREUID Challenge 2026

Training, validation, audit, and submission tooling for FREUID Challenge 2026 experiments.

## Commands

Run metric and split tests:

```powershell
python -m pytest tests
```

Run a dummy data smoke check against the included sample metadata:

```powershell
python scripts/smoke_dummy_data.py --config configs/dummy_smoke.yaml
```

Run the data audit after dataset paths are available:

```powershell
python scripts/audit_data.py --config configs/data_audit.yaml
```

The audit writes metadata summaries to `reports/data_audit.md` and
`outputs/audit/summary.json`. It does not copy or publish raw dataset images.

## License and External Resources

The source code is available under the Apache License 2.0. See `LICENSE` and
`NOTICE`.

Competition data, generated reports, predictions, checkpoints, and external
source trees are not stored in this repository.

Pretrained models, external resources, and checkpoint setup notes are listed in
`TECHNICAL_REPORT.md`.
