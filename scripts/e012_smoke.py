from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.pipeline import load_yaml, set_seed, train_one_fold


RUN_ID = "E012_convnext_small_384_e005d_recipe_lr1e4"
SMOKE_ID = f"{RUN_ID}_smoke_20260712"


def main() -> None:
    config_path = Path(f"configs/{RUN_ID}.yaml")
    config = copy.deepcopy(load_yaml(config_path))
    config["experiment"]["id"] = SMOKE_ID
    config["training"]["epochs"] = 1
    config["training"]["max_epochs"] = 1
    outputs = config["outputs"]
    outputs["run_dir"] = f"outputs/runs/{RUN_ID}/smoke_20260712"
    outputs["checkpoints_dir"] = f"outputs/checkpoints/{RUN_ID}/smoke_20260712"
    outputs["oof_predictions"] = f"outputs/oof/{RUN_ID}/smoke_20260712/fold{{fold}}_oof.csv"
    outputs["combined_oof_predictions"] = f"outputs/oof/{RUN_ID}/smoke_20260712/combined_oof.csv"
    outputs["predictions_dir"] = f"outputs/predictions/{RUN_ID}/smoke_20260712"
    outputs["log_dir"] = f"outputs/logs/{RUN_ID}/smoke_20260712"
    outputs["console_log"] = f"outputs/logs/{RUN_ID}/smoke_20260712/fold{{fold}}_console_log.txt"
    outputs["report_dir"] = f"reports/{RUN_ID}/smoke_20260712"
    outputs["validation_report"] = f"reports/{RUN_ID}/smoke_20260712/validation.md"
    args = argparse.Namespace(run_dir=None, log_file=None, batch_size=8, grad_accum_steps=2, epochs=1,
                              max_train_batches=2, max_valid_batches=2, num_workers=0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    set_seed(42)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    summary = train_one_fold(config, config_path, 0, args, device)
    report = Path(f"reports/{RUN_ID}/smoke_report.md")
    metrics = summary["best_metrics"]
    lines = [
        "# E012 ConvNeXt-Small Fold-0 Smoke Report", "",
        "Smoke metrics are plumbing-only and are not model-quality evidence.", "",
        f"- resolved model: {summary['model']['resolved_name']} ({summary['model']['weights_name']})",
        f"- fallback used: {summary['fallback_used']}",
        "- train/validation batches: 2 / 2",
        "- batch / accumulation / effective batch: 8 / 2 / 16",
        "- workers: 0; AMP: true; EMA: true",
        f"- finite train/validation loss: {metrics['train_loss']:.9g} / {metrics['validation_loss']:.9g}",
        f"- validation rows written: {metrics['valid_rows']}",
        f"- checkpoint: {summary['best_checkpoint']}",
        f"- OOF: {summary['oof_predictions']}",
        f"- runtime seconds: {summary['runtime_seconds']:.6f}",
        f"- peak GPU memory GiB: {summary['peak_gpu_memory_gb']:.6f}",
        "- score direction: higher means more fraudulent",
        "- public inference invoked: false",
        "- main E012 fold artifacts overwritten: false",
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

