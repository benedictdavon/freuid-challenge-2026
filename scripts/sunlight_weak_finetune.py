from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.external.sunlight_training import DEFAULT_CHECKPOINT_NAME, SunlightRunConfig, run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one weak-supervised Sunlight/CueNet fine-tuning job.")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--scope", choices=["decoder_head", "last_stage_decoder"], default="decoder_head")
    parser.add_argument("--encoder-lr", type=float, default=None)
    parser.add_argument("--decoder-lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-rows", type=int, default=4000)
    parser.add_argument("--max-valid-rows", type=int, default=2000)
    parser.add_argument("--max-long-side", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--checkpoint-name", default=DEFAULT_CHECKPOINT_NAME)
    parser.add_argument("--run-kind", default="pilot")
    parser.add_argument("--pooling", default="top1_mean")
    parser.add_argument("--logsumexp-tau", type=float, default=1.0)
    parser.add_argument("--spike-penalty-weight", type=float, default=0.0)
    parser.add_argument("--ranking-loss-weight", type=float, default=0.0)
    parser.add_argument("--fraud-tail-loss-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin", type=float, default=1.0)
    parser.add_argument("--hard-fraud-oversample-factor", type=float, default=0.0)
    parser.add_argument("--hard-fraud-quantile", type=float, default=0.35)
    parser.add_argument("--hard-fraud-score-path", default="outputs/oof/E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv")
    parser.add_argument("--pseudo-mask-weight", type=float, default=0.0)
    parser.add_argument("--pseudo-mask-top-fraction", type=float, default=0.05)
    parser.add_argument("--pseudo-mask-min-prob", type=float, default=0.90)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SunlightRunConfig(
        fold=args.fold,
        lr=float(args.lr),
        scope=args.scope,
        epochs=int(args.epochs),
        max_train_rows=None if args.max_train_rows < 0 else int(args.max_train_rows),
        max_valid_rows=None if args.max_valid_rows < 0 else int(args.max_valid_rows),
        max_long_side=int(args.max_long_side),
        batch_size=int(args.batch_size),
        grad_accum_steps=int(args.grad_accum_steps),
        num_workers=int(args.num_workers),
        checkpoint_name=str(args.checkpoint_name),
        encoder_lr=args.encoder_lr,
        decoder_lr=args.decoder_lr,
        run_kind=str(args.run_kind),
        pooling=str(args.pooling),
        logsumexp_tau=float(args.logsumexp_tau),
        spike_penalty_weight=float(args.spike_penalty_weight),
        ranking_loss_weight=float(args.ranking_loss_weight),
        fraud_tail_loss_weight=float(args.fraud_tail_loss_weight),
        ranking_margin=float(args.ranking_margin),
        hard_fraud_oversample_factor=float(args.hard_fraud_oversample_factor),
        hard_fraud_quantile=float(args.hard_fraud_quantile),
        hard_fraud_score_path=str(args.hard_fraud_score_path),
        pseudo_mask_weight=float(args.pseudo_mask_weight),
        pseudo_mask_top_fraction=float(args.pseudo_mask_top_fraction),
        pseudo_mask_min_prob=float(args.pseudo_mask_min_prob),
    )
    summary = run_training(cfg, device=args.device)
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
