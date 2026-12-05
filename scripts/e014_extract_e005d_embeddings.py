from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.embeddings.e005d_embeddings import (
    default_e005d_checkpoint_path,
    default_embedding_output_path,
    default_manifest_output_path,
    extract_embeddings_for_frame,
    load_e005d_fold_config,
    split_frame,
)
from freuid.pipeline import RunLogger


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen E005d penultimate embeddings.")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--splits", default="train,valid")
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    device = torch.device(args.device)
    config = load_e005d_fold_config(args.fold, Path(args.config) if args.config else None)
    checkpoint = Path(args.checkpoint) if args.checkpoint else default_e005d_checkpoint_path(args.fold)
    log_path = Path("outputs") / "logs" / "E014a_e005d_embedding_svm_knn_anomaly_probe" / f"fold{args.fold}_extract.log"
    logger = RunLogger(log_path)
    logger.info(f"checkpoint={checkpoint}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for split in [part.strip() for part in args.splits.split(",") if part.strip()]:
        output_path = default_embedding_output_path(args.fold, split)
        manifest_path = default_manifest_output_path(args.fold, split)
        if output_path.exists() and manifest_path.exists() and not args.force:
            logger.info(f"skip existing {split}: {output_path}")
            continue
        frame = split_frame(config, args.fold, split)
        summary = extract_embeddings_for_frame(
            config=config,
            checkpoint_path=checkpoint,
            frame=frame,
            fold=args.fold,
            split=split,
            output_path=output_path,
            manifest_path=manifest_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            logger=logger,
            amp=bool(config.get("training", {}).get("amp", True)),
        )
        logger.info(str(summary))
    if device.type == "cuda":
        logger.info(f"peak_gpu_memory_gb={torch.cuda.max_memory_allocated(device) / (1024**3):.3f}")
    logger.close()


if __name__ == "__main__":
    main()
