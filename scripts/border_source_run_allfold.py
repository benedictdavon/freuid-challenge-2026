from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


EXPERIMENT = "E016_segment_border_source_probe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guarded all-fold runner for E016 border/source probe.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Run all-fold even if fold0/fold4 decision did not promote.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    decision_path = Path("reports") / EXPERIMENT / "fold0_fold4_decision.json"
    if not decision_path.exists():
        raise FileNotFoundError(f"Missing gate decision: {decision_path}")
    payload = json.loads(decision_path.read_text(encoding="utf-8"))
    promote = bool(payload.get("decision", {}).get("promote_to_allfold", False))
    if not promote and not args.force:
        print("Fold0/fold4 gate did not promote; all-fold run skipped.", flush=True)
        return
    commands = [
        [sys.executable, "scripts/document_region_audit.py", "--folds", "0", "1", "2", "3", "4"],
        [sys.executable, "scripts/border_crop_score.py", "--folds", "0", "1", "2", "3", "4", "--batch-size", str(args.batch_size), "--num-workers", str(args.num_workers)],
        [sys.executable, "scripts/border_source_fusion_diagnostic.py", "--folds", "0", "1", "2", "3", "4"],
    ]
    for command in commands:
        print("running: " + " ".join(command), flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

