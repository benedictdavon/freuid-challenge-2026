from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.embeddings.e014_probe import aggregate_allfold_reports, decide_fold0_fold4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E014a all-fold probe only after the decision gate passes.")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    decision = decide_fold0_fold4()
    if not decision["promote_to_all_fold_oof"]:
        raise SystemExit("Decision gate did not promote E014a; stopping before all-fold run.")
    for fold in [int(part) for part in args.folds.split(",") if part.strip()]:
        subprocess.check_call(
            [
                sys.executable,
                "scripts/e014_extract_e005d_embeddings.py",
                "--fold",
                str(fold),
                "--splits",
                "train,valid",
                "--batch-size",
                str(args.batch_size),
                "--num-workers",
                str(args.num_workers),
            ]
        )
        subprocess.check_call([sys.executable, "scripts/e014_embedding_probe.py", "--fold", str(fold)])
    print(aggregate_allfold_reports())
    print(f"All-fold E014a diagnostics are under {Path('reports') / 'E014a_e005d_embedding_svm_knn_anomaly_probe'}")


if __name__ == "__main__":
    main()
