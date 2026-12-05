from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.embeddings.e014_probe import E014_EXPERIMENT_ID, evaluate_fold


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate E014a frozen E005d embedding probes for one fold.")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--embeddings-root", default=None)
    parser.add_argument("--report-dir", default=None)
    args = parser.parse_args()
    summary = evaluate_fold(
        args.fold,
        embeddings_root=Path(args.embeddings_root) if args.embeddings_root else None,
        report_dir=Path(args.report_dir) if args.report_dir else Path("reports") / E014_EXPERIMENT_ID,
    )
    print(summary)


if __name__ == "__main__":
    main()
