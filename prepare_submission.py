#!/usr/bin/env python3
"""Default filesystem entrypoint for the offline FREUID container."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Sequence

from freuid_repro.constants import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_SUBMISSION_PATH,
    METHOD_NAME,
)
from freuid_repro.inference import predict_labels as _predict_labels
from freuid_repro.inference import run_inference
from freuid_repro.validation import confine_output_path, write_submission_atomic


def predict_labels(
    image_paths: list[Path],
    *,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    batch_size: int | None = None,
    device: str | None = None,
) -> dict[str, float]:
    return _predict_labels(
        image_paths,
        assets_dir=assets_dir,
        batch_size=batch_size,
        device=device,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_SUBMISSION_PATH)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = os.environ.get("FREUID_OUTPUT_ROOT")
    if output_root:
        args.output = confine_output_path(args.output, output_root)
    started = time.perf_counter()
    inputs, predictions, resolved_device = run_inference(
        args.data_dir,
        assets_dir=args.assets_dir,
        batch_size=args.batch_size,
        device=args.device,
    )
    destination = write_submission_atomic(args.output, inputs, predictions)
    elapsed = time.perf_counter() - started
    print(
        f"{METHOD_NAME}: wrote {len(inputs)} rows to {destination} "
        f"using {resolved_device} in {elapsed:.1f}s"
    )
    return 0


def cli(argv: Sequence[str] | None = None) -> int:
    try:
        return main(argv)
    except Exception as exc:
        print(f"FREUID inference failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
