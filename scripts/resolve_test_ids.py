from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


IMAGE_EXTENSIONS = (".jpeg", ".jpg", ".png")


def load_config(path: Path | None) -> dict:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def find_image_for_id(image_dir: Path, image_id: str) -> Path | None:
    for suffix in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    return None


def resolve_ids(sample_submission: Path, public_test_dir: Path) -> pd.DataFrame:
    sample_df = pd.read_csv(sample_submission)
    if list(sample_df.columns[:2]) != ["id", "label"]:
        raise ValueError(f"{sample_submission} must start with columns ['id', 'label']; got {list(sample_df.columns)}.")
    rows = []
    for image_id in sample_df["id"].astype(str):
        image_path = find_image_for_id(public_test_dir, image_id)
        if image_path is None:
            rows.append(
                {
                    "id": image_id,
                    "status": "unreleased_private_placeholder",
                    "image_path": "",
                    "resolved_path": "",
                }
            )
        else:
            rows.append(
                {
                    "id": image_id,
                    "status": "available_public_test",
                    "image_path": f"{public_test_dir.name}/{image_path.name}",
                    "resolved_path": str(image_path),
                }
            )
    return pd.DataFrame(rows)


def write_summary(resolution: pd.DataFrame, output_path: Path, sample_submission: Path, public_test_dir: Path) -> None:
    counts = resolution["status"].value_counts().to_dict()
    lines = [
        "# Test ID Resolution Summary",
        "",
        f"Sample submission: `{sample_submission}`",
        f"Public-test image directory: `{public_test_dir}`",
        "",
        f"- total_ids: {len(resolution)}",
        f"- available_public_test_ids: {int(counts.get('available_public_test', 0))}",
        f"- unreleased_private_placeholder_ids: {int(counts.get('unreleased_private_placeholder', 0))}",
        "",
        "Missing private-placeholder images are expected for current public-LB work and are not treated as public inference errors.",
        "Final/private submissions require real predictions after private images are released.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve sample-submission ids to local public-test images.")
    parser.add_argument("--config", default="configs/data_audit.yaml")
    parser.add_argument("--sample-submission", default=None)
    parser.add_argument("--public-test-dir", default=None)
    parser.add_argument("--output-csv", default="reports/test_id_resolution.csv")
    parser.add_argument("--summary-md", default="reports/test_id_resolution_summary.md")
    args = parser.parse_args()

    config = load_config(Path(args.config) if args.config else None)
    data_root = Path(config.get("data_root", "data"))
    sample_submission = Path(args.sample_submission or config.get("sample_submission", data_root / "sample_submission.csv"))
    public_test_dir = Path(args.public_test_dir or config.get("public_test_dir", data_root / "public_test"))
    output_csv = Path(args.output_csv)
    summary_md = Path(args.summary_md)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_md.parent.mkdir(parents=True, exist_ok=True)
    resolution = resolve_ids(sample_submission, public_test_dir)
    resolution.to_csv(output_csv, index=False)
    write_summary(resolution, summary_md, sample_submission, public_test_dir)

    counts = resolution["status"].value_counts().to_dict()
    print(f"wrote {output_csv}")
    print(f"wrote {summary_md}")
    print(f"available_public_test_ids={int(counts.get('available_public_test', 0))}")
    print(f"unreleased_private_placeholder_ids={int(counts.get('unreleased_private_placeholder', 0))}")


if __name__ == "__main__":
    main()

