#!/usr/bin/env python
"""Deterministically generate the E029 repository freeze manifest.

Normal mode is intentionally strict: it requires a clean Git worktree, uses
the current ``HEAD`` SHA, and derives the UTC timestamp from that commit.  A
pre-commit manifest can be generated only with the explicit ``--bootstrap``
flag and an explicit UTC timestamp; its commit marker is rejected by the
normal verifier mode.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_assets import verify_manifest as verify_asset_manifest
from scripts.verify_frozen_manifest import (
    BOOTSTRAP_COMMIT,
    COMMIT_PATTERN,
    sha256_file,
    verify_frozen_manifest,
)


SCHEMA_VERSION = 1
SELECTED_METHOD = "E024C_text_code_patchcore"
DEFAULT_PACKAGE_ID = "E029_final_e024c_reproducibility_freeze"

RUNTIME_SOURCE_FILES = (
    "prepare_submission.py",
    "freuid_repro/__init__.py",
    "freuid_repro/constants.py",
    "freuid_repro/image_io.py",
    "freuid_repro/preprocessing.py",
    "freuid_repro/models.py",
    "freuid_repro/e017_anchor.py",
    "freuid_repro/patch_features.py",
    "freuid_repro/patchcore.py",
    "freuid_repro/ranking.py",
    "freuid_repro/e024c.py",
    "freuid_repro/inference.py",
    "freuid_repro/validation.py",
)

LINEAGE_SOURCE_FILES = (
    "scripts/e017_tta_probe.py",
    "scripts/e024b_fold1_diagnostic.py",
    "scripts/generalized_patchcore_memory_build.py",
    "scripts/generalized_patchcore_score_folds.py",
    "scripts/e024c_text_code_only_patchcore.py",
    "scripts/e024c_public_inference.py",
    "src/freuid/pipeline.py",
    "src/freuid/anomaly/__init__.py",
    "src/freuid/anomaly/patch_features.py",
    "src/freuid/anomaly/patchcore_categories.py",
    "src/freuid/anomaly/patchcore_category_memory.py",
    "src/freuid/anomaly/patchcore_category_scoring.py",
    "src/freuid/anomaly/patchcore_fusion.py",
    "src/freuid/anomaly/patchcore_memory.py",
    "src/freuid/anomaly/patchcore_scoring.py",
    "src/freuid/embeddings/__init__.py",
    "src/freuid/embeddings/e005d_embeddings.py",
    "src/freuid/embeddings/e014_probe.py",
    "src/freuid/fields/__init__.py",
    "src/freuid/fields/selective_anchor.py",
)

REPRO_TOOL_FILES = (
    "scripts/__init__.py",
    "scripts/package_repro_assets.py",
    "scripts/verify_assets.py",
    "scripts/verify_frozen_manifest.py",
    "scripts/verify_patchcore_reduction.py",
    "scripts/reproduce_public_predictions.py",
    "scripts/merge_private_predictions.py",
    "scripts/validate_submission.py",
)

# Documentation rendering and manifest generation are post-freeze attestation
# tools. They cannot affect container scoring and must remain editable after the
# model/input commit is pinned; admitting either would make the attestation
# self-referential and would incorrectly reject documentation-only updates.

REPRO_TEST_FILES = (
    "tests/test_repro_contract.py",
    "tests/test_repro_assets.py",
    "tests/test_repro_ranking_patchcore.py",
    "tests/test_repro_merge.py",
    "tests/test_repro_inference.py",
    "tests/test_offline_docker.py",
)

CONFIG_FILES = (
    "configs/efficientnetv2s_384_full_image.yaml",
    "configs/efficientnetv2s_384_safe_aug_lr1e4.yaml",
)

INFRASTRUCTURE_FILES = (
    "Dockerfile",
    "requirements.lock",
    ".github/workflows/reproducibility.yml",
)

DEFAULT_PUBLIC_PREDICTION = (
    "outputs/predictions/E024C_text_code_only_patchcore/"
    "E024C_text_code_patchcore_public_predictions.csv"
)
DEFAULT_SELECTED_SUBMISSION = (
    "outputs/submissions/E024C_text_code_patchcore_public_stub.csv"
)


class FrozenManifestGenerationError(RuntimeError):
    """Raised when a deterministic, complete manifest cannot be generated."""


def _relative_file(root: Path, value: str | Path, *, label: str) -> tuple[Path, str]:
    path = Path(value)
    candidate = path if path.is_absolute() else root / path
    resolved_root = root.resolve()
    resolved = candidate.resolve()
    try:
        relative = resolved.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise FrozenManifestGenerationError(f"{label} must be inside the repository: {value}") from exc
    if not resolved.is_file() or resolved.is_symlink():
        raise FrozenManifestGenerationError(f"{label} is missing or symlinked: {relative}")
    return resolved, relative


def _file_record(root: Path, relative: str, role: str) -> dict[str, Any]:
    path, normalized = _relative_file(root, relative, label=role)
    return {
        "path": normalized,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "role": role,
    }


def _group_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": str(record["path"]),
        "sha256": str(record["sha256"]),
        "size_bytes": int(record["size_bytes"]),
    }


def _reference_record(
    root: Path,
    value: str | Path,
    *,
    kind: str,
    existing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    candidate = Path(value)
    path = candidate if candidate.is_absolute() else root / candidate
    try:
        relative = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise FrozenManifestGenerationError(f"{kind} must be inside the repository: {value}") from exc
    if path.is_file() and not path.is_symlink():
        digest = sha256_file(path)
        size_bytes = path.stat().st_size
    else:
        if existing is None or existing.get("distributed") is not False:
            raise FrozenManifestGenerationError(
                f"{kind} is absent and no authenticated reference record can be reused: {relative}"
            )
        if existing.get("source_path") != relative:
            raise FrozenManifestGenerationError(
                f"{kind} source path disagrees with the existing reference record"
            )
        digest = str(existing.get("sha256", "")).lower()
        if (
            len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or len(set(digest)) == 1
        ):
            raise FrozenManifestGenerationError(f"{kind} existing reference hash is invalid")
        size_bytes = existing.get("size_bytes")
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes <= 0:
            raise FrozenManifestGenerationError(f"{kind} existing reference size is invalid")
    return {
        "distributed": False,
        "source_path": relative,
        "sha256": digest,
        "size_bytes": size_bytes,
        "role": kind,
        "reason": "Competition prediction artifact authenticated as provenance but not redistributed.",
    }


def _git(root: Path, arguments: Sequence[str]) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FrozenManifestGenerationError(f"Cannot execute Git: {exc}") from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise FrozenManifestGenerationError(f"Git {' '.join(arguments)} failed: {detail}")
    return completed.stdout.strip()


def _canonical_utc_timestamp(value: str) -> str:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise FrozenManifestGenerationError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise FrozenManifestGenerationError("Manifest timestamp must include an explicit UTC offset")
    return parsed.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _resolve_git_identity(
    root: Path,
    *,
    bootstrap: bool,
    utc_timestamp: str | None,
    recorded_commit: str | None,
    refresh_commit: bool,
) -> tuple[str, str]:
    if bootstrap:
        if utc_timestamp is None:
            raise FrozenManifestGenerationError(
                "--bootstrap requires --utc-timestamp so repeated generation is deterministic"
            )
        return BOOTSTRAP_COMMIT, _canonical_utc_timestamp(utc_timestamp)

    dirty = _git(root, ["status", "--porcelain", "--untracked-files=all"])
    if dirty:
        sample = " | ".join(dirty.splitlines()[:5])
        raise FrozenManifestGenerationError(
            f"Normal manifest generation requires a clean worktree; sample changes: {sample}"
        )
    head_sha = _git(root, ["rev-parse", "--verify", "HEAD"]).lower()
    if COMMIT_PATTERN.fullmatch(head_sha) is None:
        raise FrozenManifestGenerationError(f"Git returned an invalid HEAD SHA: {head_sha!r}")
    commit_sha = head_sha
    if not refresh_commit and recorded_commit is not None:
        candidate = recorded_commit.lower()
        if COMMIT_PATTERN.fullmatch(candidate) is not None:
            _git(root, ["cat-file", "-e", f"{candidate}^{{commit}}"])
            try:
                _git(root, ["merge-base", "--is-ancestor", candidate, head_sha])
            except FrozenManifestGenerationError as exc:
                raise FrozenManifestGenerationError(
                    "Recorded freeze-input commit is not an ancestor of HEAD; "
                    "use --refresh-commit only after auditing the new freeze inputs"
                ) from exc
            commit_sha = candidate
    if utc_timestamp is None:
        utc_timestamp = _git(root, ["show", "-s", "--format=%cI", commit_sha])
    return commit_sha, _canonical_utc_timestamp(utc_timestamp)


def _asset_records(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    asset_manifest_path = root / "assets" / "manifest.json"
    verify_asset_manifest(asset_manifest_path, asset_root=root / "assets", deep=True)
    try:
        payload = json.loads(asset_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenManifestGenerationError(f"Cannot read verified asset manifest: {exc}") from exc
    raw_assets = payload.get("assets")
    if not isinstance(raw_assets, list):
        raise FrozenManifestGenerationError("Verified asset manifest has no assets list")

    files: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    memories: list[dict[str, Any]] = []
    for raw in raw_assets:
        if not isinstance(raw, Mapping):
            raise FrozenManifestGenerationError("Asset manifest record is not an object")
        asset_relative = str(raw.get("path", ""))
        kind = str(raw.get("kind", ""))
        record = _file_record(root, f"assets/{asset_relative}", f"frozen_{kind}")
        if record["sha256"] != str(raw.get("sha256", "")).lower():
            raise FrozenManifestGenerationError(f"Asset hash changed after verification: {asset_relative}")
        if int(record["size_bytes"]) != int(raw.get("size_bytes", -1)):
            raise FrozenManifestGenerationError(f"Asset size changed after verification: {asset_relative}")
        files.append(record)
        if kind == "checkpoint":
            checkpoints.append(_group_record(record))
        elif kind == "text_code_memory":
            memories.append(_group_record(record))
        elif kind != "calibration":
            raise FrozenManifestGenerationError(f"Unexpected packaged asset kind: {kind!r}")
    return files, checkpoints, memories


def _atomic_write_and_verify(
    path: Path,
    payload: Mapping[str, Any],
    *,
    root: Path,
    bootstrap: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        verify_frozen_manifest(temporary, root=root, bootstrap=bootstrap)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def generate_manifest(
    *,
    root: Path,
    output: Path,
    public_prediction: Path,
    selected_submission: Path,
    package_id: str = DEFAULT_PACKAGE_ID,
    freeze_mode: str = "POST_FREEZE_MODE",
    bootstrap: bool = False,
    utc_timestamp: str | None = None,
    refresh_commit: bool = False,
) -> dict[str, Any]:
    root = Path(root).resolve()
    if not root.is_dir():
        raise FrozenManifestGenerationError(f"Repository root does not exist: {root}")
    output_path = output if Path(output).is_absolute() else root / output
    try:
        output_path.resolve().relative_to(root)
    except ValueError as exc:
        raise FrozenManifestGenerationError("Manifest output must remain inside the repository") from exc
    if not package_id.strip():
        raise FrozenManifestGenerationError("package_id must not be empty")
    if freeze_mode not in {"POST_FREEZE_MODE", "STRICT_BEHAVIOR_FREEZE"}:
        raise FrozenManifestGenerationError(
            "Final generator freeze_mode must be POST_FREEZE_MODE or STRICT_BEHAVIOR_FREEZE"
        )

    recorded_commit: str | None = None
    existing_manifest: Mapping[str, Any] | None = None
    if output_path.is_file() and not bootstrap:
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, Mapping):
            existing_manifest = existing
            value = existing.get("commit_sha")
            if isinstance(value, str):
                recorded_commit = value
    commit_sha, resolved_timestamp = _resolve_git_identity(
        root,
        bootstrap=bootstrap,
        utc_timestamp=utc_timestamp,
        recorded_commit=recorded_commit,
        refresh_commit=refresh_commit,
    )
    asset_files, checkpoint_hashes, memory_hashes = _asset_records(root)
    records_by_path: dict[str, dict[str, Any]] = {
        str(record["path"]): record for record in asset_files
    }

    def admit(relative: str, role: str) -> dict[str, Any]:
        record = _file_record(root, relative, role)
        existing = records_by_path.get(str(record["path"]))
        if existing is not None and existing != record:
            raise FrozenManifestGenerationError(f"Conflicting frozen-file roles: {relative}")
        records_by_path[str(record["path"])] = record
        return record

    asset_manifest_record = admit("assets/manifest.json", "asset_manifest")
    config_records = [admit(relative, "selected_training_config") for relative in CONFIG_FILES]
    calibration_records = [
        record for record in asset_files if record["role"] == "frozen_calibration"
    ]
    source_records = [
        admit(relative, "frozen_source")
        for relative in (
            *RUNTIME_SOURCE_FILES,
            *LINEAGE_SOURCE_FILES,
            *REPRO_TOOL_FILES,
            *REPRO_TEST_FILES,
        )
    ]
    docker_record = admit("Dockerfile", "dockerfile")
    dependency_record = admit("requirements.lock", "dependency_lock")
    admit("requirements-test.in", "test_dependency_specification")
    admit("requirements-test.lock", "test_dependency_lock")
    admit(".dockerignore", "docker_build_context_policy")
    admit(".github/workflows/reproducibility.yml", "reproducibility_ci")

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "selected_method": SELECTED_METHOD,
        "package_id": package_id,
        "commit_sha": commit_sha,
        "utc_timestamp": resolved_timestamp,
        "freeze_mode": freeze_mode,
        "generator": "scripts/generate_frozen_manifest.py",
        "files": sorted(records_by_path.values(), key=lambda item: str(item["path"])),
        "checkpoint_hashes": sorted(checkpoint_hashes, key=lambda item: str(item["path"])),
        "memory_hashes": sorted(memory_hashes, key=lambda item: str(item["path"])),
        "config_hashes": sorted(
            [_group_record(asset_manifest_record)]
            + [_group_record(record) for record in config_records]
            + [_group_record(record) for record in calibration_records],
            key=lambda item: str(item["path"]),
        ),
        "source_file_hashes": sorted(
            [_group_record(record) for record in source_records],
            key=lambda item: str(item["path"]),
        ),
        "dockerfile": {"distributed": True, **_group_record(docker_record)},
        "dependency_lock": {"distributed": True, **_group_record(dependency_record)},
        "public_prediction": _reference_record(
            root,
            public_prediction,
            kind="frozen_public_prediction",
            existing=(
                existing_manifest.get("public_prediction")
                if isinstance(existing_manifest, Mapping)
                and isinstance(existing_manifest.get("public_prediction"), Mapping)
                else None
            ),
        ),
        "selected_submission": _reference_record(
            root,
            selected_submission,
            kind="selected_public_submission",
            existing=(
                existing_manifest.get("selected_submission")
                if isinstance(existing_manifest, Mapping)
                and isinstance(existing_manifest.get("selected_submission"), Mapping)
                else None
            ),
        ),
    }
    _atomic_write_and_verify(
        output_path.resolve(), manifest, root=root, bootstrap=bootstrap
    )
    return manifest


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Bootstrap example: --bootstrap --utc-timestamp 2026-07-13T00:00:00Z. "
            "After committing all freeze inputs, rerun without --bootstrap; HEAD and its "
            "commit timestamp are then recorded deterministically. Later runs reuse that "
            "pinned ancestor; --refresh-commit intentionally advances it to HEAD."
        ),
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reproducibility/MODEL_FREEZE_MANIFEST.json"),
    )
    parser.add_argument(
        "--public-prediction", type=Path, default=Path(DEFAULT_PUBLIC_PREDICTION)
    )
    parser.add_argument(
        "--selected-submission", type=Path, default=Path(DEFAULT_SELECTED_SUBMISSION)
    )
    parser.add_argument("--package-id", default=DEFAULT_PACKAGE_ID)
    parser.add_argument(
        "--freeze-mode",
        choices=("POST_FREEZE_MODE", "STRICT_BEHAVIOR_FREEZE"),
        default="POST_FREEZE_MODE",
    )
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument(
        "--refresh-commit",
        action="store_true",
        help="Replace an existing pinned freeze-input commit with the current clean HEAD.",
    )
    parser.add_argument(
        "--utc-timestamp",
        default=None,
        help="Optional explicit ISO-8601 time; required in bootstrap mode.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    manifest = generate_manifest(
        root=args.root,
        output=args.output,
        public_prediction=args.public_prediction,
        selected_submission=args.selected_submission,
        package_id=args.package_id,
        freeze_mode=args.freeze_mode,
        bootstrap=bool(args.bootstrap),
        utc_timestamp=args.utc_timestamp,
        refresh_commit=bool(args.refresh_commit),
    )
    output = args.output if args.output.is_absolute() else Path(args.root) / args.output
    print(f"manifest={output.resolve()}")
    print(f"commit_sha={manifest['commit_sha']}")
    print(f"file_count={len(manifest['files'])}")


if __name__ == "__main__":
    main()
