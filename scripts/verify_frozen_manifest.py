#!/usr/bin/env python
"""Fail-closed verification of the repository model-freeze manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping


REPO_ROOT = Path(__file__).resolve().parents[1]
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
WINDOWS_ABSOLUTE_PATTERN = re.compile(r"^[A-Za-z]:[\\/]")
BOOTSTRAP_COMMIT = "WORKTREE_UNCOMMITTED"
GROUP_KEYS = ("checkpoint_hashes", "memory_hashes", "config_hashes", "source_file_hashes")
NAMED_KEYS = ("dockerfile", "dependency_lock", "public_prediction", "selected_submission")
REQUIRED_TOP_LEVEL = {
    "schema_version",
    "selected_method",
    "package_id",
    "commit_sha",
    "utc_timestamp",
    "freeze_mode",
    "files",
    *GROUP_KEYS,
    *NAMED_KEYS,
}


class FrozenManifestError(RuntimeError):
    """Raised when the frozen manifest is malformed or any file has drifted."""


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_placeholder(value: str) -> bool:
    upper = value.upper()
    return any(token in upper for token in ("TODO", "TBD", "PLACEHOLDER", "REPLACE_ME", "CHANGEME")) or (
        value.startswith("[") and value.endswith("]")
    )


def _scan_portability(value: Any, location: str = "manifest") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _scan_portability(child, f"{location}.{key}")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _scan_portability(child, f"{location}[{index}]")
        return
    if isinstance(value, str):
        if WINDOWS_ABSOLUTE_PATTERN.match(value) or value.startswith("\\\\"):
            raise FrozenManifestError(f"Absolute Windows path is forbidden at {location}: {value!r}")
        if value.startswith("/"):
            raise FrozenManifestError(f"Absolute filesystem path is forbidden at {location}: {value!r}")


def _safe_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise FrozenManifestError(f"Frozen file path must be normalized and relative: {relative!r}")
    resolved_root = root.resolve()
    resolved = (resolved_root / path).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise FrozenManifestError(f"Frozen file path escapes repository root: {relative!r}") from exc
    return resolved


def _validate_digest(value: Any, *, location: str) -> str:
    digest = str(value).lower()
    if SHA256_PATTERN.fullmatch(digest) is None:
        raise FrozenManifestError(f"Invalid SHA-256 at {location}: {value!r}")
    if len(set(digest)) == 1:
        raise FrozenManifestError(f"Placeholder SHA-256 is forbidden at {location}")
    return digest


def _normalize_record(raw: Any, *, location: str, default_path: str | None = None) -> dict[str, Any]:
    if isinstance(raw, str) and default_path is not None:
        return {"path": default_path, "sha256": _validate_digest(raw, location=f"{location}.sha256")}
    if not isinstance(raw, Mapping):
        raise FrozenManifestError(f"Frozen record at {location} must be an object")
    path = raw.get("path", default_path)
    if not isinstance(path, str) or not path or _is_placeholder(path):
        raise FrozenManifestError(f"Frozen record at {location} has an invalid path")
    digest = _validate_digest(raw.get("sha256"), location=f"{location}.sha256")
    result = dict(raw)
    result["path"] = path
    result["sha256"] = digest
    if "size_bytes" in result:
        size = result["size_bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise FrozenManifestError(f"Frozen record at {location} has invalid size_bytes")
    return result


def _group_records(value: Any, *, key: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(value, list):
        for index, raw in enumerate(value):
            records.append(_normalize_record(raw, location=f"{key}[{index}]"))
    elif isinstance(value, Mapping):
        for name, raw in value.items():
            default_path = str(name) if isinstance(raw, str) else None
            records.append(_normalize_record(raw, location=f"{key}.{name}", default_path=default_path))
    else:
        raise FrozenManifestError(f"{key} must be a non-empty list or map")
    if not records:
        raise FrozenManifestError(f"{key} must not be empty")
    return records


def _normalize_named_record(raw: Any, *, key: str, root: Path) -> dict[str, Any]:
    """Normalize a shipped or provenance-only named artifact.

    Public predictions and the selected submission are deliberate provenance
    records: competition artifacts are not redistributed in a clean clone.
    Such records must explicitly say ``distributed: false`` and still carry a
    normalized source path, exact byte size, and a non-placeholder SHA-256.
    """

    if isinstance(raw, Mapping) and raw.get("distributed") is False:
        source_path = raw.get("source_path")
        if not isinstance(source_path, str) or not source_path or _is_placeholder(source_path):
            raise FrozenManifestError(f"{key}.source_path is empty or unresolved")
        _safe_path(root, source_path)
        digest = _validate_digest(raw.get("sha256"), location=f"{key}.sha256")
        size = raw.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise FrozenManifestError(f"{key}.size_bytes must be a positive integer")
        return {
            **dict(raw),
            "distributed": False,
            "source_path": source_path,
            "sha256": digest,
            "size_bytes": size,
        }
    record = _normalize_record(raw, location=key)
    if "distributed" in record and record["distributed"] is not True:
        raise FrozenManifestError(
            f"{key}.distributed must be true for a shipped artifact or false with source_path"
        )
    return record


def _parse_utc_timestamp(value: Any) -> None:
    if not isinstance(value, str) or not value:
        raise FrozenManifestError("utc_timestamp must be a non-empty ISO-8601 string")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise FrozenManifestError(f"utc_timestamp is not valid ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise FrozenManifestError("utc_timestamp must include an explicit UTC offset")


def verify_frozen_manifest(
    manifest_path: Path,
    *,
    root: Path,
    bootstrap: bool = False,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    root = Path(root).resolve()
    if not manifest_path.is_file():
        raise FrozenManifestError(f"Frozen manifest does not exist: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenManifestError(f"Cannot read frozen manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, Mapping):
        raise FrozenManifestError("Frozen manifest root must be an object")
    missing_top = REQUIRED_TOP_LEVEL - set(manifest)
    if missing_top:
        raise FrozenManifestError(f"Frozen manifest is missing fields: {sorted(missing_top)}")
    if int(manifest.get("schema_version", -1)) != 1:
        raise FrozenManifestError("Frozen manifest schema_version must be 1")
    if manifest.get("selected_method") != "E024C_text_code_patchcore":
        raise FrozenManifestError("Frozen manifest selected_method is not E024C_text_code_patchcore")
    package_id = manifest.get("package_id")
    if not isinstance(package_id, str) or not package_id or _is_placeholder(package_id):
        raise FrozenManifestError("Frozen manifest package_id is empty or unresolved")
    commit_sha = str(manifest.get("commit_sha", ""))
    if bootstrap and commit_sha == BOOTSTRAP_COMMIT:
        pass
    elif COMMIT_PATTERN.fullmatch(commit_sha.lower()) is None:
        raise FrozenManifestError("commit_sha must be a complete 40-character hexadecimal commit")
    _parse_utc_timestamp(manifest.get("utc_timestamp"))
    freeze_mode = manifest.get("freeze_mode")
    if freeze_mode not in {"PRE_FREEZE_MODE", "POST_FREEZE_MODE", "STRICT_BEHAVIOR_FREEZE"}:
        raise FrozenManifestError(
            "freeze_mode must be PRE_FREEZE_MODE, POST_FREEZE_MODE, or STRICT_BEHAVIOR_FREEZE"
        )
    _scan_portability(manifest)

    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise FrozenManifestError("Frozen manifest files must be a non-empty list")
    records: list[dict[str, Any]] = []
    by_path: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for index, raw in enumerate(raw_files):
        record = _normalize_record(raw, location=f"files[{index}]")
        if "size_bytes" not in record or "role" not in record:
            raise FrozenManifestError(f"files[{index}] must include size_bytes and role")
        role = record["role"]
        if not isinstance(role, str) or not role or _is_placeholder(role):
            raise FrozenManifestError(f"files[{index}] has an invalid role")
        relative = record["path"]
        if relative in by_path:
            raise FrozenManifestError(f"Duplicate frozen file path: {relative}")
        path = _safe_path(root, relative)
        if not path.is_file() or path.is_symlink():
            raise FrozenManifestError(f"Frozen file is missing or symlinked: {relative}")
        expected_size = int(record["size_bytes"])
        if path.stat().st_size != expected_size:
            raise FrozenManifestError(
                f"Frozen file size changed for {relative}: expected {expected_size}, got {path.stat().st_size}"
            )
        actual_digest = sha256_file(path)
        if actual_digest != record["sha256"]:
            raise FrozenManifestError(
                f"Frozen file hash changed for {relative}: expected {record['sha256']}, got {actual_digest}"
            )
        records.append(record)
        by_path[relative] = record
        total_bytes += expected_size

    referenced_paths: set[str] = set()
    for key in GROUP_KEYS:
        for record in _group_records(manifest[key], key=key):
            frozen = by_path.get(record["path"])
            if frozen is None:
                raise FrozenManifestError(f"{key} references a path absent from files: {record['path']}")
            if frozen["sha256"] != record["sha256"]:
                raise FrozenManifestError(f"{key} hash disagrees with files for {record['path']}")
            if "size_bytes" in record and int(frozen["size_bytes"]) != int(record["size_bytes"]):
                raise FrozenManifestError(f"{key} size disagrees with files for {record['path']}")
            referenced_paths.add(record["path"])
    for key in NAMED_KEYS:
        record = _normalize_named_record(manifest[key], key=key, root=root)
        if record.get("distributed") is False:
            continue
        frozen = by_path.get(record["path"])
        if frozen is None:
            raise FrozenManifestError(f"{key} references a path absent from files: {record['path']}")
        if frozen["sha256"] != record["sha256"]:
            raise FrozenManifestError(f"{key} hash disagrees with files for {record['path']}")
        if "size_bytes" in record and int(frozen["size_bytes"]) != int(record["size_bytes"]):
            raise FrozenManifestError(f"{key} size disagrees with files for {record['path']}")
        referenced_paths.add(record["path"])

    return {
        "manifest": str(manifest_path),
        "root": str(root),
        "package_id": package_id,
        "commit_sha": commit_sha,
        "bootstrap": bool(bootstrap and commit_sha == BOOTSTRAP_COMMIT),
        "file_count": len(records),
        "verified_bytes": total_bytes,
        "grouped_reference_count": len(referenced_paths),
    }


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "reproducibility" / "MODEL_FREEZE_MANIFEST.json")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help=f"Temporarily allow commit_sha={BOOTSTRAP_COMMIT}; all file hashes remain mandatory.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    result = verify_frozen_manifest(args.manifest, root=args.root, bootstrap=bool(args.bootstrap))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
