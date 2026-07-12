from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from scripts.package_repro_assets import (
    CALIBRATION_SOURCE,
    CHECKPOINT_SOURCE_DIRS,
    EXPERIMENTS,
    MEMORY_SOURCE_DIR,
    package_assets,
)
from scripts.verify_assets import AssetVerificationError, verify_manifest
from scripts.verify_frozen_manifest import FrozenManifestError, verify_frozen_manifest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_packaging_sources(root: Path) -> dict[int, dict[str, torch.Tensor]]:
    for family, directory in CHECKPOINT_SOURCE_DIRS.items():
        target = root / directory
        target.mkdir(parents=True, exist_ok=True)
        for fold in range(5):
            torch.save(
                {
                    "fold": fold,
                    "model_state_dict": {
                        "weight": torch.arange(6, dtype=torch.float32).reshape(2, 3) + fold,
                        "bias": torch.tensor([fold], dtype=torch.int64),
                    },
                },
                target / f"{EXPERIMENTS[family]}_fold{fold}_best.pt",
            )

    full_memories: dict[int, dict[str, torch.Tensor]] = {}
    memory_dir = root / MEMORY_SOURCE_DIR
    memory_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(5):
        categories = {
            "text_like": torch.arange(12, dtype=torch.float32).reshape(3, 4) + fold,
            "code_like": torch.arange(8, dtype=torch.float32).reshape(2, 4) - fold,
            "photo_like": torch.full((1, 4), float(fold)),
        }
        full_memories[fold] = categories
        torch.save(
            {
                "category_memory": categories,
                "metadata": {
                    "fold": fold,
                    "feature_dim": 4,
                    "category_assignment": "position_grid_v1",
                    "category_patch_counts": {
                        "text_like": 120,
                        "code_like": 40,
                        "photo_like": 60,
                    },
                    "selected_category_patch_counts": {
                        "text_like": 3,
                        "code_like": 2,
                        "photo_like": 1,
                    },
                    "train_image_count": 20,
                    "genuine_train_image_count": 10,
                    "seed": 2026,
                },
            },
            memory_dir / f"fold{fold}_category_memory_bank.pt",
        )

    calibration_path = root / CALIBRATION_SOURCE
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_path.write_text(
        json.dumps(
            {
                "calibration": {
                    "per_fold_platt": {
                        "score_E002_original": {
                            str(fold): {"a": 1.0 + fold / 10.0, "b": -fold / 20.0}
                            for fold in range(5)
                        },
                        "score_E005d_original_plus_center_crop_0p95_mean": {
                            str(fold): {"a": 0.8 + fold / 10.0, "b": fold / 30.0}
                            for fold in range(5)
                        },
                    }
                }
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return full_memories


def test_package_assets_is_lossless_portable_idempotent_and_deep_verifiable(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    assets = tmp_path / "assets"
    memories = _write_packaging_sources(source)

    first = package_assets(source, assets)
    first_manifest_bytes = (assets / "manifest.json").read_bytes()
    second = package_assets(source, assets)

    assert first == second
    assert (assets / "manifest.json").read_bytes() == first_manifest_bytes
    assert first["asset_count"] == 16
    assert verify_manifest(assets / "manifest.json", deep=True)["kind_counts"] == {
        "checkpoint": 10,
        "text_code_memory": 5,
        "calibration": 1,
    }
    for fold in range(5):
        reduced = torch.load(
            assets / "memories" / f"fold{fold}_text_code.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert set(reduced) == {"category_memory", "metadata"}
        assert set(reduced["category_memory"]) == {"text_like", "code_like"}
        assert torch.equal(reduced["category_memory"]["text_like"], memories[fold]["text_like"])
        assert torch.equal(reduced["category_memory"]["code_like"], memories[fold]["code_like"])
        assert not Path(reduced["metadata"]["source_memory_path"]).is_absolute()


def test_asset_verifier_rejects_byte_drift_and_absolute_metadata(tmp_path: Path) -> None:
    source = tmp_path / "source"
    assets = tmp_path / "assets"
    _write_packaging_sources(source)
    package_assets(source, assets)
    manifest_path = assets / "manifest.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["assets"][0]["origin"] = "C:\\private\\checkpoint.pt"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AssetVerificationError, match="Absolute local path"):
        verify_manifest(manifest_path)

    package_assets(source, assets, force=True)
    calibration = assets / "calibration" / "e017_tta_calibration.json"
    calibration.write_bytes(calibration.read_bytes() + b"\n")
    with pytest.raises(AssetVerificationError, match="size mismatch|SHA-256 mismatch"):
        verify_manifest(manifest_path)


def _frozen_manifest_fixture(root: Path) -> tuple[Path, dict[str, object], Path]:
    contents = {
        "assets/checkpoint.pt": b"checkpoint",
        "assets/memory.pt": b"memory",
        "configs/model.yaml": b"model: frozen\n",
        "freuid_repro/inference.py": b"# frozen inference\n",
        "Dockerfile": b"FROM scratch\n",
        "requirements.lock": b"numpy==1.0\n",
    }
    for relative, body in contents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)

    def record(relative: str, role: str) -> dict[str, object]:
        path = root / relative
        return {
            "path": relative,
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
            "role": role,
        }

    files = [record(relative, f"frozen_{index}") for index, relative in enumerate(contents)]
    by_path = {item["path"]: item for item in files}

    def grouped(relative: str) -> list[dict[str, object]]:
        item = by_path[relative]
        return [{"path": relative, "sha256": item["sha256"], "size_bytes": item["size_bytes"]}]

    def shipped(relative: str) -> dict[str, object]:
        item = by_path[relative]
        return {"path": relative, "sha256": item["sha256"], "size_bytes": item["size_bytes"]}

    manifest: dict[str, object] = {
        "schema_version": 1,
        "selected_method": "E024C_text_code_patchcore",
        "package_id": "freuid-e024c-2026",
        "commit_sha": "WORKTREE_UNCOMMITTED",
        "utc_timestamp": "2026-07-13T00:00:00Z",
        "freeze_mode": "STRICT_BEHAVIOR_FREEZE",
        "files": files,
        "checkpoint_hashes": grouped("assets/checkpoint.pt"),
        "memory_hashes": grouped("assets/memory.pt"),
        "config_hashes": grouped("configs/model.yaml"),
        "source_file_hashes": grouped("freuid_repro/inference.py"),
        "dockerfile": shipped("Dockerfile"),
        "dependency_lock": shipped("requirements.lock"),
        "public_prediction": {
            "distributed": False,
            "source_path": "reports/public_predictions.csv",
            "sha256": _sha256_bytes(b"public-predictions"),
            "size_bytes": len(b"public-predictions"),
        },
        "selected_submission": {
            "distributed": False,
            "source_path": "submissions/selected.csv",
            "sha256": _sha256_bytes(b"selected-submission"),
            "size_bytes": len(b"selected-submission"),
        },
    }
    path = root / "reproducibility" / "MODEL_FREEZE_MANIFEST.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path, manifest, root / "assets" / "checkpoint.pt"


def test_frozen_manifest_bootstrap_and_provenance_only_records(tmp_path: Path) -> None:
    path, manifest, drift_target = _frozen_manifest_fixture(tmp_path)

    with pytest.raises(FrozenManifestError, match="40-character"):
        verify_frozen_manifest(path, root=tmp_path)
    summary = verify_frozen_manifest(path, root=tmp_path, bootstrap=True)
    assert summary["bootstrap"] is True
    assert summary["file_count"] == 6

    manifest["commit_sha"] = "a" * 40
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert verify_frozen_manifest(path, root=tmp_path)["bootstrap"] is False

    drift_target.write_bytes(b"changed")
    with pytest.raises(FrozenManifestError, match="size changed|hash changed"):
        verify_frozen_manifest(path, root=tmp_path)


def test_frozen_manifest_rejects_nonportable_or_placeholder_provenance(tmp_path: Path) -> None:
    path, manifest, _ = _frozen_manifest_fixture(tmp_path)
    manifest["commit_sha"] = "b" * 40
    manifest["public_prediction"]["source_path"] = "C:\\private\\prediction.csv"  # type: ignore[index]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(FrozenManifestError, match="Absolute Windows path"):
        verify_frozen_manifest(path, root=tmp_path)

    manifest["public_prediction"]["source_path"] = "reports/public.csv"  # type: ignore[index]
    manifest["public_prediction"]["sha256"] = "0" * 64  # type: ignore[index]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(FrozenManifestError, match="Placeholder SHA-256"):
        verify_frozen_manifest(path, root=tmp_path)
