from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from scripts.validate_submission import validate_submission


def _docker_image() -> tuple[str, str]:
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("Docker CLI is unavailable")
    try:
        daemon = subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"Docker daemon is unavailable: {exc}")
    if daemon.returncode != 0:
        pytest.skip(f"Docker daemon is unavailable: {daemon.stderr.strip()}")
    image = os.environ.get("FREUID_DOCKER_IMAGE", "freuid-repro:local")
    inspected = subprocess.run(
        [docker, "image", "inspect", image],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if inspected.returncode != 0:
        pytest.skip(f"Docker image {image!r} is not available locally")
    return docker, image


def _run_container(docker: str, image: str, data: Path, output: Path) -> subprocess.CompletedProcess[str]:
    output.mkdir()
    return subprocess.run(
        [
            docker,
            "run",
            "--rm",
            "--read-only",
            "--network",
            "none",
            "-e",
            "CUDA_VISIBLE_DEVICES=",
            "--mount",
            f"type=bind,source={data.resolve()},target=/data,readonly",
            "--mount",
            f"type=bind,source={output.resolve()},target=/submissions",
            image,
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )


def test_offline_cpu_container_is_byte_deterministic(tmp_path: Path) -> None:
    docker, image = _docker_image()
    data = tmp_path / "data"
    data.mkdir()
    Image.new("RGB", (17, 13), color=(12, 80, 190)).save(data / "b.PNG")
    Image.new("RGB", (19, 11), color=(220, 40, 30)).save(data / "a.jpg", format="JPEG")

    first = _run_container(docker, image, data, tmp_path / "first")
    assert first.returncode == 0, f"stdout:\n{first.stdout}\nstderr:\n{first.stderr}"
    second = _run_container(docker, image, data, tmp_path / "second")
    assert second.returncode == 0, f"stdout:\n{second.stdout}\nstderr:\n{second.stderr}"
    first_csv = tmp_path / "first" / "submission.csv"
    second_csv = tmp_path / "second" / "submission.csv"
    validate_submission(data, first_csv)
    validate_submission(data, second_csv)
    assert first_csv.read_bytes() == second_csv.read_bytes()


def test_offline_container_rejects_corrupt_supported_input_without_partial_output(
    tmp_path: Path,
) -> None:
    docker, image = _docker_image()
    data = tmp_path / "data"
    data.mkdir()
    (data / "corrupt.png").write_bytes(b"not a valid image")
    output = tmp_path / "output"

    result = _run_container(docker, image, data, output)

    assert result.returncode != 0
    assert not (output / "submission.csv").exists()
