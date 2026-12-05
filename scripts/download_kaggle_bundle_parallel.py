"""Resumable parallel downloader for a Kaggle competition bundle.

The Kaggle CLI downloads a competition bundle over one HTTP stream.  This
helper uses the same locally authenticated Kaggle client to obtain that bundle
and downloads disjoint byte ranges concurrently.  It is intentionally limited
to downloading and verifying the archive; extraction is a separate step.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from pathlib import PurePosixPath

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import ApiDownloadDataFilesRequest


def download_url(competition: str) -> str:
    api = KaggleApi()
    api.authenticate()
    client = api.build_kaggle_client()
    request = ApiDownloadDataFilesRequest()
    request.competition_name = competition
    return client.competitions.competition_api_client.download_data_files(request).url


def remote_size(url: str) -> int:
    response = requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=90)
    try:
        if response.status_code != 206:
            raise RuntimeError(f"Kaggle range probe returned HTTP {response.status_code}")
        content_range = response.headers.get("Content-Range", "")
        if "/" not in content_range:
            raise RuntimeError("Kaggle range probe did not return Content-Range")
        return int(content_range.rsplit("/", 1)[1])
    finally:
        response.close()


def load_manifest(path: Path, total_size: int, chunk_size: int) -> set[int]:
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("total_size") != total_size or data.get("chunk_size") != chunk_size:
        raise RuntimeError(f"Existing manifest is incompatible: {path}")
    return set(data.get("completed_chunks", []))


def write_manifest(path: Path, total_size: int, chunk_size: int, completed: set[int]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "total_size": total_size,
                "chunk_size": chunk_size,
                "completed_chunks": sorted(completed),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def extract_private_test(archive_path: Path, destination: Path, expected_count: int | None) -> None:
    """Verify the completed archive and materialize only private-test files."""
    prefix = "private_test/private_test/"
    with zipfile.ZipFile(archive_path) as archive:
        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise RuntimeError(f"Archive integrity check failed at {corrupt_member}")
        members = [
            member
            for member in archive.infolist()
            if not member.is_dir() and member.filename.startswith(prefix)
        ]
        if expected_count is not None and len(members) != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} private-test files, found {len(members)} in the archive"
            )
        staging = destination.with_name(destination.name + ".download-staging")
        if staging.exists():
            raise RuntimeError(f"Refusing to overwrite existing staging directory: {staging}")
        staging.mkdir(parents=True)
        for number, member in enumerate(members, start=1):
            relative = PurePosixPath(member.filename).relative_to(prefix)
            target = staging.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                while block := source.read(1024 * 1024):
                    output.write(block)
            if number % 1000 == 0 or number == len(members):
                print(f"extracted {number}/{len(members)} private-test files", flush=True)
        extracted = sum(1 for item in staging.rglob("*") if item.is_file())
        if extracted != len(members):
            raise RuntimeError(f"Extraction count mismatch: expected {len(members)}, found {extracted}")
        if destination.exists():
            raise RuntimeError(f"Refusing to overwrite existing destination: {destination}")
        staging.replace(destination)
        print(f"Extracted and verified {extracted} private-test files at {destination}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--competition", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-size-mib", type=int, default=128)
    parser.add_argument("--extract-private-dir", type=Path)
    parser.add_argument("--expected-private-count", type=int)
    args = parser.parse_args()

    if args.workers < 1 or args.chunk_size_mib < 1:
        raise SystemExit("workers and chunk-size-mib must be positive")

    if args.extract_private_dir is not None and args.expected_private_count is not None and args.extract_private_dir.exists():
        existing_count = sum(1 for item in args.extract_private_dir.rglob("*") if item.is_file())
        if existing_count == args.expected_private_count:
            print(f"Private test set already verified at {args.extract_private_dir}", flush=True)
            return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output.with_suffix(args.output.suffix + ".ranges.json")
    chunk_size = args.chunk_size_mib * 1024 * 1024
    url = download_url(args.competition)
    url_lock = threading.Lock()
    total_size = remote_size(url)
    chunk_count = (total_size + chunk_size - 1) // chunk_size
    completed = load_manifest(manifest_path, total_size, chunk_size)

    if not args.output.exists():
        with args.output.open("wb") as archive:
            archive.truncate(total_size)
    elif args.output.stat().st_size != total_size:
        raise RuntimeError(f"Existing archive has unexpected size: {args.output}")

    lock = threading.Lock()
    write_manifest(manifest_path, total_size, chunk_size, completed)

    def fetch(index: int) -> int:
        nonlocal url
        start = index * chunk_size
        end = min(total_size - 1, start + chunk_size - 1)
        expected = end - start + 1
        for attempt in range(1, 7):
            with url_lock:
                request_url = url
            response = requests.get(request_url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=180)
            try:
                if response.status_code in {401, 403}:
                    with url_lock:
                        url = download_url(args.competition)
                    raise RuntimeError(f"chunk {index}: refreshed expired Kaggle download URL")
                if response.status_code != 206:
                    raise RuntimeError(f"chunk {index}: HTTP {response.status_code}")
                content_range = response.headers.get("Content-Range")
                if content_range != f"bytes {start}-{end}/{total_size}":
                    raise RuntimeError(f"chunk {index}: unexpected range {content_range!r}")
                written = 0
                with args.output.open("r+b", buffering=0) as archive:
                    archive.seek(start)
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if block:
                            archive.write(block)
                            written += len(block)
                if written != expected:
                    raise RuntimeError(f"chunk {index}: wrote {written} bytes, expected {expected}")
                with lock:
                    completed.add(index)
                    write_manifest(manifest_path, total_size, chunk_size, completed)
                    print(f"completed {len(completed)}/{chunk_count} ranges", flush=True)
                return index
            except (OSError, requests.RequestException, RuntimeError) as error:
                if attempt == 6:
                    raise RuntimeError(f"chunk {index} failed after {attempt} attempts: {error}") from error
                time.sleep(attempt * 2)
            finally:
                response.close()
        raise AssertionError("unreachable")

    pending = [index for index in range(chunk_count) if index not in completed]
    print(f"Downloading {len(pending)} remaining ranges with {args.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, index) for index in pending]
        for future in as_completed(futures):
            future.result()

    if len(completed) != chunk_count or args.output.stat().st_size != total_size:
        raise RuntimeError("Archive download did not complete")
    print(f"Completed {args.output} ({total_size} bytes)", flush=True)
    if args.extract_private_dir is not None:
        extract_private_test(args.output, args.extract_private_dir, args.expected_private_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
