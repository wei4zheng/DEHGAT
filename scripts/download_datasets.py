#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "download_manifest.json"

PUBLIC_DATASETS = {
    "ieee_cis_hf": {
        "urls": [
            "https://huggingface.co/datasets/Kshitijbhatt1998/ieee-fraud-detection-pipeline-features/resolve/main/fraud_features.parquet?download=true",
            "https://hf-mirror.com/datasets/Kshitijbhatt1998/ieee-fraud-detection-pipeline-features/resolve/main/fraud_features.parquet",
        ],
        "archive": RAW / "ieee_cis_hf" / "fraud_features.parquet",
        "expected": RAW / "ieee_cis_hf" / "fraud_features.parquet",
        "sha256": "e97ec2bbdefee767b671fa918c411f999449449c154c363efba65a30a4fb6ec0",
        "extract": False,
    },
    "yelpchi": {
        "urls": [
            "https://github.com/Split-GNN/SplitGNN/raw/refs/heads/master/data/YelpChi.zip",
            "https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/YelpChi.zip",
            "https://data.dgl.ai/dataset/FraudYelp.zip",
        ],
        "archive": RAW / "yelpchi" / "YelpChi.zip",
        "expected": RAW / "yelpchi" / "YelpChi.mat",
        "extract": True,
    },
    "amazon": {
        "urls": [
            "https://github.com/Split-GNN/SplitGNN/raw/refs/heads/master/data/Amazon.zip",
            "https://raw.githubusercontent.com/YingtongDou/CARE-GNN/master/data/Amazon.zip",
            "https://data.dgl.ai/dataset/FraudAmazon.zip",
        ],
        "archive": RAW / "amazon" / "Amazon.zip",
        "expected": RAW / "amazon" / "Amazon.mat",
        "extract": True,
    },
}


def sha256(path: Path) -> str:
    """Return a checksum that can be stored with each local file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest() -> dict:
    if not MANIFEST.exists():
        return {"files": {}}
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"files": {}}


def save_manifest(manifest: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def record_file(name: str, path: Path, source_url: str, status: str, error: str | None = None) -> None:
    manifest = load_manifest()
    entry = {
        "status": status,
        "path": str(path.relative_to(ROOT)),
        "source_url": source_url,
    }
    if path.exists() and path.is_file():
        entry["bytes"] = path.stat().st_size
        entry["sha256"] = sha256(path)
    if error:
        entry["error"] = error
    manifest.setdefault("files", {})[name] = entry
    save_manifest(manifest)


def download(url: str, destination: Path) -> None:
    """Stream one file to disk and keep partial data away from the final path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "DEHGAT-Dataset-Downloader/1.1"})
    with urlopen(request, timeout=180) as response, temporary.open("wb") as handle:
        total = int(response.headers.get("Content-Length", "0"))
        downloaded = 0
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            handle.write(block)
            downloaded += len(block)
            if total:
                print(f"\r{destination.name}: {downloaded * 100.0 / total:6.2f}%", end="", flush=True)
    print()
    temporary.replace(destination)


def extract_single_mat(archive: Path, destination_dir: Path, expected_name: str) -> Path:
    """Extract the matrix file while ignoring unrelated archive entries."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        candidates = [name for name in bundle.namelist() if Path(name).name == expected_name]
        if not candidates:
            raise RuntimeError(f"{archive} does not contain {expected_name}")
        target = destination_dir / expected_name
        with bundle.open(candidates[0]) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output)
    return target


def verify_expected_checksum(path: Path, expected: str | None) -> None:
    if not expected:
        return
    actual = sha256(path)
    if actual.lower() != expected.lower():
        path.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {path.name}: {actual}")


def download_public_dataset(name: str, force: bool) -> None:
    item = PUBLIC_DATASETS[name]
    expected: Path = item["expected"]
    archive: Path = item["archive"]
    if expected.exists() and not force:
        verify_expected_checksum(expected, item.get("sha256"))
        print(f"{name}: {expected} already exists")
        record_file(name, expected, "existing local file", "available")
        return

    errors: list[str] = []
    for url in item["urls"]:
        try:
            print(f"{name}: downloading from {url}")
            download(url, archive)
            if item.get("extract", False):
                target = extract_single_mat(archive, expected.parent, expected.name)
            else:
                target = archive
            verify_expected_checksum(target, item.get("sha256"))
            print(f"{name}: ready at {target}")
            print(f"{name}: SHA256 {sha256(target)}")
            record_file(name, target, url, "available")
            return
        except (HTTPError, URLError, TimeoutError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
            errors.append(f"{url}: {exc}")
            archive.unlink(missing_ok=True)
            expected.unlink(missing_ok=True)

    message = "\n  ".join(errors)
    record_file(name, expected, item["urls"][0], "unavailable", message)
    raise RuntimeError(f"Unable to download {name}:\n  {message}")


def download_ieee_cis(force: bool) -> None:
    """Download the original competition files after Kaggle authorization."""
    destination = RAW / "ieee_cis"
    destination.mkdir(parents=True, exist_ok=True)
    expected = destination / "train_transaction.csv"
    if expected.exists() and not force:
        print(f"ieee_cis: {expected} already exists")
        record_file("ieee_cis", expected, "Kaggle competition API", "available")
        return

    kaggle = shutil.which("kaggle")
    if kaggle is None:
        raise RuntimeError(
            "The Kaggle command line tool is not installed. Install kaggle, configure "
            "the API token, and accept the IEEE-CIS competition rules."
        )
    command = [
        kaggle,
        "competitions",
        "download",
        "-c",
        "ieee-fraud-detection",
        "-p",
        str(destination),
        "--force",
    ]
    subprocess.run(command, check=True)
    archive = destination / "ieee-fraud-detection.zip"
    if not archive.exists():
        archives = sorted(destination.glob("*.zip"))
        if not archives:
            raise RuntimeError("Kaggle finished without creating a zip archive")
        archive = archives[0]
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(destination)
    if not expected.exists():
        raise RuntimeError(f"Expected file was not extracted: {expected}")
    print(f"ieee_cis: extracted files to {destination}")
    record_file("ieee_cis", expected, "Kaggle competition API", "available")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download fraud datasets and write checksums")
    parser.add_argument("--all", action="store_true", help="Download public files and the Kaggle files")
    parser.add_argument("--public", action="store_true", help="Download public files without Kaggle")
    parser.add_argument("--ieee-cis", action="store_true", help="Download the original IEEE-CIS files through Kaggle")
    parser.add_argument("--ieee-cis-hf", action="store_true", help="Download the processed public IEEE-CIS parquet file")
    parser.add_argument("--yelpchi", action="store_true", help="Download YelpChi")
    parser.add_argument("--amazon", action="store_true", help="Download Amazon Fraud")
    parser.add_argument("--force", action="store_true", help="Replace existing files")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = {
        "ieee_cis": args.all or args.ieee_cis,
        "ieee_cis_hf": args.all or args.public or args.ieee_cis_hf,
        "yelpchi": args.all or args.public or args.yelpchi,
        "amazon": args.all or args.public or args.amazon,
    }
    if not any(selected.values()):
        print("Select at least one dataset, --public, or --all", file=sys.stderr)
        return 2

    failures: list[str] = []
    for name in ("ieee_cis_hf", "yelpchi", "amazon"):
        if selected[name]:
            try:
                download_public_dataset(name, args.force)
            except Exception as exc:
                failures.append(f"{name}: {exc}")
                print(f"{name}: {exc}", file=sys.stderr)
    if selected["ieee_cis"]:
        try:
            download_ieee_cis(args.force)
        except Exception as exc:
            failures.append(f"ieee_cis: {exc}")
            print(f"ieee_cis: {exc}", file=sys.stderr)

    if failures:
        print("One or more datasets could not be downloaded. See data/raw/download_manifest.json.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
