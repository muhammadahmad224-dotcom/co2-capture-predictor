#!/usr/bin/env python3
"""
Build a distributable ZIP of the CO2 Capture Capacity Predictor.

The archive contains everything a user needs to install and run the app
offline, except the heavy per-machine folders (.venv, __pycache__, dist) and
the optional wheels/ cache.

Examples:
    python scripts/build_release.py
    python scripts/build_release.py --with-wheels
    python scripts/build_release.py --output dist
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXCLUDED_DIRS = {
    ".venv",
    "__pycache__",
    ".git",
    ".idea",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "dist-offline",
    "node_modules",
    "logs",
    "backups",
    "uploads",
}

EXCLUDED_NAMES = {
    ".DS_Store",
    "Thumbs.db",
    ".create_shortcut.ps1",
    "dataset_original.csv",
    "run_all.sh",
}

EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".log"}


def read_version():
    version_file = ROOT / "VERSION"
    if version_file.exists():
        text = version_file.read_text(encoding="utf-8").strip()
        if text:
            return text
    return "0.0.0"


def should_skip(path, include_wheels):
    relative = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in relative.parts):
        return True
    if not include_wheels and relative.parts and relative.parts[0] == "wheels":
        return True
    if path.name in EXCLUDED_NAMES:
        return True
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def collect_files(include_wheels):
    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if should_skip(path, include_wheels):
            continue
        files.append(path)
    return sorted(files)


def build(include_wheels, output_dir):
    version = read_version()
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / f"co2-capture-predictor-v{version}.zip"
    if archive.exists():
        archive.unlink()

    files = collect_files(include_wheels)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(ROOT).as_posix())

    size_mb = archive.stat().st_size / (1024 * 1024)
    print(f"Created {archive} ({len(files)} files, {size_mb:.1f} MB)")
    print("The archive includes the installer, launchers and model artefacts.")
    if not include_wheels:
        print("Tip: use --with-wheels to bundle offline dependency wheels.")
    return archive


def main():
    parser = argparse.ArgumentParser(description="Build the release ZIP.")
    parser.add_argument(
        "--with-wheels",
        action="store_true",
        help="include the wheels/ folder for a fully offline install",
    )
    parser.add_argument(
        "--output",
        default="dist",
        help="output folder (default: dist)",
    )
    args = parser.parse_args()

    output_dir = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    build(args.with_wheels, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
