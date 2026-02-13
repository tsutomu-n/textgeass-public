#!/usr/bin/env python3
"""
Cleanup generated output folders to prevent disk growth.

Defaults:
  - Deletes subdirectories older than --days in:
      ocr_results/, pdfs_images/, processed_img/
  - Does not touch files outside these directories.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
TARGET_DIRS = [
    BASE_DIR / "ocr_results",
    BASE_DIR / "pdfs_images",
    BASE_DIR / "processed_img",
]


def iter_subdirs(root: Path):
    if not root.exists():
        return []
    return [p for p in root.iterdir() if p.is_dir()]


def cleanup_dirs(days: int, dry_run: bool) -> list[str]:
    now = time.time()
    cutoff = now - days * 86400
    removed: list[str] = []

    for root in TARGET_DIRS:
        for sub in iter_subdirs(root):
            try:
                mtime = sub.stat().st_mtime
            except FileNotFoundError:
                continue
            if mtime < cutoff:
                removed.append(str(sub))
                if not dry_run:
                    shutil.rmtree(sub, ignore_errors=True)
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Cleanup generated outputs.")
    parser.add_argument("--days", type=int, default=7, help="Delete items older than this many days.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be deleted.")
    args = parser.parse_args()

    removed = cleanup_dirs(args.days, args.dry_run)
    if args.dry_run:
        print("DRY RUN: would remove:")
    else:
        print("Removed:")
    for path in removed:
        print(path)


if __name__ == "__main__":
    main()
