#!/usr/bin/env python3
"""
Purge all generated outputs under:
  ocr_results/, pdfs_images/, processed_img/
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
TARGET_DIRS = [
    BASE_DIR / "ocr_results",
    BASE_DIR / "pdfs_images",
    BASE_DIR / "processed_img",
]


def _format_bytes(size: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024:
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}PB"


def _item_size(path: Path) -> int:
    if path.is_file():
        try:
            return path.stat().st_size
        except FileNotFoundError:
            return 0
    size = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                size += p.stat().st_size
            except FileNotFoundError:
                continue
    return size


def purge(force: bool, verbose: bool) -> list[tuple[str, int, float]]:
    removed: list[tuple[str, int, float]] = []
    for root in TARGET_DIRS:
        if not root.exists():
            continue
        for child in root.iterdir():
            size = _item_size(child)
            try:
                mtime = child.stat().st_mtime
            except FileNotFoundError:
                mtime = 0
            removed.append((str(child), size, mtime))
            if force:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    try:
                        child.unlink()
                    except FileNotFoundError:
                        pass
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Purge all generated outputs.")
    parser.add_argument("--force", action="store_true", help="Actually delete files and directories.")
    parser.add_argument("--verbose", action="store_true", help="List all items (default shows summary).")
    args = parser.parse_args()

    removed = purge(args.force, args.verbose)
    label = "Removed" if args.force else "DRY RUN: would remove"
    total_size = sum(size for _, size, _ in removed)
    count = len(removed)
    times = [t for _, _, t in removed if t]
    oldest = min(times) if times else None
    newest = max(times) if times else None

    print(f"{label}: {count} items, total {_format_bytes(total_size)}")
    if oldest is not None and newest is not None:
        old_s = datetime.fromtimestamp(oldest).strftime("%Y-%m-%d %H:%M")
        new_s = datetime.fromtimestamp(newest).strftime("%Y-%m-%d %H:%M")
        print(f"Range: {old_s} 〜 {new_s}")

    # show top 10 largest as a helpful preview
    preview = sorted(removed, key=lambda x: x[1], reverse=True)[:10]
    if preview:
        print("Top 10 largest:")
        for path, size, _ in preview:
            print(f"- {_format_bytes(size):>9}  {path}")

    if args.verbose:
        print("All items:")
        for path, size, _ in removed:
            print(f"- {_format_bytes(size):>9}  {path}")


if __name__ == "__main__":
    main()
