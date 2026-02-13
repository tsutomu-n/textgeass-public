"""低信頼や特定セグメントを含むページだけを再OCRキューに落とすスクリプト。

使い方:
  python -m textgeass.tools.post.extract_segments_for_recheck \
    --meta-dir ocr_results/output3_flash/meta \
    --segment-types EQUATION FIGURE \
    --confidence-threshold 0.8 \
    --output /tmp/recheck_segments.list

出力:
  再OCR対象の画像パスを1行ずつ列挙したファイル。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_meta_files(meta_dir: Path):
    for meta_file in meta_dir.glob("**/*_meta.json"):
        with open(meta_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        yield meta_file, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-dir", required=True, help="ocr_results/<job>/meta ディレクトリ")
    parser.add_argument("--output", required=True, help="出力する再OCRリストファイル")
    parser.add_argument("--confidence-threshold", type=float, default=0.8, help="この値未満を再OCR対象にする")
    parser.add_argument(
        "--segment-types",
        nargs="*",
        default=["EQUATION", "FIGURE"],
        help="含まれていたら再OCR対象にするセグメントタイプ (例: EQUATION FIGURE TABLE TEXT)",
    )
    args = parser.parse_args()

    meta_dir = Path(args.meta_dir)
    targets = []
    for meta_file, data in load_meta_files(meta_dir):
        seg_types = data.get("segment_types", [])
        conf = data.get("confidence", 1.0)
        needs_segment = any(st in args.segment_types for st in seg_types)
        low_conf = conf < args.confidence_threshold
        if needs_segment or low_conf:
            orig = data.get("original_image")
            if orig:
                targets.append(orig)

    targets = sorted(set(targets))
    Path(args.output).write_text("\n".join(targets), encoding="utf-8")
    print(f"再OCR対象 {len(targets)} 件を {args.output} に出力しました")


if __name__ == "__main__":
    main()
