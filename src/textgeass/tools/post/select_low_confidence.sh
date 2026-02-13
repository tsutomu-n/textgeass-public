#!/usr/bin/env bash
# 抽出条件:
#  - confidence < 0.8 または needs_review == true
# 出力:
#  - /tmp/recheck.list に original_image のパスを列挙

set -euo pipefail

META_DIR=${1:-ocr_results/fast-pass/meta}
OUT=${2:-/tmp/recheck.list}

if ! command -v jq >/dev/null 2>&1; then
  echo "jq が必要です" >&2
  exit 1
fi

find "$META_DIR" -name '*_meta.json' -print0 |
  xargs -0 jq -r '
    select((.confidence // 1) < 0.8 or (.needs_review // false == true))
    | .original_image
  ' |
  sort -u > "$OUT"

echo "再処理対象を $OUT に出力しました ($(wc -l < "$OUT") 件)"
