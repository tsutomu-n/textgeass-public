"""Unified CLI for PDF to Image conversion, image preprocessing, and OCR execution.

This command-line interface wraps the following internal scripts / modules.

1. PDF ➜ Image: `src/textgeass/tools/pdf/pdf_to_png/pdf2png.py`
2. Image preprocessing: `src/textgeass/preprocess/image_processor.py`
3. OCR (Gemini / Google-GenAI)

The CLI allows you to execute the whole pipeline with one command
or run each stage individually.

Usage examples
--------------
# Run full pipeline (PDF→PNG → preprocess → OCR)
uv run python -m textgeass.cli run

# Only PDF → PNG (skip the rest)
uv run python -m textgeass.cli pdf

# Only preprocess images already in the configured *input_folder*
uv run python -m textgeass.cli preprocess

Important notes
---------------
* All configuration comes from `config.yaml` (default). A template
  lives at `src/textgeass/config/config.sample.yaml`.
* The PDF
  converter JSON config (default: `src/textgeass/tools/pdf/pdf_to_png/config.json`). Adjust paths
  via CLI flags when necessary.
* Make sure to **install requirements** with `uv sync`.
* OCR support is implemented via Gemini OCR modules.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List

from .config.settings import load_settings, setup_logger
from .pipeline import (
    PipelineError,
    add_preprocess_flags,
    convert_pdfs,
    md2csv,
    preprocess_images,
    run_images,
    run_ocr,
)

EXIT_SUCCESS = 0
EXIT_INPUT_ERROR = 2
EXIT_API_KEY_MISSING = 3
EXIT_RATE_LIMIT = 4
EXIT_PARTIAL = 5
EXIT_INTERNAL = 6


def _exit_code_for_error(error_code: str) -> int:
    if error_code in {"input_error", "input_not_found", "config_error", "pdf_conversion_failed"}:
        return EXIT_INPUT_ERROR
    if error_code == "api_key_missing":
        return EXIT_API_KEY_MISSING
    if error_code == "rate_limit":
        return EXIT_RATE_LIMIT
    if error_code == "partial_failure":
        return EXIT_PARTIAL
    return EXIT_INTERNAL


def _exit_code_for_summary(summary: dict) -> int:
    status = summary.get("status")
    error_codes = summary.get("error_codes") or []
    if "rate_limit" in error_codes:
        return EXIT_RATE_LIMIT
    if "api_key_missing" in error_codes:
        return EXIT_API_KEY_MISSING
    if status == "success":
        return EXIT_SUCCESS
    if status == "partial":
        return EXIT_PARTIAL
    return EXIT_INTERNAL


def _emit_json(obj: dict, to_stdout: bool, json_out: str | None) -> None:
    payload = json.dumps(obj, ensure_ascii=False)
    if to_stdout:
        print(payload)
    if json_out:
        Path(json_out).write_text(payload, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:  # noqa: D401
    """Return the top-level argument parser (with sub-commands)."""
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument(
        "--json",
        action="store_true",
        help="機械可読なJSONサマリをstdoutに出力",
    )
    common_parser.add_argument(
        "--json-out",
        help="機械可読なJSONサマリをファイルに出力",
    )
    common_parser.add_argument(
        "--log-output",
        choices=["stdout", "stderr", "file", "none"],
        help="ログ出力先の切り替え",
    )
    common_parser.add_argument(
        "--log-file",
        help="ログファイルのパス（log_output=file の場合に使用）",
    )

    # Global options — apply to *all* sub-commands.
    parser = argparse.ArgumentParser(
        prog="textgeass",
        description="Unified pipeline for PDF→Image→OCR processing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[common_parser],
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config.yaml",
        help="Path to YAML configuration for image preprocessing & logging",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ---------------------------------------------------------------------
    # Sub-command: pdf
    # ---------------------------------------------------------------------
    pdf_parser = sub.add_parser(
        "pdf",
        help="Convert PDFs to PNG images",
        parents=[common_parser],
    )
    default_pdf_config = Path(__file__).resolve().parents[0] / "tools" / "pdf" / "pdf_to_png" / "config.json"
    pdf_parser.add_argument(
        "--pdf-config",
        default=str(default_pdf_config),
        help="Path to JSON config used by pdf_to_png/pdf2png.py",
    )
    pdf_parser.set_defaults(func=convert_pdfs)

    # ---------------------------------------------------------------------
    # Sub-command: preprocess
    # ---------------------------------------------------------------------
    prep_parser = sub.add_parser(
        "preprocess",
        help="Preprocess images (noise removal, binarisation, …)",
        parents=[common_parser],
    )
    prep_parser.add_argument(
        "-i",
        "--input",
        help="入力ディレクトリ（省略時は設定の input_folder を使用）",
    )
    prep_parser.add_argument(
        "--processed",
        help="前処理後の出力ディレクトリ（省略時は設定の output_folder を使用）",
    )
    prep_parser.add_argument(
        "--print-effective-config",
        action="store_true",
        help="設定ファイルとCLI上書きを適用した後の有効設定を表示して終了",
    )
    prep_parser.add_argument(
        "--crop-config",
        help="特定領域のみを前処理するためのYAML設定ファイル（top/left/bottom/right を0〜1の相対比率で指定）",
    )

    add_preprocess_flags(prep_parser)

    prep_parser.set_defaults(func=preprocess_images)

    # ---------------------------------------------------------------------
    # Sub-command: ocr
    # ---------------------------------------------------------------------
    ocr_parser = sub.add_parser(
        "ocr",
        help="Run OCR on processed images",
        parents=[common_parser],
    )
    ocr_parser.add_argument(
        "-i",
        "--input",
        help="Input directory with preprocessed images (defaults to output_folder from config)",
    )
    ocr_parser.add_argument(
        "--input-type",
        default="auto",
        choices=["auto", "images", "pdf"],
        help="入力タイプ（auto=自動判定）",
    )
    ocr_parser.add_argument(
        "-o",
        "--output",
        help="Output directory for OCR results (defaults to 'ocr_results')",
    )
    ocr_parser.add_argument(
        "--pdf-output",
        help="PDF入力時の中間画像出力ディレクトリ",
    )
    ocr_parser.add_argument(
        "--pdf-config",
        default=str(default_pdf_config),
        help="PDF変換用config.json（PDF入力時に使用）",
    )
    ocr_parser.add_argument("--job-name", help="ジョブ名。未指定は日時で自動生成")
    ocr_parser.add_argument(
        "-c",
        "--config",
        default="config.yaml",
        help="Path to configuration file",
    )
    ocr_parser.add_argument("--ocr-config", help="Path to OCR-specific configuration file")
    ocr_parser.add_argument(
        "-e",
        "--engine",
        default=None,
        choices=["gemini", "gemini_v2"],
        help="OCR engine to use",
    )
    ocr_parser.add_argument("--recursive", action="store_true", help="Recursively process subdirectories")
    ocr_parser.add_argument(
        "--save-metadata",
        action="store_true",
        help="Save metadata for each processed image",
    )
    ocr_parser.add_argument(
        "--enable-recovery",
        action="store_true",
        help="Enable recovery for low confidence results",
    )
    ocr_parser.add_argument(
        "--use-segments",
        action="store_true",
        help="Use content segmentation for better results (geminiのみ。gemini_v2では無視され警告します)",
    )
    ocr_parser.add_argument(
        "--segment-off-pattern",
        action="append",
        help="パターンにマッチしたファイルはセグメント分割を無効化（glob, 複数指定可）",
    )
    ocr_parser.add_argument(
        "--rate-limit-delay",
        type=float,
        default=None,
        help="Delay between API calls to avoid rate limits (seconds). None は設定値を使用",
    )
    ocr_parser.add_argument(
        "--media-resolution",
        choices=["LOW", "MEDIUM", "HIGH", "UNSPECIFIED"],
        help="Gemini media_resolution (PDF/画像の解像度指定)",
    )
    ocr_parser.add_argument(
        "--media-resolution-high-pattern",
        action="append",
        help="ファイルパスがマッチした場合に media_resolution を HIGH にするglob。複数指定可",
    )
    # 数式ページ向け: OCR前処理フラグ（Gemini内部の軽前処理に反映）
    ocr_parser.add_argument(
        "--threshold",
        action="store_true",
        help="Enable adaptive thresholding (数式/細字向け)",
    )
    ocr_parser.add_argument(
        "--no-threshold",
        action="store_false",
        dest="threshold",
        help="Disable adaptive thresholding",
    )
    ocr_parser.add_argument(
        "--threshold-method",
        choices=["gaussian", "mean", "otsu", "triangle", "auto"],
        help="Thresholding method for OCR pre-filter",
    )
    ocr_parser.add_argument(
        "--skew",
        action="store_true",
        help="Apply skew correction before OCR",
    )
    ocr_parser.add_argument(
        "--no-skew",
        action="store_false",
        dest="skew",
        help="Disable skew correction before OCR",
    )
    ocr_parser.add_argument(
        "--skew-method",
        choices=["simple", "advanced", "text_based"],
        help="Skew detection method for OCR pre-filter",
    )
    ocr_parser.add_argument(
        "--print-effective-config",
        action="store_true",
        help="設定ファイルとCLI上書きを適用した後の有効設定を表示して終了",
    )
    ocr_parser.add_argument(
        "--measure-duration",
        action="store_true",
        help="前処理開始からドキュメント出力完了までの経過時間を計測してサマリに出力",
    )
    ocr_parser.add_argument(
        "--merge-mode",
        choices=["none", "all", "per-dir"],
        help="OCR出力の結合モード（none/all/per-dir）",
    )
    ocr_parser.set_defaults(func=run_ocr)

    # ---------------------------------------------------------------------
    # Sub-command: images (original images → preprocess → OCR)
    # ---------------------------------------------------------------------
    img_parser = sub.add_parser(
        "images",
        help="Execute pipeline from original images (preprocess ➜ OCR)",
        parents=[common_parser],
    )
    img_parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input directory with original images (png/jpg/jpeg). 前処理は必須です。",
    )
    img_parser.add_argument(
        "--processed",
        help="前処理後の画像の出力ディレクトリ（省略時は <output_folder>/<入力フォルダ名>）",
    )
    img_parser.add_argument(
        "-o",
        "--output",
        help="Output directory for OCR results (defaults to 'ocr_results')",
    )
    img_parser.add_argument("--job-name", help="ジョブ名。未指定は日時で自動生成")
    img_parser.add_argument(
        "--crop-config",
        help="特定領域のみを前処理するためのYAML設定ファイル（top/left/bottom/right を0〜1の相対比率で指定）",
    )
    add_preprocess_flags(img_parser)
    img_parser.add_argument("--ocr-config", help="Path to OCR-specific configuration file")
    img_parser.add_argument(
        "-e",
        "--engine",
        default=None,
        choices=["gemini", "gemini_v2"],
        help="OCR engine to use",
    )
    img_parser.add_argument("--recursive", action="store_true", help="Recursively process subdirectories")
    img_parser.add_argument("--save-metadata", action="store_true", help="Save metadata for each processed image")
    img_parser.add_argument("--enable-recovery", action="store_true", help="Enable recovery for low confidence results")
    img_parser.add_argument(
        "--use-segments",
        action="store_true",
        help="Use content segmentation for better results (geminiのみ。gemini_v2では無視され警告します)",
    )
    img_parser.add_argument(
        "--segment-off-pattern",
        action="append",
        help="パターンにマッチしたファイルはセグメント分割を無効化（glob, 複数指定可）",
    )
    img_parser.add_argument(
        "--rate-limit-delay",
        type=float,
        default=None,
        help="Delay between API calls to avoid rate limits (seconds). None は設定値を使用",
    )
    img_parser.add_argument(
        "--media-resolution",
        choices=["LOW", "MEDIUM", "HIGH", "UNSPECIFIED"],
        help="Gemini media_resolution (PDF/画像の解像度指定)",
    )
    img_parser.add_argument(
        "--media-resolution-high-pattern",
        action="append",
        help="ファイルパスがマッチした場合に media_resolution を HIGH にするglob。複数指定可",
    )
    img_parser.add_argument(
        "--print-effective-config",
        action="store_true",
        help="設定ファイルとCLI上書きを適用した後の有効設定を表示して終了",
    )
    img_parser.add_argument(
        "--measure-duration",
        action="store_true",
        help="前処理開始からドキュメント出力完了までの経過時間を計測してサマリに出力",
    )
    img_parser.add_argument(
        "--merge-mode",
        choices=["none", "all", "per-dir"],
        help="OCR出力の結合モード（none/all/per-dir）",
    )
    img_parser.set_defaults(func=run_images)

    # ---------------------------------------------------------------------
    # Sub-command: run (full pipeline)
    # ---------------------------------------------------------------------
    run_parser = sub.add_parser(
        "run",
        help="Execute the full pipeline (pdf ➜ preprocess ➜ ocr)",
        parents=[common_parser],
    )
    run_parser.add_argument(
        "-e",
        "--engine",
        default=None,
        choices=["gemini", "gemini_v2"],
        help="OCR engine to use",
    )
    run_parser.add_argument(
        "--pdf-config",
        default=str(default_pdf_config),
        help="Path to JSON config for pdf2png",
    )
    run_parser.add_argument(
        "--pdf-input",
        help="PDF入力ディレクトリ（pdf2pngのinput_directoryを上書き）",
    )
    run_parser.add_argument(
        "--pdf-output",
        help="PDF出力ディレクトリ（pdf2pngのoutput_directoryを上書き）",
    )
    run_parser.add_argument(
        "--processed",
        help="前処理後の画像出力ディレクトリ（省略時は設定の output_folder を使用）",
    )
    run_parser.add_argument(
        "-o",
        "--output",
        help="OCR結果出力ディレクトリ（省略時は設定の ocr_results_dir を使用）",
    )
    run_parser.add_argument(
        "--crop-config",
        help="特定領域のみを前処理するためのYAML設定ファイル（top/left/bottom/right を0〜1の相対比率で指定）",
    )
    run_parser.add_argument(
        "--ocr-config",
        help="Path to OCR-specific configuration file",
    )
    run_parser.add_argument("--job-name", help="ジョブ名。未指定は日時で自動生成")
    run_parser.add_argument(
        "--use-segments",
        action="store_true",
        help="Use content segmentation for better results",
    )
    run_parser.add_argument(
        "--segment-off-pattern",
        action="append",
        help="パターンにマッチしたファイルはセグメント分割を無効化（glob, 複数指定可）",
    )
    run_parser.add_argument(
        "--enable-recovery",
        action="store_true",
        help="Enable recovery for low confidence results",
    )
    run_parser.add_argument(
        "--rate-limit-delay",
        type=float,
        default=None,
        help="Delay between API calls to avoid rate limits (seconds). None は設定値を使用",
    )
    run_parser.add_argument(
        "--save-metadata",
        action="store_true",
        help="Save metadata for each processed image",
    )
    run_parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively process subdirectories",
    )
    run_parser.add_argument(
        "--print-effective-config",
        action="store_true",
        help="設定ファイルとCLI上書きを適用した後の有効設定を表示して終了",
    )

    # 前処理オプション（preprocess と同じものを run でも受け付ける）
    add_preprocess_flags(run_parser)
    run_parser.add_argument(
        "--media-resolution",
        choices=["LOW", "MEDIUM", "HIGH", "UNSPECIFIED"],
        help="Gemini media_resolution (PDF/画像の解像度指定)",
    )
    run_parser.add_argument(
        "--media-resolution-high-pattern",
        action="append",
        help="ファイルパスがマッチした場合に media_resolution を HIGH にするglob。複数指定可",
    )
    run_parser.add_argument(
        "--measure-duration",
        action="store_true",
        help="前処理開始からドキュメント出力完了までの経過時間を計測してサマリに出力",
    )
    run_parser.add_argument(
        "--merge-mode",
        choices=["none", "all", "per-dir"],
        help="OCR出力の結合モード（none/all/per-dir）",
    )
    run_parser.set_defaults(func=None)  # we’ll call in *main* based on name.

    # ---------------------------------------------------------------------
    # Sub-command: md2csv (OCR結果Markdown -> data.csv)
    # ---------------------------------------------------------------------
    md2csv_parser = sub.add_parser(
        "md2csv",
        help="Collect CSV text from OCR Markdown results (md/) into a single data.csv under the job directory",
        parents=[common_parser],
    )
    md2csv_parser.add_argument(
        "--job-name",
        required=True,
        help="対象OCRジョブ名（ocr_results/<job-name>/md/*.md を集約）",
    )
    md2csv_parser.add_argument(
        "-o",
        "--output",
        help="OCR結果ベースディレクトリ（省略時は設定の ocr_results_dir を使用）",
    )
    md2csv_parser.set_defaults(func=md2csv)

    return parser


def main(argv: List[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    wants_json = bool(getattr(args, "json", False) or getattr(args, "json_out", None))

    if wants_json and not getattr(args, "log_output", None):
        args.log_output = "stderr"

    # ログ設定を構成ファイルに合わせて初期化（ステージ共通）
    try:
        logging_settings = load_settings(args.config)
        if getattr(args, "log_output", None):
            logging_settings.log_output = args.log_output
        if getattr(args, "log_file", None):
            logging_settings.log_file = args.log_file
        setup_logger(logging_settings)
    except Exception:
        # 設定読み込みに失敗しても最低限のログは出す
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.StreamHandler(sys.stderr if wants_json else sys.stdout)],
        )

    # Dispatch …
    summary: dict | None = None
    try:
        if args.command == "run":
            # Full pipeline → PDF → preprocess → OCR
            if not hasattr(args, "engine"):
                args.engine = "gemini"
            if not hasattr(args, "rate_limit_delay"):
                args.rate_limit_delay = None
            if not hasattr(args, "job_name"):
                args.job_name = None
            if not hasattr(args, "output"):
                args.output = None

            convert_pdfs(args)
            if getattr(args, "measure_duration", False):
                args.pipeline_start_ts = time.time()

            if getattr(args, "pdf_output", None):
                args.preprocess_input = args.pdf_output
            if getattr(args, "processed", None):
                args.preprocess_output = args.processed

            preprocess_images(args)

            if getattr(args, "processed", None):
                args.input = args.processed

            summary = run_ocr(args)
        elif args.command == "ocr":
            if getattr(args, "measure_duration", False):
                args.pipeline_start_ts = time.time()
            summary = args.func(args)
        elif args.command == "images":
            if getattr(args, "measure_duration", False):
                args.pipeline_start_ts = time.time()
            summary = args.func(args)
        elif args.command == "md2csv":
            args.func(args)
        else:
            # Individual stages
            args.func(args)  # mypyはここでargs.funcが存在することを確認できない
    except PipelineError as e:
        error_summary = {
            "status": "failed",
            "command": args.command,
            "error_code": e.code,
            "message": str(e),
        }
        exit_code = _exit_code_for_error(e.code)
        error_summary["exit_code"] = exit_code
        if wants_json:
            _emit_json(error_summary, to_stdout=bool(args.json), json_out=args.json_out)
        raise SystemExit(exit_code)
    except Exception as e:
        error_summary = {
            "status": "failed",
            "command": args.command,
            "error_code": "internal_error",
            "message": str(e),
        }
        exit_code = EXIT_INTERNAL
        error_summary["exit_code"] = exit_code
        if wants_json:
            _emit_json(error_summary, to_stdout=bool(args.json), json_out=args.json_out)
        raise SystemExit(exit_code)

    if summary is not None:
        summary["command"] = args.command
        exit_code = _exit_code_for_summary(summary)
        summary["exit_code"] = exit_code
        if wants_json:
            _emit_json(summary, to_stdout=bool(args.json), json_out=args.json_out)
        if exit_code != EXIT_SUCCESS:
            raise SystemExit(exit_code)


if __name__ == "__main__":  # pragma: no cover
    main()
