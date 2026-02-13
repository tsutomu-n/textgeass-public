from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from ..config.settings import load_settings, setup_logger
from ..preprocess.image_processor import process_images


def apply_preprocess_overrides(settings, args):
    """CLI引数をSettingsに適用する共通処理"""
    if hasattr(args, "grayscale") and args.grayscale is not None:
        settings.apply_grayscale = args.grayscale
    if hasattr(args, "noise_removal") and args.noise_removal is not None:
        settings.apply_noise_removal = args.noise_removal
    if hasattr(args, "contrast") and args.contrast is not None:
        settings.apply_contrast_enhancement = args.contrast
    if hasattr(args, "skew") and args.skew is not None:
        settings.apply_skew_correction = args.skew
    if hasattr(args, "threshold") and args.threshold is not None:
        settings.apply_adaptive_thresholding = args.threshold
    if hasattr(args, "resolution") and args.resolution is not None:
        settings.apply_resolution_optimization = args.resolution

    if getattr(args, "noise_method", None) is not None:
        settings.noise_removal_method = args.noise_method
    if getattr(args, "contrast_method", None) is not None:
        settings.contrast_method = args.contrast_method
    if getattr(args, "threshold_method", None) is not None:
        settings.thresholding_method = args.threshold_method
    if getattr(args, "skew_method", None) is not None:
        settings.skew_detection_method = args.skew_method
    if getattr(args, "target_ppi", None) is not None:
        settings.target_ppi = args.target_ppi
    if getattr(args, "max_dimension", None) is not None:
        settings.max_dimension = args.max_dimension if args.max_dimension > 0 else None
    return settings


def apply_logging_overrides(settings, args):
    """ログ出力先のCLI上書き"""
    if getattr(args, "log_output", None):
        settings.log_output = args.log_output
    if getattr(args, "log_file", None):
        settings.log_file = args.log_file
    return settings


def add_preprocess_flags(parser: argparse.ArgumentParser) -> None:
    """前処理関連の共通フラグを追加"""
    parser.add_argument(
        "--grayscale",
        action="store_true",
        default=None,
        help="Apply grayscale conversion",
    )
    parser.add_argument(
        "--no-grayscale",
        action="store_false",
        dest="grayscale",
        default=None,
        help="Disable grayscale conversion",
    )
    parser.add_argument(
        "--noise-removal",
        action="store_true",
        default=None,
        help="Apply noise removal",
    )
    parser.add_argument(
        "--no-noise-removal",
        action="store_false",
        dest="noise_removal",
        default=None,
        help="Disable noise removal",
    )
    parser.add_argument(
        "--noise-method",
        choices=["gaussian", "median", "bilateral", "nlm", "auto"],
        help="Noise removal method",
    )
    parser.add_argument(
        "--contrast",
        action="store_true",
        default=None,
        help="Apply contrast enhancement",
    )
    parser.add_argument(
        "--no-contrast",
        action="store_false",
        dest="contrast",
        default=None,
        help="Disable contrast enhancement",
    )
    parser.add_argument(
        "--contrast-method",
        choices=["simple", "adaptive", "auto"],
        help="Contrast enhancement method",
    )
    parser.add_argument(
        "--skew",
        action="store_true",
        default=None,
        help="Apply skew correction",
    )
    parser.add_argument(
        "--no-skew",
        action="store_false",
        dest="skew",
        default=None,
        help="Disable skew correction",
    )
    parser.add_argument(
        "--skew-method",
        choices=["simple", "advanced", "text_based"],
        help="Skew detection method",
    )
    parser.add_argument(
        "--threshold",
        action="store_true",
        default=None,
        help="Apply thresholding",
    )
    parser.add_argument(
        "--no-threshold",
        action="store_false",
        dest="threshold",
        default=None,
        help="Disable thresholding",
    )
    parser.add_argument(
        "--threshold-method",
        choices=["gaussian", "mean", "otsu", "triangle", "auto"],
        help="Thresholding method",
    )
    parser.add_argument(
        "--resolution",
        action="store_true",
        default=None,
        help="Apply resolution optimization",
    )
    parser.add_argument(
        "--no-resolution",
        action="store_false",
        dest="resolution",
        default=None,
        help="Disable resolution optimization",
    )
    parser.add_argument(
        "--target-ppi",
        type=int,
        help="Target PPI for resolution optimization",
    )
    parser.add_argument(
        "--max-dimension",
        type=int,
        help="Max long-side pixels after optimization (<=0 で無制限)",
    )


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


class PipelineError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _run_subprocess(cmd: List[str], cwd: Path | None = None, check: bool = True) -> None:
    """Run *cmd* in a subprocess and stream its output.

    Args:
        cmd: Command list, e.g. ``[sys.executable, "script.py"]``.
        cwd: Working directory for the subprocess.
        check: When *True* (default) raise ``CalledProcessError`` if the
            command exits with a non-zero status.
    """
    logging.debug("Executing subprocess: %s", " ".join(cmd))

    # `text=True` streams as str, not bytes ➜ easier to read.
    result = subprocess.run(cmd, cwd=cwd, check=check, text=True)
    logging.debug("Subprocess exited with code %s", result.returncode)


# ---------------------------------------------------------------------------
# Stage 1 – PDF ➜ PNG conversion
# ---------------------------------------------------------------------------


def _find_pdf2png_script(base_dir: Path) -> Path:
    """textgeass/tools/pdf/pdf_to_png/pdf2png.py を優先して探す"""
    candidates = [
        base_dir / "tools" / "pdf" / "pdf_to_png" / "pdf2png.py",
        base_dir / "pdf" / "pdf_to_png" / "pdf2png.py",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError("pdf2png.py が見つかりません。src/textgeass/tools/pdf/pdf_to_png/ に配置してください。")


def _resolve_pdf_config(path_str: str, base_dir: Path) -> Path:
    """pdf2png用コンフィグの優先解決。textgeass/tools 前置きを自動補完"""
    path = Path(path_str)
    # 絶対パス指定はそのまま
    if path.is_absolute() and path.exists():
        return path
    # カレント/プロジェクト直下で存在すれば採用
    if path.exists():
        return path.resolve()
    # textgeass/tools を補う
    tools_path = base_dir / (Path("tools") / path if path.parts and path.parts[0] != "tools" else path)
    if tools_path.exists():
        return tools_path.resolve()
    raise FileNotFoundError(f"PDF変換設定が見つかりません: {path_str}")


def convert_pdfs(args: argparse.Namespace) -> None:
    """Invoke the existing *pdf2png.py* script.

    We call the script via *python -m* to ensure the correct interpreter is
    used (the same one that runs this CLI).
    """
    base_dir = Path(__file__).resolve().parents[1]
    repo_root = Path(__file__).resolve().parents[3]
    try:
        pdf2png_script = _find_pdf2png_script(base_dir)
    except FileNotFoundError as e:
        logging.error(str(e))
        raise PipelineError("input_error", str(e))

    try:
        config_path = _resolve_pdf_config(args.pdf_config, base_dir)
    except FileNotFoundError as e:
        logging.error(str(e))
        raise PipelineError("input_error", str(e))

    overrides = {}
    if getattr(args, "pdf_input", None):
        input_dir = Path(args.pdf_input).resolve()
        if not input_dir.exists():
            raise PipelineError("input_not_found", f"PDF入力ディレクトリが存在しません: {input_dir}")
        overrides["input_directory"] = str(input_dir)
    if getattr(args, "pdf_output", None):
        overrides["output_directory"] = str(Path(args.pdf_output).resolve())
    if getattr(args, "pdf_log_file", None):
        overrides["log_file"] = str(Path(args.pdf_log_file).resolve())
    if getattr(args, "pdf_verbose", None) is True:
        overrides["verbose"] = True

    config_path_to_use = config_path
    if overrides:
        import tempfile

        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            cfg.update(overrides)
            tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
            with tmp as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            config_path_to_use = Path(tmp.name)
        except Exception as e:
            logging.error(f"PDF変換設定の上書きに失敗しました: {e}")
            raise PipelineError("config_error", f"PDF変換設定の上書きに失敗しました: {e}")

    cmd: List[str] = [
        sys.executable,
        str(pdf2png_script),
        "--config",
        str(config_path_to_use),
    ]

    # 軽いPPIチェック（300〜600推奨をガイド）
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        dpi = cfg.get("dpi", 300)
        if dpi < 200:
            logging.warning(f"DPI {dpi} は低めです。300以上を推奨します。")
        if dpi > 600:
            logging.warning(f"DPI {dpi} は高めです。600以下を推奨します。")
    except Exception:
        pass

    try:
        _run_subprocess(cmd, cwd=repo_root if repo_root.exists() else None)
    except subprocess.CalledProcessError as e:
        raise PipelineError("internal_error", f"PDF変換に失敗しました: {e}")


# ---------------------------------------------------------------------------
# Stage 2 – Image preprocessing
# ---------------------------------------------------------------------------


def preprocess_images(args: argparse.Namespace) -> None:
    """
    Run the image preprocessing stage using *image_processor.py*.

    This function has been enhanced to handle subdirectories in the input folder.
    It will process each subdirectory separately if they exist.
    """
    # 設定を読み込み、コマンドライン引数で上書きする
    settings = load_settings(args.config)
    settings = apply_preprocess_overrides(settings, args)
    override_input = getattr(args, "preprocess_input", None) or getattr(args, "input", None)
    override_output = getattr(args, "processed", None) or getattr(args, "preprocess_output", None)
    if override_input:
        settings.input_folder = str(override_input)
    if override_output:
        settings.output_folder = str(override_output)
    settings = apply_logging_overrides(settings, args)
    setup_logger(settings)

    _apply_crop_config(settings, getattr(args, "crop_config", None))

    if getattr(args, "print_effective_config", False):
        print(settings.model_dump())
        return

    # 元の入力ディレクトリを保存
    base_input_dir = settings.input_folder
    logging.info(f"入力ディレクトリ: {base_input_dir}")

    if not os.path.exists(base_input_dir):
        message = f"入力ディレクトリ {base_input_dir} が存在しません"
        logging.error(message)
        raise PipelineError("input_not_found", message)

    # 元の出力ディレクトリを保存
    base_output_dir = settings.output_folder

    # 現在の設定を表示
    logging.info("現在の前処理設定:")
    logging.info(f"  グレースケール変換: {settings.apply_grayscale}")
    logging.info(f"  ノイズ除去: {settings.apply_noise_removal} (方法: {settings.noise_removal_method})")
    logging.info(f"  コントラスト強調: {settings.apply_contrast_enhancement} (方法: {settings.contrast_method})")
    logging.info(f"  傾き補正: {settings.apply_skew_correction} (方法: {settings.skew_detection_method})")
    logging.info(f"  二値化: {settings.apply_adaptive_thresholding} (方法: {settings.thresholding_method})")
    logging.info(f"  解像度最適化: {settings.apply_resolution_optimization} (PPI: {settings.target_ppi})")
    logging.info(
        "  クロップ: %s (top=%s, left=%s, bottom=%s, right=%s)",
        settings.crop_enabled,
        settings.crop_top_ratio,
        settings.crop_left_ratio,
        settings.crop_bottom_ratio,
        settings.crop_right_ratio,
    )

    # サブディレクトリを確認
    subdirs = []
    for item in os.listdir(base_input_dir):
        item_path = os.path.join(base_input_dir, item)
        if os.path.isdir(item_path):
            subdirs.append(item)

    # サブディレクトリがある場合、各サブディレクトリを個別に処理
    total_subdirs = len(subdirs) if subdirs else 1  # サブディレクトリがない場合はベースディレクトリのみ
    total_processed = 0

    if subdirs:
        logging.info(f"{len(subdirs)} 個のサブディレクトリを処理します")

        for subdir in subdirs:
            subdir_path = os.path.join(base_input_dir, subdir)
            logging.info(f"サブディレクトリ {subdir} を処理します")

            # 入力ディレクトリを更新
            settings.input_folder = subdir_path

            # 出力ディレクトリを更新（サブディレクトリの名前を保持）
            settings.output_folder = os.path.join(base_output_dir, subdir)

            try:
                # 処理実行
                process_images(settings)
                total_processed += 1
            except Exception as e:
                logging.error(f"サブディレクトリ {subdir_path} の処理中にエラーが発生しました: {e}")

            # 出力ディレクトリ設定を元に戻す
            settings.output_folder = base_output_dir

    # サブディレクトリがない場合、またはサブディレクトリ処理後にベースディレクトリも処理
    else:
        logging.info("サブディレクトリが見つかりません。ベースディレクトリを処理します。")
        try:
            # 設定を元に戻す
            settings.input_folder = base_input_dir
            settings.output_folder = base_output_dir

            # 処理実行
            process_images(settings)
            total_processed += 1
        except Exception as e:
            logging.error(f"ベースディレクトリ {base_input_dir} の処理中にエラーが発生しました: {e}")

    # 設定を元に戻す
    settings.input_folder = base_input_dir

    logging.info(f"合計 {total_processed}/{total_subdirs} 個のディレクトリを処理しました")


def _apply_crop_config(settings, crop_config_path: str | None) -> None:
    """crop設定ファイルを読み込み、Settingsに適用する（オプション）"""
    if not crop_config_path:
        return
    try:
        with open(crop_config_path, "r", encoding="utf-8") as f:
            crop_config_data = yaml.safe_load(f) or {}
        # top-level に書いても、crop: ネストに書いてもOKとする
        crop_cfg = crop_config_data.get("crop", crop_config_data)
        settings.crop_enabled = bool(crop_cfg.get("enabled", True))
        if "top_ratio" in crop_cfg:
            settings.crop_top_ratio = float(crop_cfg["top_ratio"])
        if "left_ratio" in crop_cfg:
            settings.crop_left_ratio = float(crop_cfg["left_ratio"])
        if "bottom_ratio" in crop_cfg:
            settings.crop_bottom_ratio = float(crop_cfg["bottom_ratio"])
        if "right_ratio" in crop_cfg:
            settings.crop_right_ratio = float(crop_cfg["right_ratio"])
        logging.info(
            "crop_config を適用しました: enabled=%s, top=%s, left=%s, bottom=%s, right=%s",
            settings.crop_enabled,
            settings.crop_top_ratio,
            settings.crop_left_ratio,
            settings.crop_bottom_ratio,
            settings.crop_right_ratio,
        )
    except FileNotFoundError:
        message = f"crop設定ファイルが見つかりません: {crop_config_path}"
        logging.error(message)
        raise PipelineError("input_not_found", message)
    except Exception as e:
        message = f"crop設定ファイルの読み込みまたは適用に失敗しました: {e}"
        logging.error(message)
        raise PipelineError("config_error", message)


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if "rate limit" in msg or "ratelimit" in msg or "too many requests" in msg or "429" in msg:
        return True
    try:
        from google import genai

        rate_limit_cls = getattr(genai.errors, "RateLimitError", None)
        if rate_limit_cls and isinstance(exc, rate_limit_cls):
            return True
        if isinstance(exc, genai.errors.ServerError) and ("rate" in msg or "429" in msg):
            return True
    except Exception:
        return False
    return False


def _classify_ocr_exception(exc: Exception) -> Tuple[str, str]:
    msg = str(exc) or exc.__class__.__name__
    if _is_rate_limit_error(exc):
        return ("rate_limit", msg)
    if isinstance(exc, FileNotFoundError):
        return ("input_not_found", msg)
    if isinstance(exc, ValueError) and ("API_KEY" in msg or "api key" in msg.lower()):
        return ("api_key_missing", msg)
    return ("error", msg)


def run_images(args: argparse.Namespace) -> Dict[str, Any]:
    """
    画像（原本）から実行するパイプライン: preprocess → OCR

    - PDF変換は行わない
    - 前処理は必須
    """
    settings = load_settings(args.config)
    settings = apply_preprocess_overrides(settings, args)
    settings = apply_logging_overrides(settings, args)
    setup_logger(settings)

    raw_input_dir = Path(args.input)
    if not raw_input_dir.exists():
        message = f"入力ディレクトリ {raw_input_dir} が存在しません"
        logging.error(message)
        raise PipelineError("input_not_found", message)

    processed_dir = Path(getattr(args, "processed", None) or (Path(settings.output_folder) / raw_input_dir.name))

    # 前処理
    _apply_crop_config(settings, getattr(args, "crop_config", None))
    settings.input_folder = str(raw_input_dir)
    settings.output_folder = str(processed_dir)

    if getattr(args, "print_effective_config", False):
        print(settings.model_dump())
        return {"status": "success"}

    if getattr(args, "measure_duration", False):
        args.pipeline_start_ts = time.time()

    process_images(settings)

    # OCR: 前処理済みフォルダを入力として渡す
    args.input = str(processed_dir)
    return run_ocr(args)


# ---------------------------------------------------------------------------
# Post-processing – Markdown (OCR結果) ➜ CSV
# ---------------------------------------------------------------------------


def md2csv(args: argparse.Namespace) -> None:
    """
    OCR結果のMarkdownファイル群から data.csv を生成するユーティリティ。

    想定レイアウト:
      ocr_results/<job_name>/
        ├─ md/   ... *.md (中身はヘッダー付きCSVのみ)
        └─ data.csv  ... ここに集約出力
    """

    # 設定から ocr_results_dir を取得
    settings = load_settings(args.config)
    base_results_dir = Path(args.output or settings.ocr_results_dir)

    job_name = args.job_name
    job_dir = base_results_dir / job_name
    md_dir = job_dir / "md"
    out_csv = job_dir / "data.csv"

    if not md_dir.exists():
        logging.error(f"Markdownディレクトリが見つかりません: {md_dir}")
        raise SystemExit(1)

    # gray派生のみを集約対象とする（*_gray.md）
    md_files = sorted(md_dir.glob("*_gray.md"))
    if not md_files:
        logging.error(f"Markdownファイルが見つかりません: {md_dir}")
        raise SystemExit(1)

    logging.info("md2csv を実行します: job=%s, md_dir=%s, output=%s", job_name, md_dir, out_csv)

    header_written = False
    header_line: str | None = None

    def _extract_csv_blocks(text: str) -> list[list[str]]:
        """
        Markdownテキストから ```csv ブロックを抽出して行リストのリストとして返す。
        ブロックがない場合は空リスト。
        """
        blocks: list[list[str]] = []
        in_block = False
        current: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not in_block and stripped.startswith("```csv"):
                in_block = True
                current = []
                continue
            if in_block:
                if stripped.startswith("```"):
                    if current:
                        blocks.append(current)
                    in_block = False
                    current = []
                else:
                    if stripped:
                        current.append(stripped)
        return blocks

    with out_csv.open("w", encoding="utf-8", newline="") as f_out:
        for md_path in md_files:
            text = md_path.read_text(encoding="utf-8")

            # 1. ```csv ブロックがあればそれを優先的に使用
            csv_blocks = _extract_csv_blocks(text)
            if csv_blocks:
                for block in csv_blocks:
                    if not block:
                        continue
                    current_header = block[0]
                    data_lines = block[1:]

                    if not header_written:
                        header_line = current_header
                        f_out.write(header_line + "\n")
                        header_written = True
                    else:
                        if header_line is not None and current_header != header_line:
                            logging.warning("異なるヘッダーを持つCSVブロックを検出しました: %s", md_path)

                    for row in data_lines:
                        f_out.write(row + "\n")
                continue

            # 2. フォールバック: ファイル全体がCSVのみで構成されている場合
            lines = [line for line in text.splitlines() if line.strip()]
            if not lines:
                continue

            current_header = lines[0]
            data_lines = lines[1:]

            if not header_written:
                header_line = current_header
                f_out.write(header_line + "\n")
                header_written = True
            else:
                if header_line is not None and current_header != header_line:
                    logging.warning("異なるヘッダーを持つファイルを検出しました: %s", md_path)

            for row in data_lines:
                f_out.write(row + "\n")

    logging.info("md2csv 完了: %s", out_csv)


# ---------------------------------------------------------------------------
# Stage 3 – OCR
# ---------------------------------------------------------------------------


def run_ocr(args: argparse.Namespace) -> Dict[str, Any]:
    """Run OCR on images.

    This function supports different OCR engines, including Gemini OCR.
    Returns a summary dictionary for machine-readable output.
    """
    import json
    from pathlib import Path

    import yaml

    # 設定の読み込み
    settings = load_settings(args.config)
    settings = apply_preprocess_overrides(settings, args)
    settings = apply_logging_overrides(settings, args)
    setup_logger(settings)
    base_settings = settings.model_copy(deep=True)

    def _read_prompt_profile(profile: str) -> str:
        candidate = Path(profile)
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
        repo_root = Path(__file__).resolve().parents[3]
        base_dirs = [
            repo_root / "prompts" / "domains",
            repo_root / "prompts",
        ]
        if candidate.suffix:
            for base_dir in base_dirs:
                resolved = base_dir / candidate
                if resolved.is_file():
                    return resolved.read_text(encoding="utf-8")
        else:
            for base_dir in base_dirs:
                md_candidate = base_dir / f"{profile}.md"
                if md_candidate.is_file():
                    return md_candidate.read_text(encoding="utf-8")
                txt_candidate = base_dir / f"{profile}.txt"
                if txt_candidate.is_file():
                    return txt_candidate.read_text(encoding="utf-8")
        raise FileNotFoundError(f"prompt_profile が見つかりません: {profile}")

    # 共通の入出力設定を先に確定
    input_dir = Path(args.input or settings.output_folder)
    input_type = getattr(args, "input_type", "auto")
    pdf_output_dir = Path(getattr(args, "pdf_output", None) or settings.input_folder)
    pdf_config_path = getattr(args, "pdf_config", None)

    def _model_short(model_str: str) -> str:
        m = model_str.replace("models/", "").replace("gemini-", "")
        if m.startswith("2.5-flash-lite"):
            return "g25flashlite"
        if m.startswith("2.5-flash"):
            return "g25flash"
        if m.startswith("2.5-pro"):
            return "g25pro"
        if m.startswith("3-pro"):
            return "g3pro"
        return "".join(c for c in m if c.isalnum()) or "model"

    def _auto_job_name(active_model: str):
        # job_name 未指定時の簡易命名: YYYYMMDD-HHMM-<inputdir>-<modelshort>
        ts = datetime.now().strftime("%Y%m%d-%H%M")
        src = Path(args.input or settings.output_folder).name or "input"
        model_short = _model_short(active_model)
        return f"{ts}-{src}-{model_short}"

    # job_name 決定（base_config 確定後に再設定するため、いったん仮置き）
    job_name = getattr(args, "job_name", None) or settings.job_name
    base_output_dir = Path(args.output or settings.ocr_results_dir)
    pdf_conversion_used = False
    pdf_files: List[Path] = []

    if getattr(args, "print_effective_config", False):
        print(settings.model_dump())
        return {"status": "success"}

    if not input_dir.exists():
        message = f"入力パスが存在しません: {input_dir}"
        logging.error(message)
        raise PipelineError("input_not_found", message)

    if input_dir.is_file():
        if input_type == "pdf" or (input_type == "auto" and input_dir.suffix.lower() == ".pdf"):
            pdf_files = [input_dir]
    elif input_dir.is_dir() and input_type in {"auto", "pdf"}:
        candidates = sorted(input_dir.glob("*.pdf"))
        if input_type == "pdf":
            pdf_files = candidates
        elif candidates:
            image_candidates: List[Path] = []
            for ext in settings.image_formats:
                image_candidates.extend(list(input_dir.glob(f"*.{ext}")))
            if not image_candidates:
                pdf_files = candidates

    if pdf_files:
        pdf_conversion_used = True
        base_dir = Path(__file__).resolve().parents[1]
        default_pdf_config = base_dir / "tools" / "pdf" / "pdf_to_png" / "config.json"
        pdf_config_path = pdf_config_path or str(default_pdf_config)
        try:
            resolved_config = _resolve_pdf_config(str(pdf_config_path), base_dir)
        except FileNotFoundError as e:
            raise PipelineError("input_error", str(e))

        from ..tools.pdf.pdf_to_png import pdf2png as pdf2png_module

        try:
            pdf_config = pdf2png_module.load_config(str(resolved_config))
        except Exception as e:
            raise PipelineError("config_error", f"PDF変換設定の読み込みに失敗しました: {e}")

        if getattr(args, "pdf_output", None) is None:
            pdf_output_dir = Path(pdf_config.output_directory)
        pdf_config.output_directory = str(pdf_output_dir)
        os.makedirs(pdf_output_dir, exist_ok=True)

        errors: List[Tuple[Path, Exception]] = []
        conversion_start = time.time()
        logging.info("PDF変換を開始します (対象: %d件)", len(pdf_files))
        with ThreadPoolExecutor(max_workers=pdf_config.concurrent_jobs) as executor:
            future_to_pdf = {
                executor.submit(pdf2png_module.convert_pdf_to_png, str(pdf_file), pdf_config): pdf_file
                for pdf_file in pdf_files
            }
            for future in as_completed(future_to_pdf):
                pdf_file = future_to_pdf[future]
                try:
                    future.result()
                except Exception as e:
                    logging.error("PDF変換に失敗しました: %s (%s)", pdf_file, e)
                    errors.append((pdf_file, e))

        if not errors:
            try:
                import fitz  # PyMuPDF
            except Exception as e:
                raise PipelineError("internal_error", f"PDFページ数の検証に失敗しました: {e}")

            for pdf_file in pdf_files:
                try:
                    with fitz.open(str(pdf_file)) as doc:
                        total_pages = doc.page_count
                except Exception as e:
                    errors.append((pdf_file, e))
                    continue

                output_subdir = pdf_output_dir / pdf_file.stem
                ext = str(pdf_config.image_format).lower()
                missing = []
                for page in range(1, total_pages + 1):
                    expected = output_subdir / f"{pdf_file.stem}_page_{page:03d}.{ext}"
                    if not expected.exists():
                        missing.append(str(expected))
                        continue
                    try:
                        if expected.stat().st_mtime < conversion_start - 1:
                            missing.append(str(expected))
                    except FileNotFoundError:
                        missing.append(str(expected))
                if missing:
                    errors.append((pdf_file, RuntimeError(f"出力不足: {len(missing)}件")))

        if errors:
            message = f"PDF変換に失敗しました: {len(errors)}件"
            raise PipelineError("pdf_conversion_failed", message)

        if len(pdf_files) == 1:
            input_dir = pdf_output_dir / pdf_files[0].stem
            args.recursive = False
        else:
            input_dir = pdf_output_dir
            args.recursive = True

    # OCRエンジンの選択
    engine_value = args.engine or getattr(settings, "ocr_engine", None) or "gemini"
    ocr_engine = engine_value.lower()

    processor_with_segments = None
    effective_use_segments = bool(getattr(args, "use_segments", False) or settings.use_segments)
    effective_enable_recovery = bool(getattr(args, "enable_recovery", False) or settings.enable_recovery)

    if ocr_engine == "gemini":
        from dotenv import load_dotenv

        from ..ocr.gemini_ocr import (
            ContentSegmenter,
            GeminiOCRConfig,
            GeminiOCRProcessor,
            MultimodalOCRProcessor,
            OCRErrorRecovery,
        )

        # 環境変数の読み込み
        load_dotenv()

        # APIキー（GOOGLE_API_KEY なければ GEMINI_API_KEY を参照）
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            message = "GOOGLE_API_KEY または GEMINI_API_KEY が設定されていません。.envを確認してください。"
            logging.error(message)
            raise PipelineError("api_key_missing", message)

        # Gemini OCR設定の読み込み
        gemini_config = GeminiOCRConfig()
        model_from_config = False
        config_source = args.ocr_config or args.config
        if config_source and os.path.exists(config_source):
            try:
                with open(config_source, "r", encoding="utf-8") as f:
                    config_data = yaml.safe_load(f) or {}
                    gemini_config_data = config_data.get("gemini_ocr", {})

                    # 設定の適用
                    if "model" in gemini_config_data:
                        gemini_config.model = gemini_config_data["model"]
                        model_from_config = True
                    if "temperature" in gemini_config_data:
                        gemini_config.temperature = float(gemini_config_data["temperature"])
                    if "confidence_threshold" in gemini_config_data:
                        gemini_config.confidence_threshold = float(gemini_config_data["confidence_threshold"])
                    if "max_retries" in gemini_config_data:
                        gemini_config.max_retries = int(gemini_config_data["max_retries"])
                    if "retry_delay" in gemini_config_data:
                        gemini_config.retry_delay = int(gemini_config_data["retry_delay"])
                    if "retry_jitter_ratio" in gemini_config_data:
                        gemini_config.retry_jitter_ratio = float(gemini_config_data["retry_jitter_ratio"])
                    if "domain_terms_path" in gemini_config_data:
                        gemini_config.domain_terms_path = gemini_config_data["domain_terms_path"]
                    if "fallback_models" in gemini_config_data:
                        raw_models = gemini_config_data["fallback_models"] or []
                        if isinstance(raw_models, (list, tuple)):
                            gemini_config.fallback_models = [str(m) for m in raw_models if m]
                        else:
                            gemini_config.fallback_models = [str(raw_models)]
                    if "media_resolution" in gemini_config_data:
                        gemini_config.media_resolution = str(gemini_config_data["media_resolution"]).upper()
                    if "user_prompt" in gemini_config_data:
                        gemini_config.user_prompt = str(gemini_config_data["user_prompt"])
                    if "base_prompt" in gemini_config_data:
                        gemini_config.base_prompt = str(gemini_config_data["base_prompt"])
                    if "domain_prompt" in gemini_config_data:
                        gemini_config.domain_prompt = str(gemini_config_data["domain_prompt"])
                    if "prompt_joiner" in gemini_config_data:
                        gemini_config.prompt_joiner = str(gemini_config_data["prompt_joiner"])
                    if "prompt_profile" in gemini_config_data:
                        prompt_profile = str(gemini_config_data["prompt_profile"])
                        if prompt_profile:
                            try:
                                gemini_config.domain_prompt = _read_prompt_profile(prompt_profile)
                            except Exception as e:
                                message = f"prompt_profile の読み込みに失敗しました: {e}"
                                logging.error(message)
                                raise PipelineError("config_error", message)

                    logging.info(f"Gemini OCR設定を読み込みました: {config_source}")
            except Exception as e:
                message = f"OCR設定ファイルの読み込みに失敗しました: {e}"
                logging.error(message)
                raise PipelineError("config_error", message)

            if getattr(args, "media_resolution", None):
                gemini_config.media_resolution = args.media_resolution
            # proモデルは media_resolution 未指定が安全（INVALID_ARGUMENT 回避）
        if not model_from_config and getattr(settings, "ocr_model", None):
            gemini_config.model = str(settings.ocr_model)
        env_ocr_model = os.getenv("GEMINI_OCR_MODEL")
        env_model = os.getenv("GEMINI_MODEL")
        if env_ocr_model:
            gemini_config.model = env_ocr_model
        elif env_model:
            gemini_config.model = env_model

        # proモデルは media_resolution 未指定が安全（INVALID_ARGUMENT 回避）
        if str(gemini_config.model).startswith("gemini-2.5-pro"):
            gemini_config.media_resolution = None

        # OCRプロセッサの初期化
        try:
            ocr_processor = GeminiOCRProcessor(gemini_config, settings)
            error_recovery = OCRErrorRecovery(ocr_processor)

            # マルチモーダル処理の初期化（セグメント分割を使用する場合）
            if effective_use_segments:
                segmenter = ContentSegmenter(settings=settings)
                processor_with_segments = MultimodalOCRProcessor(ocr_processor, segmenter)

            logging.info(f"Gemini OCRプロセッサを初期化しました (モデル: {gemini_config.model})")
        except Exception as e:
            message = f"OCRプロセッサの初期化に失敗しました: {e}"
            logging.error(message)
            raise PipelineError("internal_error", message)

        base_config = gemini_config

    elif ocr_engine == "gemini_v2":
        from dotenv import load_dotenv

        from ..ocr.gemini_ocr_v2 import (
            GeminiOCRConfigV2,
            GeminiOCRProcessorV2,
            OCRErrorRecoveryV2,
        )

        load_dotenv()

        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            message = "GOOGLE_API_KEY または GEMINI_API_KEY が設定されていません。.envを確認してください。"
            logging.error(message)
            raise PipelineError("api_key_missing", message)

        gemini_config = GeminiOCRConfigV2()
        model_from_config = False
        config_source = args.ocr_config or args.config
        if config_source and os.path.exists(config_source):
            try:
                with open(config_source, "r", encoding="utf-8") as f:
                    config_data = yaml.safe_load(f) or {}
                    gemini_config_data = config_data.get("gemini_ocr", {})

                    if "model" in gemini_config_data:
                        gemini_config.model = gemini_config_data["model"]
                        model_from_config = True
                    if "temperature" in gemini_config_data:
                        gemini_config.temperature = float(gemini_config_data["temperature"])
                    if "confidence_threshold" in gemini_config_data:
                        gemini_config.confidence_threshold = float(gemini_config_data["confidence_threshold"])
                    if "max_retries" in gemini_config_data:
                        gemini_config.max_retries = int(gemini_config_data["max_retries"])
                    if "retry_delay" in gemini_config_data:
                        gemini_config.retry_delay = int(gemini_config_data["retry_delay"])
                    if "max_output_tokens" in gemini_config_data:
                        gemini_config.max_output_tokens = int(gemini_config_data["max_output_tokens"])
                    if "domain_terms_path" in gemini_config_data:
                        gemini_config.domain_terms_path = gemini_config_data["domain_terms_path"]
                    if "media_resolution" in gemini_config_data:
                        gemini_config.media_resolution = str(gemini_config_data["media_resolution"]).upper()
                    if "user_prompt" in gemini_config_data:
                        gemini_config.user_prompt = str(gemini_config_data["user_prompt"])
                    if "base_prompt" in gemini_config_data:
                        gemini_config.base_prompt = str(gemini_config_data["base_prompt"])
                    if "domain_prompt" in gemini_config_data:
                        gemini_config.domain_prompt = str(gemini_config_data["domain_prompt"])
                    if "prompt_joiner" in gemini_config_data:
                        gemini_config.prompt_joiner = str(gemini_config_data["prompt_joiner"])
                    if "prompt_profile" in gemini_config_data:
                        prompt_profile = str(gemini_config_data["prompt_profile"])
                        if prompt_profile:
                            try:
                                gemini_config.domain_prompt = _read_prompt_profile(prompt_profile)
                            except Exception as e:
                                message = f"prompt_profile の読み込みに失敗しました: {e}"
                                logging.error(message)
                                raise PipelineError("config_error", message)

                    logging.info(f"Gemini OCR v2設定を読み込みました: {config_source}")
            except Exception as e:
                message = f"OCR設定ファイルの読み込みに失敗しました: {e}"
                logging.error(message)
                raise PipelineError("config_error", message)

            if getattr(args, "media_resolution", None):
                gemini_config.media_resolution = args.media_resolution
        if not model_from_config and getattr(settings, "ocr_model", None):
            gemini_config.model = str(settings.ocr_model)
        env_ocr_model = os.getenv("GEMINI_OCR_MODEL")
        env_model = os.getenv("GEMINI_MODEL")
        if env_ocr_model:
            gemini_config.model = env_ocr_model
        elif env_model:
            gemini_config.model = env_model

        # proモデルは media_resolution 未指定が安全（INVALID_ARGUMENT 回避）
        if str(gemini_config.model).startswith("gemini-2.5-pro"):
            gemini_config.media_resolution = None

        try:
            ocr_processor = GeminiOCRProcessorV2(gemini_config, settings)
            error_recovery = OCRErrorRecoveryV2(ocr_processor)

            if effective_use_segments:
                logging.warning("gemini_v2 エンジンでは use_segments は未対応のため無視します")
            logging.info(f"Gemini OCR v2プロセッサを初期化しました (モデル: {gemini_config.model})")
        except Exception as e:
            message = f"OCRプロセッサの初期化に失敗しました: {e}"
            logging.error(message)
            raise PipelineError("internal_error", message)

        base_config = gemini_config

    else:
        logging.error(f"未サポートのOCRエンジン: {ocr_engine}")
        logging.info("サポートされているエンジン: gemini, gemini_v2")
        raise PipelineError("input_error", f"未サポートのOCRエンジン: {ocr_engine}")

    # base_config が確定したあとで job_name を補完し、出力パスを作成
    if not job_name:
        active_model = getattr(base_config, "model", getattr(args, "engine", "gemini"))
        job_name = _auto_job_name(active_model)
    output_dir = base_output_dir / job_name / "md"
    meta_dir = base_output_dir / job_name / "meta"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)
    # 共通の画像処理フロー
    image_extensions = [f".{ext}" for ext in settings.image_formats]

    if input_dir.is_dir():
        if args.recursive:
            image_files = []
            for ext in image_extensions:
                image_files.extend(list(input_dir.glob(f"**/*{ext}")))
        else:
            image_files = []
            for ext in image_extensions:
                image_files.extend(list(input_dir.glob(f"*{ext}")))
    else:
        image_files = [input_dir] if input_dir.suffix.lower() in image_extensions else []

    image_files = sorted(image_files)

    variant_suffixes = [
        "_deskewed",
        "_contrast",
        "_denoised",
        "_optimized",
        "_binary",
        "_gray",
        "_original",
    ]

    def _strip_variant_suffix(stem: str) -> str:
        for suffix in variant_suffixes:
            if stem.endswith(suffix):
                return stem[: -len(suffix)]
        return stem

    def _dedupe_variant_files(files: List[Path]) -> List[Path]:
        grouped: Dict[Tuple[Path, str], List[Path]] = {}
        for path in files:
            base_stem = _strip_variant_suffix(path.stem)
            key = (path.parent, base_stem)
            grouped.setdefault(key, []).append(path)

        deduped: List[Path] = []
        for (parent, base_stem), group_files in grouped.items():
            base_file = next((p for p in group_files if p.stem == base_stem), None)
            if base_file is not None:
                deduped.append(base_file)
            else:
                ext = group_files[0].suffix if group_files else ".png"
                deduped.append(parent / f"{base_stem}{ext}")
        return sorted(deduped)

    deduped_files = _dedupe_variant_files(image_files)
    if len(deduped_files) != len(image_files):
        logging.info("派生画像を統合: %d → %d", len(image_files), len(deduped_files))
    image_files = deduped_files

    segment_off_patterns = getattr(args, "segment_off_pattern", None) or settings.segment_off_patterns or []

    if not image_files:
        message = f"処理対象の画像が見つかりません: {input_dir}"
        logging.warning(message)
        raise PipelineError("input_not_found", message)

    logging.info(f"{len(image_files)}個の画像を処理します")
    pipeline_start = getattr(args, "pipeline_start_ts", time.time())

    high_patterns = getattr(args, "media_resolution_high_pattern", None) or []
    results: List[Dict[str, Any]] = []
    page_results: List[Dict[str, Any]] = []
    error_codes: List[str] = []
    for i, image_path in enumerate(image_files):
        try:
            if input_dir.is_dir():
                rel_path = image_path.relative_to(input_dir)
                output_base = output_dir / rel_path.parent
                meta_base = meta_dir / rel_path.parent
            else:
                output_base = output_dir
                meta_base = meta_dir

            os.makedirs(output_base, exist_ok=True)
            os.makedirs(meta_base, exist_ok=True)

            structured_suffix = settings.structured_md_suffix or ""
            raw_suffix = settings.raw_md_suffix or ""
            if settings.dual_output:
                structured_name = f"{image_path.stem}{structured_suffix}.md"
                raw_name = f"{image_path.stem}{raw_suffix}.md"
                output_file = output_base / structured_name
                output_file_raw = output_base / raw_name
            else:
                output_file = output_base / f"{image_path.stem}.md"
                output_file_raw = None

            logging.info(f"[{i + 1}/{len(image_files)}] 処理中: {image_path}")

            # per-file media_resolution ＋ 数式ページ向け前処理オプション
            rel_str = str(rel_path if input_dir.is_dir() else image_path.name)
            matched = high_patterns and any(fnmatch.fnmatch(rel_str, pat) for pat in high_patterns)
            seg_off = segment_off_patterns and any(fnmatch.fnmatch(rel_str, pat) for pat in segment_off_patterns)

            if hasattr(ocr_processor, "ocr_config"):
                ocr_processor.ocr_config.media_resolution = "HIGH" if matched else base_config.media_resolution

            # 数式ページには閾値処理と単純スキュー補正を強制適用（元設定は base_settings）
            if matched:
                tuned = base_settings.model_copy(deep=True)
                tuned.apply_adaptive_thresholding = True
                tuned.thresholding_method = tuned.thresholding_method or "otsu"
                tuned.apply_skew_correction = True
                tuned.skew_detection_method = tuned.skew_detection_method or "simple"
                ocr_processor.settings = tuned
            else:
                ocr_processor.settings = base_settings

            # セグメント分割の適用可否をファイルごとに切り替え
            current_processor = (
                processor_with_segments
                if (processor_with_segments is not None and not seg_off)
                else ocr_processor
            )

            start_time = time.time()
            result = current_processor.process_image(str(image_path))

            if result["confidence"] < getattr(base_config, "confidence_threshold", 0.85) and effective_enable_recovery:
                logging.info(f"低信頼度結果のリカバリーを試行します (信頼度: {result['confidence']:.2f})")
                result = error_recovery.recover_low_confidence(result)

            process_time = time.time() - start_time

            with open(output_file, "w", encoding="utf-8") as f:
                f.write(result["text"])

            if settings.dual_output and output_file_raw is not None:
                raw_result = current_processor.process_image(
                    str(image_path),
                    prompt_override=settings.raw_prompt,
                    enable_header_hints=False,
                )
                with open(output_file_raw, "w", encoding="utf-8") as f:
                    f.write(raw_result["text"])

            if args.save_metadata:
                meta_file = meta_base / f"{image_path.stem}_meta.json"
                meta_data = {
                    "confidence": result["confidence"],
                    "needs_review": result["needs_review"],
                    "process_time": process_time,
                    "original_image": str(image_path),
                }
                if "segment_count" in result:
                    meta_data["segment_count"] = result["segment_count"]
                    meta_data["segment_types"] = result["segment_types"]

                with open(meta_file, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=2, ensure_ascii=False)

            results.append(
                {
                    "file": str(image_path),
                    "output": str(output_file),
                    "confidence": result["confidence"],
                    "needs_review": result["needs_review"],
                    "process_time": process_time,
                }
            )
            page_result = {
                "file": str(image_path),
                "status": "success",
                "output": str(output_file),
                "confidence": result["confidence"],
                "needs_review": result["needs_review"],
                "process_time": process_time,
            }
            if settings.dual_output and output_file_raw is not None:
                page_result["output_raw"] = str(output_file_raw)
            page_results.append(page_result)

            logging.info(
                f"処理完了: {image_path.name} → {output_file.name} (信頼度: {result['confidence']:.2f}, 処理時間: {process_time:.2f}秒)"
            )

            rate_delay = getattr(args, "rate_limit_delay", None)
            rate_delay = rate_delay if rate_delay is not None else settings.rate_limit_delay
            if i < len(image_files) - 1 and rate_delay > 0:
                time.sleep(rate_delay)

        except Exception as e:
            err_code, err_msg = _classify_ocr_exception(e)
            error_codes.append(err_code)
            logging.error(f"画像の処理中にエラーが発生しました: {image_path} - {e}")
            page_results.append(
                {
                    "file": str(image_path),
                    "status": "failed",
                    "error_code": err_code,
                    "error_message": err_msg,
                }
            )
            continue

    total_images = len(image_files)
    processed = len(results)
    failed = total_images - processed
    avg_confidence = sum(r["confidence"] for r in results) / processed if processed else None
    avg_time = sum(r["process_time"] for r in results) / processed if processed else None
    review_count = sum(1 for r in results if r["needs_review"]) if processed else 0

    if results:
        summary_rows = [
            ("処理画像数", processed),
            ("平均信頼度", f"{avg_confidence:.2f}" if avg_confidence is not None else "N/A"),
            ("平均処理時間(秒)", f"{avg_time:.2f}" if avg_time is not None else "N/A"),
            ("要レビュー数", f"{review_count} ({(review_count / processed * 100):.1f}%)" if processed else "0"),
            ("出力ディレクトリ", str(output_dir)),
        ]
        col_width = max(len(str(k)) for k, _ in summary_rows) + 2
        lines = ["処理サマリー", "-" * (col_width + 24)]
        for k, v in summary_rows:
            lines.append(f"{str(k).ljust(col_width)}: {v}")
        logging.info("\n" + "\n".join(lines))

    end_ts = time.time()
    status = "success" if processed == total_images and total_images > 0 else "partial" if processed > 0 else "failed"
    merge_mode = getattr(args, "merge_mode", None)
    if merge_mode is None:
        merge_mode = "all" if settings.merge_outputs else "none"

    run_meta = {
        "job_name": job_name,
        "start_time": pipeline_start,
        "end_time": end_ts,
        "total_images": total_images,
        "processed": processed,
        "failed": failed,
        "needs_review": review_count,
        "avg_confidence": avg_confidence,
        "avg_process_time_sec": avg_time,
        "total_duration_sec": end_ts - pipeline_start,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "meta_dir": str(meta_dir),
        "model": getattr(base_config, "model", None),
        "media_resolution": getattr(base_config, "media_resolution", None),
        "use_segments": effective_use_segments,
        "segment_off_patterns": segment_off_patterns,
        "enable_recovery": effective_enable_recovery,
        "status": status,
        "page_results": page_results,
        "error_codes": sorted(set(error_codes)),
        "pdf_conversion_used": pdf_conversion_used,
        "pdf_output_dir": str(pdf_output_dir) if pdf_conversion_used else None,
        "merge_mode": merge_mode,
    }
    with open(meta_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    merged_outputs: List[str] = []
    # MDの結合出力（任意）
    if merge_mode in {"all", "per-dir"}:
        target_dirs = [output_dir]
        if merge_mode == "per-dir":
            subdirs = [p for p in output_dir.iterdir() if p.is_dir()]
            target_dirs = subdirs or [output_dir]

        for target_dir in target_dirs:
            if settings.dual_output:
                structured_path = target_dir / settings.merged_structured_name
                raw_path = target_dir / settings.merged_raw_name
                _merge_markdown_outputs(
                    target_dir,
                    settings.structured_md_suffix,
                    settings.merged_structured_name,
                    add_page_headers=True,
                )
                _merge_markdown_outputs(
                    target_dir,
                    settings.raw_md_suffix,
                    settings.merged_raw_name,
                    add_page_headers=True,
                )
                if structured_path.exists() and structured_path.stat().st_size > 0:
                    merged_outputs.append(str(structured_path))
                if raw_path.exists() and raw_path.stat().st_size > 0:
                    merged_outputs.append(str(raw_path))
            else:
                structured_path = target_dir / settings.merged_structured_name
                _merge_markdown_outputs(
                    target_dir,
                    "",
                    settings.merged_structured_name,
                    add_page_headers=True,
                )
                if structured_path.exists() and structured_path.stat().st_size > 0:
                    merged_outputs.append(str(structured_path))

    # 出力クリーンアップ（任意）
    if settings.cleanup_days is not None:
        try:
            _cleanup_outputs(days=int(settings.cleanup_days))
        except Exception as e:
            logging.warning(f"クリーンアップに失敗しました: {e}")

    if getattr(args, "measure_duration", False):
        logging.info(f"総経過時間: {run_meta['total_duration_sec']:.2f} 秒 (前処理開始→ドキュメント出力完了)")

    summary = dict(run_meta)
    summary["merged_outputs"] = merged_outputs or None
    summary["status"] = status
    summary["meta_path"] = str(meta_dir / "run_meta.json")
    return summary


def _cleanup_outputs(days: int) -> None:
    """生成物ディレクトリを日数でクリーンアップ"""
    if days <= 0:
        return
    base_dir = Path(__file__).resolve().parents[3]
    targets = [
        base_dir / "ocr_results",
        base_dir / "pdfs_images",
        base_dir / "processed_img",
    ]
    cutoff = time.time() - days * 86400
    removed = 0
    for root in targets:
        if not root.exists():
            continue
        for sub in root.iterdir():
            if not sub.is_dir():
                continue
            try:
                if sub.stat().st_mtime < cutoff:
                    shutil.rmtree(sub, ignore_errors=True)
                    removed += 1
            except FileNotFoundError:
                continue
    logging.info(f"クリーンアップ: {removed} 件削除 (対象: {', '.join(str(t) for t in targets)})")


def _merge_markdown_outputs(
    md_dir: Path,
    suffix: str,
    output_name: str,
    add_page_headers: bool = True,
) -> None:
    if not md_dir.exists():
        return
    pattern = f"*{suffix}.md"
    files = [p for p in md_dir.glob(pattern) if p.name != output_name]
    if not files or len(files) <= 1:
        return

    def _page_key(p: Path) -> tuple[int, str]:
        m = re.search(r"_page_(\d+)", p.stem)
        return (int(m.group(1)) if m else 0, p.name)

    files = sorted(files, key=_page_key)
    out_path = md_dir / output_name
    with open(out_path, "w", encoding="utf-8") as out:
        for idx, p in enumerate(files, 1):
            if add_page_headers:
                out.write(f"## page {idx}\n\n")
            out.write(p.read_text(encoding="utf-8").rstrip())
            out.write("\n\n")
