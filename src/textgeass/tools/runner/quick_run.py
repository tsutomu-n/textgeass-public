#!/usr/bin/env python3
"""
最小インタラクティブランチャー（個人用）

ステップ:
 1) PDFを一覧表示して番号選択（デフォルトは最新更新の先頭）
 2) モデル選択: g25flash (default) / g25pro / g25flashlite
 3) オプション選択: use_segments / enable_recovery / media_resolution(MEDIUM/HIGH)
 4) ジョブ名自動生成を確認して実行

依存: なし（標準入力のみ）
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
import tempfile
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
INPUT_DIR = ROOT / "inputs"
DEFAULT_CFG = "config.yaml"
DEFAULT_PDF_CFG = str(Path(__file__).resolve().parents[1] / "pdf" / "pdf_to_png" / "config.json")
DEFAULT_OCR_CFG = "ocr_config.yaml"


def list_pdfs():
    pdfs = sorted(INPUT_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pdfs


def pick_pdf(pdfs):
    print("PDFを選択してください（Enterでデフォルト=先頭）")
    for idx, p in enumerate(pdfs, 1):
        print(f"  {idx}: {p.name}")
    choice = input("> ").strip()
    if choice == "" or not choice.isdigit():
        return pdfs[0]
    i = int(choice)
    if 1 <= i <= len(pdfs):
        return pdfs[i - 1]
    return pdfs[0]


def pick_model():
    options = ["gemini-3-flash-preview", "gemini-2.5-pro", "gemini-3-flash-preview-lite"]
    print("モデルを選択（Enterで1）:")
    for i, m in enumerate(options, 1):
        print(f"  {i}: {m}")
    choice = input("> ").strip()
    if choice == "" or not choice.isdigit():
        return options[0]
    i = int(choice)
    if 1 <= i <= len(options):
        return options[i - 1]
    return options[0]


def pick_options():
    use_segments = input("use_segments? [y/N] (default: N): ").strip().lower()
    use_segments = use_segments == "y"
    enable_recovery = input("enable_recovery? [y/N] (default: N): ").strip().lower()
    enable_recovery = enable_recovery == "y"
    print("media_resolution: 1) MEDIUM [default]  2) HIGH")
    mr = input("> ").strip()
    media_resolution = "HIGH" if mr == "2" else "MEDIUM"
    return use_segments, enable_recovery, media_resolution


def model_short(m: str) -> str:
    m = m.replace("models/", "").replace("gemini-", "")
    if m.startswith("2.5-flash-lite"):
        return "g25flashlite"
    if m.startswith("2.5-flash"):
        return "g25flash"
    if m.startswith("2.5-pro"):
        return "g25pro"
    if m.startswith("3-pro"):
        return "g3pro"
    return "".join(c for c in m if c.isalnum()) or "model"


def gen_job_name(pdf: Path, model: str) -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M")
    pdfbase = pdf.stem
    return f"{ts}-{pdfbase}-{model_short(model)}"


def main():
    pdfs = list_pdfs()
    if not pdfs:
        print("inputs/ にPDFがありません。")
        return
    pdf = pick_pdf(pdfs)
    model = pick_model()
    use_segments, enable_recovery, media_resolution = pick_options()
    job_name = gen_job_name(pdf, model)

    print("\n=== 確認 ===")
    print(f"PDF: {pdf}")
    print(f"model: {model}")
    print(f"use_segments: {use_segments}")
    print(f"enable_recovery: {enable_recovery}")
    print(f"media_resolution: {media_resolution}")
    print(f"job_name: {job_name}")
    go = input("実行しますか? [Y/n]: ").strip().lower()
    if go == "n":
        print("キャンセルしました。")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pdf_dir = Path(tmpdir) / "pdfs"
        tmp_pdf_dir.mkdir(parents=True, exist_ok=True)
        tmp_pdf = tmp_pdf_dir / pdf.name
        tmp_pdf.write_bytes(pdf.read_bytes())

        tmp_pdf_cfg = Path(tmpdir) / "pdf_config.json"
        pdf_cfg = {
            "input_directory": str(tmp_pdf_dir),
            "output_directory": str(ROOT / "pdfs_images"),  # 既存の出力規約に合わせる
            "max_dimension": 1980,
            "dpi": 300,
            "color_mode": "grayscale",
            "image_format": "PNG",
            "concurrent_jobs": 4,
            "trim_enabled": False,
            "trim_threshold": 0.1,
            "timeout": 120,
            "retry_attempts": 3,
        }
        tmp_pdf_cfg.write_text(json.dumps(pdf_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            "uv",
            "run",
            "python",
            "-m",
            "textgeass.cli",
            "-c",
            DEFAULT_CFG,
            "run",
            "--pdf-config",
            str(tmp_pdf_cfg),
            "--ocr-config",
            DEFAULT_OCR_CFG,
            "--media-resolution",
            media_resolution,
            "--job-name",
            job_name,
            "--engine",
            "gemini",
        ]
        if use_segments:
            cmd.append("--use-segments")
        if enable_recovery:
            cmd.append("--enable-recovery")
        cmd.append("--recursive")

        # 実行
        print("\n実行コマンド:")
        print(" ".join(cmd))
        env = os.environ.copy()
        env["IMG_OCR_INPUT"] = str(pdf)  # 使わないが将来用
        subprocess.run(cmd, check=True, cwd=ROOT)
        print(f"\n完了: ocr_results/{job_name}/md に出力しました。")



if __name__ == "__main__":
    main()
