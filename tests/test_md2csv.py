import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from textgeass.cli import md2csv  # noqa: E402


class DummyArgs:
    def __init__(self, config: str, job_name: str, output: str | None = None):
        self.config = config
        self.job_name = job_name
        self.output = output


def test_md2csv_creates_data_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # ダミー設定ファイルを作成
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "ocr_results_dir: 'ocr_results'\n",
        encoding="utf-8",
    )

    # ocr_results/<job>/md にダミーmdを2つ作成
    job_name = "test_job"
    md_dir = tmp_path / "ocr_results" / job_name / "md"
    md_dir.mkdir(parents=True)

    md1 = md_dir / "a_gray.md"
    md1.write_text(
        "名称,北緯_度,北緯_分,北緯_秒,東経_度,東経_分,東経_秒,備考\n"
        "A工,36,13,55.88,138,37,40.11,\n",
        encoding="utf-8",
    )

    md2 = md_dir / "b_gray.md"
    md2.write_text(
        "名称,北緯_度,北緯_分,北緯_秒,東経_度,東経_分,東経_秒,備考\n"
        "B工,35,10,10.00,137,20,20.00,\n",
        encoding="utf-8",
    )

    # カレントディレクトリをtmp_pathに切り替えて実行
    monkeypatch.chdir(tmp_path)
    args = DummyArgs(config=str(config_path), job_name=job_name, output=None)

    md2csv(args)

    out_csv = tmp_path / "ocr_results" / job_name / "data.csv"
    assert out_csv.exists()
    content = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert content[0] == "名称,北緯_度,北緯_分,北緯_秒,東経_度,東経_分,東経_秒,備考"
    assert "A工,36,13,55.88,138,37,40.11," in content[1:]
    assert "B工,35,10,10.00,137,20,20.00," in content[1:]
