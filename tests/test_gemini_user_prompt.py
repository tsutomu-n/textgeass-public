import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "fixtures/..", "..", "src")))

from textgeass.ocr.gemini_ocr import GeminiOCRConfig, GeminiOCRProcessor  # noqa: E402
from textgeass.config.settings import Settings  # noqa: E402


@pytest.mark.parametrize("custom_prompt", ["TEST_PROMPT", "名前だけをCSVで出力してください。"])
def test_gemini_user_prompt_override(monkeypatch, custom_prompt: str):
    """GeminiOCRConfig.user_prompt が指定された場合、_get_user_prompt がそれを優先することを検証"""
    # ダミーAPIキーを設定してクライアント初期化エラーを回避
    monkeypatch.setenv("GOOGLE_API_KEY", "DUMMY")

    config = GeminiOCRConfig(user_prompt=custom_prompt)
    settings = Settings()

    processor = GeminiOCRProcessor(config, settings)
    assert processor._get_user_prompt() == custom_prompt
