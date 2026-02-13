import os
from typing import Optional

from google.genai import types


def get_api_key() -> str:
    """環境変数から Gemini/Gemini API キーを取得する。

    優先度: GOOGLE_API_KEY → GEMINI_API_KEY
    """
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("環境変数 GOOGLE_API_KEY または GEMINI_API_KEY が設定されていません")
    return api_key


def normalize_media_resolution(res: Optional[str]) -> Optional[types.MediaResolution]:
    """文字列または None を MediaResolution Enum に正規化する。未対応文字列は None。"""
    if not res:
        return None
    res_up = str(res).upper()
    enum_key = res_up if res_up.startswith("MEDIA_RESOLUTION_") else f"MEDIA_RESOLUTION_{res_up}"
    return getattr(types.MediaResolution, enum_key, None)
