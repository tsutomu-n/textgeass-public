"""
最新のGoogle Gemini APIを使用したテキスト生成・画像処理クラス
"""

import logging
import os
from pathlib import Path
from typing import BinaryIO, Optional, Union

from dotenv import load_dotenv
from google import genai
from google.genai import types

from .common import get_api_key, normalize_media_resolution

# 環境変数の読み込み
load_dotenv()

# ロガーの設定
logger = logging.getLogger(__name__)


class GeminiProcessor:
    """Gemini APIを使用したテキスト生成・画像処理クラス"""

    def __init__(self, api_key: Optional[str] = None):
        """
        Gemini APIクライアントの初期化

        Args:
            api_key: API Key（Noneの場合は環境変数から取得）
        """
        self.api_key = api_key or get_api_key()

        # クライアントの初期化
        self.client = genai.Client(api_key=self.api_key)
        logger.info("Gemini APIクライアントを初期化しました")

    def generate_text(
        self,
        prompt: str,
        model: str = "gemini-3-flash-preview",
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> str:
        """
        テキスト生成を実行

        Args:
            prompt: 入力プロンプト
            model: 使用するモデル名
            temperature: 生成の多様性（0.0-1.0）
            max_output_tokens: 最大出力トークン数

        Returns:
            生成されたテキスト
        """
        try:
            logger.debug(f"テキスト生成開始: モデル={model}, プロンプト長={len(prompt)}")
            response = self.client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )
            logger.debug("テキスト生成完了")
            return str(response.text)
        except Exception as e:
            logger.error(f"テキスト生成中にエラーが発生しました: {e}")
            raise

    def process_image(
        self,
        image_source: Union[str, Path, bytes, BinaryIO],
        prompt: str,
        model: str = "gemini-3-flash-preview",
        media_resolution: Optional[str] = None,
    ) -> str:
        """
        画像処理を実行

        Args:
            image_source: 画像ファイルパス、バイナリデータ、またはファイルオブジェクト
            prompt: 画像に対するプロンプト
            model: 使用するモデル名

        Returns:
            生成されたテキスト
        """
        try:
            # 画像データの取得
            image_bytes = self._get_image_bytes(image_source)
            mime_type = self._guess_mime_type(image_source)

            logger.debug(f"画像処理開始: モデル={model}, 画像サイズ={len(image_bytes)}バイト")

            # 画像とプロンプトを送信
            request_kwargs = {
                "model": model,
                "contents": [
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(text=prompt),
                            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        ],
                    )
                ],
            }
            # 公式推奨の GenerateContentConfig 経由で media_resolution を指定
            norm_res = normalize_media_resolution(media_resolution)

            if norm_res:
                try:
                    request_kwargs["config"] = types.GenerateContentConfig(media_resolution=norm_res)
                except Exception:
                    # 型不整合などで失敗する古いクライアント向けフォールバック
                    pass

            try:
                response = self.client.models.generate_content(**request_kwargs)
            except TypeError as e:
                # config が未サポートなクライアントでのフォールバック
                if "config" in request_kwargs:
                    request_kwargs.pop("config", None)
                    response = self.client.models.generate_content(**request_kwargs)
                else:
                    raise
            logger.debug("画像処理完了")
            return str(response.text)
        except Exception as e:
            logger.error(f"画像処理中にエラーが発生しました: {e}")
            raise

    def _get_image_bytes(self, image_source: Union[str, Path, bytes, BinaryIO]) -> bytes:
        """画像ソースからバイトデータを取得"""
        if isinstance(image_source, (str, Path)):
            with open(image_source, "rb") as f:
                return f.read()
        elif isinstance(image_source, bytes):
            return image_source
        elif hasattr(image_source, "read") and callable(image_source.read):
            return image_source.read()
        else:
            raise TypeError(f"サポートされていない画像ソース形式: {type(image_source)}")

    def _guess_mime_type(self, image_source: Union[str, Path, bytes, BinaryIO]) -> str:
        """画像ソースからMIMEタイプを推測"""
        if isinstance(image_source, (str, Path)):
            path = str(image_source).lower()
            if path.endswith(".jpg") or path.endswith(".jpeg"):
                return "image/jpeg"
            elif path.endswith(".png"):
                return "image/png"
            elif path.endswith(".webp"):
                return "image/webp"
            elif path.endswith(".gif"):
                return "image/gif"
        # デフォルト
        return "image/jpeg"
