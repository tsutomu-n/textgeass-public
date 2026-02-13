"""
Gemini APIを使用した改良版OCRプロセッサモジュール
"""

import logging
import os
import tempfile
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from google import genai
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .gemini_processor import GeminiProcessor
from .common import normalize_media_resolution
from ..preprocess.adaptive_thresholding import adaptive_threshold
from ..preprocess.contrast_enhancement import enhance_contrast
from ..preprocess.noise_removal import remove_noise
from ..preprocess.ocr_enhancements import load_best_available_variant
from ..preprocess.skew_correction import correct_skew
from ..config.settings import Settings

# ロガーの設定
logger = logging.getLogger(__name__)


@dataclass
class GeminiOCRConfigV2:
    """Gemini OCR固有の設定クラス（改良版）"""

    model: str = "gemini-3-flash-preview"
    user_prompt: Optional[str] = None
    base_prompt: Optional[str] = None
    domain_prompt: Optional[str] = None
    prompt_joiner: str = "\n\n"
    temperature: float = 0.0
    confidence_threshold: float = 0.85
    max_retries: int = 3
    retry_delay: int = 2
    max_output_tokens: int = 4096
    domain_terms_path: Optional[str] = None
    media_resolution: Optional[str] = "MEDIUM"


class ContentTypeV2(Enum):
    """コンテンツタイプ"""

    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    EQUATION = "equation"
    UNKNOWN = "unknown"


class GeminiOCRProcessorV2:
    """Gemini APIを使用した改良版OCRプロセッサ"""

    def __init__(
        self,
        ocr_config: Optional[GeminiOCRConfigV2] = None,
        settings: Optional[Settings] = None,
    ):
        """
        Gemini OCRプロセッサの初期化

        Args:
            ocr_config: Gemini OCR設定
            settings: 全体設定
        """
        self.ocr_config = ocr_config or GeminiOCRConfigV2()
        self.settings = settings or Settings()

        # GeminiProcessorの初期化
        self.gemini = GeminiProcessor()

        # ドメイン用語の読み込み
        self.domain_terms: List[str] = []
        if self.ocr_config.domain_terms_path:
            self._load_domain_terms()

    def _load_domain_terms(self):
        """ドメイン専門用語の読み込み"""
        try:
            import json

            path = self.ocr_config.domain_terms_path
            if path is not None and os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.domain_terms = data.get("terms", [])
                    logger.info(f"{len(self.domain_terms)}個のドメイン用語を読み込みました")
            else:
                logger.warning(f"ドメイン用語ファイルが見つかりません: {path}")
        except Exception as e:
            logger.error(f"ドメイン用語の読み込みに失敗しました: {e}")

    def _get_default_prompt(self) -> str:
        """OCR用の既定プロンプトを返す"""
        return """あなたは土木施工管理技士試験問題のOCRエキスパートです。
        1. 画像から全テキストを正確に抽出し、元の表記・レイアウトを維持してください。
        2. 出力形式: 必ずMarkdown形式で構造化してください。
        3. 表の場合: Markdownテーブル形式で再現し、セル結合や複雑なレイアウトも保持してください。
        4. 箇条書きや番号付きリスト: 正確に再現してください。
        5. 図や数式: 図表番号とキャプションを含め、図中のテキストも抽出してください。
        6. 特殊記号: ©, ®, ™, §などの特殊記号も正確に抽出してください。
        7. 不明瞭な部分: @@不明瞭@@と明示してください。
        """

    def _get_user_prompt(self) -> str:
        """ユーザープロンプトを組み立てる（v1と同じ優先順位）。"""
        if getattr(self.ocr_config, "user_prompt", None):
            return str(self.ocr_config.user_prompt)
        parts = [
            str(self.ocr_config.base_prompt).strip() if getattr(self.ocr_config, "base_prompt", None) else "",
            str(self.ocr_config.domain_prompt).strip() if getattr(self.ocr_config, "domain_prompt", None) else "",
        ]
        parts = [p for p in parts if p]
        if parts:
            joiner = str(getattr(self.ocr_config, "prompt_joiner", "\n\n") or "\n\n")
            return joiner.join(parts)
        return self._get_default_prompt()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((genai.errors.ServerError, TimeoutError, ConnectionError)),
        reraise=True,
    )
    def process_image(self, image_path: str) -> Dict[str, Any]:
        """
        画像を処理してOCR結果を返す

        Args:
            image_path: 処理する画像のパス

        Returns:
            OCR結果と信頼度を含む辞書
        """
        try:
            logger.info(f"OCR処理開始: {image_path}")

            # 画像の読み込み
            image = load_best_available_variant(image_path)
            if image is None:
                image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"画像の読み込みに失敗しました: {image_path}")

            # 前処理
            processed_image = self._preprocess_image(image)

            # 一時ファイルとして保存
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
                temp_path = temp_file.name
                cv2.imwrite(temp_path, processed_image)

            try:
                # ユーザープロンプト（user_prompt > base+domain > default）
                user_prompt = self._get_user_prompt()

                # Gemini APIでOCR処理
                media_res = normalize_media_resolution(self.ocr_config.media_resolution)
                ocr_text = self.gemini.process_image(
                    image_source=temp_path,
                    prompt=user_prompt,
                    model=self.ocr_config.model,
                    media_resolution=media_res.name if media_res else None,
                )

                # 結果の検証
                result = self._validate_result(ocr_text)
                result["original_image"] = image_path

                logger.info(f"OCR処理完了: 信頼度={result['confidence']:.2f}, 要レビュー={result['needs_review']}")
                return result
            finally:
                # 一時ファイルの削除
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

        except Exception as e:
            logger.error(f"OCR処理中にエラーが発生しました: {e}")
            raise

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        OCR前の画像前処理

        Args:
            image: 処理する画像

        Returns:
            前処理済み画像
        """
        processed = image.copy()

        if self.settings.apply_grayscale and len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

        if self.settings.apply_noise_removal:
            processed = remove_noise(
                processed,
                method=self.settings.noise_removal_method,
                ksize=self.settings.blur_ksize,
                sigma_color=self.settings.sigma_color,
                sigma_space=self.settings.sigma_space,
                h=self.settings.nlm_h,
            )

        if self.settings.apply_skew_correction:
            processed = correct_skew(processed, method=self.settings.skew_detection_method)

        if self.settings.apply_contrast_enhancement:
            processed = enhance_contrast(
                processed,
                method=self.settings.contrast_method,
                brightness=self.settings.brightness,
                contrast=self.settings.contrast,
                clip_limit=self.settings.clip_limit,
            )

        if self.settings.apply_adaptive_thresholding:
            processed = adaptive_threshold(
                processed,
                method=self.settings.thresholding_method,
                block_size=self.settings.block_size,
                c=self.settings.c_value,
                invert=self.settings.invert_binary,
            )

        return processed

    def _validate_result(self, ocr_text: str) -> Dict[str, Any]:
        """OCR結果の検証"""
        # ドメイン用語スコア
        domain_score = self._calculate_domain_term_score(ocr_text)

        # 構造スコア
        structure_score = self._validate_structure(ocr_text)

        # 不明瞭な部分の比率
        unclear_pattern = "@@不明瞭@@"
        unclear_count = ocr_text.count(unclear_pattern)
        total_chars = len(ocr_text)
        unclear_ratio = unclear_count / total_chars if total_chars > 0 else 0

        # 総合信頼度スコア（ドメイン用語30%、構造40%、不明瞭さ30%）
        confidence = domain_score * 0.3 + structure_score * 0.4 + (1 - unclear_ratio) * 0.3

        # レビューが必要かどうか
        needs_review = confidence < self.ocr_config.confidence_threshold

        return {
            "text": ocr_text,
            "confidence": confidence,
            "domain_score": domain_score,
            "structure_score": structure_score,
            "unclear_ratio": unclear_ratio,
            "needs_review": needs_review,
        }

    def _calculate_domain_term_score(self, text: str) -> float:
        """
        ドメイン用語の検出率を計算

        Args:
            text: OCRテキスト

        Returns:
            ドメイン用語スコア（0.0〜1.0）
        """
        if not self.domain_terms:
            # ドメイン用語がない場合は中間値を返す
            return 0.5

        # 検出されたドメイン用語の数
        detected_terms = 0
        for term in self.domain_terms:
            if term.lower() in text.lower():
                detected_terms += 1

        # 検出率を計算（最低0.3、最大1.0）
        if len(self.domain_terms) > 0:
            base_score = detected_terms / len(self.domain_terms)
            # 最低スコアを0.3に設定（ドメイン用語が少ない場合でも極端に低くならないように）
            return max(0.3, base_score)
        else:
            return 0.5

    def _validate_structure(self, text: str) -> float:
        """
        構造の検証（表や箇条書きなど）

        Args:
            text: OCRテキスト

        Returns:
            構造スコア（0.0〜1.0）
        """
        # 構造要素のパターン
        patterns = {
            "table": ["|", "+-", "---"],
            "list": ["- ", "* ", "1. ", "2. "],
            "heading": ["# ", "## ", "### "],
            "code_block": ["```", "    "],
            "equation": ["$$", "$"],
        }

        # 各パターンの検出数
        detected = 0
        total_patterns = len(patterns)

        for category, pattern_list in patterns.items():
            for pattern in pattern_list:
                if pattern in text:
                    detected += 1
                    break  # カテゴリごとに1回だけカウント

        # Markdownの構造が検出されない場合は低いスコア
        if detected == 0:
            return 0.4

        # 検出率を計算（最低0.4、最大1.0）
        base_score = detected / total_patterns
        return max(0.4, base_score)


class OCRErrorRecoveryV2:
    """OCRエラーリカバリークラス（改良版）"""

    def __init__(self, ocr_processor: GeminiOCRProcessorV2):
        """
        OCRエラーリカバリーの初期化

        Args:
            ocr_processor: OCRプロセッサ
        """
        self.ocr_processor = ocr_processor

    def recover_low_confidence(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """低信頼度結果のリカバリー処理"""
        if not result.get("needs_review", False):
            # レビューが不要な場合はそのまま返す
            return result

        logger.info(f"低信頼度結果のリカバリー開始: 信頼度={result['confidence']:.2f}")

        image_path = result.get("original_image")
        if not image_path or not os.path.exists(image_path):
            logger.warning("リカバリー処理に必要な元画像が見つかりません")
            return result

        # 異なる前処理手法を試す
        recovery_methods = [
            self._apply_enhanced_contrast,
            self._apply_advanced_denoising,
            self._apply_resolution_scaling,
        ]

        best_result = result

        for method in recovery_methods:
            try:
                # 前処理を適用
                processed_path = method(image_path)
                if not processed_path:
                    continue

                # 再度OCR処理
                new_result = self.ocr_processor.process_image(processed_path)

                # 一時ファイルの削除
                if os.path.exists(processed_path) and processed_path != image_path:
                    os.unlink(processed_path)

                # より良い結果が得られた場合は更新
                if new_result["confidence"] > best_result["confidence"]:
                    logger.info(f"より良い結果が得られました: {method.__name__}, 信頼度={new_result['confidence']:.2f}")
                    best_result = new_result

                    # 十分な信頼度が得られた場合は終了
                    if not best_result.get("needs_review", False):
                        break

            except Exception as e:
                logger.error(f"リカバリー処理中にエラーが発生しました: {method.__name__}, {e}")

        logger.info(f"リカバリー処理完了: 最終信頼度={best_result['confidence']:.2f}")
        return best_result

    def _apply_enhanced_contrast(self, image_path: str) -> Optional[str]:
        """強化されたコントラスト調整を適用"""
        try:
            # 画像の読み込み
            image = cv2.imread(image_path)
            if image is None:
                return None

            # グレースケール変換
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # CLAHE（コントラスト制限付き適応的ヒストグラム平坦化）
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

            # 一時ファイルとして保存
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
                temp_path = temp_file.name
                cv2.imwrite(temp_path, enhanced)
                return temp_path

        except Exception as e:
            logger.error(f"コントラスト強調処理中にエラーが発生しました: {e}")
            return None

    def _apply_advanced_denoising(self, image_path: str) -> Optional[str]:
        """高度なノイズ除去を適用"""
        try:
            # 画像の読み込み
            image = cv2.imread(image_path)
            if image is None:
                return None

            # ノンローカルミーンズデノイジング
            denoised = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

            # 一時ファイルとして保存
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
                temp_path = temp_file.name
                cv2.imwrite(temp_path, denoised)
                return temp_path

        except Exception as e:
            logger.error(f"ノイズ除去処理中にエラーが発生しました: {e}")
            return None

    def _apply_resolution_scaling(self, image_path: str) -> Optional[str]:
        """解像度のスケーリングを適用"""
        try:
            # 画像の読み込み
            image = cv2.imread(image_path)
            if image is None:
                return None

            # 2倍にスケーリング
            height, width = image.shape[:2]
            scaled = cv2.resize(image, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)

            # 一時ファイルとして保存
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
                temp_path = temp_file.name
                cv2.imwrite(temp_path, scaled)
                return temp_path

        except Exception as e:
            logger.error(f"解像度スケーリング処理中にエラーが発生しました: {e}")
            return None


class ContentSegmenterV2:
    """コンテンツセグメンテーションクラス（改良版）"""

    def segment_image(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        画像をコンテンツタイプ別にセグメント化

        Args:
            image: 入力画像

        Returns:
            セグメント情報のリスト
        """
        # グレースケール変換
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 二値化
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # ノイズ除去
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # 輪郭検出
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        segments = []

        for i, contour in enumerate(contours):
            # 小さすぎる輪郭は無視
            if cv2.contourArea(contour) < 500:
                continue

            # バウンディングボックス
            x, y, w, h = cv2.boundingRect(contour)

            # セグメント画像の切り出し
            segment_img = image[y : y + h, x : x + w]

            # コンテンツタイプの分類
            content_type = self._classify_segment(segment_img)

            segments.append(
                {
                    "segment_id": i,
                    "segment_type": content_type.value,
                    "segment_bbox": (x, y, w, h),
                    "segment_image": segment_img,
                }
            )

        # 位置情報でソート（上から下、左から右）
        segments = sorted(segments, key=lambda s: (s["segment_bbox"][1], s["segment_bbox"][0]))

        return segments

    def _classify_segment(self, image: np.ndarray) -> ContentTypeV2:
        """
        セグメントのコンテンツタイプを分類

        Args:
            image: セグメント画像

        Returns:
            コンテンツタイプ
        """
        # グレースケール変換
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 特徴量の計算

        # 1. 水平・垂直線の検出（表の特徴）
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)

        h_lines = 0
        v_lines = 0

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if abs(x2 - x1) > abs(y2 - y1):
                    h_lines += 1
                else:
                    v_lines += 1

        # 表の特徴: 水平線と垂直線が多い
        if h_lines >= 3 and v_lines >= 3:
            return ContentTypeV2.TABLE

        # 2. テキスト密度の計算
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        text_density = np.sum(binary == 255) / (binary.shape[0] * binary.shape[1])

        # 3. アスペクト比
        aspect_ratio = image.shape[1] / image.shape[0] if image.shape[0] > 0 else 0

        # 図の特徴: テキスト密度が低く、アスペクト比が特定の範囲内
        if text_density < 0.2 and 0.5 < aspect_ratio < 2.0:
            return ContentTypeV2.FIGURE

        # 数式の特徴: テキスト密度が中程度で、アスペクト比が広い
        if 0.1 < text_density < 0.3 and aspect_ratio > 3.0:
            return ContentTypeV2.EQUATION

        # デフォルトはテキスト
        return ContentTypeV2.TEXT
