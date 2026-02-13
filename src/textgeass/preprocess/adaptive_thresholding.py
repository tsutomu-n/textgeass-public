"""Adaptive thresholding utilities."""

import logging
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def adaptive_threshold(
    image: np.ndarray,
    method: Literal["gaussian", "mean", "otsu", "triangle", "auto"] = "gaussian",
    max_value: int = 255,
    block_size: int = 11,
    c: float = 2.0,
    invert: bool = False,
) -> np.ndarray:
    """
    適応的二値化を適用します。マルチモーダルLLM向けに最適化されています。

    Args:
        image (np.ndarray): 入力グレースケール画像
        method (str): 二値化の方法
            - 'gaussian': ガウシアン適応的二値化
            - 'mean': 平均値適応的二値化
            - 'otsu': 大津の二値化（大域画像全体に対して適用）
            - 'triangle': 三角法二値化（大域画像全体に対して適用）
            - 'auto': 画像の特性に基づいて自動選択
        max_value (int): 二値化後の最大値
        block_size (int): 適応的二値化のブロックサイズ（奇数である必要あり）
        c (float): 適応的二値化の定数値
        invert (bool): Trueの場合、結果を反転します（THRESH_BINARY_INVを使用）

    Returns:
        np.ndarray: 二値化後の画像
    """
    try:
        # 入力画像の検証
        if image is None or image.size == 0:
            logger.error("無効な入力画像です")
            return image

        # グレースケールに変換（カラー画像の場合）
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # ブロックサイズの検証
        if block_size % 2 == 0 or block_size < 3:
            logger.warning(
                f"Invalid block_size: {block_size}. Must be a positive odd integer >= 3. Using block_size=11 instead."
            )
            block_size = 11

        # 二値化タイプの設定
        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

        # 'auto'メソッドの場合、画像の特性に基づいて最適な方法を選択
        if method == "auto":
            # ヒストグラムの分析
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            hist_std = np.std(hist)
            hist_range = np.max(gray) - np.min(gray)

            # ヒストグラムが二峰性の場合は大津法が適している
            if hist_std > 50 and hist_range > 100:
                logger.info("二峰性ヒストグラムを検出しました。大津法を使用します。")
                method = "otsu"
            # コントラストが低い場合は適応的方法が適している
            elif hist_range < 80:
                logger.info("低コントラスト画像を検出しました。ガウシアン適応的二値化を使用します。")
                method = "gaussian"
            # それ以外は三角法を試す
            else:
                logger.info("三角法二値化を使用します。")
                method = "triangle"

        # 選択された方法に基づいて二値化を適用
        if method == "gaussian":
            # ガウシアン適応的二値化
            result = cv2.adaptiveThreshold(
                gray,
                max_value,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                thresh_type,
                block_size,
                c,
            )
            logger.info(f"ガウシアン適応的二値化を適用しました（block_size={block_size}, c={c}）")

        elif method == "mean":
            # 平均値適応的二値化
            result = cv2.adaptiveThreshold(gray, max_value, cv2.ADAPTIVE_THRESH_MEAN_C, thresh_type, block_size, c)
            logger.info(f"平均値適応的二値化を適用しました（block_size={block_size}, c={c}）")

        elif method == "otsu":
            # 大津の二値化（大域画像全体に対して適用）
            _, result = cv2.threshold(gray, 0, max_value, thresh_type + cv2.THRESH_OTSU)
            logger.info("大津の二値化を適用しました")

        elif method == "triangle":
            # 三角法二値化（大域画像全体に対して適用）
            _, result = cv2.threshold(gray, 0, max_value, thresh_type + cv2.THRESH_TRIANGLE)
            logger.info("三角法二値化を適用しました")

        # Literal型で定義されているため、ここには到達しないはずだが、型チェックのために削除

        return result

    except Exception as e:
        logger.error(f"適応的二値化中にエラーが発生しました: {e}")
        # エラーが発生した場合は元の画像を返す
        return image


def simple_threshold(image: np.ndarray, threshold: int = 127, max_value: int = 255, invert: bool = False) -> np.ndarray:
    """
    単純な二値化を適用します。

    Args:
        image (np.ndarray): 入力画像
        threshold (int): 二値化の閾値
        max_value (int): 二値化後の最大値
        invert (bool): Trueの場合、結果を反転します

    Returns:
        np.ndarray: 二値化後の画像
    """
    try:
        # グレースケールに変換（カラー画像の場合）
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # 二値化タイプの設定
        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

        # 単純な二値化を適用
        _, result = cv2.threshold(gray, threshold, max_value, thresh_type)
        logger.info(f"単純な二値化を適用しました（threshold={threshold}, max_value={max_value}, invert={invert}）")

        return result

    except Exception as e:
        logger.error(f"単純な二値化中にエラーが発生しました: {e}")
        # エラーが発生した場合は元の画像を返す
        return image
