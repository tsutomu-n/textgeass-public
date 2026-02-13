"""Contrast enhancement utilities."""

import logging
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def enhance_contrast(
    image: np.ndarray,
    method: str = "adaptive",
    brightness: float = 0,
    contrast: float = 0,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    コントラストを強調します。マルチモーダルLLM向けに最適化されています。

    Args:
        image (np.ndarray): 入力画像（グレースケールまたはカラー）
        method (str): コントラスト強調の方法
            - 'simple': 単純なコントラスト調整
            - 'adaptive': 適応的ヒストグラム平坦化（CLAHE）
            - 'auto': 画像特性に基づいて自動選択
        brightness (float): 明るさの調整値。-100から100の範囲。デフォルトは0。
        contrast (float): コントラストの調整値。-100から100の範囲。デフォルトは0。
        clip_limit (float): CLAHEのクリップ制限値（適応的方法の場合のみ使用）
        tile_grid_size (Tuple[int, int]): CLAHEのタイルグリッドサイズ（適応的方法の場合のみ使用）

    Returns:
        np.ndarray: コントラスト強調後の画像
    """
    try:
        # 入力画像の検証
        if image is None or image.size == 0:
            logger.error("無効な入力画像です")
            return image

        # 画像の種類を判断（グレースケールまたはカラー）
        is_color = len(image.shape) == 3 and image.shape[2] == 3

        # 'auto'メソッドの場合、画像特性に基づいて最適な方法を選択
        if method == "auto":
            # ヒストグラムの分析
            if is_color:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            else:
                hist = cv2.calcHist([image], [0], None, [256], [0, 256])

            # ヒストグラムの標準偏差を計算
            hist_std = np.std(hist)

            # コントラストが低い場合（ヒストグラムが集中している場合）はCLAHEを使用
            if hist_std < 40:
                logger.info("低コントラスト画像を検出しました。適応的方法を使用します。")
                method = "adaptive"
            else:
                logger.info("適切なコントラスト画像を検出しました。単純な方法を使用します。")
                method = "simple"

        # 選択された方法に基づいて処理
        if method == "adaptive":
            # 適応的ヒストグラム平坦化（CLAHE）
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

            if is_color:
                # カラー画像の場合、Lab色空間で処理
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                luminance, a, b = cv2.split(lab)

                # L（輝度）チャンネルにCLAHEを適用
                luminance_clahe = clahe.apply(luminance)

                # チャンネルを結合して色空間を戻す
                enhanced_lab = cv2.merge((luminance_clahe, a, b))
                result = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            else:
                # グレースケール画像の場合、直接CLAHEを適用
                result = clahe.apply(image)

            logger.info("適応的ヒストグラム平坦化（CLAHE）を適用しました")

        else:  # 'simple'
            # 単純なコントラストと明るさの調整
            alpha = (contrast + 100) / 100  # コントラスト調整係数
            beta = brightness  # 明るさ調整値

            result = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
            logger.info(f"単純なコントラスト調整を適用しました（alpha={alpha:.2f}, beta={beta:.2f}）")

        return result

    except Exception as e:
        logger.error(f"コントラスト強調中にエラーが発生しました: {e}")
        # エラーが発生した場合は元の画像を返す
        return image


def auto_brightness_contrast(image: np.ndarray, clip_hist_percent: float = 1.0) -> np.ndarray:
    """
    画像の明るさとコントラストを自動調整します。

    Args:
        image (np.ndarray): 入力画像
        clip_hist_percent (float): ヒストグラムのクリップ率（%）

    Returns:
        np.ndarray: 調整後の画像
    """
    try:
        # グレースケールに変換（カラー画像の場合）
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # ヒストグラムの計算
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_size = len(hist)

        # ヒストグラムの累積分布関数を計算
        accumulator = [float(hist[0])]
        for i in range(1, hist_size):
            accumulator.append(accumulator[i - 1] + float(hist[i]))

        # 正規化
        maximum = accumulator[-1]
        for i in range(hist_size):
            accumulator[i] /= maximum

        # クリップするピクセル数を計算
        clip_hist_percent *= 0.01  # パーセントに変換
        min_gray = 0
        while accumulator[min_gray] < clip_hist_percent:
            min_gray += 1

        max_gray = hist_size - 1
        while accumulator[max_gray] > (1.0 - clip_hist_percent):
            max_gray -= 1

        # 明るさとコントラストの自動調整パラメータを計算
        input_range = max_gray - min_gray
        alpha = 255.0 / input_range
        beta = -min_gray * alpha

        # 調整を適用
        auto_result = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        logger.info(f"自動明るさ・コントラスト調整を適用しました（alpha={alpha:.2f}, beta={beta:.2f}）")

        return auto_result

    except Exception as e:
        logger.error(f"自動明るさ・コントラスト調整中にエラーが発生しました: {e}")
        # エラーが発生した場合は元の画像を返す
        return image
