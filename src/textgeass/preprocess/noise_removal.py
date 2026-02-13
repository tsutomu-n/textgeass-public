"""Noise removal utilities."""

import logging
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def remove_noise(
    image: np.ndarray,
    method: Literal["gaussian", "median", "bilateral", "nlm", "auto"] = "auto",
    ksize: int = 3,
    sigma_color: float = 75,
    sigma_space: float = 75,
    h: float = 10,
    template_window_size: int = 7,
    search_window_size: int = 21,
) -> np.ndarray:
    """
    画像からノイズを除去します。マルチモーダルLLM向けに最適化されています。

    Args:
        image (np.ndarray): 入力画像（グレースケールまたはカラー）
        method (str): ノイズ除去の方法
            - 'gaussian': ガウシアンフィルター（単純なノイズ除去）
            - 'median': メディアンフィルター（ゴミノイズに効果的）
            - 'bilateral': バイラテラルフィルター（エッジを保存しながらノイズ除去）
            - 'nlm': 非局所平均法（Non-Local Means）（高品質なノイズ除去、計算コストが高い）
            - 'auto': 画像の特性に基づいて自動選択
        ksize (int): ガウシアンとメディアンフィルターのカーネルサイズ（奇数である必要あり）
        sigma_color (float): バイラテラルフィルターの色空間のシグマ値
        sigma_space (float): バイラテラルフィルターの座標空間のシグマ値
        h (float): NLMフィルターのフィルター強度パラメータ（大きいほどノイズ除去が強くなる）
        template_window_size (int): NLMフィルターのテンプレートウィンドウサイズ
        search_window_size (int): NLMフィルターの検索ウィンドウサイズ

    Returns:
        np.ndarray: ノイズ除去後の画像
    """
    try:
        # 入力画像の検証
        if image is None or image.size == 0:
            logger.error("無効な入力画像です")
            return image

        # カーネルサイズの検証（テスト期待: 偶数は例外）
        if ksize % 2 == 0 or ksize < 1:
            raise ValueError("blur_ksize must be a positive odd integer")

        # 'auto'メソッドの場合、画像のノイズレベルを評価して最適な方法を選択
        if method == "auto":
            # グレースケールに変換（カラー画像の場合）
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()

            # ラプラシアンフィルタを適用してノイズレベルを評価
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

            # ノイズレベルに基づいて方法を選択
            if laplacian_var < 100:  # ノイズが少ない
                logger.info(f"ノイズレベルが低いです（{laplacian_var:.2f}）。ガウシアンフィルターを使用します。")
                method = "gaussian"
            elif laplacian_var < 500:  # 中程度のノイズ
                logger.info(f"中程度のノイズレベルです（{laplacian_var:.2f}）。バイラテラルフィルターを使用します。")
                method = "bilateral"
            elif laplacian_var < 1000:  # 高いノイズ
                logger.info(f"高いノイズレベルです（{laplacian_var:.2f}）。メディアンフィルターを使用します。")
                method = "median"
            else:  # 非常に高いノイズ
                logger.info(f"非常に高いノイズレベルです（{laplacian_var:.2f}）。非局所平均法を使用します。")
                method = "nlm"

        # 選択された方法に基づいてノイズ除去を適用
        if method == "gaussian":
            # ガウシアンフィルター（単純で高速）
            result = cv2.GaussianBlur(image, (ksize, ksize), 0)
            logger.info(f"ガウシアンフィルターを適用しました（ksize={ksize}）")

        elif method == "median":
            # メディアンフィルター（ゴミノイズに効果的）
            result = cv2.medianBlur(image, ksize)
            logger.info(f"メディアンフィルターを適用しました（ksize={ksize}）")

        elif method == "bilateral":
            # バイラテラルフィルター（エッジを保存しながらノイズ除去）
            result = cv2.bilateralFilter(image, ksize, sigma_color, sigma_space)
            logger.info(
                f"バイラテラルフィルターを適用しました（ksize={ksize}, sigma_color={sigma_color}, sigma_space={sigma_space}）"
            )

        elif method == "nlm":
            # 非局所平均法（高品質なノイズ除去、計算コストが高い）
            if len(image.shape) == 3:
                # カラー画像の場合
                result = cv2.fastNlMeansDenoisingColored(image, None, h, h, template_window_size, search_window_size)
            else:
                # グレースケール画像の場合
                result = cv2.fastNlMeansDenoising(image, None, h, template_window_size, search_window_size)
            logger.info(
                f"非局所平均法を適用しました（h={h}, template_window_size={template_window_size}, search_window_size={search_window_size}）"
            )

        # Literal型で定義されているため、ここには到達しないはずだが、型チェックのために削除

        return result

    except ValueError as e:
        # パラメータ異常は呼び出し側で検知させる
        raise
    except Exception as e:
        logger.error(f"ノイズ除去中にエラーが発生しました: {e}")
        # エラーが発生した場合は元の画像を返す
        return image


def estimate_noise(image: np.ndarray) -> float:
    """
    画像のノイズレベルを推定します。

    Args:
        image (np.ndarray): 入力画像

    Returns:
        float: 推定されたノイズレベル
    """
    try:
        # グレースケールに変換（カラー画像の場合）
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # ラプラシアンフィルタを適用してノイズレベルを評価
        # float型にキャストして戻り値の型を明確にする
        noise_level = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        logger.info(f"推定されたノイズレベル: {noise_level:.2f}")

        return noise_level

    except Exception as e:
        logger.error(f"ノイズレベル推定中にエラーが発生しました: {e}")
        return 0.0
