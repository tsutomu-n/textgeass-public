"""Resolution optimization utilities."""

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def optimize_resolution(
    image: np.ndarray,
    target_ppi: int = 300,
    original_ppi: Optional[float] = None,
    max_dimension: Optional[int] = None,
    preserve_aspect_ratio: bool = True,
) -> np.ndarray:
    """
    画像の解像度を最適化します。マルチモーダルLLMのOCR性能は約300 PPIで最適化されます。

    Args:
        image (np.ndarray): 入力画像
        target_ppi (int): 目標解像度（PPI）、デフォルトは300 PPI
        original_ppi (Optional[int]): 元画像の解像度（PPI）、不明な場合はNone
        max_dimension (Optional[int]): 最大画像サイズ（ピクセル）、メモリ制約がある場合に指定

    Returns:
        np.ndarray: 最適化された解像度の画像
    """
    try:
        # 元の画像サイズ
        height, width = image.shape[:2]

        # 解像度が不明な場合はデフォルト72 PPIと仮定
        effective_original_ppi = original_ppi or 72.0

        # スケーリング係数を計算
        scale_factor = target_ppi / effective_original_ppi

        # サイズ上限がある場合、過剰な拡大を事前に抑制
        if max_dimension:
            max_scale_by_dim = max_dimension / max(height, width)
            if scale_factor > max_scale_by_dim:
                logger.info(
                    "max_dimension 制約によりスケールを抑制します: "+
                    f"scale {scale_factor:.2f} → {max_scale_by_dim:.2f}"
                )
                scale_factor = max_scale_by_dim

        # 新しいサイズを計算
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)

        # 元のサイズと大きく変わらない場合はスキップ
        if 0.95 <= scale_factor <= 1.05:
            logger.info(f"現在の解像度が目標に近いため ({effective_original_ppi} PPI)、リサイズをスキップします")
            return image

        logger.info(f"画像解像度を最適化します: {original_ppi} PPI → {target_ppi} PPI")
        logger.info(f"画像サイズ: {width}x{height} → {new_width}x{new_height}")

        # 拡大の場合はINTER_CUBIC、縮小の場合はINTER_AREA
        interpolation = cv2.INTER_CUBIC if scale_factor > 1 else cv2.INTER_AREA

        resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
        if not preserve_aspect_ratio:
            return resized
        # preserve_aspect_ratio が True の場合も、cv2.resize が比率を維持するため追加処理なし
        return resized

    except Exception as e:
        logger.error(f"解像度最適化中にエラーが発生しました: {e}")
        # エラーが発生した場合は元の画像を返す
        return image


def calculate_ppi(width_px: int, height_px: int, width_in: float, height_in: float) -> Optional[float]:
    """
    ピクセル寸法と物理寸法からPPIを計算します。
    いずれかの寸法が0/未指定の場合は None を返す。
    """
    try:
        if width_in and height_in and width_in > 0 and height_in > 0:
            # mmが渡されるケースに対応（25.4mm=1in）
            if width_in > 10 or height_in > 10:
                width_in /= 25.4
                height_in /= 25.4
            ppi_w = width_px / width_in
            ppi_h = height_px / height_in
            return (ppi_w + ppi_h) / 2
    except Exception as e:
        logger.error(f"PPI計算に失敗しました: {e}")
    return None


def resize_to_target_ppi(
    image: np.ndarray,
    original_ppi: float,
    target_ppi: float,
    max_dimension: Optional[int] = None,
    preserve_aspect_ratio: bool = True,
) -> np.ndarray:
    """
    テスト互換API: current_ppi, target_ppi の順で受け取りリサイズする。
    """
    return optimize_resolution(
        image,
        target_ppi=target_ppi,
        original_ppi=original_ppi,
        max_dimension=max_dimension,
        preserve_aspect_ratio=preserve_aspect_ratio,
    )
