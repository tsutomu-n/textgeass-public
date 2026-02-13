"""OCR enhancement helpers."""

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def _load_variant(image_path: str, suffix: str) -> Optional[np.ndarray]:
    """同じディレクトリにある派生画像（*_suffix.png）を探して読み込む。"""
    path = Path(image_path)
    candidate = path.with_name(f"{path.stem}_{suffix}.png")
    if candidate.exists():
        img = cv2.imread(str(candidate))
        if img is not None:
            return img
    return None


def load_best_available_variant(image_path: str) -> Optional[np.ndarray]:
    """既存の派生画像から品質が高そうなものを優先して取得。"""
    preference = [
        "deskewed",
        "contrast",
        "denoised",
        "optimized",
        "binary",
        "gray",
        "original",
    ]
    for suf in preference:
        img = _load_variant(image_path, suf)
        if img is not None:
            return img
    return None


def enhanced_contrast(image_path: str | np.ndarray) -> np.ndarray:
    """CLAHEベースのコントラスト強調。既存派生画像があればそれを再利用。"""
    if isinstance(image_path, str):
        reuse = _load_variant(image_path, "contrast")
        if reuse is not None:
            return reuse
        image = cv2.imread(image_path)
    else:
        image = image_path
    if image is None:
        raise ValueError("画像の読み込みに失敗しました")

    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l_channel)
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
    return enhanced


def advanced_denoise(image_path: str | np.ndarray) -> np.ndarray:
    """NLMeansベースのノイズ除去。既存派生画像があれば再利用。"""
    if isinstance(image_path, str):
        reuse = _load_variant(image_path, "denoised")
        if reuse is not None:
            return reuse
        image = cv2.imread(image_path)
    else:
        image = image_path
    if image is None:
        raise ValueError("画像の読み込みに失敗しました")

    if len(image.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)


def upscale_image(image_path: str | np.ndarray, scale: float = 2.0) -> np.ndarray:
    """解像度スケーリング。既存派生画像があれば再利用（_optimized相当）。"""
    if isinstance(image_path, str):
        reuse = _load_variant(image_path, "optimized")
        if reuse is not None:
            return reuse
        image = cv2.imread(image_path)
    else:
        image = image_path
    if image is None:
        raise ValueError("画像の読み込みに失敗しました")

    height, width = image.shape[:2]
    return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_CUBIC)
