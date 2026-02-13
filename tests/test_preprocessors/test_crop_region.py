import os
import sys

import cv2
import numpy as np
import pytest

# モジュールのインポートパスを追加
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from textgeass.preprocess.image_processor import process_image


def test_process_image_with_crop(tmp_path):
    """crop_enabled が有効な場合に指定領域だけが処理されることを検証"""
    height, width = 300, 200
    image = np.ones((height, width), dtype=np.uint8) * 128

    input_path = tmp_path / "input.png"
    cv2.imwrite(str(input_path), image)

    output_dir = tmp_path / "out"
    os.makedirs(output_dir, exist_ok=True)

    # ページの上 1/3 × 左 1/2 のみを対象にする
    result = process_image(
        input_path=str(input_path),
        output_folder=str(output_dir),
        apply_grayscale=True,
        apply_noise_removal=False,
        apply_contrast_enhancement=False,
        apply_skew_correction=False,
        apply_adaptive_thresholding=False,
        apply_resolution_optimization=False,
        crop_enabled=True,
        crop_top_ratio=0.0,
        crop_left_ratio=0.0,
        crop_bottom_ratio=1.0 / 3.0,
        crop_right_ratio=0.5,
    )

    assert result

    # _original.png がクロップ後のサイズになっていることを確認
    original_path = output_dir / "input_original.png"
    assert original_path.exists()

    cropped = cv2.imread(str(original_path), cv2.IMREAD_GRAYSCALE)
    expected_h = int(height * (1.0 / 3.0))
    expected_w = int(width * 0.5)

    assert cropped.shape[0] == expected_h
    assert cropped.shape[1] == expected_w
