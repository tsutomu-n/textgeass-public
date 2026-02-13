"""
解像度最適化モジュールのテスト
"""

import os
import sys
import pytest
import numpy as np

# モジュールのインポートパスを追加
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

from textgeass.preprocess.resolution_optimizer import (
    optimize_resolution,
    calculate_ppi,
    resize_to_target_ppi,
)


def test_calculate_ppi():
    """PPI計算機能のテスト"""
    # テスト用の画像を作成（100x100ピクセル、1インチ = 25.4mm）
    width_px, height_px = 100, 100
    width_mm, height_mm = 25.4, 25.4  # 1インチ

    # 期待値: 100 PPI (100ピクセル/1インチ)
    expected_ppi = 100.0

    # 実際の計算結果
    actual_ppi = calculate_ppi(width_px, height_px, width_mm, height_mm)

    # 浮動小数点の比較なので、許容誤差を設定
    assert abs(actual_ppi - expected_ppi) < 0.01


def test_resize_to_target_ppi():
    """ターゲットPPIへのリサイズ機能のテスト"""
    # テスト用の画像を作成（100x100ピクセル、グレースケール）
    test_image = np.ones((100, 100), dtype=np.uint8) * 128

    # 現在のPPI: 100 PPI、ターゲットPPI: 300 PPI
    # 期待値: 300/100 = 3倍のサイズ（300x300ピクセル）
    current_ppi = 100.0
    target_ppi = 300.0
    expected_shape = (300, 300)

    # リサイズ実行
    resized_image = resize_to_target_ppi(test_image, current_ppi, target_ppi)

    # 結果の検証
    assert resized_image.shape[:2] == expected_shape


def test_optimize_resolution():
    """解像度最適化機能のテスト"""
    # テスト用の画像を作成（100x100ピクセル、グレースケール）
    test_image = np.ones((100, 100), dtype=np.uint8) * 128

    # ターゲットPPI: 300 PPI（デフォルト値）
    # 現在のPPIは不明なので、デフォルト値（72 PPI）が使用されるはず
    # 期待値: 300/72 ≈ 4.17倍のサイズ（約417x417ピクセル）
    target_ppi = 300
    expected_min_size = 400  # 概算

    # 最適化実行
    optimized_image = optimize_resolution(test_image, target_ppi=target_ppi)

    # 結果の検証（サイズが増加していることを確認）
    assert optimized_image.shape[0] >= expected_min_size
    assert optimized_image.shape[1] >= expected_min_size


def test_optimize_resolution_max_dimension_caps_upscale():
    """max_dimension が過剰拡大を抑えることを検証"""
    test_image = np.ones((300, 600), dtype=np.uint8) * 128

    optimized_image = optimize_resolution(test_image, target_ppi=600, max_dimension=1200)

    assert max(optimized_image.shape[:2]) <= 1200
    # 元画像よりは拡大されていること
    assert optimized_image.shape[0] > 300


def test_preserve_aspect_ratio():
    """アスペクト比維持機能のテスト"""
    # テスト用の非正方形画像を作成（100x200ピクセル、グレースケール）
    test_image = np.ones((100, 200), dtype=np.uint8) * 128
    original_aspect_ratio = 200 / 100  # 2.0

    # 最適化実行（アスペクト比維持）
    optimized_image = optimize_resolution(test_image, target_ppi=300, preserve_aspect_ratio=True)

    # 結果のアスペクト比を計算
    new_aspect_ratio = optimized_image.shape[1] / optimized_image.shape[0]

    # アスペクト比が維持されていることを確認（許容誤差あり）
    assert abs(new_aspect_ratio - original_aspect_ratio) < 0.01


def test_color_image_optimization():
    """カラー画像の最適化テスト"""
    # テスト用のカラー画像を作成（100x100ピクセル、RGB）
    test_image = np.ones((100, 100, 3), dtype=np.uint8) * 128

    # 最適化実行
    optimized_image = optimize_resolution(test_image, target_ppi=300)

    # 結果の検証（チャンネル数が維持されていることを確認）
    assert len(optimized_image.shape) == 3
    assert optimized_image.shape[2] == 3


if __name__ == "__main__":
    pytest.main(["-v", __file__])
