"""
設定ファイルの検証モジュール

このモジュールは、config.yamlファイルの検証を行います。
設定パラメータが正しい型と範囲内にあることを確認します。
"""

import logging
import os
from typing import Any, Dict, List

import yaml

logger = logging.getLogger(__name__)

# 有効な設定値のセット
VALID_CONFIG: Dict[str, Dict[str, Any]] = {
    # 基本設定
    "log_level": {
        "type": str,
        "values": {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"},
    },
    "log_format": {"type": str},
    "log_file": {"type": str, "optional": True},
    "input_folder": {"type": str},
    "output_folder": {"type": str},
    "ocr_results_dir": {"type": str},
    "image_formats": {"type": list, "element_type": str},
    "model": {"type": str},
    "rate_limit_delay": {"type": float, "min": 0.0, "optional": True},
    "use_segments": {"type": bool, "optional": True},
    "enable_recovery": {"type": bool, "optional": True},
    "gemini_ocr": {"type": dict, "optional": True},
    # 基本前処理設定
    "apply_grayscale": {"type": bool},
    "apply_noise_removal": {"type": bool},
    "apply_contrast_enhancement": {"type": bool},
    "apply_skew_correction": {"type": bool},
    "apply_adaptive_thresholding": {"type": bool},
    "apply_resolution_optimization": {"type": bool},
    # ノイズ除去設定
    "noise_removal_method": {
        "type": str,
        "values": {"gaussian", "median", "bilateral", "nlm", "auto"},
    },
    "blur_ksize": {"type": int, "min": 1, "odd": True},
    "sigma_color": {"type": float, "min": 0},
    "sigma_space": {"type": float, "min": 0},
    "nlm_h": {"type": float, "min": 0},
    # コントラスト強調設定
    "contrast_method": {"type": str, "values": {"simple", "adaptive", "auto"}},
    "brightness": {"type": float, "min": -100, "max": 100},
    "contrast": {"type": float, "min": -100, "max": 100},
    "clip_limit": {"type": float, "min": 0},
    # 二値化設定
    "thresholding_method": {
        "type": str,
        "values": {"gaussian", "mean", "otsu", "triangle", "auto"},
    },
    "threshold": {"type": int, "min": 0, "max": 255},
    "block_size": {"type": int, "min": 3, "odd": True},
    "c_value": {"type": float},
    "invert_binary": {"type": bool},
    # 傾き補正設定
    "skew_detection_method": {
        "type": str,
        "values": {"simple", "advanced", "text_based"},
    },
    "max_skew_angle": {"type": float, "min": 0, "max": 90},
    "rotation_border_mode": {
        "type": str,
        "values": {"constant", "replicate", "reflect", "wrap"},
    },
    # 解像度最適化設定
    "target_ppi": {"type": int, "min": 72, "max": 1200},
    "preserve_aspect_ratio": {"type": bool},
    # その他の設定
    "imagemagick_binary": {"type": str},
    "num_processes": {"type": int, "min": 1, "optional": True},
}


def validate_config(config_data: Dict[str, Any]) -> List[str]:
    """
    設定データを検証し、エラーメッセージのリストを返します。

    Args:
        config_data: 検証する設定データ

    Returns:
        エラーメッセージのリスト。エラーがない場合は空リスト。
    """
    errors = []

    # 必須パラメータの存在確認
    for param, validation in VALID_CONFIG.items():
        if isinstance(validation, dict) and param not in config_data and not validation.get("optional", False):
            errors.append(f"必須パラメータ '{param}' が設定ファイルにありません")

    # 各パラメータの型と値の検証
    for param, value in config_data.items():
        if param not in VALID_CONFIG:
            errors.append(f"不明なパラメータ '{param}' が設定ファイルにあります")
            continue

        validation = VALID_CONFIG[param]
        if not isinstance(validation, dict):
            errors.append(f"パラメータ '{param}' の検証情報が辞書型ではありません")
            continue

        # 型チェック
        if "type" not in validation:
            errors.append(f"パラメータ '{param}' の検証情報にtypeがありません")
            continue

        expected_type = validation["type"]
        if not isinstance(value, expected_type):
            errors.append(
                f"パラメータ '{param}' の型が不正です。期待: {expected_type.__name__}, 実際: {type(value).__name__}"
            )
            continue

        # リスト要素の型チェック
        if (
            isinstance(expected_type, type)
            and expected_type is list
            and isinstance(validation, dict)
            and "element_type" in validation
        ):
            element_type = validation["element_type"]
            for i, item in enumerate(value):
                if not isinstance(
                    item,
                    eval(element_type) if isinstance(element_type, str) else element_type,
                ):
                    errors.append(
                        f"パラメータ '{param}[{i}]' の型が不正です。期待: {element_type}, 実際: {type(item).__name__}"
                    )

        # 値の範囲チェック
        if isinstance(validation, dict) and "values" in validation and value not in validation["values"]:
            errors.append(f"パラメータ '{param}' の値が不正です。期待: {validation['values']}, 実際: {value}")

        # 数値の最小値チェック
        if isinstance(validation, dict) and "min" in validation and value < validation["min"]:
            errors.append(f"パラメータ '{param}' の値が小さすぎます。最小値: {validation['min']}, 実際: {value}")

        # 数値の最大値チェック
        if isinstance(validation, dict) and "max" in validation and value > validation["max"]:
            errors.append(f"パラメータ '{param}' の値が大きすぎます。最大値: {validation['max']}, 実際: {value}")

        # 奇数チェック
        if isinstance(validation, dict) and "odd" in validation and validation["odd"] and value % 2 == 0:
            errors.append(f"パラメータ '{param}' の値は奇数である必要があります。実際: {value}")

    return errors


def load_and_validate_config(config_path: str) -> Dict[str, Any]:
    """
    設定ファイルを読み込み、検証します。

    Args:
        config_path: 設定ファイルのパス

    Returns:
        検証済みの設定データ

    Raises:
        ValueError: 設定ファイルが存在しない、または検証エラーがある場合
    """
    if not os.path.exists(config_path):
        raise ValueError(f"設定ファイル '{config_path}' が見つかりません")

    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    errors = validate_config(config_data)
    if errors:
        error_msg = "設定ファイルに以下のエラーがあります:\n" + "\n".join(errors)
        logger.error(error_msg)
        raise ValueError(error_msg)

    return config_data


def generate_default_config() -> Dict[str, Any]:
    """
    デフォルトの設定を生成します。

    Returns:
        デフォルト設定のディクショナリ
    """
    default_config = {
        # 基本設定
        "log_level": "INFO",
        "log_format": "%(asctime)s - %(levelname)s - %(message)s",
        "log_file": None,
        "input_folder": "pdfs_images",
        "output_folder": "processed_img",
        "ocr_results_dir": "ocr_results",
        "image_formats": ["png", "jpg", "jpeg"],
        "model": "gemini-3-flash-preview",
        "rate_limit_delay": 0.5,
        # 基本前処理設定
        "apply_grayscale": True,
        "apply_noise_removal": False,
        "apply_contrast_enhancement": True,
        "apply_skew_correction": True,
        "apply_adaptive_thresholding": False,
        "apply_resolution_optimization": True,
        # ノイズ除去設定
        "noise_removal_method": "auto",
        "blur_ksize": 3,
        "sigma_color": 75.0,
        "sigma_space": 75.0,
        "nlm_h": 10.0,
        # コントラスト強調設定
        "contrast_method": "adaptive",
        "brightness": 0.0,
        "contrast": 10.0,
        "clip_limit": 2.0,
        # 二値化設定
        "thresholding_method": "auto",
        "threshold": 160,
        "block_size": 11,
        "c_value": 2.0,
        "invert_binary": False,
        # 傾き補正設定
        "skew_detection_method": "text_based",
        "max_skew_angle": 45.0,
        "rotation_border_mode": "constant",
        # 解像度最適化設定
        "target_ppi": 600,
        "preserve_aspect_ratio": True,
        "max_dimension": 1980,
        # その他の設定
        "imagemagick_binary": "convert",
    }

    return default_config
