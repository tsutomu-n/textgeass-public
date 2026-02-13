import logging
import os
import subprocess
from multiprocessing import Pool
from typing import List, Literal, Optional

import cv2
from tqdm import tqdm

from .adaptive_thresholding import adaptive_threshold, simple_threshold
from .contrast_enhancement import enhance_contrast

# 前処理モジュールをインポート
from .noise_removal import remove_noise
from .resolution_optimizer import optimize_resolution
from .skew_correction import detect_skew, rotate_image
from ..config.settings import Settings, load_settings, setup_logger

# ロガーの設定
logger = logging.getLogger(__name__)


def process_image(
    input_path: str,
    output_folder: str,
    threshold: int = 160,
    imagemagick_binary: str = "convert",
    # 基本前処理設定
    apply_grayscale: bool = True,
    apply_noise_removal: bool = False,
    apply_contrast_enhancement: bool = True,
    apply_skew_correction: bool = True,
    apply_adaptive_thresholding: bool = False,
    apply_resolution_optimization: bool = True,
    max_dimension: Optional[int] = 1980,
    # ノイズ除去設定
    noise_removal_method: str = "auto",
    blur_ksize: int = 3,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
    nlm_h: float = 10.0,
    # コントラスト強調設定
    contrast_method: str = "adaptive",
    brightness: float = 0.0,
    contrast: float = 10.0,
    clip_limit: float = 2.0,
    # 二値化設定
    thresholding_method: str = "auto",
    block_size: int = 11,
    c_value: float = 2.0,
    invert_binary: bool = False,
    # 傾き補正設定
    skew_detection_method: str = "text_based",
    max_skew_angle: float = 45.0,
    rotation_border_mode: str = "constant",
    # 解像度最適化設定
    target_ppi: int = 600,
    preserve_aspect_ratio: bool = True,
    # クロップ設定（相対比率で指定）
    crop_enabled: bool = False,
    crop_top_ratio: float = 0.0,
    crop_left_ratio: float = 0.0,
    crop_bottom_ratio: float = 1.0,
    crop_right_ratio: float = 1.0,
) -> bool:
    """
    画像を処理し、マルチモーダルLLM向けに最適化された前処理を行います。

    Args:
        input_path (str): 処理対象の画像ファイルパス
        output_folder (str): 処理後の画像を保存するフォルダ
        threshold (int): 二値化の閾値
        imagemagick_binary (str): ImageMagickのバイナリ名またはパス

        # 基本前処理設定
        apply_grayscale (bool): グレースケール変換を適用するか
        apply_noise_removal (bool): ノイズ除去を適用するか
        apply_contrast_enhancement (bool): コントラスト強調を適用するか
        apply_skew_correction (bool): 傾き補正を適用するか
        apply_adaptive_thresholding (bool): 二値化を適用するか
        apply_resolution_optimization (bool): 解像度最適化を適用するか
        max_dimension (Optional[int]): 解像度最適化後の長辺最大サイズ（ピクセル）

        # ノイズ除去設定
        noise_removal_method (str): ノイズ除去の方法
        blur_ksize (int): ガウシアン/メディアンフィルタのカーネルサイズ
        sigma_color (float): バイラテラルフィルタの色空間シグマ値
        sigma_space (float): バイラテラルフィルタの座標空間シグマ値
        nlm_h (float): 非局所平均法のフィルタ強度

        # コントラスト強調設定
        contrast_method (str): コントラスト強調の方法
        brightness (float): 明るさ調整値
        contrast (float): コントラスト調整値
        clip_limit (float): CLAHEのクリップ制限値

        # 二値化設定
        thresholding_method (str): 二値化の方法
        block_size (int): 適応的二値化のブロックサイズ
        c_value (float): 適応的二値化の定数値
        invert_binary (bool): 二値化結果を反転するか

        # 傾き補正設定
        skew_detection_method (str): 傾き検出の方法
        max_skew_angle (float): 検出する最大傾き角度
        rotation_border_mode (str): 回転時の境界処理モード

        # 解像度最適化設定
        target_ppi (int): 目標解像度（PPI）
        preserve_aspect_ratio (bool): アスペクト比を維持するか

    Returns:
        bool: 処理が成功したかどうか
    """
    try:
        # 画像を読み込む（カラーまたはグレースケール）
        if apply_grayscale:
            image = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        else:
            image = cv2.imread(input_path, cv2.IMREAD_COLOR)

        if image is None:
            logger.error(f"画像の読み込みに失敗しました: {input_path}")
            return False

        # ページの一部のみを対象にするクロップ処理
        if crop_enabled:
            try:
                height, width = image.shape[:2]
                top = int(height * crop_top_ratio)
                bottom = int(height * crop_bottom_ratio)
                left = int(width * crop_left_ratio)
                right = int(width * crop_right_ratio)

                # インデックスを安全な範囲にクランプし、少なくとも1ピクセルの領域を確保
                top = max(0, min(top, height - 1))
                left = max(0, min(left, width - 1))
                bottom = max(top + 1, min(bottom, height))
                right = max(left + 1, min(right, width))

                image = image[top:bottom, left:right]
                logger.info(
                    "クロップを適用しました: "
                    f"top={crop_top_ratio}, left={crop_left_ratio}, "
                    f"bottom={crop_bottom_ratio}, right={crop_right_ratio} "
                    f"(pixels: y={top}:{bottom}, x={left}:{right})"
                )
            except Exception as e:
                logger.error(f"クロップ処理中にエラーが発生しました: {e}")
                return False

        # 元の画像を保存
        original_path = os.path.join(
            output_folder,
            f"{os.path.splitext(os.path.basename(input_path))[0]}_original.png",
        )
        cv2.imwrite(original_path, image)

        # 解像度最適化
        if apply_resolution_optimization:
            logger.info(f"解像度最適化を適用します（目標PPI: {target_ppi}）")
            # optimize_resolution関数のシグネチャに合わせて引数を調整
            image = optimize_resolution(
                image,
                target_ppi=target_ppi,
                max_dimension=max_dimension,
                preserve_aspect_ratio=preserve_aspect_ratio,
            )

            # 最適化された画像を保存
            optimized_path = os.path.join(
                output_folder,
                f"{os.path.splitext(os.path.basename(input_path))[0]}_optimized.png",
            )
            cv2.imwrite(optimized_path, image)

        # ノイズ除去
        if apply_noise_removal:
            logger.info(f"ノイズ除去を適用します（方法: {noise_removal_method}）")
            # noise_removal_methodをLiteral型に変換
            method: Literal["gaussian", "median", "bilateral", "nlm", "auto"] = "gaussian"
            if noise_removal_method in ["gaussian", "median", "bilateral", "nlm", "auto"]:
                method = noise_removal_method  # type: ignore

            image = remove_noise(
                image,
                method=method,
                ksize=blur_ksize,
                sigma_color=sigma_color,
                sigma_space=sigma_space,
                h=nlm_h,
            )

            # ノイズ除去後の画像を保存
            denoised_path = os.path.join(
                output_folder,
                f"{os.path.splitext(os.path.basename(input_path))[0]}_denoised.png",
            )
            cv2.imwrite(denoised_path, image)

        # コントラスト強調
        if apply_contrast_enhancement:
            logger.info(f"コントラスト強調を適用します（方法: {contrast_method}）")
            image = enhance_contrast(
                image,
                method=contrast_method,
                brightness=brightness,
                contrast=contrast,
                clip_limit=clip_limit,
            )

            # コントラスト強調後の画像を保存
            contrast_path = os.path.join(
                output_folder,
                f"{os.path.splitext(os.path.basename(input_path))[0]}_contrast.png",
            )
            cv2.imwrite(contrast_path, image)

        # 傾き補正
        if apply_skew_correction:
            logger.info(f"傾き補正を適用します（方法: {skew_detection_method}）")
            # detect_skew関数のシグネチャに合わせて引数を調整（max_angleパラメータは存在しない）
            angle = detect_skew(image, method=skew_detection_method)
            if angle != 0:
                logger.info(f"傾き角度 {angle:.2f} 度を検出しました。補正します。")
                # border_modeをint型に変換
                border_mode_map = {
                    "constant": cv2.BORDER_CONSTANT,
                    "replicate": cv2.BORDER_REPLICATE,
                    "reflect": cv2.BORDER_REFLECT,
                    "wrap": cv2.BORDER_WRAP,
                }
                border_mode_int = border_mode_map.get(rotation_border_mode, cv2.BORDER_CONSTANT)
                image = rotate_image(image, angle, border_mode=border_mode_int)

                # 傾き補正後の画像を保存
                deskewed_path = os.path.join(
                    output_folder,
                    f"{os.path.splitext(os.path.basename(input_path))[0]}_deskewed.png",
                )
                cv2.imwrite(deskewed_path, image)

        # 二値化
        if apply_adaptive_thresholding:
            logger.info(f"二値化を適用します（方法: {thresholding_method}）")
            if thresholding_method == "simple":
                image = simple_threshold(image, threshold=threshold, invert=invert_binary)
            else:
                image = adaptive_threshold(
                    image,
                    method=thresholding_method,
                    block_size=block_size,
                    c=c_value,
                    invert=invert_binary,
                )

            # 二値化後の画像を保存
            binary_path = os.path.join(
                output_folder,
                f"{os.path.splitext(os.path.basename(input_path))[0]}_binary.png",
            )
            cv2.imwrite(binary_path, image)

        # グレースケール変換
        if apply_grayscale:
            gray_path = os.path.join(
                output_folder,
                f"{os.path.splitext(os.path.basename(input_path))[0]}_gray.png",
            )
            cv2.imwrite(gray_path, image)

        return True

    except Exception as e:
        logger.error(f"画像処理中にエラーが発生しました: {e}")
        return False


def process_images(settings: Settings) -> None:
    """
    設定に基づいて複数画像を並列処理します。
    """
    input_folder = settings.input_folder
    output_folder = settings.output_folder

    if not os.path.exists(input_folder):
        raise FileNotFoundError(f"入力フォルダが見つかりません: {input_folder}")

    os.makedirs(output_folder, exist_ok=True)

    # 入力フォルダ内の画像ファイルを取得
    files = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if f.lower().endswith(tuple(settings.image_formats))
    ]

    if not files:
        logger.warning(f"入力フォルダに画像ファイルがありません: {input_folder}")
        return

    # ImageMagickによる追加前処理が必要な場合
    imagemagick_binary = settings.imagemagick_binary

    # 並列処理用のパラメータ
    process_args = []
    for file in files:
        process_args.append(
            (
                file,
                output_folder,
                settings.threshold,
                imagemagick_binary,
                settings.apply_grayscale,
                settings.apply_noise_removal,
                settings.apply_contrast_enhancement,
                settings.apply_skew_correction,
                settings.apply_adaptive_thresholding,
                settings.apply_resolution_optimization,
                settings.max_dimension,
                settings.noise_removal_method,
                settings.blur_ksize,
                settings.sigma_color,
                settings.sigma_space,
                settings.nlm_h,
                settings.contrast_method,
                settings.brightness,
                settings.contrast,
                settings.clip_limit,
                settings.thresholding_method,
                settings.block_size,
                settings.c_value,
                settings.invert_binary,
                settings.skew_detection_method,
                settings.max_skew_angle,
                settings.rotation_border_mode,
                settings.target_ppi,
                settings.preserve_aspect_ratio,
                settings.crop_enabled,
                settings.crop_top_ratio,
                settings.crop_left_ratio,
                settings.crop_bottom_ratio,
                settings.crop_right_ratio,
            )
        )

    # マルチプロセスで並列処理
    num_processes = settings.num_processes or os.cpu_count() or 1
    logger.info(f"{num_processes}プロセスで並列処理を開始します")

    with Pool(processes=num_processes) as pool:
        list(
            tqdm(
                pool.starmap(process_image, process_args),
                total=len(process_args),
                desc="Processing images",
            )
        )


def process_images_from_config(config_path: str) -> None:
    """
    設定ファイルを読み込み、前処理を実行します。
    """
    settings = load_settings(config_path)
    setup_logger(settings)
    process_images(settings)
