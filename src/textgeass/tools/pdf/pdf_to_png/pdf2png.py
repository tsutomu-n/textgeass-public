import argparse
import glob
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageChops


@dataclass
class ConvertConfig:
    log_file: str = "conversion.log"
    verbose: bool = False
    input_directory: str = "inputs"
    output_directory: str = "pdfs_images"
    max_dimension: int = 1980  # 画像の最大サイズ（ピクセル）
    dpi: int = 300  # DPI
    color_mode: str = "grayscale"  # 色模式
    image_format: str = "PNG"  # 画像形式
    concurrent_jobs: int = 4  # 並行ジョブ数
    trim_enabled: bool = False  # トリミングの有無
    trim_threshold: float = 0.1  # トリミング閾値
    timeout: int = 60  # タイムアウト（秒）
    retry_attempts: int = 3  # リトライ回数


def load_config(config_path: str) -> ConvertConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        config_dict = json.load(f)

    # 明示的に型をキャストする
    config_dict["max_dimension"] = int(config_dict.get("max_dimension", 1800))
    config_dict["dpi"] = int(config_dict.get("dpi", 300))
    config_dict["concurrent_jobs"] = int(config_dict.get("concurrent_jobs", 4))
    config_dict["timeout"] = int(config_dict.get("timeout", 60))
    config_dict["retry_attempts"] = int(config_dict.get("retry_attempts", 3))
    config_dict["trim_threshold"] = float(config_dict.get("trim_threshold", 0.1))

    return ConvertConfig(**config_dict)


def setup_logging(log_file: str, verbose: bool) -> None:
    """
    ログ設定を行います。ログはファイルおよびコンソールに出力されます。

    Args:
        log_file (str): ログファイルのパス。
        verbose (bool): Trueの場合、ログレベルをDEBUGに設定。Falseの場合はINFO。
    """
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)

    # ファイルハンドラ
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    file_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # コンソールハンドラ
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    console_formatter = logging.Formatter("%(levelname)s - %(message)s")
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)


def trim_image(image: Image.Image, threshold: float) -> Image.Image:
    """
    画像のトリミングを行います。指定された閾値に基づいて周囲の均一な背景を削除します。

    Args:
        image (Image.Image): トリミング対象の画像。
        threshold (float): トリミングの閾値。

    Returns:
        Image.Image: トリミング後の画像。
    """
    bg = Image.new(image.mode, image.size, image.getpixel((0, 0)))
    diff = ImageChops.difference(image, bg)
    bbox = diff.getbbox()
    if bbox:
        return image.crop(bbox)
    return image


def resize_image(image: Image.Image, max_dimension: int) -> Image.Image:
    """
    画像のサイズを最大寸法に基づいてリサイズします。アスペクト比を維持します。

    Args:
        image (Image.Image): リサイズ対象の画像。
        max_dimension (int): 画像の最大寸法（ピクセル）。

    Returns:
        Image.Image: リサイズ後の画像。
    """
    width, height = image.size
    if max(width, height) > max_dimension:
        scaling_factor = max_dimension / float(max(width, height))
        new_size = (int(width * scaling_factor), int(height * scaling_factor))
        return image.resize(new_size, Image.LANCZOS)  # Image.ANTIALIAS は非推奨
    return image


def convert_pdf_to_png(pdf_file: str, config: ConvertConfig) -> None:
    """
    単一のPDFファイルをPNG画像に変換します。各ページごとにPNGファイルを生成します。

    Args:
        pdf_file (str): 変換対象のPDFファイルのパス。
        config (ConvertConfig): 変換設定。
    """
    attempt = 0
    while attempt < config.retry_attempts:
        try:
            base_name = os.path.splitext(os.path.basename(pdf_file))[0]
            output_dir = os.path.join(config.output_directory, base_name)
            os.makedirs(output_dir, exist_ok=True)
            logging.info(f"変換開始: {pdf_file}")

            # PDFを開く
            doc = fitz.open(pdf_file)
            total_pages = len(doc)
            for page_number in range(total_pages):
                start_time = time.time()
                page = doc.load_page(page_number)
                pix = page.get_pixmap(dpi=config.dpi)
                # PixmapをPIL Imageに変換
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                if config.color_mode.lower() == "grayscale":
                    img = img.convert("L")
                    logging.debug(f"ページ {page_number + 1} をグレースケールに変換しました。")
                if config.trim_enabled:
                    img = trim_image(img, config.trim_threshold)
                    logging.debug(f"ページ {page_number + 1} をトリミングしました。")
                if config.max_dimension:
                    img = resize_image(img, config.max_dimension)
                    logging.debug(f"ページ {page_number + 1} をリサイズしました。")
                output_filename = f"{base_name}_page_{page_number + 1:03d}.{config.image_format.lower()}"
                output_path = os.path.join(output_dir, output_filename)
                img.save(output_path, config.image_format.upper())
                logging.info(f"保存しました: {output_path}")

                # タイムアウトチェック
                elapsed_time = time.time() - start_time
                if elapsed_time > config.timeout:
                    raise TimeoutError(f"ページ {page_number + 1} の処理がタイムアウトしました。")

            doc.close()
            logging.info(f"変換完了: {pdf_file}")
            break  # 成功したらループを抜ける

        except TimeoutError as e:
            attempt += 1
            logging.error(f"{e} (Attempt {attempt}/{config.retry_attempts})")
            if attempt >= config.retry_attempts:
                logging.error(f"ファイル {pdf_file} の変換に失敗しました。タイムアウトが発生しました。")
        except Exception as e:
            attempt += 1
            logging.error(
                f"ファイル {pdf_file} の変換中にエラーが発生しました: {e} (Attempt {attempt}/{config.retry_attempts})"
            )
            if attempt >= config.retry_attempts:
                logging.error(f"ファイル {pdf_file} の変換に失敗しました。エラーが繰り返し発生しています。")


def main():
    """
    メイン関数。コマンドライン引数を解析し、設定をロードしてPDFからPNGへの変換を実行します。
    """
    parser = argparse.ArgumentParser(description="PDFをPNGに変換するスクリプト")
    default_config = Path(__file__).resolve().parent / "config.json"
    parser.add_argument(
        "--config",
        type=str,
        default=str(default_config),
        help="設定ファイルのパス（デフォルト: src/textgeass/tools/pdf/pdf_to_png/config.json）",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    setup_logging(config.log_file, config.verbose)
    logging.info("ロギングが正しく設定されました。")

    os.makedirs(config.output_directory, exist_ok=True)
    logging.info(f"出力ディレクトリを確認/作成しました: {config.output_directory}")

    pdf_files = glob.glob(os.path.join(config.input_directory, "*.pdf"))
    total_files = len(pdf_files)
    logging.info(f"変換対象のPDFファイル数: {total_files}")

    if total_files == 0:
        logging.warning("変換対象のPDFファイルが見つかりませんでした。")
        return

    with ThreadPoolExecutor(max_workers=config.concurrent_jobs) as executor:
        future_to_pdf = {executor.submit(convert_pdf_to_png, pdf_file, config): pdf_file for pdf_file in pdf_files}
        completed = 0

        for future in as_completed(future_to_pdf):
            pdf_file = future_to_pdf[future]
            try:
                future.result()
                completed += 1
                logging.info(f"進捗状況: {completed}/{total_files} ({completed / total_files * 100:.2f}%)")
            except Exception as e:
                logging.error(f"ファイル {pdf_file} の変換に失敗しました: {e}")

    successful = completed
    failed = total_files - successful
    logging.info(f"変換完了: 成功 {successful}, 失敗 {failed}")
    logging.info("全てのPDFファイルのPNGへの変換処理が終了しました。")


if __name__ == "__main__":
    main()
