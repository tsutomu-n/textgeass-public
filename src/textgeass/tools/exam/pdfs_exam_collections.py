import datetime
import logging
import os
import sys
import traceback
import uuid
from typing import Dict, List
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google import genai
from PIL import Image


def load_config() -> Dict:
    """Load configuration from YAML file."""
    try:
        config_path = Path(__file__).resolve().parent / "config_exam.yaml"
        with open(config_path, "r", encoding="utf-8") as config_file:
            return yaml.safe_load(config_file)
    except FileNotFoundError:
        raise FileNotFoundError("Configuration file 'config_exam.yaml' not found.")
    except yaml.YAMLError as e:
        raise ValueError(f"Error parsing YAML configuration: {e}")


# Load configuration
config = load_config()

# Load API key from environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is not set in the environment variables.")

genai.configure(api_key=api_key)


def load_and_validate_config(config_path: str) -> Dict:
    """設定ファイルを読み込み、検証します。

    Args:
        config_path (str): 設定ファイルのパス。

    Returns:
        Dict: 検証済みの設定辞書。
    """
    # 設定の読み込みと検証のロジックを実装
    # 例:
    import yaml

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    # 必要な設定項目の検証を行う
    required_keys = [
        "api_key",
        "gemini_model",
        "input_dir",
        "output_dir",
        "output_file",
        "output_image_path",
        "log_level",
        "log_format",
        "image_prompt",
    ]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"設定ファイルに必要なキーが欠けています: {key}")
    return config


def setup_logging(log_level: str, log_format: str) -> None:
    """ログ設定を行います。

    Args:
        log_level (str): ログレベル。
        log_format (str): ログフォーマット。
    """
    logging.basicConfig(level=log_level, format=log_format)


def setup_gemini_vision(api_key: str, model: str):
    """Gemini Vision モデルをセットアップします。

    Args:
        api_key (str): APIキー。
        model (str): モデル名。

    Returns:
        GeminiVisionModel: セットアップされたモデル。
    """
    # モデルのセットアップロジックを実装
    # 例:
    from some_gemini_library import GeminiVisionModel

    model_instance = GeminiVisionModel(api_key=api_key, model_name=model)
    return model_instance


def get_first_image(input_dir: str) -> str:
    """入力ディレクトリから最初の画像ファイルを取得します。

    Args:
        input_dir (str): 入力ディレクトリのパス。

    Returns:
        str: 最初の画像ファイルのパス。
    """
    supported_extensions = [".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff"]
    for filename in sorted(os.listdir(input_dir)):
        if any(filename.lower().endswith(ext) for ext in supported_extensions):
            return os.path.join(input_dir, filename)
    raise FileNotFoundError(f"サポートされている画像ファイルが見つかりません: {input_dir}")


def preprocess_image(image_path: str) -> Image.Image:
    """画像を前処理します。

    Args:
        image_path (str): 画像ファイルのパス。

    Returns:
        Image.Image: 前処理済みの画像オブジェクト。
    """
    image = Image.open(image_path)
    # 必要な前処理を追加
    # 例: リサイズ、グレースケール変換など
    return image


def analyze_image_content(model, image: Image.Image, prompt: str) -> None:
    """画像の内容を分析します。

    Args:
        model: 使用するモデル。
        image (Image.Image): 分析対象の画像。
        prompt (str): 分析のためのプロンプト。
    """
    # 画像分析のロジックを実装
    # 例:
    analysis_result = model.analyze(image, prompt)
    logging.info(f"画像分析結果: {analysis_result}")


def detect_figures(image: Image.Image) -> List[Dict]:
    """画像から図形を検出します。

    Args:
        image (Image.Image): 検出対象の画像。

    Returns:
        List[Dict]: 検出された図形のリスト。
    """
    # 図形検出のロジックを実装
    # 例:
    from some_detection_library import detect_figures

    figures = detect_figures(image)
    return figures


def generate_markdown(model, image_path: str) -> str:
    """画像に基づいてMarkdownを生成します。

    Args:
        model: 使用するモデル。
        image_path (str): 画像ファイルのパス。

    Returns:
        str: 生成されたMarkdownコンテンツ。
    """
    # マークダウン生成のロジックを実装
    # 例:
    description = model.describe_image(image_path)
    markdown = f"![Description]({image_path})\n\n{description}\n\n"
    return markdown


def post_process_markdown(markdown_content: str, saved_images: List[Dict]) -> str:
    """Markdownコンテンツを後処理します。

    Args:
        markdown_content (str): 生成されたMarkdownコンテンツ。
        saved_images (List[Dict]): 保存された画像情報のリスト。

    Returns:
        str: 後処理されたMarkdownコンテンツ。
    """
    logging.info("Markdownの後処理を開始します")
    # ここに必要な後処理を追加
    # 例: 画像パスを正しい形式に変換
    for index, image_info in enumerate(saved_images, start=1):
        image_path = image_info["path"]
        # 連番を三桁にフォーマット
        unique_image_path = f"{index:03d}_{os.path.basename(image_path)}"
        markdown_content += f"![Figure {index}]({unique_image_path})\n\n"
    logging.info("Markdownの後処理が完了しました")
    return markdown_content


def save_image_sections(
    image: Image.Image,
    figures: List[Dict],
    output_image_dir: str,
    naming_method: str = "sequential",
) -> List[Dict]:
    """
    画像セクションを保存し、ファイル名を命名します。

    Args:
        image (Image.Image): 処理対象の画像オブジェクト。
        figures (List[Dict]): 検出された図のリスト。
        output_image_dir (str): 画像を保存するディレクトリのパス。
        naming_method (str): 命名方法。'sequential'（連番）、'timestamp'（タイムスタンプ）、'uuid'（UUID）のいずれか。

    Returns:
        List[Dict]: 保存された画像情報のリスト。
    """
    saved_images = []
    os.makedirs(output_image_dir, exist_ok=True)

    for idx, figure in enumerate(figures, start=1):
        # 画像セクションを保存
        section = image.crop(figure)

        if naming_method == "sequential":
            # 連番を三桁の数値にフォーマット
            unique_id = f"{idx:03d}"
            image_filename = f"image_{unique_id}.png"

        elif naming_method == "timestamp":
            # タイムスタンプを使用
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
            image_filename = f"image_{timestamp}.png"

        elif naming_method == "uuid":
            # UUIDを使用
            unique_id = uuid.uuid4()
            image_filename = f"image_{unique_id}.png"

        else:
            raise ValueError(
                "無効な命名方法が指定されました。'sequential', 'timestamp', 'uuid' のいずれかを選択してください。"
            )

        image_path = os.path.join(output_image_dir, image_filename)
        section.save(image_path)
        saved_images.append({"path": image_path})

    return saved_images


def main() -> None:
    """メイン処理を実行します。"""
    load_dotenv()
    config = load_and_validate_config("config_exam.yaml")
    setup_logging(
        log_level=config.get("log_level", "INFO"),
        log_format=config.get("log_format", "%(asctime)s - %(levelname)s - %(message)s"),
    )

    model = setup_gemini_vision(config["api_key"], config["gemini_model"])

    input_file = get_first_image(config["input_dir"])

    preprocessed_image = preprocess_image(input_file)
    analyze_image_content(model, preprocessed_image, config["image_prompt"])

    os.makedirs(config["output_dir"], exist_ok=True)
    output_md = os.path.join(config["output_dir"], config["output_file"])
    output_image_dir = os.path.join(config["output_dir"], config["output_image_path"])

    os.makedirs(output_image_dir, exist_ok=True)

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"入力ファイルが見つかりません: {input_file}")

    # 画像の読み込みと前処理
    image = Image.open(input_file)
    figures = detect_figures(image)  # detect_figuresは図表検出の関数と仮定

    saved_images = save_image_sections(image, figures, output_image_dir, naming_method="sequential")

    # マークダウンの生成
    markdown_content = ""
    for img in saved_images:
        markdown_content += generate_markdown(model, img["path"])

    # マークダウンの後処理
    processed_markdown = post_process_markdown(markdown_content, saved_images)

    # 生成したマークダウンを保存
    with open(output_md, "w", encoding="utf-8") as file:
        file.write(processed_markdown)
    logging.info(f"マークダウンファイルを生成しました: {output_md}")

    logging.info("全ての処理が完了しました。人間によるレビューと修正を行ってください。")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as fnf_error:
        logging.error(f"ファイルが見つかりません: {fnf_error}")
        sys.exit(1)
    except ValueError as val_error:
        logging.error(f"値エラー: {val_error}")
        sys.exit(1)
    except Exception:
        logging.error("予期せぬエラーが発生しました:")
        logging.error(traceback.format_exc())
        sys.exit(1)
