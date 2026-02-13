import logging
import os
import sys
import traceback
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Tuple
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google import genai
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from .gemini_global_rate_limiter import GlobalRateLimiter


@dataclass
class Config:
    gemini_model: str
    input_dir: str
    output_dir: str
    output_image_path: str
    log_level: str
    log_format: str
    image_prompt: str
    archive_types: List[str]
    image_preprocessing: Dict[str, Any] = field(default_factory=dict)
    figure_importance_threshold: float = 0.5
    figure_naming_method: str = "sequential"
    max_retries: int = 3
    retry_delay: int = 5
    language: Dict[str, str] = field(default_factory=dict)
    ocr: Dict[str, str] = field(default_factory=dict)
    output_format: Dict[str, str] = field(default_factory=dict)
    image_optimization: Dict[str, Any] = field(default_factory=dict)
    security: Dict[str, bool] = field(default_factory=dict)
    performance: Dict[str, Any] = field(default_factory=dict)
    debug: Dict[str, bool] = field(default_factory=dict)
    log_file: str = "png2md_exam_conversion.log"
    api_key: str = ""


def load_config(config_path: str) -> Config:
    try:
        with open(config_path, "r", encoding="utf-8") as file:
            config_dict = yaml.safe_load(file)

        # Config クラスで定義されているフィールドのみを抽出
        valid_fields = {f.name for f in fields(Config)}
        filtered_config = {k: v for k, v in config_dict.items() if k in valid_fields}

        return Config(**filtered_config)
    except FileNotFoundError:
        raise FileNotFoundError(f"設定ファイルが見つかりません: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"YAML設定ファイルの解析エラー: {e}")
    except TypeError as e:
        raise ValueError(f"設定ファイルの形式が正しくありません: {e}")


def setup_logging(config: Config) -> None:
    logging.basicConfig(
        level=config.log_level,
        format=config.log_format,
        handlers=[
            logging.FileHandler(config.log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def setup_gemini_vision(api_key: str, model_name: str) -> genai.GenerativeModel:
    genai.configure(api_key=api_key)
    try:
        model = genai.GenerativeModel(model_name)
        logging.info("Gemini Vision モデルのセットアップに成功しました")
        return model
    except Exception as e:
        logging.error(f"Gemini Vision モデルのセットアップに失敗しました: {e}")
        raise


def get_input_files(input_dir: str, archive_types: List[str]) -> List[Tuple[str, str]]:
    supported_extensions = set(archive_types)
    input_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if os.path.splitext(file.lower())[1] in supported_extensions:
                full_path = os.path.join(root, file)
                relative_path = os.path.relpath(full_path, input_dir)
                input_files.append((full_path, relative_path))
    return sorted(input_files)


def preprocess_image(image_path: str) -> Image.Image:
    return Image.open(image_path)


global_limiter = GlobalRateLimiter(calls=1, period=1.0)


@global_limiter
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def analyze_and_generate_markdown(model: genai.GenerativeModel, image: Image.Image, prompt: str) -> str:
    try:
        response = model.generate_content([prompt, image])
        logging.info("画像分析とマークダウン生成が完了しました")
        return response.text
    except Exception as e:
        logging.error(f"画像分析中にエラーが発生しました: {e}")
        raise


def post_process_markdown(markdown_content: str, image_info: Tuple[str, str]) -> str:
    _, relative_path = image_info
    file_name = os.path.splitext(os.path.basename(relative_path))[0]
    return f"# {file_name}\n\n{markdown_content}\n\n![Original Image]({relative_path})\n\n"


def process_single_file(model: genai.GenerativeModel, config: Config, full_path: str, relative_path: str) -> None:
    logging.info(f"処理中のファイル: {full_path}")
    preprocessed_image = preprocess_image(full_path)
    markdown_content = analyze_and_generate_markdown(model, preprocessed_image, config.image_prompt)
    processed_markdown = post_process_markdown(markdown_content, (full_path, relative_path))

    output_md = os.path.join(config.output_dir, os.path.splitext(relative_path)[0] + ".md")
    os.makedirs(os.path.dirname(output_md), exist_ok=True)

    with open(output_md, "w", encoding="utf-8") as file:
        file.write(processed_markdown)
    logging.info(f"マークダウンファイルを生成しました: {output_md}")


def main() -> None:
    try:
        config_path = Path(__file__).resolve().parent / "png2md_exam_config.yaml"
        config = load_config(str(config_path))
        setup_logging(config)

        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY") or config.api_key
        if not api_key:
            raise ValueError("GEMINI_API_KEYが環境変数に設定されていません。")

        model = setup_gemini_vision(api_key, config.gemini_model)
        logging.info(f"APIコールのレート制限: {global_limiter.calls}回 / {global_limiter.period}秒")

        input_files = get_input_files(config.input_dir, config.archive_types)
        if not input_files:
            raise FileNotFoundError(f"サポートされている画像ファイルが見つかりません: {config.input_dir}")

        for full_path, relative_path in input_files:
            process_single_file(model, config, full_path, relative_path)

        logging.info("全ての処理が完了しました。人間によるレビューと修正を行ってください。")

    except Exception as e:
        logging.error(f"予期せぬエラーが発生しました: {e}")
        logging.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
