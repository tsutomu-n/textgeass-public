import json
import logging
import os
from typing import Dict, List
from pathlib import Path

import cv2
import yaml
from dotenv import load_dotenv
from google import genai
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential


def load_config() -> Dict:
    """設定ファイルを読み込む"""
    try:
        config_path = Path(__file__).resolve().parent / "config_exam.yaml"
        with open(config_path, "r", encoding="utf-8") as config_file:
            return yaml.safe_load(config_file)
    except Exception as e:
        raise RuntimeError(f"設定ファイルの読み込みに失敗しました: {e}")


# 設定の読み込み
config = load_config()

# 環境変数からAPI keyを読み込む
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEYが設定されていません。")

genai.configure(api_key=api_key)

# ロギングの設定
log_file = "exam_conversion.log"
logging.basicConfig(
    level=config["log_level"],
    format=config["log_format"],
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(),  # コンソールにも出力
    ],
)
logging.info("ログ出力を開始します")


def preprocess_image(image_path: str) -> Image.Image:
    """画像を前処理する"""
    img = cv2.imread(image_path)
    if img is None:
        logging.error(f"画像の読み込みに失敗しました: {image_path}")
        raise ValueError(f"画像の読み込みに失敗しました: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray)
    _, binary = cv2.threshold(denoised, 150, 255, cv2.THRESH_BINARY)
    logging.info("画像の前処理が完了しました")
    return Image.fromarray(binary)


def setup_gemini_vision() -> genai.GenerativeModel:
    """Gemini Vision モデルをセットアップする"""
    try:
        model = genai.GenerativeModel(config["gemini_model"])
        logging.info("Gemini Vision モデルのセットアップに成功しました")
        return model
    except Exception as e:
        logging.error(f"Gemini Vision モデルのセットアップに失敗しました: {e}")
        raise


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def analyze_image_content(model: genai.GenerativeModel, image: Image.Image) -> Dict:
    """Gemini Visionを使用して画像内の図表の位置を特定する"""
    try:
        logging.info("画像分析を開始します")
        prompt = """
        この画像内の図表や重要な視覚要素を特定し、それぞれの位置座標（左上のx, y座標と右下のx, y座標）を提供してください。
        結果は以下の形式のJSON形式で返してください：
        {
            "figures": [
                {
                    "description": "図の説明",
                    "coordinates": [x1, y1, x2, y2],
                    "importance": 0-1の値
                },
                ...
            ]
        }
        """
        response = model.generate_content([prompt, image])
        logging.debug(f"Gemini AI からの応答: {response.text}")

        try:
            result = json.loads(response.text)
            figures = result.get("figures", [])
            logging.info(f"検出された図表の数: {len(figures)}")
            return result
        except json.JSONDecodeError:
            logging.error(f"JSONのパースに失敗しました。応答テキスト: {response.text}")
            return {"figures": []}
    except Exception as e:
        logging.error(f"画像分析中にエラーが発生しました: {e}")
        raise


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def convert_image_to_markdown(model: genai.GenerativeModel, image: Image.Image) -> str:
    """Gemini Visionを使用して画像をマークダウンに変換する"""
    try:
        logging.info("画像をマークダウンに変換します")
        prompt = """
        この画像は土木施工管理技士の試験問題です。画像の内容を可能な限り正確にマークダウン形式に変換してください。
        以下の点に注意してください：
        1. 問題文、図表、選択肢などの構造を正確に維持すること
        2. 数式や特殊記号は可能な限りマークダウンで表現すること
        3. 図や表は適切に記述し、必要に応じて画像として埋め込む指示を含めること
        4. 日本語の縦書きテキストや複雑な表構造にも対応すること
        5. マークダウンの構造を明確にし、読みやすさを保つこと
        """
        response = model.generate_content([prompt, image])
        logging.info("画像をマークダウンに変換しました")
        return response.text
    except Exception as e:
        logging.error(f"画像の変換中にエラーが発生しました: {e}")
        raise


def save_image_sections(
    image: Image.Image,
    figures: List[Dict],
    output_dir: str,
    importance_threshold: float = 0.5,
) -> List[Dict]:
    """重要度が閾値を超える図を保存し、ファイルパスのリストを返す"""
    logging.info(f"図表の保存を開始します。出力ディレクトリ: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    saved_images = []
    logging.info(f"処理する図表の数: {len(figures)}")
    for i, figure in enumerate(figures):
        importance = figure.get("importance", 0)
        logging.debug(f"図表 {i + 1} の重要度: {importance}")
        if importance >= importance_threshold:
            try:
                coordinates = figure.get("coordinates", [0, 0, image.width, image.height])
                logging.debug(f"図表 {i + 1} の座標: {coordinates}")
                section_image = image.crop(coordinates)
                image_filename = f"figure_{i + 1}.png"
                image_path = os.path.join(output_dir, image_filename)
                section_image.save(image_path)
                saved_images.append(
                    {
                        "path": image_path,
                        "description": figure.get("description", f"図 {i + 1}"),
                    }
                )
                logging.info(f"図表 {i + 1} を保存しました: {image_path}")
            except Exception as e:
                logging.error(f"図表 {i + 1} の保存中にエラーが発生しました: {e}")
    logging.info(f"保存された図表の数: {len(saved_images)}")
    return saved_images


def post_process_markdown(markdown: str, saved_images: List[Dict]) -> str:
    """マークダウンを後処理し、保存した画像を埋め込む"""
    logging.info("マークダウンの後処理を開始します")
    for image in saved_images:
        markdown = markdown.replace(
            f"[図: {image['description']}]",
            f"![{image['description']}]({image['path']})",
        )
        logging.debug(f"図 {image['description']} をマークダウンに埋め込みました")
    logging.info("マークダウンの後処理が完了しました")
    return markdown


def main():
    try:
        logging.info("メイン処理を開始します")
        model = setup_gemini_vision()
        input_file = config["input_file"]
        output_dir = config["output_dir"]
        output_file = os.path.join(output_dir, config["output_file"])
        output_image_dir = os.path.join(output_dir, config["output_image_path"])

        # 出力ディレクトリの作成
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_image_dir, exist_ok=True)

        if not os.path.exists(input_file):
            raise FileNotFoundError(f"入力ファイルが見つかりません: {input_file}")

        # 画像の前処理
        preprocessed_image = preprocess_image(input_file)

        # 画像内の図表を分析
        image_analysis = analyze_image_content(model, preprocessed_image)

        # 画像をマークダウンに変換
        markdown_content = convert_image_to_markdown(model, preprocessed_image)

        # 重要な図を保存
        saved_images = save_image_sections(preprocessed_image, image_analysis.get("figures", []), output_image_dir)

        # マークダウンの後処理
        processed_markdown = post_process_markdown(markdown_content, saved_images)

        # 生成したマークダウンを保存
        with open(output_file, "w", encoding="utf-8") as file:
            file.write(processed_markdown)
        logging.info(f"マークダウンファイルを生成しました: {output_file}")

        logging.info("全ての処理が完了しました。人間によるレビューと修正を行ってください。")

    except Exception as e:
        logging.error(f"予期せぬエラーが発生しました: {e}")
        raise


if __name__ == "__main__":
    main()
