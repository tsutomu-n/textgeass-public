import json
import logging
import os
import re
from typing import Dict, List
from pathlib import Path

import cv2
import numpy as np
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
    handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()],
)
logging.info("ログ出力を開始します")


def adaptive_preprocess(image: np.ndarray) -> np.ndarray:
    """画像を適応的に前処理する"""
    logging.info("画像の適応的前処理を開始します")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    contrast = np.std(gray)

    if brightness < 100:
        gray = cv2.equalizeHist(gray)
        logging.debug("低輝度画像に対してヒストグラム平坦化を適用しました")

    if contrast < 50:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        logging.debug("低コントラスト画像に対してCLAHEを適用しました")

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    logging.info("画像の適応的前処理が完了しました")
    return binary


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
def extract_text_with_gemini(model: genai.GenerativeModel, image: Image.Image) -> str:
    """Gemini Visionを使用して画像からテキストを抽出する"""
    try:
        logging.info("Gemini Visionを使用してテキスト抽出を開始します")
        prompt = "この画像に含まれるすべてのテキストを抽出し、元のレイアウトを可能な限り保持して出力してください。"
        response = model.generate_content([prompt, image])
        logging.info("テキスト抽出が完了しました")
        return response.text
    except Exception as e:
        logging.error(f"テキスト抽出中にエラーが発生しました: {e}")
        raise


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def convert_image_to_markdown(
    model: genai.GenerativeModel,
    image: Image.Image,
    figures: List[Dict],
    extracted_text: str,
) -> str:
    """Gemini Visionを使用して画像をマークダウンに変換する"""
    try:
        logging.info("画像をマークダウンに変換します")
        prompt = f"""
        この画像は日本の国家資格である一級土木施工管理技士の試験問題です。画像の内容を可能な限り正確にマークダウン形式に変換してください。
        以下の点に注意してください：
        1. 問題文、図表、選択肢などの構造を正確に維持すること
        2. 数式や特殊記号は可能な限りマークダウンで表現すること
        3. 図や表は以下のフォーマットで記述してください：
           - 図の場合: [図: 図の説明]
           - 表の場合: [表: 表の説明]
           その後に、表の内容をマークダウンの表形式で記述してください
        4. 日本語の縦書きテキストや複雑な表構造にも対応すること
        5. マークダウンの構造を明確にし、読みやすさを保つこと

        また、以下の図表情報が検出されています。これらの情報を参考に、適切な位置に図表の参照を挿入してください：
        {json.dumps(figures, ensure_ascii=False, indent=2)}

        さらに、画像から抽出されたテキストは以下の通りです。これを参考にしてください：
        {extracted_text}
        """
        response = model.generate_content([prompt, image])
        logging.info("画像をマークダウンに変換しました")
        return response.text
    except Exception as e:
        logging.error(f"画像の変換中にエラーが発生しました: {e}")
        raise


def process_table(table_str: str) -> str:
    """マークダウン形式の表を処理する"""
    lines = table_str.strip().split("\n")
    if len(lines) < 2:
        return table_str  # 十分な行がない場合、元の文字列を返す

    # ヘッダー行の処理
    header = "| " + " | ".join(cell.strip() for cell in lines[0].split("|") if cell.strip()) + " |"
    separator = "|" + "|".join(["---" for _ in header.split("|") if _]) + "|"

    # 本体行の処理
    body = []
    for line in lines[1:]:
        processed_line = "| " + " | ".join(cell.strip() for cell in line.split("|") if cell.strip()) + " |"
        body.append(processed_line)

    # 処理された表を組み立てる
    processed_table = "\n".join([header, separator] + body)
    return processed_table


def process_equations(markdown: str) -> str:
    """数式を処理する"""
    # インライン数式の処理
    markdown = re.sub(r"\$(.+?)\$", r"\\(\1\\)", markdown)

    # ディスプレイ数式の処理
    markdown = re.sub(r"\$\$(.+?)\$\$", r"\n\n\\[\1\\]\n\n", markdown)

    return markdown


def optimize_markdown_structure(markdown: str) -> str:
    """マークダウン構造を最適化する"""
    # 見出しレベルの最適化
    lines = markdown.split("\n")
    current_level = 0
    for i, line in enumerate(lines):
        if line.startswith("#"):
            level = len(re.match(r"^#+", line).group())
            if level > current_level + 1:
                level = current_level + 1
            current_level = level
            lines[i] = "#" * level + line.lstrip("#")

    # リストの階層構造の維持
    list_pattern = re.compile(r"^(\s*)[-*+]\s")
    current_indent = 0
    for i, line in enumerate(lines):
        match = list_pattern.match(line)
        if match:
            indent = len(match.group(1))
            if indent > current_indent:
                lines[i] = "  " * (current_indent // 2) + line.lstrip()
            current_indent = indent

    return "\n".join(lines)


def post_process_markdown(markdown: str, saved_images: List[Dict]) -> str:
    """マークダウンを後処理し、保存した画像を埋め込む"""
    logging.info("マークダウンの後処理を開始します")

    # 表の処理
    table_pattern = r"\[表: (.+?)\]\n((?:\|.+\|\n)+)"
    markdown = re.sub(
        table_pattern,
        lambda m: f"\n\n{process_table(m.group(2))}\n\n表: {m.group(1)}\n\n",
        markdown,
    )

    # 図の埋め込み
    for image in saved_images:
        markdown = markdown.replace(
            f"[図: {image['description']}]",
            f"\n\n![{image['description']}]({image['path']})\n\n図: {image['description']}\n\n",
        )
        logging.debug(f"図表 {image['description']} をマークダウンに埋め込みました")

    # 数式の処理
    markdown = process_equations(markdown)

    # マークダウン構造の最適化
    markdown = optimize_markdown_structure(markdown)

    logging.info("マークダウンの後処理が完了しました")
    return markdown


def save_image_sections(
    image: Image.Image,
    figures: List[Dict],
    output_dir: str,
    importance_threshold: float = 0.5,
) -> List[Dict]:
    """重要な図表を保存する"""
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
                image_filename = f"figure_{i}.png"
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

        # 画像の読み込みと前処理
        image = cv2.imread(input_file)
        if image is None:
            raise ValueError(f"画像の読み込みに失敗しました: {input_file}")
        preprocessed_image = adaptive_preprocess(image)
        pil_image = Image.fromarray(preprocessed_image)

        # テキスト抽出
        extracted_text = extract_text_with_gemini(model, pil_image)

        # 画像内の図表を分析
        image_analysis = analyze_image_content(model, pil_image)

        # 画像をマークダウンに変換
        markdown_content = convert_image_to_markdown(
            model, pil_image, image_analysis.get("figures", []), extracted_text
        )

        # 重要な図を保存
        saved_images = save_image_sections(pil_image, image_analysis.get("figures", []), output_image_dir)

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
