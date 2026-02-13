import json
import logging
import os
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

# Configure logging
log_file = config.get("log_file", "exam_conversion.log")
logging.basicConfig(
    level=config.get("log_level", "INFO"),
    format=config.get("log_format", "%(asctime)s - %(levelname)s - %(message)s"),
    handlers=[logging.FileHandler(log_file, encoding="utf-8")],
)
logging.info("Logging initialized")


def adaptive_preprocess(image: np.ndarray) -> np.ndarray:
    """
    Adaptively preprocess the image based on its characteristics.

    Args:
        image (np.ndarray): Input image in BGR format.

    Returns:
        np.ndarray: Preprocessed binary image.
    """
    logging.info("Starting adaptive image preprocessing")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    contrast = np.std(gray)

    if brightness < config.get("brightness_threshold", 100):
        gray = cv2.equalizeHist(gray)
        logging.debug("Applied histogram equalization to low brightness image")

    if contrast < config.get("contrast_threshold", 50):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        logging.debug("Applied CLAHE to low contrast image")

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    logging.info("Adaptive image preprocessing completed")
    return binary


def setup_gemini_vision() -> genai.GenerativeModel:
    """Set up and return the Gemini Vision model."""
    try:
        model = genai.GenerativeModel(config["gemini_model"])
        logging.info("Gemini Vision model setup successful")
        return model
    except KeyError:
        raise ValueError("Gemini model name not specified in configuration")
    except Exception as e:
        raise RuntimeError(f"Failed to set up Gemini Vision model: {e}")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def analyze_image_content(model: genai.GenerativeModel, image: Image.Image) -> Dict:
    """
    Analyze image content using Gemini Vision to identify figures and their locations.

    Args:
        model (genai.GenerativeModel): Initialized Gemini Vision model.
        image (Image.Image): Input image to analyze.

    Returns:
        Dict: Analysis result containing figure information.
    """
    logging.info("Starting image content analysis")
    try:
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
        logging.debug(f"Gemini AI response: {response.text}")

        try:
            result = json.loads(response.text)
            figures = result.get("figures", [])
            logging.info(f"Number of detected figures: {len(figures)}")
            return result
        except json.JSONDecodeError:
            logging.error(f"Failed to parse JSON. Response text: {response.text}")
            return {"figures": []}
    except Exception as e:
        logging.error(f"Error during image analysis: {e}")
        raise


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def extract_text_with_gemini(model: genai.GenerativeModel, image: Image.Image) -> str:
    """
    Extract text from the image using Gemini Vision.

    Args:
        model (genai.GenerativeModel): Initialized Gemini Vision model.
        image (Image.Image): Input image to extract text from.

    Returns:
        str: Extracted text from the image.
    """
    logging.info("Starting text extraction using Gemini Vision")
    try:
        prompt = "この画像に含まれるすべてのテキストを抽出し、元のレイアウトを可能な限り保持して出力してください。"
        response = model.generate_content([prompt, image])
        logging.info("Text extraction completed")
        return response.text
    except Exception as e:
        logging.error(f"Error during text extraction: {e}")
        raise


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def convert_image_to_markdown(
    model: genai.GenerativeModel,
    image: Image.Image,
    figures: List[Dict],
    extracted_text: str,
) -> str:
    """
    Convert the image content to markdown format using Gemini Vision.

    Args:
        model (genai.GenerativeModel): Initialized Gemini Vision model.
        image (Image.Image): Input image to convert.
        figures (List[Dict]): List of detected figures in the image.
        extracted_text (str): Text extracted from the image.

    Returns:
        str: Markdown representation of the image content.
    """
    logging.info("Starting image to markdown conversion")
    try:
        prompt = f"""
        この画像の内容をマークダウン形式に変換してください。以下の情報を使用してください：

        1. 抽出されたテキスト：
        {extracted_text}

        2. 検出された図表：
        {json.dumps(figures, ensure_ascii=False, indent=2)}

        マークダウンには以下の要素を含めてください：
        - 見出し（適切なレベルで）
        - 段落
        - リスト（箇条書きや番号付き）
        - 表（検出された場合）
        - 画像への参照（図表が検出された場合）
        - コードブロック（コードが含まれている場合）

        できるだけ原本の構造を維持しつつ、読みやすく整形されたマークダウンを生成してください。
        """
        response = model.generate_content([prompt, image])
        logging.info("Image to markdown conversion completed")
        return response.text
    except Exception as e:
        logging.error(f"Error during image to markdown conversion: {e}")
        raise


def save_image_sections(image: Image.Image, figures: List[Dict], output_dir: str) -> List[Dict]:
    """
    Save important sections of the image based on figure information.

    Args:
        image (Image.Image): Original input image.
        figures (List[Dict]): List of detected figures in the image.
        output_dir (str): Directory to save the image sections.

    Returns:
        List[Dict]: Information about saved images.
    """
    logging.info(f"Starting figure saving. Output directory: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    saved_images = []
    importance_threshold = config.get("figure_importance_threshold", 0.5)
    logging.info(f"Number of figures to process: {len(figures)}")

    for i, figure in enumerate(figures):
        importance = figure.get("importance", 0)
        logging.debug(f"Figure {i + 1} importance: {importance}")
        if importance >= importance_threshold:
            try:
                coordinates = figure.get("coordinates", [0, 0, image.width, image.height])
                logging.debug(f"Figure {i + 1} coordinates: {coordinates}")
                section_image = image.crop(coordinates)
                image_filename = f"figure_{i}.png"
                image_path = os.path.join(output_dir, image_filename)
                section_image.save(image_path)
                saved_images.append(
                    {
                        "path": image_path,
                        "description": figure.get("description", f"Figure {i + 1}"),
                    }
                )
                logging.info(f"Saved figure {i + 1}: {image_path}")
            except Exception as e:
                logging.error(f"Error saving figure {i + 1}: {e}")

    logging.info(f"Number of saved figures: {len(saved_images)}")
    return saved_images


def post_process_markdown(markdown_content: str, saved_images: List[Dict]) -> str:
    """
    Post-process the markdown content to include references to saved images.

    Args:
        markdown_content (str): Original markdown content.
        saved_images (List[Dict]): Information about saved images.

    Returns:
        str: Updated markdown content with image references.
    """
    logging.info("Starting markdown post-processing")
    for image in saved_images:
        image_reference = f"![{image['description']}]({image['path']})"
        markdown_content += f"\n\n{image_reference}"
    logging.info("Markdown post-processing completed")
    return markdown_content


def main():
    """Main function to orchestrate the image to markdown conversion process."""
    try:
        logging.info("Starting main process")
        model = setup_gemini_vision()
        input_file = config["input_file"]
        output_dir = config["output_dir"]
        output_file = os.path.join(output_dir, config["output_file"])
        output_image_dir = os.path.join(output_dir, config["output_image_path"])

        # Create output directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_image_dir, exist_ok=True)

        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Input file not found: {input_file}")

        # Load and preprocess image
        image = cv2.imread(input_file)
        if image is None:
            raise ValueError(f"Failed to load image: {input_file}")
        preprocessed_image = adaptive_preprocess(image)
        pil_image = Image.fromarray(preprocessed_image)

        # Extract text
        extracted_text = extract_text_with_gemini(model, pil_image)

        # Analyze image content
        image_analysis = analyze_image_content(model, pil_image)

        # Convert image to markdown
        markdown_content = convert_image_to_markdown(
            model, pil_image, image_analysis.get("figures", []), extracted_text
        )

        # Save important figures
        saved_images = save_image_sections(pil_image, image_analysis.get("figures", []), output_image_dir)

        # Post-process markdown
        processed_markdown = post_process_markdown(markdown_content, saved_images)

        # Save generated markdown
        with open(output_file, "w", encoding="utf-8") as file:
            file.write(processed_markdown)
        logging.info(f"Generated markdown file: {output_file}")

        logging.info("All processes completed. Please review and modify the result as needed.")

    except Exception as e:
        logging.error(f"Unexpected error occurred: {e}")
        raise


if __name__ == "__main__":
    main()
