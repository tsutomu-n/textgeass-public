import glob
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from dotenv import load_dotenv
from google import genai


# --- 設定の読み込み ---
def load_config(config_path):
    """YAMLファイルから設定を読み込みます。"""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"エラー: 設定ファイルが見つかりません: {config_path}")
        exit(1)
    except yaml.YAMLError as e:
        print(f"エラー: YAMLの解析中にエラーが発生しました: {e}")
        exit(1)


# --- ロガーの設定 ---
def setup_logger(config):
    """ロガーを設定します。"""
    log_level = config.get("log_level", "DEBUG").upper()
    numeric_level = getattr(logging, log_level, None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"無効なログレベル: {log_level}")

    log_format = config.get("log_format", "%(asctime)s - %(levelname)s - %(message)s")
    log_file = config.get("log_file", "logs/md2json.log")

    # ログディレクトリが存在しない場合は作成
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(filename=log_file, encoding="utf-8", level=numeric_level, format=log_format)
    logger = logging.getLogger(__name__)
    return logger


# --- Gemini APIによる処理 ---
def perform_gemini_processing(markdown_content, markdown_path, logger, config):
    """Gemini APIを使用してMarkdownファイルの内容全体を処理し、表データをJSON形式で抽出します。"""
    try:
        logger.debug(f"Gemini processing started for: {markdown_path}")

        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

        chat = genai.ChatSession()  # functions引数を削除

        messages = [
            {
                "role": "user",
                "content": f"以下のMarkdownテキストから表データを抽出して、JSON形式で返してください:\n\n{markdown_content}",
            }
        ]

        functions = [
            {
                "name": "extract_table_data",
                "description": "Markdownテキストから表データを抽出して、JSON形式で返します。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "markdown_text": {
                            "type": "string",
                            "description": "処理対象のMarkdownテキスト",
                        }
                    },
                    "required": ["markdown_text"],
                },
            }
        ]

        response = chat.send_message(
            messages, functions=functions, function_call={"name": "extract_table_data"}
        )  # functionsとfunction_callをsend_messageに渡す

        processed_text = response.text if response and response.text else None

        if processed_text:
            logger.debug(f"Gemini processing complete: {processed_text[:50]}...")
            try:
                response_json = json.loads(processed_text)
                table_data = response_json
                return {"text": processed_text, "tables": table_data}
            except json.JSONDecodeError as e:
                logger.error(f"{markdown_path}: JSONDecodeError: {e}. Gemini response:\n{processed_text}")
                return {"text": processed_text, "tables": None}
        else:
            logger.error(f"{markdown_path} : Gemini processing failed.")
            return None

    except Exception as e:
        logger.error(f"{markdown_path} : Gemini processing error: {e}")
        return None


# --- Markdownファイルの処理 ---
def process_markdown(markdown_path, config, logger):
    """Markdownファイルを処理し、テキストと表データを抽出します。"""
    try:
        with open(markdown_path, "r", encoding="utf-8") as f:
            md_content = f.read()

        results = perform_gemini_processing(md_content, markdown_path, logger, config)

        return results

    except Exception as e:
        logger.error(f"{markdown_path}: Markdownファイルの処理中にエラーが発生しました: {e}")
        return None


def process_files(config, logger):
    """すべてのMarkdownファイルを並列処理し、結果をJSONファイルに保存します。"""
    input_folder = config.get("input_folder", "md2json")
    ocr_results_dir = config.get("ocr_results_dir", "ocr_results")
    max_workers = config.get("max_workers", 5)

    os.makedirs(ocr_results_dir, exist_ok=True)

    markdown_files = glob.glob(os.path.join(input_folder, "*.md"))
    logger.debug(f"Markdown files found: {markdown_files}")

    if not markdown_files:
        logger.warning("処理対象のMarkdownファイルがありません。")
        return

    all_results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_markdown, markdown_file, config, logger): markdown_file
            for markdown_file in markdown_files
        }

        for future in as_completed(futures):
            result = future.result()
            if result:
                all_results.append(result)

    output_filename = os.path.join(ocr_results_dir, "ocr_results.json")

    def save_results(results, output_path, logger):
        """結果をJSONファイルに保存します。"""
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=4)
            logger.info(f"結果を保存しました: {output_path}")
        except Exception as e:
            logger.error(f"結果の保存中にエラーが発生しました: {e}")

    save_results(all_results, output_filename, logger)


# --- メイン処理 ---
def main():
    load_dotenv(dotenv_path=".env")
    config_path = Path(__file__).resolve().parent / "md2json_config.yaml"

    if not os.path.exists(config_path):
        print(f"エラー：設定ファイルが見つかりません：{config_path}")
        exit(1)

    config = load_config(config_path)

    logger = setup_logger(config)
    logger.info("処理を開始します。")

    process_files(config, logger)


if __name__ == "__main__":
    main()
