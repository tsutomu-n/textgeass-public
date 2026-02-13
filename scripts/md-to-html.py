#!/usr/bin/env python3
"""
Markdown to HTML Converter
日本語文書に特化したMarkdown to HTMLの変換ツール
必須機能：日本語タイポグラフィ最適化、PDF出力、スマホ最適化
"""

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Pattern, Tuple
from urllib.parse import urlparse
from xml.etree.ElementTree import Element

from loguru import logger
import markdown
from markdown.extensions import Extension
from markdown.preprocessors import Preprocessor
from markdown.treeprocessors import Treeprocessor

# オプション依存パッケージ
try:
    from weasyprint import HTML, CSS
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    logger.warning("WeasyPrint not installed. PDF export will be disabled.")

# ログ設定
logger.remove()  # デフォルトハンドラを削除
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True
)
logger.add(
    "log/markdown_converter.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    rotation="10 MB",
    retention="1 week",
    encoding="utf-8",
    level="DEBUG"
)

# 定数定義
DEFAULT_INPUT_DIR = Path("markdown")
DEFAULT_OUTPUT_DIR = Path("html")
DEFAULT_PDF_DIR = Path("pdf")
DEFAULT_MAX_WORKERS = 4

# 日本語タイポグラフィ定数
JAPANESE_TYPOGRAPHY_RULES = {
    # 約物の後の不要なスペース削除
    '。　': '。',
    '、　': '、',
    '」　': '」',
    '』　': '』',
    '）　': '）',
    '】　': '】',
    '〉　': '〉',
    '》　': '》',
    '〕　': '〕',
    '｝　': '｝',
    
    # 約物の前の不要なスペース削除
    '　「': '「',
    '　『': '『',
    '　（': '（',
    '　【': '【',
    '　〈': '〈',
    '　《': '《',
    '　〔': '〔',
    '　｛': '｛',
    
    # 連続する約物の調整
    '。。': '。',
    '、、': '、',
    '　　': '　',  # 連続全角スペースを1つに
}

# 日本語と英数字の間に半角スペースを入れるパターン
JA_EN_SPACE_PATTERN = re.compile(
    r'([ぁ-んァ-ヶー一-龠々〆〇]+)([a-zA-Z0-9]+)|([a-zA-Z0-9]+)([ぁ-んァ-ヶー一-龠々〆〇]+)'
)
FENCE_PATTERN = re.compile(r"^\s*([`~]{3,})(.*)$")

class JapaneseTypographyPreprocessor(Preprocessor):
    """日本語タイポグラフィの最適化処理"""
    
    def run(self, lines: List[str]) -> List[str]:
        processed_lines = []
        in_fenced_block = False
        fence_char = ""
        fence_len = 0
        for line in lines:
            fence_match = FENCE_PATTERN.match(line)
            if fence_match:
                marker = fence_match.group(1)
                if not in_fenced_block:
                    in_fenced_block = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                else:
                    if marker[0] == fence_char and len(marker) >= fence_len:
                        in_fenced_block = False
                        fence_char = ""
                        fence_len = 0
                processed_lines.append(line)
                continue

            if in_fenced_block:
                processed_lines.append(line)
                continue
            if line.startswith("    ") or line.startswith("\t"):
                processed_lines.append(line)
                continue
                
            # 約物処理
            for old, new in JAPANESE_TYPOGRAPHY_RULES.items():
                line = line.replace(old, new)
            
            # 日本語と英数字の間に半角スペース挿入
            def replace_func(match):
                groups = match.groups()
                if groups[0] and groups[1]:  # 日本語→英数字
                    return f"{groups[0]} {groups[1]}"
                else:  # 英数字→日本語
                    return f"{groups[2]} {groups[3]}"
            
            line = JA_EN_SPACE_PATTERN.sub(replace_func, line)
            processed_lines.append(line)
            
        return processed_lines

class JapaneseTypographyExtension(Extension):
    """日本語タイポグラフィ拡張"""
    
    def extendMarkdown(self, md: markdown.Markdown) -> None:
        md.preprocessors.register(
            JapaneseTypographyPreprocessor(md), 'japanese_typography', 200
        )

# 画像パターン定義（既存コードから）
@dataclass
class ImagePattern:
    """画像パターンの定義クラス"""
    name: str
    patterns: List[Pattern[str]]
    css_class: str

    @classmethod
    def compile(cls, name: str, patterns: List[str], css_class: str) -> "ImagePattern":
        """パターンをコンパイルしてImagePatternを作成"""
        return cls(
            name=name,
            patterns=[re.compile(p, re.IGNORECASE) for p in patterns],
            css_class=css_class,
        )

class ImageConfig:
    """画像設定の管理クラス"""
    DEFAULT_PATTERNS = [
        ImagePattern.compile(
            name="avatar",
            patterns=[r"avatars\.[^/]+\.com", r"/avatar/", r"gravatar.com"],
            css_class="avatar",
        ),
        ImagePattern.compile(
            name="banner",
            patterns=[r"\.svg$", r"/banner/", r"banner\."],
            css_class="banner",
        ),
    ]

    def __init__(self, patterns: Optional[List[ImagePattern]] = None):
        self.patterns = patterns or self.DEFAULT_PATTERNS

    def get_css_class(self, src: str) -> str:
        """画像URLからCSSクラスを決定"""
        if not src:
            return "content-image"

        normalized_src = urlparse(src).path.lower()

        for pattern in self.patterns:
            if any(p.search(normalized_src) for p in pattern.patterns):
                return pattern.css_class

        return "content-image"

class ImageClassExtension(Extension):
    """Markdown拡張: 画像クラスの処理"""
    def __init__(
        self, image_config: Optional[ImageConfig] = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.image_config = image_config or ImageConfig()

    def extendMarkdown(self, md: markdown.Markdown) -> None:
        md.treeprocessors.register(
            ImageClassTreeprocessor(md, self.image_config), "image_class", 15
        )

class ImageClassTreeprocessor(Treeprocessor):
    """画像要素の処理"""
    def __init__(self, md: markdown.Markdown, image_config: ImageConfig) -> None:
        super().__init__(md)
        self.image_config = image_config

    def run(self, root: Element) -> None:
        for elem in root.iter("img"):
            try:
                self._process_image(elem)
                logger.debug(
                    f"Processing image: src={elem.get('src', '')}, class={elem.get('class', '')}"
                )
            except Exception as e:
                logger.warning(f"Error processing image {elem.get('src', '')}: {e}")

    def _process_image(self, elem: Element) -> None:
        src = elem.get("src", "")
        classes = set(filter(None, elem.get("class", "").split()))

        css_class = self.image_config.get_css_class(src)
        classes.add(css_class)

        alt = elem.get("alt", "")
        size_match = re.search(r"\{:.*?size-(small|medium|large).*?\}", alt)
        if size_match:
            classes.add(f"img-{size_match.group(1)}")
            elem.set("alt", re.sub(r"\{:.*?\}", "", alt).strip())

        elem.set("class", " ".join(sorted(classes)))
        logger.debug(f"Set image classes: {' '.join(sorted(classes))}")

@dataclass
class MarkdownConverter:
    """Markdown to HTML コンバーター"""
    def __init__(
        self,
        input_file: Path,
        output_file: Path,
        output_root: Path,
        pdf_dir: Path,
        pdf_enabled: bool,
    ) -> None:
        self.input_file = input_file
        self.output_file = output_file
        self.output_root = output_root
        self.pdf_dir = pdf_dir
        self.pdf_enabled = pdf_enabled
        self.image_config = ImageConfig()
        self.metadata = {}

    def calculate_reading_time(self, text: str) -> int:
        """読了時間を計算（日本語は400字/分）"""
        # HTMLタグを除去
        text_only = re.sub(r'<[^>]+>', '', text)
        # 日本語文字数をカウント
        japanese_chars = len(re.findall(r'[ぁ-んァ-ヶー一-龠々〆〇]', text_only))
        # 英単語数をカウント
        english_words = len(re.findall(r'\b[a-zA-Z]+\b', text_only))
        
        # 読了時間を計算（日本語400字/分、英語200単語/分）
        minutes = japanese_chars / 400 + english_words / 200
        return max(1, round(minutes))

    def count_characters(self, text: str) -> Tuple[int, int]:
        """文字数と原稿用紙換算枚数を計算"""
        text_only = re.sub(r'<[^>]+>', '', text)
        char_count = len(text_only.replace('\n', '').replace(' ', ''))
        pages = char_count / 400  # 原稿用紙1枚=400字
        return char_count, pages

    def read_markdown(self) -> str:
        """Markdownファイルを読み込む"""
        try:
            return self.input_file.read_text(encoding="utf-8")
        except Exception as e:
            logger.error(f"Error reading markdown file {self.input_file}: {e}")
            raise

    def save_html(self, content: str) -> None:
        """HTMLファイルを保存する"""
        try:
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
            self.output_file.write_text(content, encoding="utf-8")
        except Exception as e:
            logger.error(f"Error saving HTML file {self.output_file}: {e}")
            raise

    def save_pdf(self, html_content: str) -> None:
        """PDFファイルを保存する"""
        if not self.pdf_enabled:
            return
        if not PDF_AVAILABLE:
            logger.warning("PDF export skipped: WeasyPrint not installed")
            return
            
        try:
            pdf_file = self.pdf_dir / self.output_file.relative_to(self.output_root).with_suffix(".pdf")
            pdf_file.parent.mkdir(parents=True, exist_ok=True)
            
            # WeasyPrintでPDF生成
            html = HTML(string=html_content, base_url=str(self.output_file.parent))
            css = CSS(string='''
                @page {
                    size: A4;
                    margin: 20mm 15mm 25mm;
                    @bottom-center {
                        content: counter(page) "/" counter(pages);
                        font-size: 10pt;
                        color: #555;
                    }
                }
                body {
                    font-family: "Noto Sans CJK JP", "Hiragino Sans", "Yu Gothic", sans-serif;
                    font-size: 11pt;
                    line-height: 1.8;
                    color: #000;
                }
                h1, h2, h3, h4, h5, h6 {
                    break-after: avoid;
                    break-inside: avoid;
                }
                pre, blockquote, table, figure {
                    break-inside: avoid;
                }
                pre {
                    font-size: 9pt;
                    background: #f6f8fa;
                    padding: 1em;
                    border: 1px solid #ddd;
                }
                code {
                    font-family: "SF Mono", "Consolas", monospace;
                    background: #f6f8fa;
                }
                img {
                    max-width: 100%;
                    height: auto;
                }
                .reading-info, .utility-buttons, .toc {
                    display: none;
                }
            ''')
            html.write_pdf(pdf_file, stylesheets=[css])
            logger.info(f"Saved PDF: {pdf_file}")
        except Exception as e:
            logger.error(f"Error saving PDF file: {e}")

    def convert(self) -> None:
        """Markdownファイルを読み込み、HTMLに変換して保存する"""
        try:
            md_content = self.read_markdown()
            html_content = self.convert_to_html(md_content)
            self.save_html(html_content)
            
            # PDF出力（オプション）
            self.save_pdf(html_content)
                
            logger.info(f"Converted {self.input_file} -> {self.output_file}")
        except Exception as e:
            logger.error(f"Conversion error for {self.input_file}: {e}")
            raise

    def convert_to_html(self, content: str) -> str:
        """MarkdownをHTMLに変換する"""
        try:
            # Markdownの拡張機能を設定
            extensions = [
                "extra",
                "codehilite",
                "nl2br",
                "sane_lists",
                "toc",
                "tables",
                "fenced_code",
                "footnotes",
                "attr_list",
                "def_list",
                "abbr",
                "meta",
                JapaneseTypographyExtension(),  # 日本語タイポグラフィ
                ImageClassExtension(self.image_config),
            ]

            extension_configs = {
                "codehilite": {
                    "css_class": "highlight",
                    "use_pygments": True,
                    "noclasses": False,
                    "linenums": False,
                },
                "toc": {
                    "permalink": True,
                    "permalink_class": "headerlink",
                    "permalink_title": "Permanent link",
                    "baselevel": 1,
                },
                "extra": {
                    "footnotes": {
                        "BACKLINK_TEXT": "↩",
                    },
                },
            }

            md = markdown.Markdown(
                extensions=extensions,
                extension_configs=extension_configs,
                output_format="html5",
            )

            html_body = md.convert(content)

            # メタデータを保存
            if hasattr(md, 'Meta'):
                self.metadata = md.Meta

            # 読了時間と文字数を計算
            reading_time = self.calculate_reading_time(html_body)
            char_count, pages = self.count_characters(html_body)

            # 目次がある場合は挿入
            if hasattr(md, "toc"):
                if md.toc:
                    html_body = f'<div class="toc">{md.toc}</div>\n{html_body}'

            return self.get_html_template(
                self.input_file.stem, 
                html_body,
                reading_time,
                char_count,
                pages
            )
        except Exception as e:
            logger.error(f"HTML conversion error: {e}")
            raise

    def get_html_template(
        self, 
        title: str, 
        content: str,
        reading_time: int,
        char_count: int,
        pages: float
    ) -> str:
        """HTMLテンプレートを生成"""
        # 現在の日時
        now = datetime.now().strftime("%Y年%m月%d日 %H:%M")
        
        return f"""<!DOCTYPE html>
<html lang="ja" data-theme="light">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        /* ベーススタイル */
        :root {{
            --bg-color: #ffffff;
            --text-color: #1F2328;
            --code-bg: #f6f8fa;
            --border-color: #d0d7de;
            --link-color: #0969da;
            --link-hover-color: #0a47a9;
            --heading-color: #1F2328;
            --blockquote-color: #656d76;
            --blockquote-border: #d0d7de;
            --code-text: #1F2328;
            --info-bg: #f0f9ff;
            --info-text: #0c4a6e;
        }}
        
        /* Sonokai Atlantis ダークテーマ */
        [data-theme="dark"] {{
            --bg-color: #2A2F38;
            --text-color: #E1E3E4;
            --code-bg: #24272E;
            --border-color: #333846;
            --link-color: #7AD5F1;
            --link-hover-color: #BAE6F7;
            --heading-color: #9DD274;
            --blockquote-color: #828A9A;
            --blockquote-border: #373C4B;
            --code-text: #E1E3E4;
            --info-bg: #1e3a5f;
            --info-text: #bae6fd;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans CJK JP", "Hiragino Sans", "Yu Gothic", sans-serif;
            line-height: 1.8;
            color: var(--text-color);
            background-color: var(--bg-color);
            max-width: 900px;
            margin: 0 auto;
            padding: 2rem;
            text-rendering: optimizeLegibility;
            -webkit-font-smoothing: antialiased;
        }}

        /* 日本語組版の基本設定 */
        :where(:root) {{
            overflow-wrap: anywhere;
            line-break: strict;
            text-autospace: normal;
            text-spacing-trim: trim-start;
        }}

        :where(pre, time, input:not([type="button" i], [type="submit" i], [type="reset" i]), textarea, [contenteditable]) {{
            text-autospace: no-autospace;
        }}

        :where(pre) {{
            text-spacing-trim: space-all;
        }}

        :where(:lang(en)) {{
            font-kerning: normal;
        }}

        :where(:lang(ja)) {{
            font-kerning: none;
        }}

        /* 読書情報バー */
        .reading-info {{
            position: sticky;
            top: 0;
            background: var(--bg-color);
            border-bottom: 1px solid var(--border-color);
            padding: 0.75rem 1rem;
            margin: -2rem -2rem 2rem -2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.875rem;
            color: var(--info-text);
            background-color: var(--info-bg);
            z-index: 100;
            gap: 1rem;
        }}

        .reading-stats {{
            display: flex;
            gap: 1.5rem;
        }}

        .reading-controls {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}

        .reading-progress {{
            position: absolute;
            bottom: 0;
            left: 0;
            height: 3px;
            background: var(--link-color);
            transition: width 0.3s ease;
        }}

        /* 見出しの調整 */
        h1, h2, h3, h4, h5, h6 {{
            color: var(--heading-color);
            margin-top: 2em;
            margin-bottom: 0.8em;
            font-weight: 600;
            line-height: 1.4;
            font-feature-settings: "palt" 1;
            font-kerning: normal;
        }}

        :where(h1, h2, h3, h4, h5, h6):lang(ja) {{
            word-break: auto-phrase;
        }}

        :where(:is(h1, h2, h3, h4, h5, h6, p, caption):lang(en)) {{
            text-wrap: pretty;
        }}

        h1 {{ font-size: 2em; }}
        h2 {{ font-size: 1.5em; }}
        h3 {{ font-size: 1.25em; }}

        /* 段落の調整 */
        p {{
            margin-bottom: 1.5em;
            text-align: justify;
            text-justify: inter-ideograph;
        }}

        /* コードブロックのスタイル */
        pre {{
            background-color: var(--code-bg);
            border-radius: 6px;
            padding: 1.5em;
            overflow: auto;
            font-size: 0.875em;
            line-height: 1.6;
            border: 1px solid var(--border-color);
            margin: 1.5em 0;
        }}

        code {{
            font-family: "SF Mono", Monaco, "Cascadia Code", "Roboto Mono", Consolas, "Courier New", monospace;
            padding: 0.2em 0.4em;
            margin: 0;
            font-size: 0.875em;
            background-color: var(--code-bg);
            border-radius: 3px;
            color: var(--code-text);
        }}

        pre code {{
            padding: 0;
            font-size: 1em;
            background-color: transparent;
        }}

        /* シンタックスハイライト（既存のスタイルを維持） */
        .highlight .hll {{ background-color: #ffffcc }}
        .highlight .c {{ color: #6e7781; font-style: italic }}
        .highlight .err {{ color: #a61717 }}
        .highlight .k {{ color: #cf222e; font-weight: bold }}
        .highlight .o {{ color: #000000; font-weight: bold }}
        
        /* ダークモード時のシンタックスハイライト */
        [data-theme="dark"] .highlight .c {{ color: #828A9A; }}
        [data-theme="dark"] .highlight .err {{ color: #FF6578; }}
        [data-theme="dark"] .highlight .k {{ color: #BA9CF3; }}
        [data-theme="dark"] .highlight .s {{ color: #EACB64; }}
        [data-theme="dark"] .highlight .nf {{ color: #72CCE8; }}

        /* 画像スタイル */
        img {{
            max-width: 100%;
            height: auto;
            border-radius: 6px;
            display: block;
            margin: 1.5em auto;
        }}

        .content-image {{
            max-width: 70%;
        }}

        .avatar {{
            width: 40px !important;
            height: 40px !important;
            margin: 0 0.25em !important;
            display: inline-block !important;
            vertical-align: middle;
            border-radius: 4px;
        }}

        .banner {{
            max-width: 100%;
            margin: 2em auto;
        }}

        /* サイズバリエーション */
        .img-small {{ max-width: 30% !important; }}
        .img-medium {{ max-width: 50% !important; }}
        .img-large {{ max-width: 90% !important; }}

        /* ユーティリティボタン */
        .utility-buttons {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}

        .utility-button {{
            padding: 0.5rem;
            border: 1px solid var(--border-color);
            border-radius: 6px;
            background: var(--bg-color);
            color: var(--text-color);
            cursor: pointer;
            font-size: 1rem;
            width: 2.25rem;
            height: 2.25rem;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.2s ease;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }}

        .utility-button:hover {{
            background: var(--code-bg);
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.15);
        }}

        /* フォントサイズ調整ボタン */
        .font-size-controls {{
            display: flex;
            gap: 0.25rem;
        }}

        .font-size-btn {{
            padding: 0.25rem 0.5rem;
            border: 1px solid var(--border-color);
            background: var(--bg-color);
            color: var(--text-color);
            cursor: pointer;
            font-size: 0.875rem;
            border-radius: 4px;
        }}

        /* リンクスタイル */
        a {{
            color: var(--link-color);
            text-decoration: none;
            transition: color 0.2s ease;
            border-bottom: 1px solid transparent;
        }}

        a:hover {{
            color: var(--link-hover-color);
            border-bottom-color: var(--link-hover-color);
        }}

        /* テーブルスタイル */
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 1.5em 0;
            font-size: 0.9em;
        }}

        th, td {{
            border: 1px solid var(--border-color);
            padding: 0.75em 1em;
            text-align: left;
        }}

        th {{
            background-color: var(--code-bg);
            font-weight: 600;
        }}

        /* 引用ブロック */
        blockquote {{
            margin: 1.5em 0;
            padding: 0 1.5em;
            color: var(--blockquote-color);
            border-left: 0.25em solid var(--blockquote-border);
        }}

        /* 目次 */
        .toc {{
            background: var(--code-bg);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 1.5em;
            margin-bottom: 2em;
        }}

        .toc ul {{
            list-style: none;
            padding-left: 1.5em;
        }}

        .toc > ul {{
            padding-left: 0;
        }}

        .toc a {{
            color: var(--text-color);
            border-bottom: none;
        }}

        .headerlink {{
            margin-left: 0.5em;
            opacity: 0;
            transition: opacity 0.2s;
            font-size: 0.8em;
        }}

        h1:hover .headerlink,
        h2:hover .headerlink,
        h3:hover .headerlink,
        h4:hover .headerlink,
        h5:hover .headerlink,
        h6:hover .headerlink {{
            opacity: 0.5;
        }}

        /* モバイル対応 */
        @media (max-width: 768px) {{
            body {{
                padding: 1rem;
                font-size: 16px;
                line-height: 1.7;
            }}

            .reading-info {{
                margin: -1rem -1rem 1rem -1rem;
                padding: 0.5rem;
                flex-wrap: wrap;
                gap: 0.5rem;
            }}

            .reading-stats {{
                font-size: 0.75rem;
                gap: 1rem;
            }}

            .utility-button {{
                width: 2rem;
                height: 2rem;
                font-size: 1rem;
            }}

            .content-image {{
                max-width: 100%;
            }}

            .img-small {{ max-width: 60% !important; }}
            .img-medium {{ max-width: 80% !important; }}
            .img-large {{ max-width: 100% !important; }}

            .avatar {{
                width: 32px !important;
                height: 32px !important;
            }}

            pre {{
                padding: 1rem;
                font-size: 0.8rem;
            }}

            table {{
                font-size: 0.8rem;
            }}

            h1 {{ font-size: 1.75em; }}
            h2 {{ font-size: 1.4em; }}
            h3 {{ font-size: 1.2em; }}
        }}

        /* タブレット対応 */
        @media (min-width: 769px) and (max-width: 1024px) {{
            body {{
                max-width: 750px;
            }}
        }}

        /* ---------- Print styles ---------- */
        @media print {{
            /* ❶ 用紙設定／余白 */
            @page {{
                size: A4 portrait;       /* A4 縦向き */
                margin: 20mm 15mm 25mm;  /* 上左右下 */
                @bottom-center {{        /* ❺ ページ番号 */
                    content: counter(page) " / " counter(pages);
                    font-size: 10pt;
                    color: #555;
                }}
            }}
            
            /* ❷ 色をそのまま出力（Chrome/Safari） */
            * {{
                -webkit-print-color-adjust: exact;
                print-color-adjust: exact;
                color-adjust: exact;
            }}
            
            /* ❻ 背景を白に固定 */
            html, body {{
                background: #ffffff !important;
                color: #000000 !important;
                font-size: 11pt;
                line-height: 1.6;
                max-width: 100%;
                margin: 0;
                padding: 0;
            }}
            
            /* ❸ 画面専用 UI を非表示 */
            .utility-buttons,
            .reading-info,
            #reading-progress,
            .toc,
            .headerlink {{
                display: none !important;
            }}
            
            /* ❹ 改ページ制御 */
            h1, h2, h3, h4, h5, h6 {{
                break-after: avoid-page;
                break-inside: avoid-page;
                page-break-after: avoid;
                page-break-inside: avoid;
                margin-top: 2em;
            }}
            
            pre, code, blockquote, table, figure, img {{
                break-inside: avoid-page;
                page-break-inside: avoid;
            }}
            
            /* 画像は用紙幅に収まるよう縮小 */
            img {{
                max-width: 100% !important;
                height: auto !important;
                display: block;
                margin: 1em auto;
            }}
            
            /* コードブロックの印刷最適化 */
            pre {{
                white-space: pre-wrap;
                word-wrap: break-word;
                border: 1px solid #ddd;
                padding: 1em;
                font-size: 9pt;
                line-height: 1.4;
            }}
            
            /* ハイライト背景色を維持 */
            .highlight {{
                background: #f6f8fa !important;
            }}
            
            /* テーブルの印刷最適化 */
            table {{
                border-collapse: collapse;
                font-size: 10pt;
            }}
            
            th, td {{
                border: 1px solid #ddd;
                padding: 0.5em;
            }}
            
            th {{
                background-color: #f0f0f0 !important;
            }}
            
            /* リンクの印刷表示 */
            a {{
                color: #000;
                text-decoration: underline;
            }}
            
            /* リンクのURLを印刷時に表示（オプション） */
            a[href^="http"]:after {{
                content: " (" attr(href) ")";
                font-size: 8pt;
                color: #666;
                word-wrap: break-word;
            }}
            
            /* 引用ブロックの印刷最適化 */
            blockquote {{
                border-left: 3px solid #ccc;
                padding-left: 1em;
                margin: 1em 0;
                color: #555;
            }}
            
            /* 見出しの通し番号（オプション） */
            body {{ counter-reset: h2counter; }}
            h2 {{ counter-reset: h3counter; }}
            h2:before {{
                counter-increment: h2counter;
                content: counter(h2counter) ". ";
            }}
            h3:before {{
                counter-increment: h3counter;
                content: counter(h2counter) "." counter(h3counter) " ";
            }}
        }}

        /* アクセシビリティ向上 */
        @media (prefers-reduced-motion: reduce) {{
            * {{
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
            }}
        }}

        /* フォーカススタイル */
        :focus {{
            outline: 2px solid var(--link-color);
            outline-offset: 2px;
        }}

        /* スクロールバーのスタイル（Chrome, Safari） */
        ::-webkit-scrollbar {{
            width: 10px;
            height: 10px;
        }}

        ::-webkit-scrollbar-track {{
            background: var(--code-bg);
        }}

        ::-webkit-scrollbar-thumb {{
            background: var(--border-color);
            border-radius: 5px;
        }}

        ::-webkit-scrollbar-thumb:hover {{
            background: var(--blockquote-color);
        }}
    </style>
    <script>
        // 初期化
        document.addEventListener('DOMContentLoaded', function() {{
            // 保存されたテーマを適用
            const savedTheme = localStorage.getItem('theme') || 'light';
            document.documentElement.setAttribute('data-theme', savedTheme);
            
            // 保存されたフォントサイズを適用
            const savedFontSize = localStorage.getItem('fontSize') || '16';
            document.body.style.fontSize = savedFontSize + 'px';
            
            // 読書進捗の復元
            const savedProgress = localStorage.getItem('readingProgress_' + document.location.pathname);
            if (savedProgress) {{
                window.scrollTo(0, parseInt(savedProgress));
            }}
            
            // スクロール進捗の更新
            updateReadingProgress();
        }});

        // テーマ切り替え
        function toggleTheme() {{
            const html = document.documentElement;
            const currentTheme = html.getAttribute('data-theme');
            const newTheme = currentTheme === 'light' ? 'dark' : 'light';
            html.setAttribute('data-theme', newTheme);
            localStorage.setItem('theme', newTheme);
        }}

        // フォントサイズ調整
        function changeFontSize(delta) {{
            const body = document.body;
            const currentSize = parseInt(window.getComputedStyle(body).fontSize);
            const newSize = Math.max(12, Math.min(24, currentSize + delta));
            body.style.fontSize = newSize + 'px';
            localStorage.setItem('fontSize', newSize);
        }}

        // コピー機能
        function copyToClipboard() {{
            const content = document.querySelector('body').innerText;
            navigator.clipboard.writeText(content).then(function() {{
                showNotification('コンテンツをコピーしました');
            }}).catch(function(err) {{
                console.error('コピーに失敗しました:', err);
                showNotification('コピーに失敗しました');
            }});
        }}

        // PDF出力
        function exportToPDF() {{
            window.print();
        }}

        // 通知表示
        function showNotification(message) {{
            const notification = document.createElement('div');
            notification.textContent = message;
            notification.style.cssText = `
                position: fixed;
                bottom: 2rem;
                right: 2rem;
                background: var(--heading-color);
                color: var(--bg-color);
                padding: 1rem 1.5rem;
                border-radius: 6px;
                z-index: 2000;
                animation: slideIn 0.3s ease;
            `;
            document.body.appendChild(notification);
            setTimeout(() => notification.remove(), 3000);
        }}

        // 読書進捗の更新
        function updateReadingProgress() {{
            const progressBar = document.getElementById('reading-progress');
            const scrollPercentage = (window.scrollY / (document.documentElement.scrollHeight - window.innerHeight)) * 100;
            progressBar.style.width = scrollPercentage + '%';
            
            // 進捗を保存（1秒ごと）
            if (!updateReadingProgress.timeout) {{
                updateReadingProgress.timeout = setTimeout(() => {{
                    localStorage.setItem('readingProgress_' + document.location.pathname, window.scrollY);
                    updateReadingProgress.timeout = null;
                }}, 1000);
            }}
        }}

        // スクロールイベント
        window.addEventListener('scroll', updateReadingProgress);

        // キーボードショートカット
        document.addEventListener('keydown', function(e) {{
            // Ctrl/Cmd + D: ダークモード切替
            if ((e.ctrlKey || e.metaKey) && e.key === 'd') {{
                e.preventDefault();
                toggleTheme();
            }}
            // Ctrl/Cmd + P: 印刷
            if ((e.ctrlKey || e.metaKey) && e.key === 'p') {{
                e.preventDefault();
                exportToPDF();
            }}
        }});

        // スワイプ対応（モバイル）
        let touchStartY = 0;
        let touchEndY = 0;

        document.addEventListener('touchstart', function(e) {{
            touchStartY = e.changedTouches[0].screenY;
        }}, false);

        document.addEventListener('touchend', function(e) {{
            touchEndY = e.changedTouches[0].screenY;
            handleSwipe();
        }}, false);

        function handleSwipe() {{
            if (touchEndY < touchStartY - 50) {{
                // 上スワイプ
                window.scrollBy({{ top: window.innerHeight * 0.8, behavior: 'smooth' }});
            }}
            if (touchEndY > touchStartY + 50) {{
                // 下スワイプ
                window.scrollBy({{ top: -window.innerHeight * 0.8, behavior: 'smooth' }});
            }}
        }}
    </script>
</head>
<body>
    <div class="reading-info">
        <div class="reading-stats">
            <span>📖 {reading_time}分で読了</span>
            <span>📝 {char_count:,}文字</span>
            <span>📄 原稿用紙{pages:.1f}枚</span>
        </div>
        <div class="reading-controls">
            <span>🕐 {now}</span>
            <div class="utility-buttons">
                <div class="font-size-controls">
                    <button class="font-size-btn" onclick="changeFontSize(-2)" title="文字を小さく">A-</button>
                    <button class="font-size-btn" onclick="changeFontSize(2)" title="文字を大きく">A+</button>
                </div>
                <button class="utility-button" onclick="toggleTheme()" title="テーマ切替">🌙</button>
                <button class="utility-button" onclick="copyToClipboard()" title="コピー">📋</button>
                <button class="utility-button" onclick="exportToPDF()" title="PDF出力">📄</button>
            </div>
        </div>
        <div class="reading-progress" id="reading-progress"></div>
    </div>
    
    {content}
</body>
</html>"""

@dataclass
class ConvertConfig:
    input_dir: Path
    output_dir: Path
    pdf_dir: Path
    max_workers: int
    pdf_enabled: bool

def resolve_output_path(md_file: Path, input_dir: Path, output_dir: Path) -> Path:
    try:
        relative_path = md_file.relative_to(input_dir)
        return output_dir / relative_path.with_suffix(".html")
    except ValueError:
        return output_dir / md_file.name

def process_file(md_file: Path, config: ConvertConfig) -> None:
    """単一のMarkdownファイルを処理する"""
    try:
        # 出力ファイルパスを生成
        output_file = resolve_output_path(md_file, config.input_dir, config.output_dir)
        
        # コンバータを作成して実行
        converter = MarkdownConverter(
            md_file, output_file, config.output_dir, config.pdf_dir, config.pdf_enabled
        )
        converter.convert()
    except Exception as e:
        logger.error(f"Failed to process {md_file}: {e}")
        raise

def build_md_file_list(paths: List[str], input_dir: Path) -> List[Path]:
    if not paths:
        return list(input_dir.rglob("*.md"))

    md_files: List[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            md_files.extend(path.rglob("*.md"))
        elif path.is_file() and path.suffix.lower() == ".md":
            md_files.append(path)
    return md_files

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Markdown to HTML Converter")
    parser.add_argument("paths", nargs="*", help="処理するMarkdownファイルまたはディレクトリ")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="入力ディレクトリ")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="出力ディレクトリ")
    parser.add_argument("--pdf-dir", default=str(DEFAULT_PDF_DIR), help="PDF出力ディレクトリ")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS, help="並列数")
    parser.add_argument("--no-pdf", action="store_true", help="PDF出力を無効化")
    return parser.parse_args()

@logger.catch
def main():
    """メイン処理"""
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    pdf_dir = Path(args.pdf_dir)
    pdf_enabled = not args.no_pdf

    # PDF出力が有効か確認
    if pdf_enabled and PDF_AVAILABLE:
        logger.info("PDF export is available")
    elif pdf_enabled and not PDF_AVAILABLE:
        logger.info("PDF export is disabled (install weasyprint to enable)")
    
    # 入力ディレクトリの確認
    if not args.paths and not input_dir.exists():
        logger.error(f"Input directory '{input_dir}' does not exist")
        sys.exit(1)
    
    # Markdownファイルを取得
    md_files = build_md_file_list(args.paths, input_dir)
    
    if not md_files:
        logger.warning("No markdown files found")
        sys.exit(0)
    
    logger.info(f"Found {len(md_files)} markdown files")
    config = ConvertConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        pdf_dir=pdf_dir,
        max_workers=args.max_workers,
        pdf_enabled=pdf_enabled,
    )
    
    # 並列処理で変換
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        try:
            list(executor.map(lambda f: process_file(f, config), md_files))
            logger.success("Successfully converted all files")
        except Exception as e:
            logger.error(f"Error during conversion: {e}")
            sys.exit(1)

if __name__ == "__main__":
    main()
