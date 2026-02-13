"""
Gemini 2.0 Flash OCRプロセッサモジュール
"""

import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types

# RateLimitError 後方互換（google-genai でクラス名が変わる場合に対応）
try:
    RateLimitError = genai.errors.RateLimitError
except AttributeError:  # pragma: no cover
    class RateLimitError(Exception):
        pass

from .common import get_api_key, normalize_media_resolution
from ..preprocess.adaptive_thresholding import adaptive_threshold
from ..preprocess.contrast_enhancement import enhance_contrast
from ..preprocess.noise_removal import remove_noise
from ..preprocess.skew_correction import correct_skew
from ..preprocess.ocr_enhancements import (
    advanced_denoise,
    enhanced_contrast,
    load_best_available_variant,
    upscale_image,
)
from ..config.settings import Settings

# 環境変数の読み込み
load_dotenv()

# ロガーの設定
logger = logging.getLogger(__name__)


@dataclass
class GeminiOCRConfig:
    """Gemini OCR固有の設定クラス"""

    model: str = "gemini-3-flash-preview"
    # このジョブ専用のユーザープロンプト（未指定時はデフォルト文言）
    user_prompt: Optional[str] = None
    # 汎用プロンプト（ドメイン非依存）
    base_prompt: Optional[str] = None
    # ドメインプロンプト（専門知識）
    domain_prompt: Optional[str] = None
    # base/domain を連結する区切り文字
    prompt_joiner: str = "\n\n"
    temperature: float = 0.0
    confidence_threshold: float = 0.85
    max_retries: int = 3
    retry_delay: int = 2
    # 再試行のジッター率（0.2 = 最大20%上乗せ）
    retry_jitter_ratio: float = 0.2
    # Gemini APIから返却されるレートリミット・タイムアウト系のみリトライ対象に限定
    allowed_exceptions: Tuple[Type[Exception], ...] = (
        genai.errors.ServerError,  # レートリミットやサーバーエラーを含む
        TimeoutError,
        ConnectionError,
    )
    domain_terms_path: Optional[str] = None
    media_resolution: Optional[str] = "MEDIUM"
    # 503等の一時障害時に切り替えるモデル候補（先頭から順に試す）
    fallback_models: List[str] = field(default_factory=list)


class ContentType(Enum):
    """コンテンツタイプ"""

    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    EQUATION = "equation"
    UNKNOWN = "unknown"


class GeminiOCRProcessor:
    """Gemini APIを使用したOCRプロセッサ"""

    def __init__(
        self,
        ocr_config: Optional[GeminiOCRConfig] = None,
        settings: Optional[Settings] = None,
    ):
        """
        Gemini OCRプロセッサの初期化

        Args:
            ocr_config: Gemini OCR設定
            settings: 全体設定
        """
        self.ocr_config = ocr_config or GeminiOCRConfig()
        self.settings = settings or Settings()

        # APIキーの設定
        self.client = genai.Client(api_key=get_api_key())

        # ドメイン用語の読み込み
        self.domain_terms: List[str] = []
        if self.ocr_config.domain_terms_path:
            self._load_domain_terms()
        self._domain_terms_mtime: Optional[float] = None

    def _load_domain_terms(self):
        """ドメイン専門用語の読み込み"""
        try:
            path = self.ocr_config.domain_terms_path
            if path is not None and os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.domain_terms = data.get("terms", [])
                    try:
                        self._domain_terms_mtime = os.path.getmtime(path)
                    except Exception:
                        self._domain_terms_mtime = None
                    logger.info(f"{len(self.domain_terms)}個のドメイン用語を読み込みました")
            else:
                logger.warning(f"ドメイン用語ファイルが見つかりません: {path}")
        except Exception as e:
            logger.error(f"ドメイン用語の読み込みに失敗しました: {e}")

    def _get_system_prompt(self) -> str:
        """OCR用のシステムプロンプトを生成"""
        return """あなたは土木施工管理技士試験問題のOCRエキスパートです。
        1. 画像から全テキストを正確に抽出し、元の表記・レイアウトを維持してください。
        2. 出力形式: 必ずMarkdown形式で構造化してください。
        3. 表の場合: Markdownテーブル形式で再現し、セル結合や複雑なレイアウトも保持してください。
        4. 図表キャプション: 「図X:」または「表X:」の形式で保持してください。
        5. 数式: LaTeX形式で正確に表現してください。
        6. 箇条書き: 元の形式（番号付き/記号付き）を維持してください。
        7. 選択肢: 1. 2. 3. 4. の番号付き箇条書き形式を維持してください。
        8. 不明瞭なテキスト: @@不明瞭:推測テキスト@@ の形式でマークしてください。
        9. 試験問題特有の構造（問題番号、設問、解答欄など）を正確に反映してください。
        10. 縦書きテキストも正しく左から右への読み順で処理してください。
        """

    def _get_user_prompt(self) -> str:
        """ユーザープロンプト（実質リクエスト本文）

        ocr_config.user_prompt が指定されていればそれを優先し、
        未指定の場合のみデフォルト文言を使用する。
        """
        if getattr(self.ocr_config, "user_prompt", None):
            return str(self.ocr_config.user_prompt)
        prompt_parts = [
            str(self.ocr_config.base_prompt).strip()
            if getattr(self.ocr_config, "base_prompt", None)
            else "",
            str(self.ocr_config.domain_prompt).strip()
            if getattr(self.ocr_config, "domain_prompt", None)
            else "",
        ]
        prompt_parts = [p for p in prompt_parts if p]
        if prompt_parts:
            joiner = str(getattr(self.ocr_config, "prompt_joiner", "\n\n") or "\n\n")
            return joiner.join(prompt_parts)
        return "画像からテキストを抽出し、システム指示に従ってMarkdownで返してください。"

    def _normalize_ocr_text(self, text: str) -> str:
        """OCR出力の軽い正規化（前置き文やコードフェンスの除去）"""
        if not text:
            return text

        # 先頭/末尾のコードフェンスを除去
        text = re.sub(r"^```(?:markdown)?\\n", "", text.strip(), flags=re.IGNORECASE)
        text = re.sub(r"\\n```$", "", text, flags=re.IGNORECASE)

        # よくある前置き文を除去
        prefaces = [
            "画像から抽出したテキストをMarkdown形式でまとめました。",
            "以下はOCR結果です。",
        ]
        lines = text.splitlines()
        while lines and lines[0].strip() in prefaces:
            lines.pop(0)
            # 直後の空行も取り除く
            while lines and not lines[0].strip():
                lines.pop(0)
        return "\n".join(lines).strip()

    def _postprocess_fixed_markdown(
        self,
        text: str,
        header_hint: str | None = None,
        address_hint: str | None = None,
    ) -> str:
        """固定セクションMarkdownのメタ/備考を整理する"""
        if not text or "## meta" not in text:
            return text

        lines = text.splitlines()
        sections: List[Tuple[str, List[str]]] = []
        current = None
        for line in lines:
            if line.startswith("## "):
                current = line[3:].strip().lower()
                sections.append((current, []))
                continue
            if not sections:
                # 先頭にセクションがない場合はそのまま残す
                sections.append(("", [line]))
                continue
            sections[-1][1].append(line)

        def parse_kv(lines_: List[str]) -> Dict[str, str]:
            out: Dict[str, str] = {}
            for l in lines_:
                s = l.strip()
                if not s.startswith("- "):
                    continue
                body = s[2:]
                if ":" not in body:
                    continue
                key, val = body.split(":", 1)
                out[key.strip()] = val.strip()
            return out

        meta_idx = next((i for i, (name, _) in enumerate(sections) if name == "meta"), None)
        notes_idx = next((i for i, (name, _) in enumerate(sections) if name == "notes"), None)

        meta = {}
        if meta_idx is not None:
            meta = parse_kv(sections[meta_idx][1])

        notes_lines: List[str] = []
        if notes_idx is not None:
            for l in sections[notes_idx][1]:
                s = l.strip()
                if s.startswith("- "):
                    notes_lines.append(s[2:].strip())

        def classify_issuer_line(s: str) -> str | None:
            if not s:
                return None
            if s.startswith("〒"):
                return "issuer_address"
            if s.startswith("TEL") or s.startswith("電話"):
                return "issuer_tel"
            if s.startswith("FAX"):
                return "issuer_fax"
            if s.startswith("代表取締役"):
                return "issuer_rep"
            if "株式会社" in s or "有限会社" in s or "合同会社" in s:
                return "issuer_name"
            if "土木建築" in s or "建物解体工事" in s:
                return "issuer_business"
            return None

        new_notes: List[str] = []
        moved: Dict[str, List[str]] = {}
        for n in notes_lines:
            key = classify_issuer_line(n)
            if key:
                moved.setdefault(key, []).append(n)
            else:
                new_notes.append(n)

        if moved:
            for key, vals in moved.items():
                if key == "issuer_address":
                    best = _pick_best_address([v.strip() for v in vals if v.strip()])
                    if best:
                        meta[key] = best
                    continue
                joined = " / ".join(vals)
                if key in meta and meta[key]:
                    # 既存がある場合は重複を避けて連結
                    if joined not in meta[key]:
                        meta[key] = f"{meta[key]} / {joined}"
                else:
                    meta[key] = joined

        # issuer_name が曖昧/未設定なら、本文全体から会社名を拾う
        issuer_name = meta.get("issuer_name", "")
        if not issuer_name or ("株式会社" not in issuer_name and "有限会社" not in issuer_name and "合同会社" not in issuer_name):
            company_lines = [l.strip() for l in lines if ("株式会社" in l or "有限会社" in l or "合同会社" in l)]
            if company_lines:
                meta["issuer_name"] = company_lines[0]
        # issuer_business が未設定なら、本文全体から業務内容らしき行を拾う
        if not meta.get("issuer_business"):
            for l in lines:
                if "土木建築" in l or "建物解体工事" in l:
                    meta["issuer_business"] = l.strip()
                    break
        # issuer_name の正規化（会社名周りの余計な空白を除去）
        issuer_name = meta.get("issuer_name", "")
        if issuer_name:
            issuer_name = re.sub(r"[ 　]+", "", issuer_name)
            meta["issuer_name"] = issuer_name

        # TEL / FAX を抽出補完
        if not meta.get("issuer_tel"):
            for l in lines:
                m = re.search(r"(TEL|電話)\\s*[:：]?\\s*([0-9()\\-]+)", l)
                if m:
                    meta["issuer_tel"] = m.group(2)
                    break
        if not meta.get("issuer_fax"):
            for l in lines:
                m = re.search(r"(FAX)\\s*[:：]?\\s*([0-9()\\-]+)", l)
                if m:
                    meta["issuer_fax"] = m.group(2)
                    break

        def _pick_best_address(candidates: List[str]) -> str:
            if not candidates:
                return ""
            # 数字が多く、文字数が長い行を優先
            scored = []
            for c in candidates:
                digits = len(re.findall(r"\d", c))
                scored.append((digits, len(c), c))
            scored.sort(reverse=True)
            return scored[0][2]

        # 住所（〒から始まる行）補完
        if not meta.get("issuer_address"):
            addr_lines = [l.strip() for l in lines if l.strip().startswith("〒")]
            best = _pick_best_address(addr_lines)
            if best:
                meta["issuer_address"] = best

        # 代表者名補完
        if not meta.get("issuer_rep"):
            for l in lines:
                if l.strip().startswith("代表取締役"):
                    meta["issuer_rep"] = l.strip()
                    break

        # doc_no を抽出補完（本文全体から優先）
        if not meta.get("doc_no"):
            doc_patterns = [
                r"\bNo\.?\s*[:：#]?\s*([A-Za-z0-9\-]+)",
                r"\bNO\.?\s*[:：#]?\s*([A-Za-z0-9\-]+)",
                r"番号\s*[:：]?\s*([A-Za-z0-9\-]+)",
                r"伝票番号\s*[:：]?\s*([A-Za-z0-9\-]+)",
                r"Ｎｏ\.?\s*[:：#]?\s*([A-Za-z0-9\-]+)",
            ]
            skip_prefixes = ("##", "- ")
            for l in lines:
                if l.lstrip().startswith(skip_prefixes):
                    continue
                for pat in doc_patterns:
                    m = re.search(pat, l)
                    if m:
                        meta["doc_no"] = m.group(1)
                        break
                if meta.get("doc_no"):
                    break

        # doc_no の明らかな誤抽出を除去
        if meta.get("doc_no"):
            if meta["doc_no"].lower() in {"meta", "header", "items", "totals", "notes"}:
                meta["doc_no"] = ""

        # ヘッダ行（日時/No/ページが混在しやすい）から doc_no を推定
        if not meta.get("doc_no"):
            header_candidates: List[str] = []
            for l in lines[:6]:
                s = l.strip()
                if not s or s.startswith("##"):
                    continue
                if re.search(r"\d{2,4}\D+\d{1,2}\D+\d{1,2}", s) or re.search(r"\d{1,2}:\d{2}", s):
                    header_candidates.append(s)
            for s in header_candidates:
                # No表記が崩れているケース: 数字列 + ページ表記
                if re.search(r"\d+\\s*/\\s*\\d+", s):
                    nums = re.findall(r"\b\\d{6,}\\b", s)
                    if nums:
                        meta["doc_no"] = nums[0]
                        break
            if not meta.get("doc_no"):
                for s in header_candidates:
                    nums = re.findall(r"\b\\d{8,}\\b", s)
                    if nums:
                        meta["doc_no"] = nums[0]
                        break

        # ヘッダOCRのヒントがあれば補完
        if header_hint:
            if not meta.get("doc_no"):
                nums = re.findall(r"\b\d{8,}\b", header_hint)
                if nums:
                    meta["doc_no"] = nums[0]
            if not meta.get("page"):
                m = re.search(r"(\d+)\s*/\s*(\d+)", header_hint)
                if m:
                    meta["page"] = f"{m.group(1)}/{m.group(2)}"

        # 住所OCRのヒントがあれば補完
        if address_hint:
            addr = address_hint.strip()
            if addr:
                # 複数行の場合は「〒」がある行を優先
                lines_addr = [a.strip() for a in addr.splitlines() if a.strip()]
                for a in lines_addr:
                    if a.startswith("〒"):
                        meta["issuer_address"] = a
                        break
                if not meta.get("issuer_address"):
                    meta["issuer_address"] = lines_addr[0]

        # doc_no / page の補完
        if not meta.get("doc_no"):
            for n in notes_lines:
                m = re.search(r"\bNo\.?\s*[:#]?\s*([A-Za-z0-9-]+)", n)
                if m:
                    meta["doc_no"] = m.group(1)
                    break
        page_val = meta.get("page", "")
        if page_val:
            m = re.search(r"(\d+)\s*/\s*(\d+)", page_val)
            if m:
                meta["page"] = f"{m.group(1)}/{m.group(2)}"
        else:
            for n in notes_lines:
                m = re.search(r"(\d+)\s*/\s*(\d+)", n)
                if m:
                    meta["page"] = f"{m.group(1)}/{m.group(2)}"
                    break

        # items から totals 行を除去し、必要なら totals へ反映
        items_idx = next((i for i, (name, _) in enumerate(sections) if name == "items"), None)
        totals_idx = next((i for i, (name, _) in enumerate(sections) if name == "totals"), None)

        def parse_totals(lines_: List[str]) -> Dict[str, str]:
            out: Dict[str, str] = {}
            for l in lines_:
                s = l.strip()
                if not s.startswith("- "):
                    continue
                body = s[2:]
                if ":" not in body:
                    continue
                key, val = body.split(":", 1)
                out[key.strip()] = val.strip()
            return out

        if items_idx is not None:
            totals_map: Dict[str, str] = {}
            if totals_idx is not None:
                totals_map = parse_totals(sections[totals_idx][1])
            totals_keywords = {
                "中計": "subtotal",
                "調整値引き": "adjustment",
                "工事代": "work_total",
                "消費税": "tax",
                "合計": "total",
            }
            new_items: List[str] = []
            for l in sections[items_idx][1]:
                s = l.strip()
                if not s:
                    new_items.append(l)
                    continue
                # パイプ無しの行も想定して totals を検出
                s_plain = s.strip("|").replace("**", "").strip()
                first_cell = s_plain.split("|", 1)[0].strip()
                if first_cell in totals_keywords:
                    key = totals_keywords[first_cell]
                    amount = ""
                    # 金額候補は行末側の数値
                    for num in re.findall(r"[-]?\d[\d,]*", s_plain)[::-1]:
                        if num:
                            amount = num
                            break
                    if amount and not totals_map.get(key):
                        totals_map[key] = amount
                    continue
                # 行内にパイプがある場合は正規化して残す
                if "|" in s:
                    normalized = s
                    if not normalized.startswith("|"):
                        normalized = "|" + normalized
                    if not normalized.endswith("|"):
                        normalized = normalized + "|"
                    new_items.append(normalized)
                else:
                    new_items.append(l)
            sections[items_idx] = ("items", new_items)
            if totals_idx is not None and totals_map:
                order_totals = ["subtotal", "adjustment", "work_total", "tax", "total"]
                sections[totals_idx] = (
                    "totals",
                    [f"- {k}: {totals_map.get(k, '')}" for k in order_totals],
                )

        # meta 書き戻し（固定順）
        if meta_idx is not None:
            order = [
                "date",
                "doc_no",
                "page",
                "issuer_name",
                "issuer_rep",
                "issuer_business",
                "issuer_address",
                "issuer_tel",
                "issuer_fax",
                "recipient",
            ]
            rendered: List[str] = [f"- {k}: {meta.get(k, '')}" for k in order]
            sections[meta_idx] = ("meta", rendered)

        # notes 書き戻し
        if notes_idx is not None:
            sections[notes_idx] = ("notes", [f"- {n}" for n in new_notes])

        # 再構築
        out_lines: List[str] = []
        for name, body in sections:
            if name:
                out_lines.append(f"## {name}")
            out_lines.extend(body)
        return "\n".join(out_lines).strip()

    def _extract_header_hint(self, image: np.ndarray) -> str:
        """画像の上部をOCRしてヘッダ情報のヒントを得る"""
        h = image.shape[0]
        crop_h = max(1, int(h * 0.18))
        header_img = image[:crop_h, :]
        is_success, buffer = cv2.imencode(".png", header_img)
        if not is_success:
            return ""

        prompt = (
            "Extract only the header line text that contains date, document number, and page number. "
            "Return plain text only. No markdown, no explanations."
        )
        try:
            response = self.client.models.generate_content(
                model=self.ocr_config.model,
                contents=[
                    genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part(text=prompt),
                            genai_types.Part.from_bytes(data=buffer.tobytes(), mime_type="image/png"),
                        ],
                    )
                ],
            )
            return (response.text or "").strip()
        except Exception:
            return ""

    def _extract_address_hint(self, image: np.ndarray) -> str:
        """画像の上部（会社情報帯）から住所らしき行を抽出する"""
        h = image.shape[0]
        w = image.shape[1]
        y1 = 0
        y2 = max(1, int(h * 0.35))
        x1 = int(w * 0.45)
        x2 = w
        band = image[y1:y2, x1:x2]
        is_success, buffer = cv2.imencode(".png", band)
        if not is_success:
            return ""

        prompt = (
            "Extract only the address line (starts with 〒 if present) from the issuer block. "
            "Return plain text only. No markdown, no explanations."
        )
        try:
            response = self.client.models.generate_content(
                model=self.ocr_config.model,
                contents=[
                    genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part(text=prompt),
                            genai_types.Part.from_bytes(data=buffer.tobytes(), mime_type="image/png"),
                        ],
                    )
                ],
            )
            return (response.text or "").strip()
        except Exception:
            return ""

    def process_image(
        self,
        image_path: str,
        prompt_override: str | None = None,
        enable_header_hints: bool = True,
    ) -> Dict[str, Any]:
        """
        画像を処理してOCR結果を返す

        Args:
            image_path: 処理する画像のパス

        Returns:
            OCR結果と信頼度を含む辞書
        """
        max_retries = self.ocr_config.max_retries
        delay = self.ocr_config.retry_delay
        jitter_ratio = max(0.0, self.ocr_config.retry_jitter_ratio)
        model_candidates = [self.ocr_config.model] + [
            m for m in (self.ocr_config.fallback_models or []) if m
        ]
        model_index = 0
        for attempt in range(max_retries):
            try:
                # ドメイン用語のホットリロード（変更があれば再読込）
                if self.ocr_config.domain_terms_path and os.path.exists(self.ocr_config.domain_terms_path):
                    try:
                        mtime = os.path.getmtime(self.ocr_config.domain_terms_path)
                        if self._domain_terms_mtime and mtime > self._domain_terms_mtime:
                            self._load_domain_terms()
                    except Exception:
                        pass

                # 画像の読み込み（派生画像を優先再利用）
                if isinstance(image_path, str):
                    image = load_best_available_variant(image_path)
                    if image is None:
                        if not os.path.exists(image_path):
                            raise FileNotFoundError(f"画像ファイルが見つかりません: {image_path}")
                        image = cv2.imread(image_path)
                else:
                    # NumPy配列として渡された場合
                    image = image_path
                if image is None:
                    raise ValueError(f"画像の読み込みに失敗しました: {image_path}")

                # 前処理の適用
                preprocessed_img = self._preprocess_image(image)

                header_hint = ""
                address_hint = ""
                if enable_header_hints:
                    # ヘッダ情報の補助抽出（doc_no/page補完用）
                    header_hint = self._extract_header_hint(preprocessed_img)
                    address_hint = self._extract_address_hint(preprocessed_img)

                # 一時ファイルとして保存（メモリ内で処理）
                is_success, buffer = cv2.imencode(".png", preprocessed_img)
                if not is_success:
                    raise ValueError("画像のエンコードに失敗しました")

                # Gemini APIへのリクエスト
                user_prompt = prompt_override or self._get_user_prompt()
                contents = [
                    genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part(text=user_prompt),
                            genai_types.Part.from_bytes(data=buffer.tobytes(), mime_type="image/png"),
                        ],
                    )
                ]
                active_model = model_candidates[model_index]
                request_kwargs = {
                    "model": active_model,
                    "contents": contents,
                }

                # media_resolution は GenerateContentConfig(config=) 経由で指定する（未対応クライアントはフォールバック）
                norm_res = normalize_media_resolution(self.ocr_config.media_resolution)
                if norm_res:
                    try:
                        request_kwargs["config"] = genai_types.GenerateContentConfig(
                            media_resolution=norm_res
                        )
                    except Exception:
                        pass

                logger.debug("generate_content kwargs: %s", list(request_kwargs.keys()))
                try:
                    response = self.client.models.generate_content(**request_kwargs)
                except Exception as e:
                    if "config" in request_kwargs:
                        logger.warning(
                            "config 未対応クライアントのため media_resolution を外して再試行します: %s",
                            e,
                        )
                        request_kwargs.pop("config", None)
                        response = self.client.models.generate_content(**request_kwargs)
                    else:
                        raise

                # テキスト抽出
                ocr_text = response.text or ""
                ocr_text = self._normalize_ocr_text(ocr_text)
                ocr_text = self._postprocess_fixed_markdown(
                    ocr_text,
                    header_hint=header_hint,
                    address_hint=address_hint,
                )

                # 結果の検証
                result = self._validate_result(ocr_text)
                result["original_image"] = image_path if isinstance(image_path, str) else "memory_image"

                # 明示的に型を指定して返す
                return dict(result)

            except RateLimitError as e:
                retry_after = delay or 2
                # RateLimitの場合はヘッダを優先
                if hasattr(e, "response") and e.response:
                    retry_after_header = e.response.headers.get("Retry-After")
                    if retry_after_header:
                        try:
                            retry_after = int(retry_after_header)
                        except ValueError:
                            pass
                if attempt + 1 >= max_retries:
                    logger.error("レートリミットでリトライ上限に達しました: %s", e)
                    raise
                logger.warning(f"レートリミットに達しました。{retry_after}秒待機 (attempt {attempt+1}/{max_retries})")
                time.sleep(retry_after)
            except (genai.errors.ServerError, TimeoutError, ConnectionError) as e:
                if attempt + 1 >= max_retries:
                    logger.error("再試行上限に達しました: %s", e)
                    raise
                if model_index + 1 < len(model_candidates):
                    msg = str(e).lower()
                    code = getattr(e, "code", None)
                    if code == 503 or "unavailable" in msg or "overloaded" in msg or "503" in msg:
                        prev_model = model_candidates[model_index]
                        model_index += 1
                        logger.warning(
                            "一時エラーのためモデルを切り替えます: %s → %s (%s)",
                            prev_model,
                            model_candidates[model_index],
                            e,
                        )
                backoff = delay * (2**attempt) if delay else 1 * (2**attempt)
                jitter = backoff * jitter_ratio * random.random()
                sleep_for = backoff + jitter
                logger.warning(f"一時エラーのため再試行します: {e} (wait {sleep_for:.2f}s)")
                time.sleep(sleep_for)
            except Exception as e:
                logger.error(f"OCR処理中にエラーが発生しました: {e}")
                raise

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        OCR前の画像前処理

        Args:
            image: 処理する画像

        Returns:
            前処理済み画像
        """
        processed = image.copy()

        # 設定に基づいて前処理を適用
        if self.settings.apply_noise_removal:
            method: Literal["gaussian", "median", "bilateral", "nlm", "auto"] = self.settings.noise_removal_method  # type: ignore[assignment]
            processed = remove_noise(
                processed,
                method=method,
                ksize=self.settings.blur_ksize,
                sigma_color=self.settings.sigma_color,
                sigma_space=self.settings.sigma_space,
                h=self.settings.nlm_h,
            )

        if self.settings.apply_contrast_enhancement:
            processed = enhance_contrast(
                processed,
                method=self.settings.contrast_method,
                brightness=self.settings.brightness,
                contrast=self.settings.contrast,
                clip_limit=self.settings.clip_limit,
            )

        if self.settings.apply_skew_correction:
            processed = correct_skew(processed)

        if self.settings.apply_adaptive_thresholding:
            processed = adaptive_threshold(processed, method=self.settings.thresholding_method)

        return processed

    def _validate_result(self, ocr_text: str) -> Dict[str, Any]:
        """OCR結果の検証"""
        # 専門用語の検出率
        domain_term_score = self._calculate_domain_term_score(ocr_text)

        # 構造の検証（マークダウン形式、表構造など）
        structure_score = self._validate_structure(ocr_text)

        # 不明確な部分の検出（@@マークの数をカウント）
        unclear_parts = ocr_text.count("@@")
        unclear_ratio = unclear_parts / max(len(ocr_text), 1) if unclear_parts > 0 else 0

        # 総合スコアの計算
        confidence = domain_term_score * 0.4 + structure_score * 0.4 + (1 - unclear_ratio) * 0.2

        # レビューが必要かどうか
        needs_review = confidence < self.ocr_config.confidence_threshold or unclear_parts > 0

        return {
            "text": ocr_text,
            "confidence": confidence,
            "needs_review": needs_review,
            "domain_term_score": domain_term_score,
            "structure_score": structure_score,
            "unclear_ratio": unclear_ratio,
            "unclear_parts": unclear_parts // 2,  # @@のペアの数
        }

    def _calculate_domain_term_score(self, text: str) -> float:
        """
        ドメイン用語の検出率を計算

        Args:
            text: OCRテキスト

        Returns:
            ドメイン用語スコア（0.0〜1.0）
        """
        if not self.domain_terms:
            return 0.8  # ドメイン用語がない場合はデフォルト値

        # 単純なマッチングで用語の出現をカウント
        found_terms = sum(1 for term in self.domain_terms if term.lower() in text.lower())

        # 検出率を計算（最大でも1.0）
        expected_terms = min(len(self.domain_terms), 10)  # 最大10個の用語を期待
        score = min(found_terms / expected_terms if expected_terms > 0 else 0.8, 1.0)

        return score

    def _validate_structure(self, text: str) -> float:
        """
        構造の検証（表や箇条書きなど）

        Args:
            text: OCRテキスト

        Returns:
            構造スコア（0.0〜1.0）
        """
        # マークダウン表の検出
        table_rows = text.count("|")
        has_tables = table_rows > 4  # 少なくとも2行の表（ヘッダー+区切り+データ行）

        # 箇条書きの検出
        bullet_points = sum(1 for line in text.splitlines() if line.strip().startswith(("- ", "* ", "1. ", "2. ")))
        has_bullets = bullet_points > 0

        # 見出しの検出
        headings = sum(1 for line in text.splitlines() if line.strip().startswith("#"))
        has_headings = headings > 0

        # 構造スコアの計算
        structure_elements = [has_tables, has_bullets, has_headings]
        structure_score = sum(0.3 for element in structure_elements if element) + 0.1

        return min(structure_score, 1.0)


class OCRErrorRecovery:
    """OCRエラーリカバリークラス"""

    def __init__(self, ocr_processor: GeminiOCRProcessor):
        """
        OCRエラーリカバリーの初期化

        Args:
            ocr_processor: OCRプロセッサ
        """
        self.ocr_processor = ocr_processor

    def recover_low_confidence(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """低信頼度結果のリカバリー処理"""
        # 信頼度が閾値以上なら何もしない
        if result["confidence"] >= self.ocr_processor.ocr_config.confidence_threshold:
            return result

        logger.info(f"低信頼度リカバリー開始: {result['original_image']} (信頼度: {result['confidence']:.2f})")

        # 異なる前処理パラメータでの再試行
        recovery_attempts = []

        # 1. コントラスト強調の調整（既存派生画像があれば再利用）
        contrast_img = enhanced_contrast(result["original_image"])
        contrast_result = self.ocr_processor.process_image(contrast_img)
        recovery_attempts.append(contrast_result)

        # 2. ノイズ除去の強化
        denoised_img = advanced_denoise(result["original_image"])
        denoised_result = self.ocr_processor.process_image(denoised_img)
        recovery_attempts.append(denoised_result)

        # 3. 解像度の調整
        rescaled_img = upscale_image(result["original_image"], scale=2.0)
        rescaled_result = self.ocr_processor.process_image(rescaled_img)
        recovery_attempts.append(rescaled_result)

        # 最も信頼度の高い結果を選択
        best_result = max([result] + recovery_attempts, key=lambda x: x["confidence"])

        # 元の結果より改善されたかどうか
        if best_result["confidence"] > result["confidence"]:
            improvement = best_result["confidence"] - result["confidence"]
            logger.info(
                f"リカバリー成功: 信頼度 {result['confidence']:.2f} → {best_result['confidence']:.2f} (+{improvement:.2f})"
            )
            return dict(best_result)
        else:
            logger.info("リカバリー試行: 改善なし")
            return dict(result)


class ContentSegmenter:
    """コンテンツセグメンテーションクラス"""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings()

    def segment_image(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """画像をコンテンツタイプ別にセグメント化"""
        # グレースケール変換
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 2値化
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 輪郭検出
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        segments = []

        # 各輪郭を処理
        for contour in contours:
            # 小さすぎる領域は無視
            if cv2.contourArea(contour) < self.settings.segment_min_area:
                continue

            # バウンディングボックス
            x, y, w, h = cv2.boundingRect(contour)

            # リージョン抽出
            region = image[y : y + h, x : x + w]

            # コンテンツタイプ推定
            segment_type = self._classify_segment(region)

            segments.append(
                {
                    "image": region,
                    "segment_type": segment_type.value,
                    "segment_bbox": (x, y, w, h),
                }
            )

        return segments

    def _classify_segment(self, image: np.ndarray) -> ContentType:
        """
        セグメントのコンテンツタイプを分類

        Args:
            image: セグメント画像

        Returns:
            コンテンツタイプ
        """
        # グレースケール変換
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 特徴量の計算

        # 1. 水平/垂直線の検出（表の特徴）
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)

        horizontal_lines = 0
        vertical_lines = 0

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if abs(x2 - x1) > abs(y2 - y1):
                    horizontal_lines += 1
                else:
                    vertical_lines += 1

        # 表の特徴: 水平線と垂直線が多い
        if (
            horizontal_lines >= self.settings.segment_line_threshold
            and vertical_lines >= self.settings.segment_line_threshold
        ):
            return ContentType.TABLE

        # 2. テキスト密度の計算
        text_density = np.sum(gray < 128) / (gray.shape[0] * gray.shape[1])

        # 3. アスペクト比
        aspect_ratio = image.shape[1] / image.shape[0] if image.shape[0] > 0 else 0

        # 図の特徴: テキスト密度が低く、アスペクト比が特定の範囲内
        if text_density < self.settings.segment_text_density_low and (
            self.settings.segment_aspect_ratio_min < aspect_ratio < self.settings.segment_aspect_ratio_max
        ):
            return ContentType.FIGURE

        # 数式の特徴: 特定のテキスト密度と行数
        if (
            self.settings.segment_text_density_eq_low < text_density < self.settings.segment_text_density_eq_high
            and image.shape[0] < 100
        ):
            return ContentType.EQUATION

        # デフォルトはテキスト
        return ContentType.TEXT


class MultimodalOCRProcessor:
    """マルチモーダルOCRプロセッサ"""

    def __init__(self, ocr_processor: GeminiOCRProcessor, segmenter: ContentSegmenter):
        """
        マルチモーダルOCRプロセッサの初期化

        Args:
            ocr_processor: OCRプロセッサ
            segmenter: コンテンツセグメンター
        """
        self.ocr_processor = ocr_processor
        self.segmenter = segmenter

    def process_image(
        self,
        image_path: str,
        prompt_override: str | None = None,
        enable_header_hints: bool = True,
    ) -> Dict[str, Any]:
        """
        画像を処理し、セグメント別に最適化されたOCR処理を行う

        Args:
            image_path: 処理する画像のパス

        Returns:
            OCR結果
        """
        # 画像の読み込み
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
        else:
            image = image_path
        if image is None:
            raise ValueError(f"画像の読み込みに失敗しました: {image_path}")

        # プロンプト上書きがある場合はセグメントを使わず直接処理
        if prompt_override is not None:
            return self.ocr_processor.process_image(
                image_path,
                prompt_override=prompt_override,
                enable_header_hints=enable_header_hints,
            )

        # 画像全体が小さい場合は直接処理
        if image.shape[0] < 1000 or image.shape[1] < 1000:
            return self.ocr_processor.process_image(
                image_path,
                enable_header_hints=enable_header_hints,
            )

        # セグメント分割
        segments = self.segmenter.segment_image(image)

        # セグメントが見つからない場合は全体を処理
        if not segments:
            result = self.ocr_processor.process_image(
                image_path,
                enable_header_hints=enable_header_hints,
            )
            return dict(result)

        # 各セグメントを処理
        segment_results = []

        for i, segment in enumerate(segments):
            segment_img = segment["image"]
            segment_type = segment["segment_type"]

            # セグメント固有のプロンプトを取得
            prompt = self._get_segment_specific_prompt(ContentType(segment_type))

            # セグメント処理
            result = self._process_segment(segment_img, prompt)
            result["segment_type"] = segment_type
            result["segment_bbox"] = segment["segment_bbox"]

            segment_results.append(result)

        # 結果の統合
        combined_result = self._combine_segment_results(segment_results, image_path)

        return dict(combined_result)

    def _get_segment_specific_prompt(self, segment_type: ContentType) -> str:
        """セグメントタイプに応じたプロンプト"""
        if segment_type == ContentType.TABLE:
            return """あなたは表データ抽出のエキスパートです。
            1. 画像内の表構造を正確に認識してください。
            2. マークダウン表形式で出力してください。
            3. セル結合や複雑なレイアウトも正確に表現してください。
            4. 表内のすべてのテキストを抽出してください。
            """
        elif segment_type == ContentType.FIGURE:
            return """あなたは図表認識のエキスパートです。
            1. 画像内の図表を認識し、キャプションと内容を抽出してください。
            2. 図表内のテキスト要素をすべて抽出してください。
            3. 図の中のテキスト要素を抽出してください。
            4. 「図X:」の形式をそのまま維持してください。
            """
        elif segment_type == ContentType.EQUATION:
            return """あなたは数式認識のエキスパートです。
            1. 画像内の数式を正確に抽出してください。
            2. マークダウン数式形式で出力してください。
            3. 数式が不明確な場合は@@式不明確@@と示してください。
            """
        else:
            return ""  # テキストはデフォルトのプロンプトを使用

    def _process_segment(self, segment_img: np.ndarray, prompt: str) -> Dict[str, Any]:
        """
        セグメントを処理

        Args:
            segment_img: セグメント画像
            prompt: セグメント固有のプロンプト

        Returns:
            OCR結果
        """
        # 一時ファイルとして保存（メモリ内で処理）
        is_success, buffer = cv2.imencode(".png", segment_img)
        if not is_success:
            raise ValueError("画像のエンコードに失敗しました")

        # システムプロンプトの設定
        system_prompt = self.ocr_processor._get_system_prompt()

        # セグメント固有のプロンプトがある場合は追加
        if prompt:
            system_prompt = prompt

        # Gemini APIへのリクエスト
        contents = [
            genai_types.Content(
                role="user",
                parts=[
                    genai_types.Part(text=system_prompt),
                    genai_types.Part.from_bytes(data=buffer.tobytes(), mime_type="image/png"),
                ],
            )
        ]
        response = self.ocr_processor.client.models.generate_content(
            model=self.ocr_processor.ocr_config.model,
            contents=contents,
        )

        # テキスト抽出
        ocr_text = response.text

        # 結果の検証
        result = self.ocr_processor._validate_result(ocr_text)
        result["original_image"] = "segment_image"

        return result

    def _combine_segment_results(self, segment_results: List[Dict[str, Any]], original_image: str) -> Dict[str, Any]:
        """セグメント別の結果を統合"""
        # セグメントを位置情報に基づいてソート（上から下、左から右）
        sorted_results = sorted(segment_results, key=lambda r: (r["segment_bbox"][1], r["segment_bbox"][0]))

        # 統合テキスト
        combined_text: List[str] = []

        # 各セグメントの結果を統合
        for result in sorted_results:
            if result["segment_type"] == ContentType.TABLE.value:
                # 表の場合は空行を追加
                combined_text.append("\n" + result["text"])
            elif result["segment_type"] == ContentType.FIGURE.value:
                # 図の場合も空行を追加
                combined_text.append("\n" + result["text"])
            elif result["segment_type"] == ContentType.EQUATION.value:
                # 数式の場合
                combined_text.append("\n" + result["text"] + "\n")
            else:
                # テキストの場合
                combined_text.append(result["text"])

        # テキストを連結
        combined_text_str = "\n\n".join(combined_text)

        # 信頼度は平均値
        avg_confidence = sum(r["confidence"] for r in segment_results) / len(segment_results)

        # レビューが必要かどうか
        needs_review = any(r["needs_review"] for r in segment_results)

        return {
            "text": combined_text_str,
            "confidence": avg_confidence,
            "needs_review": needs_review,
            "original_image": original_image,
            "segment_count": len(segment_results),
            "segment_types": [r["segment_type"] for r in segment_results],
        }
