import logging
import os
import sys
from typing import List, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

logger = logging.getLogger(__name__)


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    # 入出力
    input_folder: str = Field(default="pdfs_images", description="画像入力フォルダ（pdf2png出力を想定）")
    output_folder: str = Field(default="processed_img", description="処理後の画像出力フォルダ")
    ocr_results_dir: str = Field(default="ocr_results", description="OCR結果のベースディレクトリ")
    job_name: Optional[str] = Field(default=None, description="ジョブ名（省略時は日時で自動生成）")

    # 前処理共通
    threshold: int = Field(default=160, ge=0, le=255, description="二値化の閾値")
    num_processes: Optional[int] = Field(default=None, ge=1, description="プロセス数。null の場合 CPU コア数")
    image_formats: List[str] = Field(
        default_factory=lambda: ["png", "jpeg", "jpg"], description="サポートする画像フォーマット"
    )

    # ログ
    log_level: str = Field(default="INFO", description="ログレベル")
    log_format: str = Field(default="%(asctime)s - %(levelname)s - %(message)s", description="ログフォーマット")
    log_file: Optional[str] = Field(default=None, description="ログファイルパス。null ならコンソールのみ")
    log_output: Optional[str] = Field(
        default=None,
        description="ログ出力先（stdout/stderr/file/none）。未指定は従来通り（コンソール＋log_file）",
    )

    # 前処理フラグ
    apply_grayscale: bool = Field(default=True, description="グレースケール変換を適用")
    apply_noise_removal: bool = Field(default=False, description="ノイズ除去を適用")
    apply_contrast_enhancement: bool = Field(default=True, description="コントラスト強調を適用")
    apply_skew_correction: bool = Field(default=True, description="傾き補正を適用")
    apply_adaptive_thresholding: bool = Field(default=False, description="適応的二値化を適用")
    apply_resolution_optimization: bool = Field(default=True, description="解像度最適化を適用")

    # ノイズ除去
    noise_removal_method: str = Field(default="auto", description="gaussian/median/bilateral/nlm/auto")
    blur_ksize: int = Field(default=3, ge=1, description="ガウシアン/メディアンフィルタのカーネルサイズ")
    sigma_color: float = Field(default=75.0, description="バイラテラルフィルタ色シグマ")
    sigma_space: float = Field(default=75.0, description="バイラテラルフィルタ座標シグマ")
    nlm_h: float = Field(default=10.0, description="非局所平均のフィルタ強度")

    # コントラスト
    contrast_method: str = Field(default="adaptive", description="simple/adaptive/auto")
    brightness: float = Field(default=0.0, description="明るさ調整 -100〜100")
    contrast: float = Field(default=10.0, description="コントラスト調整 -100〜100")
    clip_limit: float = Field(default=2.0, description="CLAHEクリップ制限値")

    # 二値化
    thresholding_method: str = Field(default="auto", description="gaussian/mean/otsu/triangle/auto")
    block_size: int = Field(default=11, ge=3, description="適応二値化ブロックサイズ（奇数）")
    c_value: float = Field(default=2.0, description="適応二値化の定数項")
    invert_binary: bool = Field(default=False, description="二値化結果を反転")

    # 傾き補正
    skew_detection_method: str = Field(default="text_based", description="simple/advanced/text_based")
    max_skew_angle: float = Field(default=45.0, description="最大傾き角度（未使用だが互換で保持）")
    rotation_border_mode: str = Field(default="constant", description="constant/replicate/reflect/wrap")

    # 解像度
    target_ppi: int = Field(default=600, description="目標PPI")
    preserve_aspect_ratio: bool = Field(default=True, description="アスペクト比を維持")
    max_dimension: Optional[int] = Field(default=1980, description="前処理後の長辺最大ピクセル。Noneで制限なし")

    # クロップ（ページの一部のみを処理する場合）
    crop_enabled: bool = Field(
        default=False,
        description="指定した相対領域にクロップして前処理を行う（crop_config.yaml 等で有効化）",
    )
    crop_top_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="画像の上端からの相対位置 (0.0-1.0)",
    )
    crop_left_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="画像の左端からの相対位置 (0.0-1.0)",
    )
    crop_bottom_ratio: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="画像の下端からの相対位置 (0.0-1.0)",
    )
    crop_right_ratio: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="画像の右端からの相対位置 (0.0-1.0)",
    )

    # OCR
    ocr_engine: Optional[str] = Field(default=None, description="OCRエンジン名（gemini/gemini_v2 など）")
    ocr_model: Optional[str] = Field(default=None, description="OCRモデル名（エンジン共通の既定値）")
    model: str = Field(default="gemini-3-flash-preview", description="(deprecated) 旧OCRモデル名")
    rate_limit_delay: float = Field(default=0.5, ge=0.0, description="API呼び出し間隔(秒)")
    segment_off_patterns: List[str] = Field(default_factory=list, description="セグメントを無効化するファイルパターン(glob)一覧")
    use_segments: bool = Field(default=False, description="セグメント分割をデフォルト有効化するか")
    enable_recovery: bool = Field(default=False, description="低信頼リカバリをデフォルト有効化するか")
    cleanup_days: Optional[int] = Field(default=None, description="OCR後に出力ディレクトリを掃除する日数(未設定で無効)")
    dual_output: bool = Field(default=False, description="構造化MDと生MDを両方出力するか")
    structured_md_suffix: str = Field(default="_structured", description="構造化MDのファイル名サフィックス")
    raw_md_suffix: str = Field(default="_raw", description="生MDのファイル名サフィックス")
    raw_prompt: Optional[str] = Field(
        default="画像からテキストを抽出し、原文レイアウトに近いMarkdownで返してください。"
        "説明文やメタ情報は出力しない。",
        description="生MD用のプロンプト（未設定なら既定文言）",
    )
    merge_outputs: bool = Field(default=False, description="structured/raw を1本に結合するか")
    merged_structured_name: str = Field(default="merged_structured.md", description="結合structuredの出力名")
    merged_raw_name: str = Field(default="merged_raw.md", description="結合rawの出力名")
    # セグメント分類閾値（ContentSegmenter用）
    segment_min_area: int = Field(default=500, description="輪郭抽出時に無視する最小面積")
    segment_line_threshold: int = Field(default=3, description="表判定の水平/垂直線本数しきい値")
    segment_text_density_low: float = Field(default=0.2, description="図判定のテキスト密度上限")
    segment_text_density_eq_low: float = Field(default=0.1, description="数式判定の下限密度")
    segment_text_density_eq_high: float = Field(default=0.3, description="数式判定の上限密度")
    segment_aspect_ratio_min: float = Field(default=0.5, description="図判定のアスペクト比下限")
    segment_aspect_ratio_max: float = Field(default=2.0, description="図判定のアスペクト比分布上限")

    # その他
    imagemagick_binary: str = Field(default="convert", description="ImageMagickバイナリ名/パス")

    @field_validator("blur_ksize", "block_size")
    @classmethod
    def ksize_must_be_odd(cls, v, info):
        if v % 2 == 0 or v < 1:
            raise ValueError(f"{info.field_name} must be a positive odd integer")
        if info.field_name == "block_size" and v < 3:
            raise ValueError("block_size must be >= 3")
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v):
        allowed_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in allowed_levels:
            raise ValueError(f"log_level must be one of {allowed_levels}")
        return v.upper()

    @field_validator("log_output")
    @classmethod
    def validate_log_output(cls, v):
        if v is None:
            return v
        allowed = {"stdout", "stderr", "file", "none"}
        if v not in allowed:
            raise ValueError(f"log_output must be one of {allowed}")
        return v

    @field_validator("noise_removal_method")
    @classmethod
    def validate_noise_method(cls, v):
        allowed = {"gaussian", "median", "bilateral", "nlm", "auto"}
        if v not in allowed:
            raise ValueError(f"noise_removal_method must be one of {allowed}")
        return v

    @field_validator("contrast_method")
    @classmethod
    def validate_contrast_method(cls, v):
        allowed = {"simple", "adaptive", "auto"}
        if v not in allowed:
            raise ValueError(f"contrast_method must be one of {allowed}")
        return v

    @field_validator("thresholding_method")
    @classmethod
    def validate_threshold_method(cls, v):
        allowed = {"gaussian", "mean", "otsu", "triangle", "auto"}
        if v not in allowed:
            raise ValueError(f"thresholding_method must be one of {allowed}")
        return v

    @field_validator("skew_detection_method")
    @classmethod
    def validate_skew_method(cls, v):
        allowed = {"simple", "advanced", "text_based"}
        if v not in allowed:
            raise ValueError(f"skew_detection_method must be one of {allowed}")
        return v

    @field_validator("rotation_border_mode")
    @classmethod
    def validate_border_mode(cls, v):
        allowed = {"constant", "replicate", "reflect", "wrap"}
        if v not in allowed:
            raise ValueError(f"rotation_border_mode must be one of {allowed}")
        return v

    @field_validator("brightness", "contrast")
    @classmethod
    def validate_bc_range(cls, v, info):
        if not -100 <= v <= 100:
            raise ValueError(f"{info.field_name} must be between -100 and 100")
        return v

    @field_validator("clip_limit")
    @classmethod
    def validate_clip(cls, v):
        if v <= 0:
            raise ValueError("clip_limit must be positive")
        return v

    @field_validator("max_dimension")
    @classmethod
    def validate_max_dimension(cls, v):
        if v is not None and v <= 0:
            raise ValueError("max_dimension must be positive or null")
        return v

    @field_validator("target_ppi")
    @classmethod
    def validate_ppi(cls, v):
        if v <= 0:
            raise ValueError("target_ppi must be positive")
        return v

    @field_validator("crop_top_ratio", "crop_left_ratio", "crop_bottom_ratio", "crop_right_ratio")
    @classmethod
    def validate_crop_ratio(cls, v, info):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{info.field_name} must be between 0.0 and 1.0")
        return v


def load_settings(config_path: str = "config.yaml") -> Settings:
    """
    設定ファイルを読み込み、Settingsオブジェクトを作成します。
    """
    load_dotenv()
    if not os.path.exists(config_path):
        logger.warning(f"{config_path} が見つかりません。デフォルト設定を使用します。")
        return Settings()

    with open(config_path, "r") as f:
        config_data = yaml.safe_load(f) or {}
    ocr_data = config_data.pop("ocr", {}) or {}
    env_model = os.getenv("GEMINI_MODEL")
    if env_model:
        ocr_data.setdefault("model", env_model)
    if "engine" in ocr_data:
        config_data["ocr_engine"] = ocr_data["engine"]
    if "model" in ocr_data:
        config_data["ocr_model"] = ocr_data["model"]
    if "ocr_model" not in config_data and "model" in config_data:
        config_data["ocr_model"] = config_data["model"]
    if "model" not in config_data and "ocr_model" in config_data:
        config_data["model"] = config_data["ocr_model"]

    try:
        return Settings(**config_data)
    except Exception as e:
        logger.error(f"設定ファイルの検証に失敗しました: {e}")
        raise


def setup_logger(settings: Settings) -> None:
    """プロジェクト共通のロガー設定"""
    log_level = settings.log_level.upper()
    numeric_level = getattr(logging, log_level, logging.INFO)
    handlers: list[logging.Handler] = []
    log_output = settings.log_output

    if log_output is None:
        handlers = [logging.StreamHandler()]
        if settings.log_file:
            try:
                file_handler = logging.FileHandler(settings.log_file)
                handlers.append(file_handler)
            except Exception as e:
                logger.error(f"ログファイル {settings.log_file} を作成できませんでした: {e}")
    elif log_output == "stdout":
        handlers = [logging.StreamHandler(sys.stdout)]
    elif log_output == "stderr":
        handlers = [logging.StreamHandler(sys.stderr)]
    elif log_output == "file":
        log_path = settings.log_file or "textgeass.log"
        try:
            handlers = [logging.FileHandler(log_path)]
        except Exception as e:
            logger.error(f"ログファイル {log_path} を作成できませんでした: {e}")
            handlers = []
    elif log_output == "none":
        handlers = []

    log_format = settings.log_format
    if log_format.lower() == "json":
        fmt = '{"time":"%(asctime)s","level":"%(levelname)s","name":"%(name)s","message":"%(message)s"}'
    else:
        fmt = log_format

    logging.basicConfig(level=numeric_level, format=fmt, handlers=handlers, force=True)
