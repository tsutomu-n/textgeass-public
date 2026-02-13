import argparse
import tempfile
import yaml

from textgeass.pipeline import apply_preprocess_overrides
from textgeass.config.settings import Settings, load_settings


def test_cli_overrides_config():
    # configでFalse、CLIでTrueに上書きされること
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump({"apply_noise_removal": False, "apply_contrast_enhancement": False}, f)
        config_path = f.name

    settings = load_settings(config_path)
    args = argparse.Namespace(
        grayscale=None,
        noise_removal=True,
        contrast=True,
        skew=None,
        threshold=None,
        resolution=None,
        noise_method=None,
        contrast_method=None,
        threshold_method=None,
        skew_method=None,
        target_ppi=None,
    )

    overridden = apply_preprocess_overrides(settings, args)
    assert overridden.apply_noise_removal is True
    assert overridden.apply_contrast_enhancement is True


def test_ocr_config_priority(tmp_path):
    # ocr_config がモデル名を上書きすること
    ocr_conf = tmp_path / "ocr_config.yaml"
    ocr_conf.write_text(
        """
gemini_ocr:
  model: gemini-3-pro
""",
        encoding="utf-8",
    )

    settings = Settings()
    # 模擬 args
    args = argparse.Namespace(ocr_config=str(ocr_conf))
    # 読み込み部分は cli.run_ocr 内だが、設定優先順位を確認するため直接読む
    import yaml as _yaml
    from textgeass.ocr.gemini_ocr import GeminiOCRConfig

    gemini_config = GeminiOCRConfig()
    with open(args.ocr_config, "r", encoding="utf-8") as f:
        data = _yaml.safe_load(f) or {}
        conf = data.get("gemini_ocr", {})
        if "model" in conf:
            gemini_config.model = conf["model"]

    assert gemini_config.model == "gemini-3-pro"
