import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "fixtures/..", "..", "src")))

from textgeass.config.settings import Settings  # noqa: E402
from textgeass.ocr import gemini_ocr_v2  # noqa: E402


def test_gemini_v2_prompt_composition_base_and_domain(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "DUMMY")
    cfg = gemini_ocr_v2.GeminiOCRConfigV2(base_prompt="BASE", domain_prompt="DOMAIN")
    proc = gemini_ocr_v2.GeminiOCRProcessorV2(cfg, Settings())
    assert proc._get_user_prompt() == "BASE\n\nDOMAIN"


def test_gemini_v2_prompt_user_overrides(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "DUMMY")
    cfg = gemini_ocr_v2.GeminiOCRConfigV2(user_prompt="USER", base_prompt="BASE", domain_prompt="DOMAIN")
    proc = gemini_ocr_v2.GeminiOCRProcessorV2(cfg, Settings())
    assert proc._get_user_prompt() == "USER"


def test_gemini_v2_preprocess_respects_disabled_flags(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "DUMMY")

    # すべてOFFなら、各前処理関数は呼ばれないことを確認する
    monkeypatch.setattr(
        gemini_ocr_v2,
        "remove_noise",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("remove_noise should not be called")),
    )
    monkeypatch.setattr(
        gemini_ocr_v2,
        "correct_skew",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("correct_skew should not be called")),
    )
    monkeypatch.setattr(
        gemini_ocr_v2,
        "enhance_contrast",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("enhance_contrast should not be called")),
    )
    monkeypatch.setattr(
        gemini_ocr_v2,
        "adaptive_threshold",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("adaptive_threshold should not be called")),
    )

    settings = Settings(
        apply_grayscale=False,
        apply_noise_removal=False,
        apply_skew_correction=False,
        apply_contrast_enhancement=False,
        apply_adaptive_thresholding=False,
    )
    proc = gemini_ocr_v2.GeminiOCRProcessorV2(gemini_ocr_v2.GeminiOCRConfigV2(), settings)

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    out = proc._preprocess_image(image)
    assert np.array_equal(out, image)
