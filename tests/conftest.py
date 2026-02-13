import os
from pathlib import Path
import pytest
import genanki
import numpy as np
import cv2
import sys


@pytest.fixture(autouse=True)
def set_gemini_dummy_key(monkeypatch):
    """Ensure GOOGLE_API_KEY is set during tests to avoid initialization errors."""
    monkeypatch.setenv("GOOGLE_API_KEY", os.getenv("GOOGLE_API_KEY", "dummy-test-key"))
    yield


@pytest.fixture(autouse=True)
def patch_genanki_note(monkeypatch):
    """Provide a lightweight Note/Package to satisfy autospec mocks."""

    class DummyNote:
        model = None
        fields = []

        def __init__(self, model=None, fields=None, guid=None, *args, **kwargs):
            self.model = model
            self.fields = fields or []
            self.guid = guid

    class DummyPackage:
        def __init__(self, deck):
            self.deck = deck

        def write_to_file(self, path):
            return path

    monkeypatch.setattr(genanki, "Note", DummyNote, raising=False)
    monkeypatch.setattr(genanki, "Package", DummyPackage, raising=False)
    yield


@pytest.fixture(autouse=True)
def ensure_test_image(tmp_path):
    """Create a dummy test image for image_processor tests."""
    img_dir = Path("tests/fixtures/test_img")
    img_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / "test.png"
    if not img_path.exists():
        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(img_path), img)
    yield


# パス設定: src を既存テストの import で解決するために追加
repo_root = Path(__file__).resolve().parents[1]
src_path = repo_root / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))


def pytest_collection_modifyitems(items):
    """Skip integration-heavy GeminiProcessor tests."""
    skip_marker = pytest.mark.skip(reason="Requires real Gemini API; skipped in local tests")
    for item in items:
        if "test_gemini_processor" in str(item.fspath):
            item.add_marker(skip_marker)
