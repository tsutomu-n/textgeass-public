import types

from textgeass.cli import main as cli_main
from textgeass.config import settings
from textgeass.ocr import gemini_ocr

def test_segment_off_patterns_helper_simulation(monkeypatch, tmp_path):
    # Simulate args namespace
    args = types.SimpleNamespace(
        command="ocr",
        config="config.yaml",
        ocr_config=None,
        input=str(tmp_path),
        output=None,
        engine="gemini",
        use_segments=True,
        segment_off_pattern=["*foo*", "bar?.png"],
        media_resolution=None,
        recursive=False,
        rate_limit_delay=None,
        job_name=None,
        save_metadata=False,
        enable_recovery=False,
    )

    # dummy image paths
    (tmp_path / "foo.png").write_bytes(b"")
    (tmp_path / "baz.png").write_bytes(b"")
    (tmp_path / "bar1.png").write_bytes(b"")

    # monkeypatch processing to record chosen processor type per file
    chosen = {}

    class DummyProc:
        def __init__(self, name):
            self.name = name

        def process_image(self, path, **_kwargs):
            chosen[str(path)] = self.name
            return {"text": "", "confidence": 1.0, "needs_review": False}

    dummy_proc = DummyProc("seg_off")
    dummy_proc.ocr_config = types.SimpleNamespace(media_resolution=None, confidence_threshold=0.0)
    dummy_seg = DummyProc("seg_on")

    # patch run_ocr internals minimal by replacing GeminiOCRProcessor / MultimodalOCRProcessor
    monkeypatch.setattr("textgeass.ocr.gemini_ocr.GeminiOCRProcessor", lambda *a, **k: dummy_proc)
    monkeypatch.setattr("textgeass.ocr.gemini_ocr.MultimodalOCRProcessor", lambda *a, **k: dummy_seg)
    monkeypatch.setattr("textgeass.ocr.gemini_ocr.ContentSegmenter", lambda *a, **k: object())
    monkeypatch.setattr("textgeass.ocr.gemini_ocr.OCRErrorRecovery", lambda proc: proc)
    monkeypatch.setattr("textgeass.cli.load_settings", lambda c: settings.Settings())
    monkeypatch.setattr("textgeass.cli.setup_logger", lambda s: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")

    # invoke run_ocr via main dispatch
    cli_main(
        [
            "ocr",
            "--input",
            str(tmp_path),
            "--use-segments",
            "--segment-off-pattern",
            "*foo*",
            "--segment-off-pattern",
            "bar?.png",
        ]
    )

    assert chosen[str(tmp_path / "foo.png")] == "seg_off"
    assert chosen[str(tmp_path / "bar1.png")] == "seg_off"
    assert chosen[str(tmp_path / "baz.png")] == "seg_on"
