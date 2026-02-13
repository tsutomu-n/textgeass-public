from textgeass.cli import main as cli_main
from textgeass.config import settings


def test_images_command_runs_preprocess_then_ocr(monkeypatch, tmp_path):
    raw_dir = tmp_path / "raw_imgs"
    raw_dir.mkdir()
    (raw_dir / "a.png").write_bytes(b"")

    calls = []

    def fake_process_images(s):
        calls.append(("preprocess", s.input_folder, s.output_folder))

    def fake_run_ocr(args):
        calls.append(("ocr", args.input, args.job_name))

    monkeypatch.setattr("textgeass.cli.load_settings", lambda _c: settings.Settings())
    monkeypatch.setattr("textgeass.cli.setup_logger", lambda _s: None)
    monkeypatch.setattr("textgeass.pipeline.runner.load_settings", lambda _c: settings.Settings())
    monkeypatch.setattr("textgeass.pipeline.runner.setup_logger", lambda _s: None)
    monkeypatch.setattr("textgeass.pipeline.runner.process_images", fake_process_images)
    monkeypatch.setattr("textgeass.pipeline.runner.run_ocr", fake_run_ocr)

    cli_main(["images", "--input", str(raw_dir), "--job-name", "job"])

    assert calls[0] == ("preprocess", str(raw_dir), "processed_img/raw_imgs")
    assert calls[1] == ("ocr", "processed_img/raw_imgs", "job")


def test_images_command_processed_override(monkeypatch, tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "a.png").write_bytes(b"")

    processed_dir = tmp_path / "processed_override"

    calls = []

    def fake_process_images(s):
        calls.append(("preprocess", s.input_folder, s.output_folder))

    def fake_run_ocr(args):
        calls.append(("ocr", args.input, args.job_name))

    monkeypatch.setattr("textgeass.cli.load_settings", lambda _c: settings.Settings())
    monkeypatch.setattr("textgeass.cli.setup_logger", lambda _s: None)
    monkeypatch.setattr("textgeass.pipeline.runner.load_settings", lambda _c: settings.Settings())
    monkeypatch.setattr("textgeass.pipeline.runner.setup_logger", lambda _s: None)
    monkeypatch.setattr("textgeass.pipeline.runner.process_images", fake_process_images)
    monkeypatch.setattr("textgeass.pipeline.runner.run_ocr", fake_run_ocr)

    cli_main(
        [
            "images",
            "--input",
            str(raw_dir),
            "--processed",
            str(processed_dir),
            "--job-name",
            "job",
        ]
    )

    assert calls[0] == ("preprocess", str(raw_dir), str(processed_dir))
    assert calls[1] == ("ocr", str(processed_dir), "job")

