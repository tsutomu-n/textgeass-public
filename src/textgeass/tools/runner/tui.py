"""
Textual TUI for img-ocr pipeline.

目的: 初学者がフラグを暗記しなくても PDF→前処理→OCR を実行できるように、
シンプルな対話画面を提供する。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from textual import on
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RadioButton,
    RadioSet,
    RichLog,
    Static,
)

DEFAULT_PDF_CONFIG = str(Path(__file__).resolve().parents[1] / "pdf" / "pdf_to_png" / "config.json")
DEFAULT_CFG = "config.yaml"
DEFAULT_OCR_CONFIG = "ocr_config.yaml"
PDF_CONFIG_CANDIDATES = [
    DEFAULT_PDF_CONFIG,
]
IMG_CFG_CANDIDATES = [
    "config.yaml",
]
OCR_CFG_CANDIDATES = [
    "ocr_config.yaml",
]

PRESETS = {
    "standard": {"use_segments": True, "enable_recovery": True, "rate": None},
    "fast": {"use_segments": False, "enable_recovery": False, "rate": 0.0},
    "quality": {"use_segments": True, "enable_recovery": True, "rate": 0.8},
}


class JobRecord:
    def __init__(self, job_id: int, params: RunParams, status: str = "pending") -> None:
        self.job_id = job_id
        self.params = params
        self.status = status



class RunParams:
    def __init__(
        self,
        stage: str = "run",
        pdf_config: str = DEFAULT_PDF_CONFIG,
        cfg: str = DEFAULT_CFG,
        ocr_config: str = DEFAULT_OCR_CONFIG,
        job_name: str | None = None,
        use_segments: bool = True,
        enable_recovery: bool = True,
        rate_limit_delay: float | None = None,
    ) -> None:
        self.stage = stage
        self.pdf_config = pdf_config
        self.cfg = cfg
        self.ocr_config = ocr_config
        self.job_name = job_name
        self.use_segments = use_segments
        self.enable_recovery = enable_recovery
        self.rate_limit_delay = rate_limit_delay

    def to_command(self) -> List[str]:
        base = [sys.executable, "-m", "textgeass.cli"]
        common = ["-c", self.cfg]
        if self.stage == "pdf":
            return base + ["pdf", "--pdf-config", self.pdf_config]
        if self.stage == "preprocess":
            return base + ["preprocess"] + common
        if self.stage == "ocr":
            cmd = base + ["ocr"] + common + ["--ocr-config", self.ocr_config]
            if self.use_segments:
                cmd.append("--use-segments")
            if self.enable_recovery:
                cmd.append("--enable-recovery")
            if self.job_name:
                cmd += ["--job-name", self.job_name]
            if self.rate_limit_delay is not None:
                cmd += ["--rate-limit-delay", str(self.rate_limit_delay)]
            return cmd
        # full run
        cmd = base + ["run", "--pdf-config", self.pdf_config] + common + ["--ocr-config", self.ocr_config]
        if self.use_segments:
            cmd.append("--use-segments")
        if self.enable_recovery:
            cmd.append("--enable-recovery")
        if self.job_name:
            cmd += ["--job-name", self.job_name]
        if self.rate_limit_delay is not None:
            cmd += ["--rate-limit-delay", str(self.rate_limit_delay)]
        return cmd


class TuiApp(App):
    CSS = """
    Screen {
        layout: vertical;
    }
    #inputs {
        height: 18;
    }
    Input.success {
        border: tall $success;
    }
    Input.danger {
        border: tall $error;
    }
    .help {
        color: $text-muted;
    }
    #queue_box {
        min-width: 38;
    }
    #preview {
        height: 5;
        border: panel $primary;
    }
    Footer {
        dock: bottom;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self.job_seq = 0
        self.job_queue: list[JobRecord] = []
        self.running_job: Optional[JobRecord] = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Container():
            with Horizontal(id="inputs"):
                with Vertical(id="paths"):
                    yield Label("PDF config (json)")
                    yield Input(
                        placeholder="src/textgeass/tools/pdf/pdf_to_png/config.json",
                        value=DEFAULT_PDF_CONFIG,
                        id="pdf_config",
                    )
                    yield Static("入力: inputs / 出力: pdfs_images", classes="help")
                    yield Label("Preprocess config (yaml)")
                    yield Input(placeholder="config.yaml (プロジェクト直下)", value=DEFAULT_CFG, id="cfg")
                    yield Static("出力: processed_img", classes="help")
                    yield Label("OCR config (yaml)")
                    yield Input(
                        placeholder="ocr_config.yaml (プロジェクト直下)", value=DEFAULT_OCR_CONFIG, id="ocr_cfg"
                    )
                    yield Static("出力: ocr_results*", classes="help")
                    yield Label("Job name (空欄なら自動)")
                    yield Input(placeholder="例: batch_20251124", value="", id="job_name")
                with Vertical(id="options"):
                    yield Label("ステージ")
                    yield RadioSet(
                        RadioButton("フル (run)", id="stage_run", value=True),
                        RadioButton("PDFのみ", id="stage_pdf"),
                        RadioButton("前処理のみ", id="stage_pre"),
                        RadioButton("OCRのみ", id="stage_ocr"),
                        id="stage_set",
                    )
                    yield Static("run=全工程 / pdf=変換のみ / preprocess=前処理のみ / ocr=OCRのみ", classes="help")
                    yield Checkbox("use_segments", value=True, id="use_segments")
                    yield Checkbox("enable_recovery", value=True, id="enable_recovery")
                    yield Label("rate_limit_delay (秒, 空なら設定値)")
                    yield Input(value="", placeholder="例: 0.5", id="rate_delay")
                    yield Button("実行 (即時/キュー登録)", id="run_btn", variant="success")
                with Vertical(id="queue_box"):
                    yield Label("プリセット")
                    yield RadioSet(
                        RadioButton("standard", id="preset_std", value=True),
                        RadioButton("fast", id="preset_fast"),
                        RadioButton("quality", id="preset_quality"),
                        id="preset_set",
                    )
                    yield Static("standard=通常 / fast=高速 / quality=高精度", classes="help")
                    yield Label("ジョブキュー")
                    table = DataTable(id="queue_table")
                    table.add_columns("id", "stage", "job", "status")
                    yield table
                    with Horizontal():
                        yield Button("キュー追加", id="enqueue_btn", variant="primary")
                        yield Button("キュー消去", id="clear_queue", variant="warning")
                    yield Label("プレビュー")
                    yield Static("", id="preview", classes="help")
            yield Static("ログ", classes="title")
            yield RichLog(id="log", highlight=True, markup=True, wrap=True, max_lines=200)
        footer = Footer()
        footer.set_interval(0, lambda: None)  # no-op to keep footer visible
        footer_info = Static(
            "Enter:確定 | Tab:移動 | F5:実行 | Ctrl+C:終了 | Esc:終了",
            classes="help",
        )
        with Container():
            yield footer
            yield footer_info

    async def on_mount(self) -> None:
        pdf = self._resolve_default(PDF_CONFIG_CANDIDATES, DEFAULT_PDF_CONFIG)
        cfg = self._resolve_default(IMG_CFG_CANDIDATES, DEFAULT_CFG)
        ocr_cfg = self._resolve_default(OCR_CFG_CANDIDATES, DEFAULT_OCR_CONFIG)

        self.query_one("#pdf_config", Input).value = pdf
        self.query_one("#cfg", Input).value = cfg
        self.query_one("#ocr_cfg", Input).value = ocr_cfg

        log: RichLog = self.query_one("#log", RichLog)
        log.write("[bold cyan]TUI ready[/]  Enterで入力確定、Tabで移動、F5で実行。")
        await self._refresh_preview(pdf)

        queue_table: DataTable = self.query_one("#queue_table", DataTable)
        queue_table.cursor_type = "row"

    BINDINGS = [("f5", "run", "実行"), ("ctrl+c", "quit", "終了")]

    def _collect_params(self) -> RunParams:
        pdf_config = self.query_one("#pdf_config", Input).value.strip() or DEFAULT_PDF_CONFIG
        cfg = self.query_one("#cfg", Input).value.strip() or DEFAULT_CFG
        ocr_cfg = self.query_one("#ocr_cfg", Input).value.strip() or DEFAULT_OCR_CONFIG
        job = self.query_one("#job_name", Input).value.strip() or None
        stage_set: RadioSet = self.query_one("#stage_set", RadioSet)
        pressed = stage_set.pressed_button
        if pressed and pressed.id == "stage_pdf":
            stage = "pdf"
        elif pressed and pressed.id == "stage_pre":
            stage = "preprocess"
        elif pressed and pressed.id == "stage_ocr":
            stage = "ocr"
        else:
            stage = "run"
        use_segments = self.query_one("#use_segments", Checkbox).value
        enable_recovery = self.query_one("#enable_recovery", Checkbox).value
        rate_raw = self.query_one("#rate_delay", Input).value.strip()
        try:
            rate = float(rate_raw) if rate_raw else None
        except ValueError:
            rate = None
        return RunParams(
            stage=stage,
            pdf_config=pdf_config,
            cfg=cfg,
            ocr_config=ocr_cfg,
            job_name=job,
            use_segments=use_segments,
            enable_recovery=enable_recovery,
            rate_limit_delay=rate,
        )

    @on(Button.Pressed, "#run_btn")
    async def run_button(self) -> None:
        await self.action_run()

    @on(Button.Pressed, "#enqueue_btn")
    async def enqueue_only(self) -> None:
        job = self._enqueue(self._collect_params(), auto_start=False)
        log: RichLog = self.query_one("#log", RichLog)
        log.write(f"[bold]キュー登録[/] #{job.job_id} （開始は別ジョブ処理待ち）")

    @on(Button.Pressed, "#clear_queue")
    async def clear_queue(self) -> None:
        self.job_queue.clear()
        self._update_queue_table()
        log: RichLog = self.query_one("#log", RichLog)
        log.write("[yellow]キューをクリアしました（実行中ジョブは継続）[/yellow]")

    @on(Input.Blurred, "#pdf_config")
    @on(Input.Blurred, "#cfg")
    @on(Input.Blurred, "#ocr_cfg")
    async def validate_path(self, event: Input.Blurred) -> None:
        value = event.input.value.strip()
        if not value:
            return
        path = os.path.expanduser(value)
        path = os.path.abspath(path)
        event.input.value = path
        exists = os.path.exists(path)
        event.input.remove_class("danger")
        event.input.remove_class("success")
        if exists:
            event.input.add_class("success")
            if event.input.id == "pdf_config":
                await self._refresh_preview(path)
        else:
            event.input.add_class("danger")
            log: RichLog = self.query_one("#log", RichLog)
            log.write(f"[yellow]警告[/]: {path} が見つかりません")

    @on(RadioSet.Changed, "#preset_set")
    def preset_changed(self, event: RadioSet.Changed) -> None:
        button = event.pressed
        if not button:
            return
        preset_id = button.id
        if preset_id == "preset_fast":
            self._apply_preset("fast")
        elif preset_id == "preset_quality":
            self._apply_preset("quality")
        else:
            self._apply_preset("standard")

    async def action_run(self) -> None:  # type: ignore[override]
        params = self._collect_params()
        log: RichLog = self.query_one("#log", RichLog)
        job = self._enqueue(params, auto_start=True)
        log.clear()
        log.write(f"[bold]キューに追加[/]: #{job.job_id} {' '.join(job.params.to_command())}")

    async def _run_command(self, job: JobRecord) -> None:
        log: RichLog = self.query_one("#log", RichLog)
        env = os.environ.copy()
        cmd = job.params.to_command()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        assert proc.stdout
        async for line in proc.stdout:
            log.write(line.decode(errors="ignore").rstrip())
        code = await proc.wait()
        if code == 0:
            log.write(f"[green][OK][/green] #{job.job_id} 完了")
            self._update_job_status(job.job_id, "done")
            self._write_summary(log)
        else:
            log.write(f"[red][NG][/red] #{job.job_id} 終了コード {code}")
            self._update_job_status(job.job_id, "error")

    @staticmethod
    def _resolve_default(candidates: List[str], fallback: str) -> str:
        for cand in candidates:
            if os.path.exists(cand):
                return os.path.abspath(cand)
        return os.path.abspath(fallback)

    def _apply_preset(self, name: str) -> None:
        preset = PRESETS.get(name, PRESETS["standard"])
        self.query_one("#use_segments", Checkbox).value = preset["use_segments"]
        self.query_one("#enable_recovery", Checkbox).value = preset["enable_recovery"]
        rate_input: Input = self.query_one("#rate_delay", Input)
        if preset["rate"] is None:
            rate_input.value = ""
        else:
            rate_input.value = str(preset["rate"])
        log: RichLog = self.query_one("#log", RichLog)
        log.write(f"[cyan]preset applied:[/] {name}")

    async def _refresh_preview(self, pdf_config_path: str) -> None:
        preview: Static = self.query_one("#preview", Static)
        try:
            path = Path(pdf_config_path).expanduser()
            if not path.exists():
                preview.update("config not found")
                return
            data = json.loads(path.read_text(encoding="utf-8"))
            input_dir = Path(data.get("input_directory", "inputs"))
            if not input_dir.is_absolute():
                input_dir = path.parent / input_dir
            pdfs = sorted(input_dir.glob("*.pdf"))
            sample = ", ".join(p.name for p in pdfs[:3]) or "なし"
            preview.update(f"{len(pdfs)} 件 / {input_dir}\n{sample}")
        except Exception as e:
            preview.update(f"preview error: {e}")

    def _write_summary(self, log: RichLog) -> None:
        stage_set: RadioSet = self.query_one("#stage_set", RadioSet)
        pressed = stage_set.pressed_button
        stage = pressed.id if pressed else "run"
        outputs = {
            "run": "pdfs_images/, processed_img/, ocr_results/",
            "pdf": "pdfs_images/",
            "preprocess": "processed_img/",
            "ocr": "ocr_results/",
        }
        log.write(f"出力先の例: {outputs.get(stage, 'ocr_results/')}")

    def _enqueue(self, params: RunParams, auto_start: bool = False) -> JobRecord:
        self.job_seq += 1
        job = JobRecord(self.job_seq, params)
        self.job_queue.append(job)
        self._update_queue_table()
        if auto_start and self.running_job is None:
            asyncio.create_task(self._run_next())
        return job

    async def _run_next(self) -> None:
        if self.running_job is not None:
            return
        if not self.job_queue:
            return
        job = self.job_queue.pop(0)
        self.running_job = job
        self._update_job_status(job.job_id, "running")
        self._update_queue_table()
        try:
            await self._run_command(job)
        finally:
            self.running_job = None
            self._update_queue_table()
            await self._run_next()

    def _update_queue_table(self) -> None:
        table: DataTable = self.query_one("#queue_table", DataTable)
        table.clear()
        if not table.columns:
            table.add_columns("id", "stage", "job", "status")
        for job in self.job_queue:
            table.add_row(str(job.job_id), job.params.stage, job.params.job_name or "-", job.status)
        if self.running_job:
            # running job is not in queue; show at top
            table.add_row(
                str(self.running_job.job_id),
                self.running_job.params.stage,
                self.running_job.params.job_name or "-",
                "running",
            )

    def _update_job_status(self, job_id: int, status: str) -> None:
        # running job might not be in queue list
        if self.running_job and self.running_job.job_id == job_id:
            self.running_job.status = status
        for job in self.job_queue:
            if job.job_id == job_id:
                job.status = status
        self._update_queue_table()


if __name__ == "__main__":
    TuiApp().run()
