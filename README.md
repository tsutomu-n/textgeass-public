# TextGeass

TextGeass は、PDFまたは画像から「前処理→OCR→Markdown出力」までを一括で行うOCRパイプラインです（Geminiを利用）。

## ドキュメント（詳細）

詳細は `docs/` にまとめています（READMEは全体像と最短手順）。

- ドキュメント索引: [`docs/README.md`](docs/README.md)
- 最短で動かす: [`docs/ジュニア_クイックスタート.md`](docs/ジュニア_クイックスタート.md)
- 設定: [`docs/ジュニア_設定.md`](docs/ジュニア_設定.md)
- 全体フロー: [`docs/ジュニア_ワークフロー.md`](docs/ジュニア_ワークフロー.md)
- 詰まりどころ: [`docs/ジュニア_トラブルシューティング.md`](docs/ジュニア_トラブルシューティング.md)

## クイックスタート（PDF / 画像）

以下は **リポジトリルート** で実行します。

### 1) 依存関係のインストール
```bash
uv sync
```

### 2) 設定ファイル（config.yaml）を作る
```bash
cp src/textgeass/config/config.sample.yaml config.yaml
```

### 3) APIキーを設定する（Gemini）
```bash
cp .env.example .env
```
`.env` は自動ロードされます（python-dotenv）。シェル環境変数で渡す場合:
```bash
export GOOGLE_API_KEY="YOUR_KEY"
# または
export GEMINI_API_KEY="YOUR_KEY"
```

### 4) 入力を置く
- PDF原本: `inputs/` にPDFを置く
- 画像原本: `inputs_images/<job>/` を作り、画像（png/jpg/jpeg）を置く
  - 例: `inputs_images/求人票_20260120/`

※ `inputs/` と `inputs_images/` は `.gitignore` 対象です（原本はコミットしない運用）。

### 5) 実行する

#### PDFの場合（PDF→PNG→前処理→OCR）
```bash
uv run python -m textgeass.cli -c config.yaml run --recursive --job-name demo
```
※ 既定のPDF変換（`inputs/` → `pdfs_images/<PDF名>/`）はサブディレクトリを作るため、`run` ではOCRで `--recursive` が必要です。

#### 画像の場合（原本画像→前処理→OCR）
```bash
uv run python -m textgeass.cli -c config.yaml images --input inputs_images/<job> --job-name <job>
```

### 6) 出力を確認する

- OCR結果（Markdown）: `ocr_results/<job>/md/`
- OCRメタデータ: `ocr_results/<job>/meta/`（`--save-metadata` を付けた場合）
- PDFの場合のみ中間生成物:
  - `pdfs_images/`（PDF→PNG）
- 前処理後画像:
  - `processed_img/`（前処理結果。画像入力では既定で `processed_img/<入力フォルダ名>/`）

出力ファイル仕様（代表）:
- `dual_output: true` の場合:
  - `*_structured.md`（構造化Markdown）
  - `*_raw.md`（原文レイアウト寄せMarkdown）
- `merge_outputs: true` の場合（かつ複数ページのみ）:
  - `merged_structured.md`
  - `merged_raw.md`

## できること（概要）

- PDF一括処理: PDF→PNG→前処理→OCR（`run`）
- 画像一括処理: 原本画像→前処理→OCR（`images`、前処理は必須）
- OCRエンジン切替: `gemini` / `gemini_v2`
- 前処理（設定でON/OFF可能）:
  - グレースケール、ノイズ除去、コントラスト強調、傾き補正、二値化、解像度最適化、クロップ
- OCR補助:
  - セグメント分割（`--use-segments`）
  - 低信頼リカバリ（`--enable-recovery`）
- 生成物管理:
  - `cleanup_days` によるOCR後の自動クリーンアップ
  - `scripts/cleanup_outputs.py` / `scripts/purge_outputs.py` による手動整理

## ディレクトリと運用ルール

- 入力（原本）
  - `inputs/` … PDF原本（`run` 用）
  - `inputs_images/` … 画像原本（`images` 用。`inputs_images/<job>/` を作る）
- 中間生成物
  - `pdfs_images/` … PDFをPNG化した結果（`run` のみ）
  - `processed_img/` … 前処理後の画像
- 出力（成果物）
  - `ocr_results/` … OCR結果（`ocr_results/<job>/md/*.md` など）

## 主なコマンド

### 全体実行（PDF）
```bash
uv run python -m textgeass.cli -c config.yaml run --recursive --job-name <job>
```

### 全体実行（画像・前処理必須）
```bash
uv run python -m textgeass.cli -c config.yaml images --input inputs_images/<job> --job-name <job>
```
前処理後の出力先を明示する場合:
```bash
uv run python -m textgeass.cli -c config.yaml images --input inputs_images/<job> --processed processed_img/<job> --job-name <job>
```

### PDF→PNGだけ
```bash
uv run python -m textgeass.cli pdf
```
PDF変換設定を変える場合:
```bash
uv run python -m textgeass.cli pdf --pdf-config src/textgeass/tools/pdf/pdf_to_png/config.json
```

### 前処理だけ
```bash
uv run python -m textgeass.cli -c config.yaml preprocess
```
クロップ（任意）:
```bash
uv run python -m textgeass.cli -c config.yaml preprocess --crop-config crop_config.yaml
```

### OCRだけ（前処理済み画像フォルダから）
```bash
uv run python -m textgeass.cli -c config.yaml ocr --input processed_img/<PDF名 または 任意フォルダ> --job-name <job>
```
`processed_img/` 配下にサブディレクトリがある場合（PDF入力の既定動作など）は:
```bash
uv run python -m textgeass.cli -c config.yaml ocr --input processed_img --recursive --job-name <job>
```
OCR追加設定（任意）:
```bash
uv run python -m textgeass.cli -c config.yaml ocr --input processed_img/<PDF名 または 任意フォルダ> --ocr-config ocr_config.yaml
```

### OCR結果をCSV化（md2csv）
```bash
uv run python -m textgeass.cli -c config.yaml md2csv --job-name <job>
```

### 生成物の整理（手動）
```bash
uv run python scripts/cleanup_outputs.py --days 7
uv run python scripts/purge_outputs.py
uv run python scripts/purge_outputs.py --force
```

### Markdown -> HTML（任意）

OCR後のMarkdownをHTMLに変換する簡易ツール。

```bash
uv run python scripts/md-to-html.py path/to/file.md
```

短縮ラッパー:
```bash
scripts/md2html path/to/file.md
```

ログ出力: `log/markdown_converter.log`

## 設定（config.yaml）

設定の詳細と編集ポイントは [`docs/ジュニア_設定.md`](docs/ジュニア_設定.md) を参照。

特に重要な項目（例）:
- 入出力:
  - `input_folder` / `output_folder` / `ocr_results_dir` / `job_name`
- OCR出力:
  - `dual_output` / `structured_md_suffix` / `raw_md_suffix` / `raw_prompt`
  - `merge_outputs` / `merged_structured_name` / `merged_raw_name`
- 生成物クリーンアップ:
  - `cleanup_days`（未設定/nullで無効）
- OCR（Gemini）:
  - `ocr.engine`（`gemini` / `gemini_v2`）
  - `ocr.model` / `gemini_ocr.model`
  - プロンプト優先順位: `gemini_ocr.user_prompt` ＞ `gemini_ocr.base_prompt + gemini_ocr.prompt_profile(or domain_prompt)` ＞ 既定文
  - `gemini_ocr.prompt_joiner`（base/domain結合文字）
  - `--use-segments` は `gemini` のみ対応（`gemini_v2` では無視される）

## 必要要件

- Python 3.12
- uv（`pyproject.toml` の依存を `uv sync` で導入）
- Optional:
  - TUI runner: `uv sync --extra runner`
  - Dev tools: `uv sync --group dev`（defaultで含める場合は不要）

## トラブルシューティング

まずは [`docs/ジュニア_トラブルシューティング.md`](docs/ジュニア_トラブルシューティング.md) を参照。

よくある原因（抜粋）:
- APIキー未設定（`GOOGLE_API_KEY` / `GEMINI_API_KEY`）
- `-c config.yaml` の指定が無い、または別ファイルを参照している
- 入力フォルダに対象ファイルがない（PDFは `inputs/`、画像は `inputs_images/<job>/`）
- 出力場所の確認漏れ（`ocr_results/<job>/md/`）
- PDF入力で `run` を使う場合に `--recursive` を付け忘れている（`processed_img/<PDF名>/` を辿れない）

## プロジェクト構成
```
src/textgeass/
  cli.py
  pipeline/
  preprocess/
  ocr/
  tools/
    pdf/pdf_to_png/
    post/
    runner/
    exam/
docs/
tests/
```

## テスト
```bash
uv run pytest -q
```
環境によって `ModuleNotFoundError: genanki` が出る場合:
```bash
uv add --group dev genanki
```
