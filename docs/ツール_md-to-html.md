# md-to-html ツール

OCRで生成したMarkdownをHTMLに変換する補助スクリプト。

## 使い方

### 単発（ファイル指定）
```bash
uv run python scripts/md-to-html.py path/to/file.md
```

### ディレクトリ指定
```bash
uv run python scripts/md-to-html.py --input-dir path/to/md --output-dir path/to/html
```

### PDF出力を無効化
```bash
uv run python scripts/md-to-html.py --no-pdf
```

### 短縮ラッパー
```bash
uv run scripts/md2html path/to/file.md
```

## 出力先
- HTML: 既定で `html/`
- PDF: 既定で `pdf/`（WeasyPrintが必要）

## ログ
- `log/markdown_converter.log`
