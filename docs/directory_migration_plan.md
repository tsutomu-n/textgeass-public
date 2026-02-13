# ディレクトリ構造の移行計画（案）

## 目的
- 生成物・入力・中間成果物の置き場を集約し、ルート直下の混雑を解消する。
- 「入力 / 中間 / 出力 / ログ」を明確に分離し、運用時の迷いを減らす。

## スコープ
- 対象: ルート直下の生成物・入力・中間成果物ディレクトリ
- 非対象: `src/`, `scripts/`, `tests/`, `docs/`, `config.yaml`, `pyproject.toml`, `README.md` などのコード/設定

## 目標構成（案）
```
data/
  input/
    pdf/
    images/
  intermediate/
    pdfs_images/
    processed_images/
  output/
    ocr_results/
    html/
    pdf/
  log/
  archive/
```

## 移動マッピング（案）
| 現状 | 移行先 |
|---|---|
| `inputs/` | `data/input/pdf/` |
| `inputs_images/` | `data/input/images/` |
| `pdfs_images/` | `data/intermediate/pdfs_images/` |
| `processed_img/` | `data/intermediate/processed_images/` |
| `ocr_results/` | `data/output/ocr_results/` |
| `html/` | `data/output/html/` |
| `pdf/` | `data/output/pdf/` |
| `log/` | `data/log/` |
| `archive/` | `data/archive/` |

## 変更が必要な参照箇所（想定）
- `config.yaml`（入出力・ログのパス）
- `src/textgeass/config/settings.py`（デフォルトパス）
- `src/textgeass/pipeline/runner.py`（入出力参照・クリーンアップ対象）
- `src/textgeass/tools/pdf/pdf_to_png/config.json`
- `scripts/*`（パスの前提があるもの）
- `.gitignore`（新しい `data/` 配下の除外）

## 手順（段階的移行）
### Phase 1: 影響調査（Read Only）
1. `rg` でパス参照を検索（`inputs`, `inputs_images`, `pdfs_images`, `processed_img`, `ocr_results`, `html`, `pdf`, `log`, `archive`）
2. `config.yaml` と `pdf_to_png/config.json` のデフォルト値を確認
3. 影響範囲リストを確定

### Phase 2: 構造準備
1. `data/` 配下ディレクトリ作成（空でOK）
2. `.gitignore` を `data/` 配下基準に整理（移行後に追加）

### Phase 3: 設定・コード更新
1. `config.yaml` と `settings.py` のデフォルトパスを新構成へ変更
2. `runner.py` の入力/出力/クリーンアップ対象ディレクトリを更新
3. `pdf_to_png/config.json` の `input_directory` / `output_directory` を更新
4. `scripts/*` のパス前提を更新

### Phase 4: データ移行
1. 既存の `inputs/` 等を `data/` 配下へ移動
2. 旧パスは空にして残さない（必要ならシンボリックリンク）

### Phase 5: 検証
1. `textgeass.cli` の `ocr` / `images` / `run` で一連の動作確認
2. 生成物が `data/` 配下に出力されることを確認
3. `.gitignore` が意図どおりに動作することを確認

## ロールバック方針
- 旧パスに戻すための逆移動手順を残す（移行作業はスクリプト化推奨）。

## 未確定点
- `archive/` の内容分類（完全に不要か、保存対象か）
- `scripts/*` のどこまでが現行パスに依存しているか

## 追記メモ
- 必要なら、移行用のワンショットスクリプトを作成する。
