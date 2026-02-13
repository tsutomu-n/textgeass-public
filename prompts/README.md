# Prompts カタログ

## 構成
```
prompts/
  domains/
    <domain>/
      <template>.md
```

## 命名ルール
- フォルダ名（domain）: 英小文字 + スネークケース
- ファイル名（template）: 英小文字 + スネークケース
- 指定形式: `prompt_profile: "<domain>/<template>"`

## 例
```
prompts/domains/civil/payroll_ledger.md
prompts/domains/hr/payroll_ledger.md
prompts/domains/finance/invoice.md
```

```
# config.yaml
gemini_ocr:
  prompt_profile: "civil/payroll_ledger"
```
