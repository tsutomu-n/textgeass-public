次の形式のMarkdownのみを出力してください。説明文・前置き文・コードフェンスは禁止。
原文にない内容は追加しない。
ヘッダ（上部の行）にある「No/番号/伝票番号/ページ」は必ず meta に入れる。
日付は「印刷日」と「対象年（令和○年分）」を分けて記載する。

構成（固定）:
## meta
- print_date:
- target_year:
- doc_no:
- page:
- issuer_name: 会社名（例: 株式会社○○）
- issuer_address:
- issuer_tel:
- issuer_fax:
- recipient:

## header
- title:
- employee_no:
- employee_name:
- department:
- employment_type:
- sex:
- birthdate:
- hire_date:

## tables
### wages
原本の「賃金・手当・控除・差引支給額」などの主表をMarkdownテーブルで再現。
左端は項目名、上端は月別列（原本の順）と「計/合計」列を含める。
セル不明は空欄。

### attendance
出勤日数・有休・欠勤・残業・休日労働など勤怠に関する表があればMarkdownテーブルで再現。
左端は項目名、上端は月別列（原本の順）と「計/合計」列を含める。

## notes
備考欄に記載された内容のみを箇条書きで記載。
