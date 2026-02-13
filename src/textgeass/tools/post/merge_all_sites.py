import csv
import glob
from pathlib import Path


def merge(root: Path, output: Path, pattern: str = "data.csv", add_folder_col: bool = True) -> None:
    """
    ocr_results 配下の各現場フォルダにある data.csv を結合し、1つのCSVにまとめる。

    Args:
        root: ルートディレクトリ (例: ocr_results)
        output: 出力CSVパス
        pattern: 検索するファイル名 (デフォルト: data.csv)
        add_folder_col: 結合時に「元フォルダ」列を付与するか
    """
    files = sorted(Path(p) for p in glob.glob(str(root / "*" / pattern)))
    if not files:
        print(f"対象CSVが見つかりません: {root}/*/{pattern}")
        return

    rows_out: list[list[str]] = []
    final_header = None

    for csv_path in files:
        job_name = csv_path.parent.name
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                continue

            # 最初のファイルのヘッダーを採用し、必要なら列追加
            if final_header is None:
                final_header = list(header)
                if add_folder_col:
                    final_header.append("元フォルダ")
            else:
                # 簡易チェック: 列数が合わない場合はスキップ
                if len(header) != len(final_header) - (1 if add_folder_col else 0):
                    print(f"警告: 列数不一致のためスキップします: {csv_path}")
                    continue

            for row in reader:
                if not row or all(not c.strip() for c in row):
                    continue
                if add_folder_col:
                    row = list(row) + [job_name]
                rows_out.append(row)

    if final_header is None:
        print("結合対象のデータがありません。")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.writer(f_out)
        writer.writerow(final_header)
        writer.writerows(rows_out)

    print(f"結合完了: {output} ( {len(rows_out)} 行 )")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="複数現場の data.csv を結合して1つのCSVにする")
    parser.add_argument("--root", type=str, default="ocr_results", help="data.csv が入っている現場フォルダ群のルート")
    parser.add_argument("--output", type=str, default="ocr_results/master_data.csv", help="出力先CSVパス")
    parser.add_argument("--pattern", type=str, default="data.csv", help="探すファイル名")
    parser.add_argument("--no-folder-col", action="store_true", help="元フォルダ列を付与しない")
    args = parser.parse_args()

    merge(
        root=Path(args.root),
        output=Path(args.output),
        pattern=args.pattern,
        add_folder_col=not args.no_folder_col,
    )


if __name__ == "__main__":
    main()

