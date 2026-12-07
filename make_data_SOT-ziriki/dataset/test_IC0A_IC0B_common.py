import csv
from pathlib import Path

source = Path(
    "/home/tsuda/M1_research/IC-SOT/make_data_SOT-ziriki/"
    "dataset/out/SOT_label/test.csv"
)
output_0a = source.with_name("test_common_IC0A.csv")
output_0b = source.with_name("test_common_IC0B.csv")

for output in (output_0a, output_0b):
    if output.exists():
        raise FileExistsError(
            f"出力先がすでにあります。別の出力名にしてください: {output}"
        )

counts = {
    "kept": 0,
    "dropped_no_0A": 0,
    "dropped_no_0B": 0,
    "dropped_no_both": 0,
    "dropped_non_0A0B_path": 0,
    "empty_path": 0,
}

with source.open("r", encoding="utf-8-sig", newline="") as src:
    reader = csv.DictReader(src)

    if not reader.fieldnames or "audio_path" not in reader.fieldnames:
        raise ValueError("CSVに audio_path 列がありません。")

    with output_0a.open("w", encoding="utf-8-sig", newline="") as dst_0a, \
         output_0b.open("w", encoding="utf-8-sig", newline="") as dst_0b:
        writer_0a = csv.DictWriter(dst_0a, fieldnames=reader.fieldnames)
        writer_0b = csv.DictWriter(dst_0b, fieldnames=reader.fieldnames)
        writer_0a.writeheader()
        writer_0b.writeheader()

        for row in reader:
            audio_path = row.get("audio_path", "")

            if not audio_path:
                counts["empty_path"] += 1
                continue

            # 0A / 0B どちらのパスが書かれていても、共通の接頭部を取り出す
            if audio_path.endswith("_IC0A.wav"):
                stem = audio_path[:-len("_IC0A.wav")]
            elif audio_path.endswith("_IC0B.wav"):
                stem = audio_path[:-len("_IC0B.wav")]
            else:
                counts["dropped_non_0A0B_path"] += 1
                continue

            path_0a = stem + "_IC0A.wav"
            path_0b = stem + "_IC0B.wav"
            has_0a = Path(path_0a).is_file()
            has_0b = Path(path_0b).is_file()

            if not (has_0a and has_0b):
                if not has_0a and not has_0b:
                    counts["dropped_no_both"] += 1
                elif not has_0a:
                    counts["dropped_no_0A"] += 1
                else:
                    counts["dropped_no_0B"] += 1
                continue

            # 両方ある行だけ、同じ行を音声パスだけ変えて両方に出力
            writer_0a.writerow({**row, "audio_path": path_0a})
            writer_0b.writerow({**row, "audio_path": path_0b})
            counts["kept"] += 1

print(f"出力先(0A): {output_0a}")
print(f"出力先(0B): {output_0b}")
print(f"0A・0B両方が存在して出力: {counts['kept']} 行（各ファイル）")
print(f"0Aのみなく除外: {counts['dropped_no_0A']} 行")
print(f"0Bのみなく除外: {counts['dropped_no_0B']} 行")
print(f"0A・0Bともになく除外: {counts['dropped_no_both']} 行")
print(f"0A/0B形式でなく除外: {counts['dropped_non_0A0B_path']} 行")
print(f"音声パスが空で除外: {counts['empty_path']} 行")
