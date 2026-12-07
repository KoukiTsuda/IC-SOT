import csv
import re
from pathlib import Path

# 入力CSV（必要に応じて書き換えてください）
source = Path("/home/tsuda/M1_research/IC-SOT/make_data_IC-ziriki/out/1and2spk_timestamp/test.csv")
output = source.with_name(source.stem + "_both_IC0A_IC0B.csv")

if output.exists():
    raise FileExistsError(
        f"出力先がすでにあります。別の出力名にしてください: {output}"
    )

# 例: .../K009_009/K009_009_IC01.wav -> .../K009_009/K009_009_IC0A.wav
#     （009a, 009b のような分割会話もフォルダ・ファイル名は K009_009 側を使う）
IC_SUFFIX = re.compile(r"_IC[0-9A-Za-z]{2}\.wav$")


def ic0x_paths(row):
    """行の IC1/IC2 の音声パスから、同じ会話の IC0A / IC0B のパスを作る。"""
    for col in ("IC1_audio_path", "IC2_audio_path"):
        p = row.get(col, "")
        if p and IC_SUFFIX.search(p):
            stem = IC_SUFFIX.sub("", p)
            return Path(stem + "_IC0A.wav"), Path(stem + "_IC0B.wav")
    return None


counts = {"kept": 0, "no_0A": 0, "no_0B": 0, "no_both": 0, "bad_path": 0}
kept_convs, dropped_convs = set(), {}
cache = {}  # 同じ会話の存在確認を何度もしないため

with source.open("r", encoding="utf-8-sig", newline="") as src:
    reader = csv.DictReader(src)
    need = {"conversationID", "IC1_audio_path", "IC2_audio_path"}
    if not reader.fieldnames or not need <= set(reader.fieldnames):
        raise ValueError(f"CSVに必要な列がありません: {need}")

    with output.open("w", encoding="utf-8-sig", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()

        for row in reader:
            paths = ic0x_paths(row)
            if paths is None:
                counts["bad_path"] += 1
                continue

            if paths not in cache:
                cache[paths] = (paths[0].is_file(), paths[1].is_file())
            has_0a, has_0b = cache[paths]

            conv = row["conversationID"]
            if has_0a and has_0b:
                writer.writerow(row)
                counts["kept"] += 1
                kept_convs.add(conv)
            else:
                key = ("no_both" if not (has_0a or has_0b)
                       else "no_0A" if not has_0a else "no_0B")
                counts[key] += 1
                dropped_convs[conv] = key

print(f"出力先: {output}")
print(f"IC0A・IC0B両方あり → 出力: {counts['kept']} 行 / {len(kept_convs)} 会話")
print(f"IC0Aなしで除外: {counts['no_0A']} 行")
print(f"IC0Bなしで除外: {counts['no_0B']} 行")
print(f"両方なしで除外: {counts['no_both']} 行")
print(f"音声パスが読めず除外: {counts['bad_path']} 行")
print("\n残った会話:", " ".join(sorted(kept_convs)))
if dropped_convs:
    print("除外した会話:")
    for conv, why in sorted(dropped_convs.items()):
        print(f"  {conv}: {why}")
