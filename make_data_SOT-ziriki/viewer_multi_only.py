import csv
import re

PRED_CSV = "test_predictions_timestamp_SOT.csv"
OUT_TXT  = "viewer_multi.txt"

TS_PATTERN = re.compile(r"<\|\d+\.\d+\|>")

def clean(text):
    """タイムスタンプを消して前後の空白を除く"""
    return TS_PATTERN.sub("", text).strip()

def is_multi(text):
    """[SC] より後ろに発話があれば True"""
    if "[SC]" not in text:
        return False
    after = text.split("[SC]", 1)[1]
    return clean(after) != ""

def main():
    with open(PRED_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    multi_rows = [r for r in rows if is_multi(r["ref"])]

    with open(OUT_TXT, "w", encoding="utf-8") as out_f:
        for r in multi_rows:
            cer = r["cer"].strip()
            cer_str = f"{float(cer):.1f}" if cer else "N/A"

            out_f.write(f"[{r['idx']}] CER: {cer_str}\n")
            out_f.write(f"audio_path : {r['audio_path']}\n")
            out_f.write(f"startTime : {r['startTime']}\n")
            out_f.write(f"ref : {clean(r['ref'])}\n")
            out_f.write(f"pred: {clean(r['pred'])}\n")
            out_f.write("\n")

    print(f"複数話者: {len(multi_rows)} / {len(rows)} 件")

if __name__ == "__main__":
    main()