import csv
import re

PRED_CSV = "test_predictions_timestamp_SOT.csv"
OUT_TXT  = "viewer.txt"

TS_PATTERN = re.compile(r"<\|\d+\.\d+\|>")

def main():
    with open(PRED_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    with open(OUT_TXT, "w", encoding="utf-8") as out_f:
        for i, r in enumerate(rows):
            ref  = TS_PATTERN.sub("", r["ref"])
            pred = TS_PATTERN.sub("", r["pred"])

            out_f.write(f"[{i}]\n")
            out_f.write(f"ref : {ref}\n")
            out_f.write(f"pred: {pred}\n")
            out_f.write("\n")   # 空行

if __name__ == "__main__":
    main()