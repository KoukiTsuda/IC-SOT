# overlap_rate_2spk.py
import csv
import json
import sys

csv.field_size_limit(sys.maxsize)

# ===== 設定 =====
INPUT_DIR = "out/1and2spk_timestamp"
SPLITS = ("train", "dev", "test")
# ================


def merge(segs):
    """同一話者内で重なる/接する区間を結合（重なりの二重計上を防ぐ）"""
    iv = sorted((s["start"], s["end"]) for s in segs if s["end"] > s["start"])
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def intersect(a, b):
    """CH1 と CH2 の区間リストが重なっている時間"""
    i = j = 0
    ov = 0.0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            ov += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return ov


def analyze(split):
    n = 0          # 2話者グループ数
    dur = 0.0      # 分母: 2話者グループの長さの合計
    ov = 0.0       # 分子: 2話者グループの重なり時間の合計
    with open(f"{INPUT_DIR}/{split}.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            a = merge(json.loads(r["IC1_segments"]))
            b = merge(json.loads(r["IC2_segments"]))
            if not (a and b):          # 1話者グループは除外
                continue
            n += 1
            dur += float(r["endTime"]) - float(r["startTime"])
            ov += intersect(a, b)
    return n, dur, ov


def main():
    print(f"{'split':6} {'#2spk':>7} {'dur[h]':>8} {'overlap[h]':>10} {'rate':>7}")
    tot_n = tot_dur = tot_ov = 0
    for sp in SPLITS:
        n, dur, ov = analyze(sp)
        tot_n += n; tot_dur += dur; tot_ov += ov
        print(f"{sp:6} {n:7d} {dur/3600:8.2f} {ov/3600:10.2f} {ov/dur*100 if dur else 0:6.2f}%")
    print(f"{'total':6} {tot_n:7d} {tot_dur/3600:8.2f} {tot_ov/3600:10.2f} "
          f"{tot_ov/tot_dur*100 if tot_dur else 0:6.2f}%")


if __name__ == "__main__":
    main()