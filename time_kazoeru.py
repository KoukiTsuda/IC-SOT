import csv

# ===== 設定 =====
CEJC_DATASET_ROOT     = "/home/tsuda/M1_research/IC-SOT/make_data_IC/out/1and2spk_timestamp"
MEISIDAI_DATASET_ROOT = "/home/tsuda/M1_research/IC-SOT/make_data_名市大/out/1and2spk_timestamp"
# ================


# あるスプリットの (endTime - startTime) の合計秒数を返す
def total_duration(path):
    
    sec = 0.0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            sec += float(r["endTime"]) - float(r["startTime"])
            
    return sec

# 1つのデータセットについて、split ごとの時間と合計を表示する
def print_dataset_hours(name, root, splits):
    print(f"{name}データセット時間")

    totals = {}
    for split in splits:
        path = f"{root}/{split}.csv"
        totals[split] = total_duration(path)

    for split, sec in totals.items():
        print(f"{split:>5}: {sec / 3600:.2f} h")

    all_sec = sum(totals.values())
    print(f"total: {all_sec / 3600:.2f} h")

def main():

    print_dataset_hours("CEJC", CEJC_DATASET_ROOT, ["train", "dev", "test"])
    print()  # 空行
    print_dataset_hours("名市大", MEISIDAI_DATASET_ROOT, ["test"])

if __name__ == "__main__":
    main()