#!/usr/bin/env python3
"""
CEJC の全会話の luu.csv にまとめる。

"""
import csv
import os

# ===== 設定 =====
CEJC_ROOT = "/home/tsuda/dataset/CEJC"
OUTPUT_CSV = "out/luu_list.csv"
# ================


# /home/tsuda/dataset/CEJC/Version1.0/data
DATA_DIR = CEJC_ROOT + "/Version1.0/data"
# /home/tsuda/dataset/CEJC/metaInfo/結合用/conversation.csv 
CONVERSATION_META = CEJC_ROOT + "/metaInfo/結合用/conversation.csv"


def main():
    # 会話の一覧(会話ID, セッションID, ...)を読み込む
    with open(CONVERSATION_META, encoding="cp932", newline="") as f:
        # 会話ID,セッションID,会話時間,話者数,コア
        meta = list(csv.DictReader(f))
        
    csv_paths = []
    for m in meta:
        conv_id = m["会話ID"]
        session_id = m["セッションID"]
        
        # CSVファイルを探す
        luu_csv_path = f"{DATA_DIR}/{session_id[:4]}/{session_id}/{conv_id}-luu.csv"
        # CSVファイルが無い場合今回のループは打ち切り
        if not os.path.exists(luu_csv_path):
            print(f"[警告] luu.csv がありません: {luu_csv_path}")
            continue
        
        csv_paths.append(luu_csv_path)
        
    # 出力先のフォルダが無ければ作る
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    
    
    fields = ["conversationID", "luuID", "speakerID", "startTime", "endTime", "text"]
    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as out_f:
        # ヘッダを書き込む
        w = csv.DictWriter(out_f, fieldnames=fields)
        w.writeheader()
        
        # 中身を書き込む
        for luu_csv_path in csv_paths:
            #会話IDを取り出す
            conv_id = os.path.basename(luu_csv_path).rsplit("-luu.csv", 1)[0]
            with open(luu_csv_path, encoding="cp932", newline="") as in_f:
                # luuID,startTime,endTime,speakerID,text
                content = list(csv.DictReader(in_f))
                for r in content:
                    w.writerow({
                        "conversationID":conv_id,
                        "luuID":         r["luuID"],
                        "speakerID":     r["speakerID"],
                        "startTime":     float(r["startTime"]),
                        "endTime":       float(r["endTime"]),
                        "text":          r["text"]
                    })


if __name__ == "__main__":
    main()
