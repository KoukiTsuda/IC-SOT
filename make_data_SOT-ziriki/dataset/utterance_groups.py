
import csv
import os
from collections import defaultdict

# ===== 設定 =====
LUU_LIST_CSV = "out/luu_list.csv"   # luu.csv のパス一覧(luu_list.py で作成)
OUTPUT_DIR = "out"       # 出力先フォルダ
GAP = 0
# ================


def main():
    # 会話IDごとに発話を分ける
    conversations = defaultdict(list)
    with open(LUU_LIST_CSV, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            r["startTime"] = float(r["startTime"])
            r["endTime"] = float(r["endTime"])
            conversations[r["conversationID"]].append(r)
    
    # conversations の構造: 会話ID -> 発話行のリスト
    #{
    #"C001_001": [発話行1, 発話行2, ...],
    #"C001_002": [発話行1, 発話行2, ...],
    # }
    
    #rowsの構造
    #発話行1, 発話行2, ...
    
    # 発話行の構造
    #{
    #"conversationID": "C001_001",
    #"luuID": "...",
    #"startTime": 0.1,  # floatに変換済み
    #"endTime": 0.5,    # floatに変換済み
    #"speakerID": "...",
    #"text": "..."
    #}
    
    
    groups = []
    for conv_id, rows in conversations.items():
        rows.sort(key=lambda r: (r["startTime"], r["endTime"], r["speakerID"]))

        cur, cur_end = [], None
        for u in rows:
            if cur and u["startTime"] < cur_end + GAP:
                cur.append(u)
                cur_end = max(cur_end, u["endTime"])
            else:
                if cur:
                    groups.append(cur)
                cur, cur_end = [u], u["endTime"]
        
        # 最後のグループを確定
        if cur:
            groups.append(cur)

        
    # groups の構造
    # groups = [
    #[発話行1, 発話行2],  # グループ1
    #[発話行3],             # グループ2
    #[発話行4, 発話行5],  # グループ3
    #]
    
    #rowsの構造
    #発話行1, 発話行2, ...
    
    #グループのCSVを出力
    g_fields = ["conversationID", "groupID", "startTime", "endTime"]
    with open(f"{OUTPUT_DIR}/groups.csv", "w", encoding="utf-8-sig", newline="") as out_f:
        # ヘッダを書き込む
        writer = csv.DictWriter(out_f, fieldnames=g_fields)
        writer.writeheader()
            
        # 中身を書き込む
        for group_id, rows in enumerate(groups, start=1):
            writer.writerow({
                "conversationID": rows[0]["conversationID"],
                "groupID": group_id,
                "startTime": min(u["startTime"] for u in rows),
                "endTime": max(u["endTime"] for u in rows),
            })
            
            
    l_fields = ["conversationID", "groupID", "luuID", "speakerID", "startTime", "endTime", "text"]
    with open(f"{OUTPUT_DIR}/labels.csv", "w", encoding="utf-8-sig", newline="") as out_f:
        # ヘッダを書き込む
        writer = csv.DictWriter(out_f, fieldnames=l_fields)
        writer.writeheader()
        
        # 中身を書き込む
        for group_id, rows in enumerate(groups, start=1):
            for u in rows:
                writer.writerow({
                    "conversationID": u["conversationID"],
                    "groupID": group_id,
                    "luuID": u["luuID"],
                    "speakerID": u["speakerID"].split("_")[0],  # speakerID の末尾の名前を削除
                    "startTime": u["startTime"],
                    "endTime": u["endTime"],
                    "text": u["text"],
                })
        
        
        
if __name__ == "__main__":
    main()
