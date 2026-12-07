import csv
import re
import sys
import json
from collections import defaultdict

# ===== 設定 =====
PRED_CSV      = "/home/tsuda/M1_research/IC-SOT/result/test_predictions_timestamp-M.csv"
NORMALIZE_DIR = "/home/tsuda/M1_research/IC-SOT/make_data_IC"   # cejc_normalize.py のあるフォルダ
MAX_DURATION  = 30.0                     # テスト用プログラムの filter と同じ値にする
OUT           = "/home/tsuda/M1_research/IC-SOT/result/kannzya_bunseki.csv"
# ================

sys.path.append(NORMALIZE_DIR)
from cejc_normalize import normalize

# <|0.00|> などのタイムスタンプトークン
TIMESTAMP_RE = re.compile(r"<\|\d+\.\d+\|>")

# 正規化を行う関数
def to_eval_text(s):
    s = TIMESTAMP_RE.sub("", s).replace("[SC]", "\uE003")    # 先にタイムスタンプを消す　[SC]は残す
    s = normalize(s)                                         # 句読点・空白を消す（タグは残る）
    s = s.replace("<unknown>", "\uE000") \
         .replace("<sing>", "\uE001")    \
         .replace("<beep>", "\uE002")    \
         .replace("\uE003", "[SC]")                          # タグを私用領域の文字に割り当てる
    return s
    


def main():
    
    #　正解ラベルと推論を配列に入れる
    refs  = []
    preds = []
    with open(PRED_CSV, encoding="utf-8-sig", newline="") as f:
        for i in csv.DictReader(f):
            
            # CSCファイルから取り出す
            ref  = i["ref"]
            pred = i["pred"]
            
            #　データの正規化
            ref  = to_eval_text(ref)
            pred = to_eval_text(pred)
            
            #　配列に追加
            refs.append(ref)
            preds.append(pred)
            
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f: 
        w = csv.writer(f)      
        for ref, pred in zip(refs, preds):
                # [SC]で分割（2つ目以降の [SC] は消す）
                ref_ch1, _, ref_ch2   = ref.partition("[SC]")
                pred_ch1, _, pred_ch2 = pred.partition("[SC]")
                
                if ref_ch2 or pred_ch2:
                    w.writerow([f"ref : {ref_ch2}"])
                    w.writerow([f"pred: {pred_ch2}"])
                    w.writerow([])
    

if __name__ == "__main__":
    main()