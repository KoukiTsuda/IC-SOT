#!/usr/bin/env python3
"""
中央のマイクで取った音声を得る
"""
import csv
import glob
import os
from pathlib import Path

import soundfile as sf


# ===== 設定 =====
CEJC_ROOT = "/home/tsuda/dataset/CEJC"
OUTPUT_CSV = "out/audio_list.csv"     
# ================

DATA_DIR = f"{CEJC_ROOT}/Version1.0/data"
CONVERSATION_META = f"{CEJC_ROOT}/metaInfo/結合用/conversation.csv"



def read_meataInfo(path):
    paths = []
    with open(path, encoding="cp932", newline="") as f:
        for meta in csv.DictReader(f):
           p_IC0A = f"{DATA_DIR}/{meta['セッションID'].split('_')[0]}/{meta['セッションID']}/{meta['会話ID']}_IC0A.wav"
           p_IC0B = f"{DATA_DIR}/{meta['セッションID'].split('_')[0]}/{meta['セッションID']}/{meta['会話ID']}_IC0B.wav"
           if Path(p_IC0A).is_file():
               paths.append((meta['会話ID'],p_IC0A))
           elif Path(p_IC0B).is_file():
               paths.append((meta['会話ID'],p_IC0B))
           else:
               paths.append((meta['会話ID'],None))
               print(f"ファイルが見つかりません: {meta['会話ID']}")
    return paths

def read_conversation_ids(path):
    """集約 luu_list.csv から会話IDの集合を返す。"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["conversationID"] for r in csv.DictReader(f)}


def main():
    paths = read_meataInfo(CONVERSATION_META)
    
    fields = ["conversationID", "audio_path"]
    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as out_f:
            w = csv.DictWriter(out_f, fieldnames=fields)
            w.writeheader()
            for p in paths:   
                w.writerow({
                             "conversationID":p[0],
                             "audio_path":p[1]
                             })


if __name__ == "__main__":
    main()
