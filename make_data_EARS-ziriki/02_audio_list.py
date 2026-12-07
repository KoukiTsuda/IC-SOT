#!/usr/bin/env python3
import csv
import glob
import os
from pathlib import Path

import soundfile as sf


# ===== 設定 =====
EARS_ROOT = "/home/tsuda/dataset/EARS"
OUTPUT_CSV  = "out/audio_list.csv"     
# ================

WAV_DIR = f"{EARS_ROOT}/EARSβ版(研究に使うのはこちら_一般配布してる完成版です）/DATA/TRAIN/WAVES"


def main():
    # iterdir() そのディレクトりーの直下のファイルやフォルダーのパスオブジェクトを返す
    # is_dir()　パスが存在しかつディレクトリの場合True
    # rglob("*.wav") パスの直下にある.wavがつくファイルのパスオブジェクトを返す
    # iterdir()やis_dir()ファイル名順に取得するわけでないので気おつける
    wav_files = []
    for path in Path(WAV_DIR).iterdir():
        if path.is_dir():
            wav_files.extend(path.rglob("*.wav"))
    
    fields = ["speaker_ID","conversationID","audio_path"]
    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as out_f:
        w = csv.DictWriter(out_f, fieldnames=fields)
        w.writeheader()
        
        for wav_file in wav_files:
            w.writerow({
                "speaker_ID"     : wav_file.parent.name,
                "conversationID" : wav_file.stem.split("-", 1)[1],
                "audio_path"     : wav_file,
            })

if __name__ == "__main__":
    main()
