#!/usr/bin/env python3
import csv
import glob
import os
import re
from pathlib import Path

import soundfile as sf


# ===== 設定 =====
WAV_DIR     = "/home/tsuda/dataset/AMI/amicorpus"
OUTPUT_CSV  = "out/02_audio_list.csv"     
# ================


def main():
    # iterdir() そのディレクトりーの直下のファイルやフォルダーのパスオブジェクトを返す
    # is_dir()　パスが存在しかつディレクトリの場合True
    # rglob("*.wav") パスの直下にある.wavがつくファイルのパスオブジェクトを返す
    # iterdir()やis_dir()ファイル名順に取得するわけでないので気おつける
    wav_files = []
    for path in sorted(Path(WAV_DIR).iterdir()):
        # EN2001みたいな文字列のフォルダが見つかったら
        if path.is_dir() and re.fullmatch(r"[A-Z]{2}\d{4}[a-z]?", path.name):
            file_path = path / "audio" / f"{path.name}.Array1-01.wav"
            # ファイルが存在したら
            if file_path.is_file():
                wav_files.append(file_path)
    
    fields = ["conversationID","sessionID","audio_path"]
    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as out_f:
        w = csv.DictWriter(out_f, fieldnames=fields)
        w.writeheader()
        
        for wav_file in wav_files:
            
            meeting_id = wav_file.name.removesuffix(".Array1-01.wav")   # "ES2002a"
            m = re.fullmatch(r"([A-Z]{2}\d{4})([a-z]?)", meeting_id)
            conversationID, sessionID = m.group(1), m.group(2)                      # "ES2002", "a"

            w.writerow({
                "conversationID" : conversationID,
                "sessionID"      : sessionID,
                "audio_path"     : wav_file,
            })

if __name__ == "__main__":
    main()
