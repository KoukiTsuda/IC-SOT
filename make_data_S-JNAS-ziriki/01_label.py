#!/usr/bin/env python3

import csv
import glob
import os
from pathlib import Path

import soundfile as sf


# ===== 設定 =====
S_JNAS_ROOT = "/home/tsuda/dataset/S-JNAS"
OUTPUT_CSV  = "out/label_list.csv"     
# ================

TRANSCRIPTION_DIR = f"{S_JNAS_ROOT}/S-JNAS Vol.1/RECOG/Transcription"


def main():
    
    transcription_file_paths = []
    for path in Path(TRANSCRIPTION_DIR).iterdir():
        if path.is_dir():
            transcription_file_paths.extend(path.rglob("*_KAN.txt"))
    
    
    fields = ["speaker_ID","conversationID","transcript"]
    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as out_f:
        w = csv.DictWriter(out_f, fieldnames=fields)
        w.writeheader()
        
        for transcription_file_path in transcription_file_paths:
            with open(transcription_file_path, encoding="utf-8-sig", newline="") as f:
                for line in f:
                    conversationID, transcript = line.split(maxsplit=1) #最初の空白で分割
                    #ノーマライズ的なことしてる
                    transcript = transcript.rstrip("\r\n")
                    transcript = "".join(transcript.split())
                    w.writerow({
                        "speaker_ID"     : transcription_file_path.parent.name,
                        "conversationID" : conversationID,
                        "transcript"     : transcript,
                    })
                
        
    
            
if __name__ == "__main__":
    main()
