#!/usr/bin/env python3
"""
出力:
  out/ic_sot_all.jsonl  全会話のグループをまとめたJSONL

1行の例:
  {
    "conversationID": "C001_001",
    "groupID": "2",
    "groups_startTime": 0.133,
    "groups_endTime": 1.866,
    "num_IC": 1,
    "SpeakerEntry": [
      {
        "speakerID": "IC01",
        "utterances": [
          {"start": 0.0, "end": 1.733, "text": "それで落ち落ち武者は何。"}
        ]
      }
    ]
  }

  SpeakerEntryはspeakerID の昇順。
  utterances の start / end は、グループ開始時刻を 0 とした相対秒。

使い方:
  utterance_groups.py → cejc_normalize.py → audio_list.py の後に
  python ic_sot_jsonl.py

読み込み例:
  import json
  with open("out/ic_sot_all.jsonl", encoding="utf-8") as f:
      groups = [json.loads(line) for line in f]
"""
import csv
import json
import os
import sys
from collections import defaultdict
from typing import NamedTuple, TypedDict

# ===== 設定 =====
AUDIO_LIST_CSV = "out/audio_list.csv"
GROUPS_CSV = "out/groups.csv"
NORMALIZED_CSV = "out/normalized.csv"
OUTPUT_ALL_JSONL = "out/ic_sot_all.jsonl"  # 全会話をまとめた出力
MAX_IC = None      # None なら上限なし。数値を入れるとそれを超えるグループは除外
SKIP_EMPTY = True  # 正規化で発話が全部消えたグループは出力しない
# ================    

class UtteranceEntry(TypedDict):
    start: float
    end: float
    text: str


class SpeakerEntry(TypedDict):
    speakerID: str
    audio_path: str
    UtteranceEntry: list[UtteranceEntry]


class UtteranceGroup(TypedDict):
    conversationID: str
    groupID: str
    groups_startTime: float
    groups_endTime: float
    num_IC: int
    SpeakerEntry: list[SpeakerEntry]

def read_audio_list(path):
    # 会話ID , IC をキーに wav パスを返す辞書
    #audio
    #{
    #"C001_001","IC01": ~/data/C001/C001_001/C001_001_IC01.wav
    #"C001_001","IC02": ~/data/C001/C001_001/C001_001_IC02.wav
    #"C001_002","IC01": ~/data/C001/C001_002/C001_002_IC01.wav
    #}
    audio = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            #左辺：キー 右辺：値
            audio[(r["conversationID"], r["RecorderID"])] = r["audio_path"]
    return audio

def read_group_data(path):
    # conversationIDをキーにして発話グループのリストを返す辞書を作成
    #all_group
    #{
    #"C001_001": [utterance_group1, utterance_group2, ...,utterance_group23],←この一列をまとめてconv_group
    #"C001_002": [utterance_group24, utterance_group25, ...
    #}
    all_group = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            all_group[row["conversationID"]].append(row)
    return all_group

def read_label_data(path):
    # conversationID , groupID , IC をキーにして、開始時間 , 終了時間 , 発話内容　が入ったタプルを返す辞書を作成
    #labels
    #{
    #"C001_001","1","IC01": [(0.048 , 0.133 , え。)],
    #"C001_001","2","IC01": [(0.133 , 1.866 , それで落ち落ち武者は何。)],
    #"C001_001","2","IC02": [(0.755 , 1.239 , そいで。)],
    #"C001_002","3","IC01": [~],
    #}
    labels = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            labels[row["conversationID"]][row["groupID"]][row["speakerID"]].append({
                "start": float(row["startTime"]),   # この時点では絶対秒
                "end": float(row["endTime"]),
                "text": row["text"],
            })
    return labels

def main():
    audio     = read_audio_list(AUDIO_LIST_CSV)
    all_group = read_group_data(GROUPS_CSV)
    labels    = read_label_data(NORMALIZED_CSV)

    with open(OUTPUT_ALL_JSONL, "w", encoding="utf-8") as out_f:
        for conv_id, conv_group in all_group.items():
            for utterance_group in conv_group:
                group_id = utterance_group["groupID"]
                group_start = float(utterance_group["startTime"])
                group_end = float(utterance_group["endTime"])
                
                # conversationID , groupID をキーにして、labelの値(=発話グループ内の全発話)を抜き出し
                # speakerIDのみをキー、タプル(開始時間 , 終了時間 , 発話内容)のリストを値にした辞書を得る
                labels_by_speakerID = labels.get(conv_id, {}).get(group_id, {})
                if SKIP_EMPTY and not labels_by_speakerID:
                    continue
                
                # 発話グループ内の話者IDとその話者が装着したICレコーダで収録した音声のパス、その話者の発話のリストをまとめる
                speaker_entries: list[SpeakerEntry] = []
                # speakerID順にキーをソートしてからループを回す
                for speakerID, utterances in sorted(labels_by_speakerID.items()):
                    
                    # 発話のリストを、グループの開始時間を 0 とした相対秒に変換してまとめる
                    utterance_entries: list[UtteranceEntry] = []
                    for u in utterances:
                        utterance_entries.append({
                            "start": round(u["start"] - group_start, 3),
                            "end": round(u["end"] - group_start, 3),
                            "text": u["text"],
                        })
                        
                    
                    speaker_entries.append({
                        "speakerID": speakerID,
                        "audio_path": audio.get((conv_id, speakerID), ""),
                        "UtteranceEntry": sorted(
                            utterance_entries,
                            key=lambda utterance: (
                                utterance["start"],
                                utterance["end"],
                            ),
                        ),
                    })
                
                # 発話グループの情報をまとめて JSONL に書き込む
                record: UtteranceGroup = {
                    "conversationID": conv_id,
                    "groupID": group_id,
                    "groups_startTime": group_start,
                    "groups_endTime": group_end,
                    "num_IC": len(speaker_entries),
                    "SpeakerEntry": speaker_entries,
                    }  
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n") 
    

if __name__ == "__main__":
    main()
