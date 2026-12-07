import csv
import glob
import json
import os
import random
from collections import defaultdict
from typing import NamedTuple, TypedDict

import split as split_cfg  # split.py の設定値と assign() を流用する

# ===== 設定 =====
INPUT_JSONL = "out/ic_sot_all.jsonl"
SPLIT_CSV = "out/split.csv"
GROUPS_CSV = "out/groups.csv"
FALLBACK_SPLIT_CSV = "out/split_from_groups.csv"
OUTPUT_DIR = "out/1and2spk_timestamp"   # ★ 既存の 2spk_timestamp を上書きしないよう別名に
MAX_DURATION = None   # 例: 30.0 にすると 30 秒超のグループを CSV に入れない
AUDIO_LIST_CSV = "out/audio_list.csv"   # ★ 追加
NUM_IC = (1, 2)                         # ★ 追加: 使うグループの話者数。(2,) にすれば従来どおり
SEED_1SPK = 0                           # ★ 追加: 1 話者グループの相手 IC を選ぶシード
# ================


class Utterance(NamedTuple):
    start: float
    end: float
    text: str
    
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

class make_2spk(TypedDict):
    conversationID: str
    groupID: str
    groups_startTime: float
    groups_endTime: float
    ic1: str
    ic2: str
    ic1_audio_path: str
    ic2_audio_path: str
    ic1_segments: list[Utterance]
    ic2_segments: list[Utterance]
    

def read_audio_list(path):
    audio = defaultdict((lambda: defaultdict(list)))
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            #左辺：キー 右辺：値
            audio[r["conversationID"]][r["RecorderID"]] = r["audio_path"]
    return audio

def read_utterancegroup(path):
    utterancegroups = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for line in f:
            utterancegroups.append(json.loads(line))
    return utterancegroups

def read_split(path):
    split = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            split[row["split"]].append(row["informantID"])
    return split
            
def data_make(utterancegroup, audio, rng):
    
    # IC 音声のない話者（Z10A / N10A など）を含むグループは除外
    if not all(s["audio_path"] for s in utterancegroup["SpeakerEntry"]):
        return None
    
    # RecorderIDをキー　パスを値にした辞書を作成
    #audio_paths
    #{
    #    "IC01": "/path/to/IC01.wav",
    #    "IC02": "/path/to/IC02.wav",
    #}
    audio_paths = audio[utterancegroup["conversationID"]].copy()
    
    if utterancegroup["num_IC"] == 1:
        if len(audio_paths) < 2:
            # 1 話者グループの相手 IC を選ぶために、同じ会話の audio_list.csv にある別 IC を 1 つランダムに選ぶ
            # その IC の segments は空 [] にする。
            # 会話に別の IC 音声がなければ除外。
            return None
        else:
            # speaker_idと同じ RecorderID のパスを除外して、残りの中からランダムに選ぶ
            audio_paths.pop(utterancegroup["SpeakerEntry"][0]["speakerID"], None)
            random_recorder = rng.choice(sorted(audio_paths)) 
            random_path = audio_paths[random_recorder]
            
            if random_recorder < utterancegroup["SpeakerEntry"][0]["speakerID"]:
                ic1 = random_recorder
                ic2 = utterancegroup["SpeakerEntry"][0]["speakerID"]
                ic1_audio_path = random_path
                ic2_audio_path = audio[utterancegroup["conversationID"]][utterancegroup["SpeakerEntry"][0]["speakerID"]]
                ic1_segments = []
                ic2_segments = [Utterance(u["start"], u["end"], u["text"]) for u in utterancegroup["SpeakerEntry"][0]["UtteranceEntry"]]
            else:
                ic1 = utterancegroup["SpeakerEntry"][0]["speakerID"]
                ic2 = random_recorder
                ic1_audio_path = audio[utterancegroup["conversationID"]][utterancegroup["SpeakerEntry"][0]["speakerID"]]
                ic2_audio_path = random_path
                ic1_segments = [Utterance(u["start"], u["end"], u["text"]) for u in utterancegroup["SpeakerEntry"][0]["UtteranceEntry"]]
                ic2_segments = []
        
    elif utterancegroup["num_IC"] == 2:
        ic1 = utterancegroup["SpeakerEntry"][0]["speakerID"]
        ic2 = utterancegroup["SpeakerEntry"][1]["speakerID"]
        ic1_audio_path = audio[utterancegroup["conversationID"]][utterancegroup["SpeakerEntry"][0]["speakerID"]]
        ic2_audio_path = audio[utterancegroup["conversationID"]][utterancegroup["SpeakerEntry"][1]["speakerID"]]
        ic1_segments = [Utterance(u["start"], u["end"], u["text"]) for u in utterancegroup["SpeakerEntry"][0]["UtteranceEntry"]]
        ic2_segments = [Utterance(u["start"], u["end"], u["text"]) for u in utterancegroup["SpeakerEntry"][1]["UtteranceEntry"]]
    else:
        return None
    
    return ic1, ic2, ic1_audio_path, ic2_audio_path, ic1_segments, ic2_segments


def write_csv(split_name, split, utterancegroups, audio, rng):
    
    split_set = split[split_name]
    
    #field = ["conversationID", "groupID", "groups_startTime", "groups_endTime",
    #          "ic1", "ic2",
    #          "ic1_audio_path", "ic2_audio_path",
    #          "ic1_segments", "ic2_segments"]
    
    field = ["conversationID","groupID","startTime","endTime",
             "IC1","IC2",
             "IC1_audio_path",
             "IC2_audio_path","IC1_segments","IC2_segments"]
    
    
    with open(f"{OUTPUT_DIR}/{split_name}.csv", "w", encoding="utf-8-sig", newline="") as out_f:
        # ヘッダを書き込む
        writer = csv.DictWriter(out_f, fieldnames=field)
        writer.writeheader()
        
        for utterancegroup in utterancegroups:
            
            # 発話グループのinformantIDが作りたいセットのに入ってなかったら抜ける
            informantID = utterancegroup["conversationID"].split('_')[0]
            if informantID not in split_set:
                continue
            
            # 書き込むデータの取り出し
            result = data_make(utterancegroup, audio, rng)
            if result is None:
                continue
            ic1, ic2, ic1_audio_path, ic2_audio_path, ic1_segments, ic2_segments = result

            # CSVに書き込む
            writer.writerow({
                "conversationID": utterancegroup["conversationID"],
                "groupID": utterancegroup["groupID"],
                "startTime": utterancegroup["groups_startTime"],
                "endTime": utterancegroup["groups_endTime"],
                "IC1": ic1,
                "IC2": ic2,
                "IC1_audio_path": ic1_audio_path,
                "IC2_audio_path": ic2_audio_path,
                "IC1_segments": json.dumps([u._asdict() for u in ic1_segments], ensure_ascii=False),
                "IC2_segments": json.dumps([u._asdict() for u in ic2_segments], ensure_ascii=False),
            })
    

def main():
    
    # ディレクトリなかったら生成
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    #num_IC が 1, 2 以外のグループを除外しつつ読み込み
    utterancegroups = read_utterancegroup(INPUT_JSONL)
    utterancegroups = [group for group in utterancegroups if group["num_IC"] in (1, 2)]
    split = read_split(SPLIT_CSV)
    audio = read_audio_list(AUDIO_LIST_CSV)
    
    rng = random.Random(SEED_1SPK)
    write_csv("train", split, utterancegroups, audio, rng)
    write_csv("dev", split, utterancegroups, audio, rng)
    write_csv("test", split, utterancegroups, audio, rng)
        
        

if __name__ == "__main__":
    main()