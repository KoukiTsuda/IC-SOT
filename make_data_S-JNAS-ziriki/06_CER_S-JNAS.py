import csv
import re
import unicodedata   # 先頭の import に追加
import fugashi
tagger = fugashi.Tagger()  
from collections import defaultdict

# ===== 設定 =====
PRED_CSV      = "test_S-JNAS.csv"
TEST_CSV      = "out/test.csv"
METAINFO      = "out/metainfo.csv"
MAX_DURATION  = 30.0                     # テスト用プログラムの filter と同じ値にする
#OUT_GROUP_CSV = "result/test_cer_per_group.csv"
#OUT_FILE_CSV  = "result/test_cer_per_file.csv"
# ================


PUNCTUATION_RE = re.compile(r'[、。,.．!?！？…‥";:；「」『』（）()［］\[\]{}<>＜＞／/]')
WHITESPACE_RE = re.compile(r"\s+")

def to_kana(text):
    text = unicodedata.normalize("NFKC", text)   # 全角/半角をそろえる
    text = normalize(text)                       # 記号・空白を除去
    out = []
    for w in tagger(text):                       # 単語に分割
        k = w.feature.kana                       # 各単語の読み（カタカナ）
        out.append(k if k else w.surface)        # 辞書にない語は表記のまま
    return "".join(out)

def normalize(text):
    text = PUNCTUATION_RE.sub("", text)
    text = WHITESPACE_RE.sub("", text)
    return text

_KD = {"〇":0,"零":0,"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9}
_KU = {"十":10,"百":100,"千":1000}
_KANJI_NUM_RUN = re.compile(r"[〇零一二三四五六七八九十百千]+")

def _kanji_run_to_arabic(s):
    """十百千 までを畳み込む（万・億は文字のまま残す: 二万→2万）。
    単位なしで数字が続いたら区切る（二十一二十二 → 21 22）。"""
    out, total, digit, last_was_digit = [], 0, None, False
    for ch in s:
        if ch in _KD:
            if last_was_digit:
                out.append(str(total + digit)); total = 0
            digit, last_was_digit = _KD[ch], True
        else:
            total += (1 if digit is None else digit) * _KU[ch]
            digit, last_was_digit = None, False
    out.append(str(total + (digit or 0)))
    return "".join(out)

def normalize_num(text):
    text = unicodedata.normalize("NFKC", text)        # ７０００ → 7000
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)      # 15,000 → 15000
    text = _KANJI_NUM_RUN.sub(lambda m: _kanji_run_to_arabic(m.group()), text)  # 二万 → 2万
    return text

def meta_info(path):
    metainfo  = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            metainfo[row["speaker_ID"]] = {
                "age"   :row["age"],
                "gender":row["gender"]
            }
    return metainfo

# 編集距離を計算する関数 (ここよく分かってない)
def edit_distance(ref, pred):
    prev = list(range(len(pred) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(pred)
        for j, h in enumerate(pred, start=1):
            cur[j] = min(prev[j] + 1,              # 脱落
                         cur[j - 1] + 1,           # 挿入
                         prev[j - 1] + (r != h))   # 置換（一致なら 0）
        prev = cur
    return prev[-1]

# CER出力
def cer(refs, preds):
    total_ref_len = 0
    total_errors = 0
    
    for ref, pred in zip(refs, preds):
        
        #　正解ラベルの文字数の合計
        total_ref_len += len(ref)
        #　編集距離の合計
        total_errors  += edit_distance(ref, pred) 
    
    cer = 100 * total_errors / total_ref_len
    return cer
    

def cer_by_spk(speakers):
    cerbyspk = defaultdict(list)
    for spk, content in speakers.items():
        refs = [ref for ref, pred in content]
        preds = [pred for ref, pred in content]
        cerbyspk[spk] = cer(refs, preds)
         
    return cerbyspk

def cer_by_age(metainfo,cerbyspk):
    cerbyage = defaultdict(list)
    for spk, spk_cer in cerbyspk.items():
        age = int(metainfo[spk]["age"])
        age_group = (age // 10) * 10
        cerbyage[age_group].append(spk_cer)
    
    return cerbyage
            
        
def main():
    metainfo = meta_info(METAINFO)
    #　正解ラベルと推論を配列に入れる
    refs  = []
    preds = []
    speakers = defaultdict(list)
    with open(PRED_CSV, encoding="utf-8-sig", newline="") as f:
        for i in csv.DictReader(f):
            
            # CSCファイルから取り出す
            ref  = i["ref"]
            pred = i["pred"]
            
            # 数字表記をそろえる
            ref  = normalize_num(ref)
            pred = normalize_num(pred)
            
            #カナに変換する
            #ref  = to_kana(ref)
            #pred = to_kana(pred)
            
            # 正規化
            ref = normalize(ref)
            pred= normalize(pred)
            
            speakers[i["speaker_ID"]].append((ref,pred))
            #　配列に追加
            refs.append(ref)
            preds.append(pred)
    
    
    # スピーカーごとに集計
    cerbyspk = cer_by_spk(speakers)
    print("============================")
    for spk, spk_cer in sorted(cerbyspk.items()):
        print(f"spk:{spk} cer:{spk_cer}")
    
    # 年齢ごとに集計
    cerbyage = cer_by_age(metainfo,cerbyspk)
    print("============================")
    for age_group, age_cers in sorted(cerbyage.items()):
        print(f"age_group:{age_group} cer:{sum(age_cers) / len(age_cers)}")
    
    # CERの計算
    print("============================")      
    print(f"total_cer:{cer(refs, preds)}")

if __name__ == "__main__":
    main()