import csv
import re
import sys
import unicodedata
import fugashi
from collections import defaultdict

tagger = fugashi.Tagger()

# ===== 設定 =====
PRED_CSV      = "/home/tsuda/M1_research/IC-SOT/result/test_predictions_timestamp_large-v3.csv"
TEST_CSV      = "/home/tsuda/M1_research/IC-SOT/make_data_IC/out/1and2spk_timestamp/test.csv"
NORMALIZE_DIR = "/home/tsuda/M1_research/IC-SOT/make_data_IC"   # cejc_normalize.py のあるフォルダ
MAX_DURATION  = 30.0                     # テスト用プログラムの filter と同じ値にする
#OUT_GROUP_CSV = "result/test_cer_per_group.csv"
#OUT_FILE_CSV  = "result/test_cer_per_file.csv"
# ================

sys.path.append(NORMALIZE_DIR)
from cejc_normalize import normalize

# <|0.00|> などのタイムスタンプトークン
TIMESTAMP_RE = re.compile(r"<\|\d+\.\d+\|>")


# 【変更】[SC] を含まない「1話者分の文字列」だけをカナに変換する関数
def to_kana(text):
    text = unicodedata.normalize("NFKC", text)   # 全角/半角をそろえる
    text = normalize(text)                       # 記号・空白を除去
    out = []
    for w in tagger(text):                       # 単語に分割
        k = w.feature.kana                       # 各単語の読み（カタカナ）
        out.append(k if k else w.surface)        # 辞書にない語（タグの私用領域文字など）は表記のまま
    return "".join(out)


# 【変更】正規化 → [SC] で分割 → 部分ごとにカナ化 → [SC] で結合
def to_eval_text(s):
    s = TIMESTAMP_RE.sub("", s)                  # 1. タイムスタンプを消す
    s = s.replace("<unknown>", "\uE000") \
         .replace("<sing>", "\uE001")    \
         .replace("<beep>", "\uE002")            # 2. タグを私用領域の1文字に退避（カナ化で崩れないように）
    parts = s.split("[SC]")                      # 3. [SC] で分割（[SC] 自体はカナ化に通さない）
    parts = [to_kana(p) for p in parts]          # 4. 部分ごとにカナ化
    return "[SC]".join(parts)                    # 5. [SC] を戻す


# 編集距離（レーベンシュタイン距離）を計算する関数
# prev[j] = ref の最初の i-1 文字を pred の最初の j 文字に変える最小コスト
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


# 【変更】ゼロ除算を避けて誤り率を表示する補助関数
def print_rate(label, errors, ref_len):
    if ref_len == 0:
        print(f"{label}: 正解文字なし（計算できません）")
        return
    rate = 100 * errors / ref_len
    print(f"{label}: {rate:.2f}%  (誤り {errors} / 正解 {ref_len} 文字)")


# CER出力
def cer(refs, preds):
    total_ref_len = 0
    total_errors = 0

    for ref, pred in zip(refs, preds):
        # [SC]の削除
        ref  = ref.replace("[SC]", "")
        pred = pred.replace("[SC]", "")

        # 正解ラベルの文字数の合計
        total_ref_len += len(ref)
        # 編集距離の合計
        total_errors  += edit_distance(ref, pred)

    print_rate("CER   ", total_errors, total_ref_len)


# SA-CER出力
def sa_cer(refs, preds):
    total_ref_len = 0
    total_errors = 0

    for ref, pred in zip(refs, preds):
        # [SC]で分割
        ref_ch1, _, ref_ch2   = ref.partition("[SC]")
        pred_ch1, _, pred_ch2 = pred.partition("[SC]")
        # 【変更】予測に [SC] が2つ以上出た場合は、2つ目以降を消す
        pred_ch2 = pred_ch2.replace("[SC]", "")

        # 正解ラベルの文字数の合計
        total_ref_len += len(ref_ch1) + len(ref_ch2)
        # 編集距離の合計
        total_errors  += edit_distance(ref_ch1, pred_ch1) + edit_distance(ref_ch2, pred_ch2)

    print_rate("SA-CER", total_errors, total_ref_len)


# チャンネルごとのCER出力
def cer_per_side(refs, preds):
    """[SC] の前（話者1）と後（話者2）で別々に CER を計算する"""
    ref_len = {"ch1": 0, "ch2": 0}
    errors  = {"ch1": 0, "ch2": 0}

    for ref, pred in zip(refs, preds):
        # [SC]で分割（2つ目以降の [SC] は消す）
        ref_ch1, _, ref_ch2   = ref.partition("[SC]")
        pred_ch1, _, pred_ch2 = pred.partition("[SC]")
        pred_ch2 = pred_ch2.replace("[SC]", "")

        ref_len["ch1"] += len(ref_ch1)
        ref_len["ch2"] += len(ref_ch2)
        errors["ch1"]  += edit_distance(ref_ch1, pred_ch1)
        errors["ch2"]  += edit_distance(ref_ch2, pred_ch2)

    print("=== チャンネルごとのCER ===")
    for side in ("ch1", "ch2"):
        print_rate(f"{side} CER", errors[side], ref_len[side])


# 複数話者のみのデータを使って実験
def multi_only(refs, preds):
    multi_refs  = []
    multi_preds = []
    for ref, pred in zip(refs, preds):
        # [SC]で分割
        ref_ch1, _, ref_ch2 = ref.partition("[SC]")

        if ref_ch1 and ref_ch2:
            multi_refs.append(ref)
            multi_preds.append(pred)

    print(f"=== 複数話者のみ ({len(multi_refs)} 件) ===")
    cer(multi_refs, multi_preds)
    sa_cer(multi_refs, multi_preds)


def main():
    # 正解ラベルと推論を配列に入れる
    refs  = []
    preds = []
    with open(PRED_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            # 【変更】to_kana は to_eval_text の中で呼ぶので、ここでは to_eval_text だけ
            ref  = to_eval_text(row["ref"])
            pred = to_eval_text(row["pred"])

            refs.append(ref)
            preds.append(pred)

    # 【変更】確認用：[SC] が残っているか最初の数件を表示
    print("=== サンプル（先頭3件） ===")
    for r, p in list(zip(refs, preds))[:3]:
        print("ref :", r)
        print("pred:", p)
    n_sc = sum("[SC]" in r for r in refs)
    print(f"[SC] を含む ref: {n_sc} / {len(refs)} 件\n")

    # CERの計算
    cer(refs, preds)
    # SA-CERの計算
    sa_cer(refs, preds)

    # 追加実験
    # [SC]の前後で誤り率が違うのか分析するため、チャンネルごとにCER出力
    cer_per_side(refs, preds)
    # 複数話者のみのデータを使って実験
    multi_only(refs, preds)


if __name__ == "__main__":
    main()