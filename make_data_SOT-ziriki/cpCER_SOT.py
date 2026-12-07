import csv
import re
import sys
from itertools import permutations

# ===== 設定 =====
PRED_CSV      = "/home/tsuda/M1_research/IC-SOT/make_data_SOT-ziriki/test_predictions_timestamp_SOT_common_IC0A.csv"
NORMALIZE_DIR = "/home/tsuda/M1_research/IC-SOT/make_data_SOT-ziriki/dataset"   # cejc_normalize.py のあるフォルダ
NUM_SPK       = 2                                                       # 話者数（SOT の出力ストリーム数）
# ================

sys.path.append(NORMALIZE_DIR)
from cejc_normalize import normalize

# <|0.00|> などのタイムスタンプトークン
TIMESTAMP_RE = re.compile(r"<\|\d+\.\d+\|>")
SC = "[SC]"


# 正規化を行う関数
def to_eval_text(s):
    s = TIMESTAMP_RE.sub("", s).replace(SC, "")    # 先にタイムスタンプを消す　[SC]は残す
    s = normalize(s)                                     # 句読点・空白を消す（タグは残る）
    s = s.replace("<unknown>", "") \
         .replace("<sing>", "")    \
         .replace("<beep>", "")    \
         .replace("", SC)                          # タグを私用領域の文字に割り当てる
    return s


# [SC] で話者ごとに分割し、必ず NUM_SPK 個のリストにする
#   [SC] が足りない → 空文字で埋める
#   [SC] が多すぎる → 余った部分は最後の話者にまとめる（"[SC]" の4文字は誤りに数えない）
def split_speakers(s):
    parts = s.split(SC)
    if len(parts) < NUM_SPK:
        parts += [""] * (NUM_SPK - len(parts))
    elif len(parts) > NUM_SPK:
        parts = parts[:NUM_SPK - 1] + ["".join(parts[NUM_SPK - 1:])]
    return parts


# 編集距離（置換・脱落・挿入をすべて 1 と数える）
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


# 1サンプルの cpCER 用の誤り数を求める
#   推論の話者の並びをすべて試し、誤りが最小になる組み合わせを採用する
#   戻り値: (最小誤り数, 採用した並び, 話者ごとの誤り数)
def best_permutation(ref_spk, pred_spk):
    best = None
    for perm in permutations(range(NUM_SPK)):
        errs = [edit_distance(ref_spk[k], pred_spk[perm[k]]) for k in range(NUM_SPK)]
        if best is None or sum(errs) < best[0]:
            best = (sum(errs), perm, errs)
    return best


# CER出力（[SC] を消して1本の文字列として比較）
def cer(refs, preds, label="CER"):
    total_ref_len = 0
    total_errors = 0
    for ref, pred in zip(refs, preds):
        ref  = ref.replace(SC, "")
        pred = pred.replace(SC, "")
        total_ref_len += len(ref)
        total_errors  += edit_distance(ref, pred)
    print(f"{label:<7}: {100 * total_errors / total_ref_len:.2f}%  (誤り {total_errors} / 正解 {total_ref_len} 文字)")


# cpCER出力（話者ごとに比較し、話者の並びは最も誤りが少ないものを採用）
def cp_cer(refs, preds):
    total_ref_len = 0
    total_errors  = 0
    n_swapped     = 0      # 並びを入れ替えたほうが良かったサンプル数
    ref_len = [0] * NUM_SPK
    errors  = [0] * NUM_SPK
    identity = tuple(range(NUM_SPK))

    for ref, pred in zip(refs, preds):
        ref_spk  = split_speakers(ref)
        pred_spk = split_speakers(pred)

        err, perm, errs = best_permutation(ref_spk, pred_spk)

        total_ref_len += sum(len(r) for r in ref_spk)
        total_errors  += err
        n_swapped     += (perm != identity)
        for k in range(NUM_SPK):
            ref_len[k] += len(ref_spk[k])
            errors[k]  += errs[k]

    print(f"cpCER  : {100 * total_errors / total_ref_len:.2f}%  (誤り {total_errors} / 正解 {total_ref_len} 文字)")
    print(f"話者の並びを入れ替えたサンプル: {n_swapped} / {len(refs)} 件")
    print("--- 話者ごとの CER（cpCER で採用した並び） ---")
    for k in range(NUM_SPK):
        if ref_len[k]:
            print(f"spk{k + 1} CER: {100 * errors[k] / ref_len[k]:.2f}%  (誤り {errors[k]} / 正解 {ref_len[k]} 文字)")

# 1話者のみ / 複数話者のみに分けて計算
def by_num_speakers(refs, preds):
    groups = {"1話者のみ": ([], []), "複数話者のみ": ([], [])}
    for ref, pred in zip(refs, preds):
        n = sum(1 for r in split_speakers(ref) if r)
        key = "複数話者のみ" if n >= 2 else "1話者のみ"
        groups[key][0].append(ref)
        groups[key][1].append(pred)

    for name, (r, p) in groups.items():
        if not r:
            continue
        print(f"\n=== {name} ({len(r)} 件) ===")
        cer(r, p)
        cp_cer(r, p)


def main():
    refs  = []
    preds = []
    with open(PRED_CSV, encoding="utf-8-sig", newline="") as f:
        lines = (line for line in f if line.strip())   # 空行（先頭の空行など）を読み飛ばす
        for row in csv.DictReader(lines):
            refs.append(to_eval_text(row["ref"]))
            preds.append(to_eval_text(row["pred"]))

    print(f"=== 全体 ({len(refs)} 件) ===")
    cer(refs, preds)
    cp_cer(refs, preds)

    by_num_speakers(refs, preds)


if __name__ == "__main__":
    main()
