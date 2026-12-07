#!/usr/bin/env python3
"""
luu_list.csv に含まれる会話について、話者ごとの IC レコーダ音声(ICxx.wav)のパスを CSV にまとめる。
会話IDとセッションIDの対応は CEJC の conversation.csv から取得する。

対象:
  {会話ID}_IC01.wav, {会話ID}_IC02.wav, ... (IC + 数字 2 桁)
対象外:
  IC0A / IC0B  … 話者個人ではない 2ch の録音
  ICxxef.wav   … 一部の会話にだけある別バージョン(通常版と同じ長さ)
  読めない wav … 0 バイト等(7z の展開失敗。check_cejc.py で確認できる)

形式の注意:
  ほとんどは 16kHz モノラルだが、44.1kHz / 2ch のファイルもある(2ch は L/R がほぼ同一)。
  ここでは変換せず samplerate / channels を記録するだけにし、切り出し時にモノラル化・16kHz 化する。

出力(1 行 = 1 会話 × 1 IC):
  conversationID  会話ID (例: K003_002a)
  ic              IC 番号 (例: IC01)。luu.csv の speakerID の先頭 4 文字と対応する
  audio_path      wav のパス

使い方:
  下の設定値を書き換えてから  python audio_list.py  で実行する。
"""
import csv
import glob
import os

import soundfile as sf


# ===== 設定 =====
CEJC_ROOT = "/home/tsuda/dataset/CEJC"
LUU_LIST_CSV = "out/luu_list.csv"     # 発話一覧(luu_list.py で作成)
OUTPUT_CSV = "out/audio_list.csv"     # 出力先
# ================

DATA_DIR = os.path.join(CEJC_ROOT, "Version1.0", "data")
CONVERSATION_META = os.path.join(CEJC_ROOT, "metaInfo", "結合用", "conversation.csv")


def read_conversation_ids(path):
    """集約 luu_list.csv から会話IDの集合を返す。"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["conversationID"] for r in csv.DictReader(f)}


def main():
    conversation_ids = read_conversation_ids(LUU_LIST_CSV)

    rows = []
    with open(CONVERSATION_META, encoding="cp932", newline="") as f:
        for meta in csv.DictReader(f):
            conv_id = meta["会話ID"]
            if conv_id not in conversation_ids:
                continue

            session_id = meta["セッションID"]
            conv_dir = os.path.join(DATA_DIR, session_id[:4], session_id)
            wavs = sorted(glob.glob(os.path.join(conv_dir, f"{conv_id}_IC[0-9][0-9].wav")))

            found = 0
            for wav in wavs:
                RecorderID = os.path.basename(wav).removeprefix(f"{conv_id}_").removesuffix(".wav")
                try:
                    sf.info(wav)
                except sf.LibsndfileError:
                    print(f"[警告] 読めない wav(スキップ): {wav}")
                    continue
                rows.append({"conversationID": conv_id, "RecorderID": RecorderID, "audio_path": wav})
                found += 1

            if found == 0:
                print(f"[警告] IC 音声がありません: {conv_id}")

    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)
    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["conversationID", "RecorderID", "audio_path"])
        w.writeheader()
        w.writerows(rows)

    n_conv = len({r["conversationID"] for r in rows})
    print(f"{n_conv} 会話 / {len(rows)} ファイル → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
