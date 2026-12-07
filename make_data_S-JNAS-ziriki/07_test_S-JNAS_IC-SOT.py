# S-JNAS (1ch) を 2ch 入力の IC-SOT モデルで評価する
#   CH1 : S-JNAS の音声
#   CH2 : CH1 と同じ長さの無音（全サンプル 0）
# 出力CSVは 06_CER_S-JNAS.py がそのまま読める形式（idx, speaker_ID, ref, pred）
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from datasets import load_dataset

# ===== 設定 =====
BASE_MODEL    = "openai/whisper-medium"
TRAINED_MODEL = "/home/tsuda/M1_research/IC-SOT/IC-SOT-weight/checkpoint-46416"  # 学習済み IC-SOT
TEST_CSV      = "out/test.csv"
EVAL_TMP      = "eval_tmp"
RESULT_CSV    = "test_S-JNAS_IC-SOT_特殊タグ抑制.csv"
BATCH_SIZE    = 8
NUM_WORKERS   = 4      # 音声読み込みを並列化（メモリが厳しければ 0）
# ================

ts_dataset = load_dataset("csv", data_files={"test": TEST_CSV}, keep_default_na=False)

DEBUG = os.environ.get("DEBUG", "0") == "1"
if DEBUG:
    ts_dataset["test"] = ts_dataset["test"].select(range(8))

meta = ts_dataset["test"].to_pandas()   # 結果CSVに speaker_ID / 正解文を書くため


# ===== プロセッサー =====
from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperProcessor

feature_extractor = WhisperFeatureExtractor.from_pretrained(BASE_MODEL)
tokenizer = WhisperTokenizer.from_pretrained(BASE_MODEL, language="ja", task="transcribe")
processor = WhisperProcessor.from_pretrained(BASE_MODEL, language="ja", task="transcribe")

# 学習時と同じ特殊トークン
SC_ID      = tokenizer.convert_tokens_to_ids("<|bo|>")
UNKNOWN_ID = tokenizer.convert_tokens_to_ids("<|haw|>")
SING_ID    = tokenizer.convert_tokens_to_ids("<|ln|>")
BEEP_ID    = tokenizer.convert_tokens_to_ids("<|ba|>")
SOT_ID     = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
LANG_ID    = tokenizer.convert_tokens_to_ids("<|ja|>")
TASK_ID    = tokenizer.convert_tokens_to_ids("<|transcribe|>")
TS_BEGIN   = tokenizer.convert_tokens_to_ids("<|0.00|>")


def load_audio(path, target_sr=16000):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        audio = resample_poly(audio, target_sr, sr).astype(np.float32)
    return audio


def get_timestamp_token_id(seconds):
    rounded = max(0.0, min(30.0, round(seconds / 0.02) * 0.02))
    return tokenizer.convert_tokens_to_ids(f"<|{rounded:.2f}|>")


# ===== データコレーター =====
# 特徴量 (160, 3000) を事前に map で全件保存すると 2万件で ~20GB になるため、
# ミニバッチを作るタイミングで音声を読み込んで特徴量を計算する
@dataclass
class SJNASTwoChannelCollator:
    processor: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        mels, label_list = [], []
        for f in features:
            ch1_audio = load_audio(f["audio_path"])
            #ch2_audio = np.zeros_like(ch1_audio)          # ★ CH1 と同じ長さの無音
            ch2_audio = ch1_audio * 10 ** (-25 / 20)

            ch1_mel = feature_extractor(ch1_audio, sampling_rate=16000).input_features[0]  # (80, 3000)
            ch2_mel = feature_extractor(ch2_audio, sampling_rate=16000).input_features[0]  # (80, 3000)
            mels.append(np.concatenate([ch1_mel, ch2_mel], axis=0))                      # (160, 3000)

            # 参考用の正解ラベル（学習時と同じ形式: 話者1 → SC → 話者2(なし) → EOS）
            # ※ CER は CSV 出力後に 06 で計算するので、これは loss 計算用
            dur = len(ch1_audio) / 16000
            ids = tokenizer(f["transcript"], add_special_tokens=False).input_ids
            labels = [LANG_ID, TASK_ID, get_timestamp_token_id(0.0)] + ids + \
                     [get_timestamp_token_id(dur), SC_ID, tokenizer.eos_token_id]
            label_list.append(labels)

        batch = {"input_features": torch.tensor(np.stack(mels), dtype=torch.float32)}
        max_len = max(len(l) for l in label_list)
        batch["labels"] = torch.tensor(
            [l + [-100] * (max_len - len(l)) for l in label_list], dtype=torch.long
        )
        return batch


# ===== モデル（学習時と同じ TwoChannelWhisper） =====
from transformers import WhisperForConditionalGeneration, GenerationMixin


class TwoChannelWhisper(WhisperForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        self.fusion = torch.nn.Conv1d(160, 80, kernel_size=1)

    def forward(self, input_features=None, **kwargs):
        if input_features is not None:
            input_features = self.fusion(input_features)
        return super().forward(input_features=input_features, **kwargs)

    def generate(self, input_features=None, **kwargs):
        kwargs.pop("labels", None)
        input_features = self.fusion(input_features)
        prompt = torch.tensor([[SOT_ID, LANG_ID, TASK_ID]], device=input_features.device)
        prompt = prompt.repeat(input_features.size(0), 1)
        return GenerationMixin.generate(
            self, input_features=input_features, decoder_input_ids=prompt, **kwargs
        )


model = TwoChannelWhisper.from_pretrained(TRAINED_MODEL)
model.generation_config.language = "ja"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None

# ===== 特殊タグの抑制 =====
# SUPPRESS_TAGS="sing,unknown" のように指定（空なら抑制なし）
SUPPRESS_TAGS = os.environ.get("SUPPRESS_TAGS", "sing,unknown")
TAG2ID = {"sing": SING_ID, "unknown": UNKNOWN_ID, "beep": BEEP_ID}
extra = [TAG2ID[t] for t in SUPPRESS_TAGS.split(",") if t]

# Whisper既定の抑制リスト（記号類）を消さないように追記する
base = list(model.generation_config.suppress_tokens or [])
model.generation_config.suppress_tokens = sorted(set(base + extra))
print("suppress:", SUPPRESS_TAGS, "->", extra)


# ===== 推論 =====
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer

eval_args = Seq2SeqTrainingArguments(
    output_dir=EVAL_TMP,
    per_device_eval_batch_size=BATCH_SIZE,
    predict_with_generate=True,
    generation_max_length=300,
    fp16=True,
    remove_unused_columns=False,      # audio_path / transcript をコレーターに渡すため必須
    dataloader_num_workers=NUM_WORKERS,
    report_to=[],
)

trainer = Seq2SeqTrainer(
    args=eval_args,
    model=model,
    data_collator=SJNASTwoChannelCollator(processor=processor),
    processing_class=processor.feature_extractor,
)

results = trainer.predict(ts_dataset["test"], metric_key_prefix="test")
print(results.metrics)


# ===== 出力の整形 =====
TAG_TEXT = {UNKNOWN_ID: "<unknown>", SING_ID: "<sing>", BEEP_ID: "<beep>"}


def ids_to_text(ids, keep_tags=False):
    """タイムスタンプ・特殊トークンを除いた文字列にする"""
    out, buf = [], []
    for i in ids:
        if i in TAG_TEXT:
            out.append(tokenizer.decode(buf, skip_special_tokens=True)); buf = []
            if keep_tags:
                out.append(TAG_TEXT[i])
        elif i < TS_BEGIN:
            buf.append(i)
    out.append(tokenizer.decode(buf, skip_special_tokens=True))
    return "".join(out).strip()


def raw_text(ids):
    """タイムスタンプ付きの生出力（確認用）"""
    s = tokenizer.decode(ids, skip_special_tokens=False, decode_with_timestamps=True)
    for t in ["<|startoftranscript|>", "<|ja|>", "<|transcribe|>", "<|endoftext|>"]:
        s = s.replace(t, "")
    return s.replace("<|bo|>", " [SC] ").replace("<|haw|>", "<unknown>") \
            .replace("<|ln|>", "<sing>").replace("<|ba|>", "<beep>").strip()


pred_ids = np.where(results.predictions == -100, tokenizer.pad_token_id, results.predictions)

rows = []
for k in range(len(pred_ids)):
    ids = [int(i) for i in pred_ids[k] if i != tokenizer.pad_token_id]
    # SC で CH1 側 / CH2 側に分割
    if SC_ID in ids:
        p = ids.index(SC_ID)
        ch1_ids, ch2_ids = ids[:p], ids[p + 1:]
    else:
        ch1_ids, ch2_ids = ids, []
    pred_ch1 = ids_to_text(ch1_ids)
    pred_ch2 = ids_to_text(ch2_ids)   # 無音チャンネルなので本来は空になるはず

    rows.append({
        "idx":        k,
        "speaker_ID": meta.loc[k, "speaker_ID"],
        "conversationID": meta.loc[k, "conversationID"],
        "ref":        meta.loc[k, "transcript"],   # 正解
        "pred":       pred_ch1 + pred_ch2,         # CER 用（CH2 側の湧き出しも挿入誤りとして数える）
        "pred_ch1":   pred_ch1,
        "pred_ch2":   pred_ch2,
        "has_SC":     SC_ID in ids,
        "pred_raw":   raw_text(ids),
    })

df = pd.DataFrame(rows)
df.to_csv(RESULT_CSV, index=False, encoding="utf-8-sig")
print("saved:", RESULT_CSV)
print(f"SC を出力した割合: {df['has_SC'].mean() * 100:.1f}%")
print(f"CH2 側に何か出力した件数: {(df['pred_ch2'] != '').sum()} / {len(df)}")
