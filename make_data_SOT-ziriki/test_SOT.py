import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from datasets import load_dataset


BASE_MODEL     = "openai/whisper-medium"  # Whisper のモデル名
TRAINED_MODEL  = "/home/tsuda/M1_research/IC-SOT/make_data_SOT-ziriki/SOT-weight/checkpoint-48444"
TEST_CSV_ROOT  = "/home/tsuda/M1_research/IC-SOT/make_data_SOT-ziriki/dataset/out/SOT_label"  # テストCSVのあるフォルダ
EVAL_TMP       = "/home/tsuda/M1_research/IC-SOT/make_data_SOT-ziriki/eval_tmp_SOT"  # 一時ファイルの置き場
NORMALIZE_DIR  = "/home/tsuda/M1_research/IC-SOT/make_data_SOT-ziriki/dataset"  # テキスト正規化のファイル、句読点削除に使用
RESULT_CSV     = "test_predictions_timestamp_SOT_common_IC0B.csv"  # 推論結果の保存先

ts_dataset = load_dataset(
    "csv",
    #data_files={"test": f"{TEST_CSV_ROOT}/test.csv"},
    data_files={"test": f"{TEST_CSV_ROOT}/test_common_IC0B.csv"},
    keep_default_na=False,
)

# 不要なカラムを削除する
ts_dataset = ts_dataset.remove_columns(["conversationID", "groupID"])

# 30秒を超える音声は除く（学習時と同じ条件）
ts_dataset = ts_dataset.filter(lambda b: b["endTime"] - b["startTime"] <= 30.0)

# デバッグ用
DEBUG = os.environ.get("DEBUG", "0") == "1"
if DEBUG:
    ts_dataset["test"] = ts_dataset["test"].select(range(8))


# プロセッサー
from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperProcessor

feature_extractor = WhisperFeatureExtractor.from_pretrained(BASE_MODEL)
tokenizer = WhisperTokenizer.from_pretrained(BASE_MODEL, language="ja", task="transcribe")
processor = WhisperProcessor.from_pretrained(BASE_MODEL, language="ja", task="transcribe")


def load_segment(path, start, end, target_sr=16000):
    sr = sf.info(path).samplerate
    audio, _ = sf.read(path, start=int(start * sr), stop=int(end * sr))
    if audio.ndim == 2:          # 2ch は L/R がほぼ同じなので平均してモノラルにする
        audio = audio.mean(axis=1)
    if sr != target_sr:
        audio = resample_poly(audio, target_sr, sr)
    return audio


# 学習時と同じ特殊トークンの割り当て
SC_ID      = tokenizer.convert_tokens_to_ids("<|bo|>")   # 話者切り替わり
UNKNOWN_ID = tokenizer.convert_tokens_to_ids("<|haw|>")
SING_ID    = tokenizer.convert_tokens_to_ids("<|ln|>")
BEEP_ID    = tokenizer.convert_tokens_to_ids("<|ba|>")

SOT_ID  = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
LANG_ID = tokenizer.convert_tokens_to_ids("<|ja|>")
TASK_ID = tokenizer.convert_tokens_to_ids("<|transcribe|>")

TAG2ID = {"<unknown>": UNKNOWN_ID, "<sing>": SING_ID, "<beep>": BEEP_ID}
TAG_RE = re.compile("(" + "|".join(map(re.escape, TAG2ID)) + ")")


def encode_text(text):
    ids = []
    for part in TAG_RE.split(text):
        if not part:
            continue
        if part in TAG2ID:
            ids.append(TAG2ID[part])
        else:
            ids += tokenizer(part, add_special_tokens=False).input_ids
    return ids


def get_timestamp_token_id(seconds: float) -> int:
    rounded = round(seconds / 0.02) * 0.02
    rounded = max(0.0, min(30.0, rounded))
    return tokenizer.convert_tokens_to_ids(f"<|{rounded:.2f}|>")


# 学習時の prepare_dataset と同じ処理（1ch 入力）
def prepare_dataset(batch):
    audio = load_segment(batch["audio_path"], batch["startTime"], batch["endTime"])
    input_features = feature_extractor(audio, sampling_rate=16000).input_features[0]  # (80, 3000)
    batch["input_features"] = input_features.astype(np.float16)

    segs1 = json.loads(batch["IC1_segments"])
    segs2 = json.loads(batch["IC2_segments"])

    labels = [SOT_ID, LANG_ID, TASK_ID]
    for seg in segs1:
        labels += [get_timestamp_token_id(seg["start"])] + encode_text(seg["text"]) + [get_timestamp_token_id(seg["end"])]
    labels += [SC_ID]
    for seg in segs2:
        labels += [get_timestamp_token_id(seg["start"])] + encode_text(seg["text"]) + [get_timestamp_token_id(seg["end"])]
    labels += [tokenizer.eos_token_id]

    batch["labels"] = labels
    return batch


# map で消える前の元データを取っておく（結果CSVに音声パス等を残すため）
test_raw = ts_dataset["test"]

ts_dataset["test"] = ts_dataset["test"].map(
    prepare_dataset,
    remove_columns=ts_dataset["test"].column_names,
    num_proc=1,
    writer_batch_size=1,
)
max_len = max(len(l) for l in ts_dataset["test"]["labels"])
print("test 最大ラベル長:", max_len)
if max_len > 300:
    print("※ 300トークンを超える正解があります（generation_max_length=300 では出し切れません）")


# モデル（学習時と同じ SOTWhisper）
from transformers import WhisperForConditionalGeneration, GenerationMixin


class SOTWhisper(WhisperForConditionalGeneration):
    # Whisper のタイムスタンプ制約を外した generate（学習時と同じ）
    def generate(self, input_features=None, **kwargs):
        kwargs.pop("labels", None)
        prompt = torch.tensor([[SOT_ID, LANG_ID, TASK_ID]], device=input_features.device)
        prompt = prompt.repeat(input_features.size(0), 1)
        return GenerationMixin.generate(
            self, input_features=input_features, decoder_input_ids=prompt, **kwargs
        )


model = SOTWhisper.from_pretrained(TRAINED_MODEL)
model.generation_config.language = "ja"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None


# データコレーター
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor,
    decoder_start_token_id=model.config.decoder_start_token_id,
)


# 評価指標
import evaluate
sys.path.append(NORMALIZE_DIR)
from cejc_normalize import normalize

metric = evaluate.load("cer")
TS_BEGIN = tokenizer.convert_tokens_to_ids("<|0.00|>")


def ids_to_plain(ids_2d):
    """タイムスタンプ・特殊トークンを除き、正規化した文字列のリストにする"""
    a = ids_2d.copy()
    a[a == -100] = tokenizer.pad_token_id
    a[a >= TS_BEGIN] = tokenizer.pad_token_id
    return [normalize(s) for s in tokenizer.batch_decode(a, skip_special_tokens=True)]


def compute_metrics(pred):
    pred_str  = ids_to_plain(pred.predictions)
    label_str = ids_to_plain(pred.label_ids)
    return {"cer": 100 * metric.compute(predictions=pred_str, references=label_str)}


from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer

eval_args = Seq2SeqTrainingArguments(
    output_dir=EVAL_TMP,
    per_device_eval_batch_size=8,
    predict_with_generate=True,
    generation_max_length=300,
    fp16=True,
    remove_unused_columns=False,
    report_to=[],
)

trainer = Seq2SeqTrainer(
    args=eval_args,
    model=model,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
)

results = trainer.predict(ts_dataset["test"], metric_key_prefix="test")
print(results.metrics)   # test_cer が出る


# ===== 推論結果と正解を並べてCSVに保存 =====
pred_ids  = np.where(results.predictions == -100, tokenizer.pad_token_id, results.predictions)
label_ids = np.where(results.label_ids   == -100, tokenizer.pad_token_id, results.label_ids)


def to_text(ids):
    s = tokenizer.decode(ids, skip_special_tokens=False, decode_with_timestamps=True)
    for t in ["<|startoftranscript|>", "<|ja|>", "<|transcribe|>", "<|endoftext|>"]:
        s = s.replace(t, "")
    return s.replace("<|bo|>", " [SC] ")     \
            .replace("<|haw|>", "<unknown>") \
            .replace("<|ln|>", "<sing>")     \
            .replace("<|ba|>", "<beep>").strip()


# サンプルごとのCER（どの発話で誤っているか確認用）
pred_plain  = ids_to_plain(results.predictions)
label_plain = ids_to_plain(results.label_ids)

rows = []
for k in range(len(pred_ids)):
    cer_k = 100 * metric.compute(predictions=[pred_plain[k]], references=[label_plain[k]]) if label_plain[k] else np.nan
    rows.append({
        "idx":        k,
        "audio_path": test_raw[k]["audio_path"],
        "startTime":  test_raw[k]["startTime"],
        "endTime":    test_raw[k]["endTime"],
        "cer":        cer_k,
        "ref":        to_text(label_ids[k]),   # 正解
        "pred":       to_text(pred_ids[k]),    # 推論
    })

result_dir = os.path.dirname(RESULT_CSV)
if result_dir:
    os.makedirs(result_dir, exist_ok=True)

pd.DataFrame(rows).to_csv(RESULT_CSV, index=False, encoding="utf-8-sig")
print("saved:", RESULT_CSV)