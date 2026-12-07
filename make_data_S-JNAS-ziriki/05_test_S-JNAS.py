import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


from dataclasses import dataclass
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from datasets import load_dataset


BASE_MODEL     = "openai/whisper-medium"  # Whisper のモデル名
TEST_CSV       = "out/test.csv"  # テストCSVのあるフォルダ
EVAL_TMP       = "eval_tmp"  # 一時ファイルの置き場
RESULT_CSV     = "test_S-JNAS.csv"  # 推論結果の保存先


ts_dataset = load_dataset("csv",data_files={"test": TEST_CSV},keep_default_na=False)

# ↓ 追加：map で列が消える前に退避
meta = ts_dataset["test"].to_pandas()

# デバッグ用
DEBUG = os.environ.get("DEBUG", "0") == "1"
if DEBUG:
    ts_dataset["test"] = ts_dataset["test"].select(range(8))
    

# プロセッサー
from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperProcessor

feature_extractor = WhisperFeatureExtractor.from_pretrained(BASE_MODEL)
tokenizer = WhisperTokenizer.from_pretrained(BASE_MODEL, language="ja", task="transcribe")
processor = WhisperProcessor.from_pretrained(BASE_MODEL, language="ja", task="transcribe")


# 学習時の prepare_dataset と同じ処理（1ch 入力）
def prepare_dataset(batch):
    wav, sr = sf.read(batch["audio_path"], dtype="float32")
    if wav.ndim > 1: wav = wav.mean(axis=1)
    if sr != 16000: wav = resample_poly(wav, 16000, sr).astype(np.float32)
    input_features = feature_extractor(wav, sampling_rate=16000).input_features[0]  # (80, 3000)
    batch["input_features"] = input_features.astype(np.float16)

    batch["labels"] = tokenizer(batch["transcript"]).input_ids
    
    return batch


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


model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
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

metric = evaluate.load("cer")
TS_BEGIN = tokenizer.convert_tokens_to_ids("<|0.00|>")


def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    
    # replace -100 with the pad_token_id
    pred_ids[pred_ids == -100] = tokenizer.pad_token_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_ids

    # we do not want to group tokens when computing the metrics
    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    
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
label_ids = np.where(results.label_ids   == -100, tokenizer.pad_token_id, results.label_ids)
pred_ids  = np.where(results.predictions == -100, tokenizer.pad_token_id, results.predictions)

label_text = tokenizer.batch_decode(label_ids, skip_special_tokens=True)   # ID → 文字列
pred_text  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)

rows = []
for k in range(len(pred_ids)):
    rows.append({
        "idx":        k,
        "speaker_ID": meta.loc[k, "speaker_ID"],
        "ref":        label_text[k],   # 正解
        "pred":       pred_text[k],    # 推論
    })

pd.DataFrame(rows).to_csv(RESULT_CSV, index=False, encoding="utf-8-sig")
print("saved:", RESULT_CSV)