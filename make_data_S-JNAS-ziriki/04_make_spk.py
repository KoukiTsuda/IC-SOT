import csv
import soundfile as sf

# ===== 設定 =====
AUDIO_LIST_CSV = "out/audio_list.csv"
LABEL_LIST_CSV = "out/label_list.csv"
TEST_CSV       = "out/test.csv"
MAX_DURATION   = 30.0   
# ================

def read_audio_data(path):
    audio = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            audio[(r["speaker_ID"],r["conversationID"])] = r["audio_path"]
    return audio

def read_label_data(path):
    label = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            label[(r["speaker_ID"],r["conversationID"])] = r["transcript"]
    return label
    

def main():
    audio_data = read_audio_data(AUDIO_LIST_CSV)
    label_data = read_label_data(LABEL_LIST_CSV)
    
    fields = ["speaker_ID","conversationID","transcript","audio_path"]
    with open(TEST_CSV, "w", encoding="utf-8-sig", newline="") as out_f:
        w = csv.DictWriter(out_f, fieldnames=fields)
        w.writeheader()
        
        missing_audio = 0
        too_long = 0
        for speaker_ID, conversationID in sorted(label_data):
            key = (speaker_ID, conversationID)
            audio_path = audio_data.get(key)
            transcript = label_data.get(key)

            if audio_path is None:
                missing_audio += 1
                continue
            
            # 30秒以上の音声除外
            duration = sf.info(audio_path).duration   # 秒
            if duration > MAX_DURATION:
                too_long += 1
                continue

            w.writerow({
                "speaker_ID": speaker_ID,
                "conversationID": conversationID,
                "transcript": transcript,
                "audio_path": audio_path,
            })
        print(f"音声が見つからず除外した件数: {missing_audio}")
        print(f"{MAX_DURATION}秒を超えて除外した件数: {too_long}")
    
if __name__ == "__main__":
    main()
