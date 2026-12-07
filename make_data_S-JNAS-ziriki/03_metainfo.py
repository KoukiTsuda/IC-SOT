from pathlib import Path
import csv

ORIGINAL_METAINFO_ROOT = "/home/tsuda/dataset/S-JNAS/S-JNAS Vol.1/DOCS/Personals_RECOG"
OUTPUT_CSV             = "out/metainfo.csv"


def make_metainfo(path):
    metainfo = {}
    # Path(METAINFO_ROOT).rglob("*.txt")でパスオブジェクトが返る
    for textfile_path in Path(path).rglob("*.txt"):
        with open(textfile_path, encoding="utf-8-sig", newline="") as f:
            content = []
            for line in f:
                content.append(line.rstrip("\r\n"))
            metainfo[content[0]] = {
                "age"   :content[4],
                "gender":content[5]
            }
    return metainfo

def main():
    
    metainfo = make_metainfo(ORIGINAL_METAINFO_ROOT)
    
    fileds = ["speaker_ID","age","gender"]
    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as out_f:
        w = csv.DictWriter(out_f, fieldnames=fileds)
        w.writeheader()
        
        for speaker_ID,content in sorted(metainfo.items()):
            w.writerow({
                    "speaker_ID": speaker_ID,
                    "age"       : content["age"],
                    "gender"    : content["gender"]
                })
    
    
    
if __name__ == "__main__":
    main()
