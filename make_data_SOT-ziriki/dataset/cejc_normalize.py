#!/usr/bin/env python3
"""out/labels.csv の転記テキストを正規化し、out/normalized.csv に出力する。"""
import csv
import os
import re
import sys

# ===== 設定 =====
INPUT_CSV = "out/labels.csv"
OUTPUT_CSV = "out/normalized.csv"
INPUT_ENCODING = "utf-8-sig"
DROP_EMPTY = True
# ================

UNKNOWN, SING, BEEP = "<unknown>", "<sing>", "<beep>"
SPECIAL_TOKENS = [UNKNOWN, SING, BEEP]

PUNCTUATION_RE = re.compile(r'[、。,.．!?！？…‥";:；「」『』（）()［］\[\]{}<>＜＞／/]')
WHITESPACE_RE = re.compile(r"\s+")
INNER_TAG_RE = re.compile(r"\(([A-Z]|[\d.]*)(?: ([^()]*))?\)")
ANGLE_RE = re.compile(r"＜[^＞]*＞|<[^>]*>")
SHARP = "＃"

_PROTECT = {token: chr(0xE000 + i) for i, token in enumerate(SPECIAL_TOKENS)}
_RESTORE = {value: key for key, value in _PROTECT.items()}


def _apply_tag(tag, content, warn):
    """一番内側のタグ1個を規則に従って置き換える。"""
    if re.fullmatch(r"[\d.]*", tag):
        return ""
    if tag in "DFIB":
        return ""
    if tag in "TCM":
        return content
    if tag == "L":
        return UNKNOWN if SHARP in content else content
    if tag == "S":
        return SING
    if tag == "R":
        return BEEP
    if tag in "XO":
        return UNKNOWN if SHARP in content else content
    if tag == "U":
        candidates = content.split("/")
        chosen = next((candidate for candidate in candidates if candidate.strip()), "")
        return UNKNOWN if SHARP in chosen else chosen
    if tag in "WKYG":
        parts = content.split("|")
        if len(parts) != 2:
            warn(f"({tag} ..) の | が 1 個ではない: {content}")
            return content
        return parts[0] if tag == "G" else parts[1]
    warn(f"未定義のタグ ({tag} ..)")
    return content


def strip_tags(text, warn=lambda message: None):
    """転記タグを処理する。句読点と空白は残す。"""
    text = text.split("@", 1)[0]
    text = ANGLE_RE.sub("", text)
    while True:
        match = INNER_TAG_RE.search(text)
        if not match:
            break
        replacement = _apply_tag(match.group(1), match.group(2) or "", warn)
        text = text[:match.start()] + replacement + text[match.end():]
    if "(" in text or ")" in text:
        warn(f"括弧の対応が取れていない: {text}")
    return text.replace(":", "").replace("%", "").replace("+", "")


def normalize(text):
    """句読点と空白を削除する。特殊トークンは保持する。"""
    for token, placeholder in _PROTECT.items():
        text = text.replace(token, placeholder)
    text = PUNCTUATION_RE.sub("", text)
    text = WHITESPACE_RE.sub("", text)
    for placeholder, token in _RESTORE.items():
        text = text.replace(placeholder, token)
    return text


def convert(text, warn=lambda message: None):
    """学習用テキストに変換する。空白を削除し、句読点は残す。"""
    return WHITESPACE_RE.sub("", strip_tags(text, warn))


def process_csv(input_csv, output_csv):
    """CSVを正規化し、(入力発話数, 出力発話数, 警告数) を返す。"""
    fields = ["conversationID", "groupID", "luuID", "startTime", "endTime", "speakerID", "text"]
    n_in = n_out = n_warn = 0
    with open(input_csv, encoding=INPUT_ENCODING, newline="") as source, \
         open(output_csv, "w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for row in csv.DictReader(source):
            n_in += 1

            def warn(message, row=row):
                nonlocal n_warn
                n_warn += 1
                print(
                    f"[警告] {row['conversationID']}:{row['luuID']} {message}",
                    file=sys.stderr,
                )

            text = convert(row["text"], warn)
            if DROP_EMPTY and not normalize(text):
                continue
            writer.writerow({
                "luuID": row["luuID"],
                "conversationID": row["conversationID"],
                "groupID": row["groupID"],
                "speakerID": row["speakerID"],
                "startTime": row["startTime"],
                "endTime": row["endTime"],
                "text": text,
            })
            n_out += 1
    return n_in, n_out, n_warn


def main():
    if not os.path.isfile(INPUT_CSV):
        sys.exit(f"入力 CSV が見つかりません: {INPUT_CSV}")

    n_in, n_out, n_warn = process_csv(INPUT_CSV, OUTPUT_CSV)
    print(
        f"入力 {n_in} 発話 → 出力 {n_out} 発話 "
        f"(記号のみで除外 {n_in - n_out}, 警告 {n_warn}) → {OUTPUT_CSV}"
    )


if __name__ == "__main__":
    main()
