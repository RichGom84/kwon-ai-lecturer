#!/usr/bin/env python3
"""Offline Korean TTS: espeak-ng phonemizer + mimic3 KSS VITS model (ONNX).

Usage: python3 make_tts.py <model_dir> <script.txt> <out.wav>
model_dir must contain generator.onnx and phonemes.txt from
MycroftAI/mimic3-voices voices/ko_KO/kss_low.
"""
import re
import subprocess
import sys
import unicodedata
import wave

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 22050
SCALES = np.array([0.667, 1.0, 0.8], dtype=np.float32)  # noise, length, noise_w
SENTENCE_GAP_SEC = 0.5
TRIM_DB = -45.0

# Readings for units/symbols espeak-ng's Korean voice does not verbalise well.
PRE_REPLACE = [
    ("100%", "백 퍼센트"),
    ("1cm", "일 센티미터"),
    ("1억 3천만", "일억 삼천만"),
    ("400톤", "사백 톤"),
    ("30년", "삼십 년"),
    ("20년", "이십 년"),
    ("1위", "일 위"),
]


def load_tokens(path):
    tok = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ", 1)
            if len(parts) == 2:
                tok[parts[1]] = int(parts[0])
    return tok


def espeak_ipa(text):
    out = subprocess.run(
        ["espeak-ng", "-v", "ko", "-q", "--ipa"],
        input=text, capture_output=True, text=True, check=True,
    ).stdout
    return out.replace("\n", " ").split()


def clause_to_ids(words, tok, ids, skipped):
    first = True
    for w in words:
        if not first:
            ids += [tok["#"], tok["_"]]
        first = False
        for ch in unicodedata.normalize("NFD", w):
            if ch in tok:
                ids += [tok[ch], tok["_"]]
            elif ch not in ("‍", "͡", "̯"):
                skipped.add(ch)


def sentence_to_ids(sentence, tok, skipped):
    ids = [tok["^"], tok["_"]]
    # keep clause punctuation as its own token
    for piece in re.split(r"([,.])", sentence):
        piece = piece.strip()
        if not piece:
            continue
        if piece in (",", "."):
            ids += [tok[piece], tok["_"]]
        else:
            clause_to_ids(espeak_ipa(piece), tok, ids, skipped)
    ids.append(tok["$"])
    return ids


def trim_silence(audio, keep_sec=0.08):
    """Trim leading/trailing near-silence so sentence gaps stay consistent."""
    thresh = 10 ** (TRIM_DB / 20)
    loud = np.flatnonzero(np.abs(audio) > thresh)
    if loud.size == 0:
        return audio
    keep = int(SAMPLE_RATE * keep_sec)
    return audio[max(0, loud[0] - keep): min(len(audio), loud[-1] + keep)]


def main(model_dir, script_path, out_path):
    tok = load_tokens(f"{model_dir}/phonemes.txt")
    sess = ort.InferenceSession(f"{model_dir}/generator.onnx")

    text = open(script_path, encoding="utf-8").read().strip()
    for a, b in PRE_REPLACE:
        text = text.replace(a, b)
    text = text.replace("'", "")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

    skipped = set()
    gap = np.zeros(int(SAMPLE_RATE * SENTENCE_GAP_SEC), dtype=np.float32)
    chunks = []
    for s in sentences:
        ids = sentence_to_ids(s, tok, skipped)
        audio = sess.run(
            None,
            {
                "input": np.array([ids], dtype=np.int64),
                "input_lengths": np.array([len(ids)], dtype=np.int64),
                "scales": SCALES,
            },
        )[0].reshape(-1).astype(np.float32)
        audio = trim_silence(audio)
        chunks += [audio, gap]
        print(f"{len(ids):4d} tokens -> {len(audio)/SAMPLE_RATE:5.1f}s | {s[:40]}")

    pcm = np.concatenate(chunks)
    pcm = pcm / max(1e-6, np.abs(pcm).max()) * 0.9
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())
    print(f"wrote {out_path}: {len(pcm)/SAMPLE_RATE:.1f}s")
    if skipped:
        print("skipped codepoints:", [(c, hex(ord(c))) for c in sorted(skipped)])


if __name__ == "__main__":
    main(*sys.argv[1:4])
