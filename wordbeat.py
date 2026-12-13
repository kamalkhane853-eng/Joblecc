#!/usr/bin/env python3
"""wordbeat — word-level timestamps from narration audio, for animation sync.

Runs a Parakeet transducer model (via sherpa-onnx) over a 16 kHz mono WAV
voiceover and writes a JSON list of every spoken word with its start time:

    [{"word": "your", "start": 0.0}, {"word": "phone", "start": 0.4}, ...]

Animators and explainer-video pipelines use this to trigger a visual beat
exactly on the word that names it ("on 'steals', the arm grabs the orb")
instead of guessing timings by ear.

Usage:
    python3 wordbeat.py voice16k.wav --model-dir ./parakeet-model -o words.json
    python3 wordbeat.py voice16k.wav --model-dir ./parakeet-model \
        --script script.txt          # also report script-word coverage

The model directory must contain the sherpa-onnx Parakeet transducer files:
encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt
(e.g. sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8).

Convert any voiceover to the required format with ffmpeg:
    ffmpeg -i voice.mp3 -ar 16000 -ac 1 voice16k.wav
"""

import argparse
import json
import os
import re
import sys
import wave


def load_wav_16k_mono(path):
    """Read a 16 kHz mono 16-bit WAV file into a float32 numpy array."""
    import numpy as np

    with wave.open(path, "rb") as w:
        sr, n, ch, width = (
            w.getframerate(),
            w.getnframes(),
            w.getnchannels(),
            w.getsampwidth(),
        )
        raw = w.readframes(n)
    if sr != 16000 or ch != 1 or width != 2:
        sys.exit(
            f"error: {path} is {sr} Hz, {ch} channel(s), {width * 8}-bit; "
            "wordbeat needs 16000 Hz mono 16-bit.\n"
            f"Convert it with:  ffmpeg -i {path} -ar 16000 -ac 1 voice16k.wav"
        )
    return sr, np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def recognize(model_dir, sr, samples, num_threads=2):
    """Run the Parakeet transducer; return (text, tokens, timestamps)."""
    import sherpa_onnx

    needed = ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]
    missing = [f for f in needed if not os.path.isfile(os.path.join(model_dir, f))]
    if missing:
        sys.exit(f"error: model dir {model_dir} is missing: {', '.join(missing)}")

    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(model_dir, "encoder.int8.onnx"),
        decoder=os.path.join(model_dir, "decoder.int8.onnx"),
        joiner=os.path.join(model_dir, "joiner.int8.onnx"),
        tokens=os.path.join(model_dir, "tokens.txt"),
        num_threads=num_threads,
        model_type="nemo_transducer",
    )
    stream = rec.create_stream()
    stream.accept_waveform(sr, samples)
    rec.decode_stream(stream)
    res = stream.result
    return res.text, list(res.tokens), list(res.timestamps)


def tokens_to_words(tokens, timestamps):
    """Merge subword tokens into words.

    Parakeet/sentencepiece tokens start a new word when they begin with the
    word-boundary marker '▁' (or a plain space). A word's start time is the
    timestamp of its first token.
    """
    words = []
    current, start = None, None
    for tok, ts in zip(tokens, timestamps):
        if tok.startswith("▁") or tok.startswith(" "):
            if current:
                words.append({"word": current, "start": round(start, 3)})
            current, start = tok.lstrip("▁ ").lower(), ts
        elif current is None:
            current, start = tok.lower(), ts
        else:
            current += tok.lower()
    if current:
        words.append({"word": current, "start": round(start, 3)})
    return [w for w in words if w["word"]]


def script_coverage(script_path, words):
    """Fraction of script words that appear in the recognized words."""
    with open(script_path, encoding="utf-8") as fh:
        script_words = re.findall(r"[a-z0-9']+", fh.read().lower())
    if not script_words:
        return None
    # Multiset intersection: a script word counts once for each time it was
    # actually heard. Punctuation is stripped from recognized words first,
    # and number words ("ten") will not match digits ("10") — that small
    # undercount is expected and honest.
    from collections import Counter

    heard = Counter(re.sub(r"[^a-z0-9']", "", w["word"]) for w in words)
    matched = 0
    for sw in script_words:
        if heard[sw] > 0:
            heard[sw] -= 1
            matched += 1
    return matched, len(script_words)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="wordbeat",
        description="Word-level start times from narration audio, for animation sync.",
    )
    ap.add_argument("wav", help="16 kHz mono 16-bit WAV voiceover")
    ap.add_argument("--model-dir", required=True,
                    help="sherpa-onnx Parakeet transducer model directory")
    ap.add_argument("-o", "--output", default="words.json",
                    help="output JSON path (default: words.json)")
    ap.add_argument("--script", help="optional script text file; reports what "
                                     "fraction of its words were recognized")
    ap.add_argument("--threads", type=int, default=2, help="inference threads")
    args = ap.parse_args(argv)

    sr, samples = load_wav_16k_mono(args.wav)
    text, tokens, timestamps = recognize(args.model_dir, sr, samples, args.threads)
    words = tokens_to_words(tokens, timestamps)

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(words, fh, indent=1)
        fh.write("\n")

    print(f"transcript: {text}")
    print(f"{len(words)} words -> {args.output}")
    if args.script:
        cov = script_coverage(args.script, words)
        if cov:
            matched, total = cov
            print(f"script coverage: {matched}/{total} words "
                  f"({100.0 * matched / total:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
