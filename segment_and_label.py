"""Segment long recordings into cry clips and label them interactively.

Commands:
    python segment_and_label.py segment <audio.wav> [--baby ID] [--model PATH]
    python segment_and_label.py label [--dir PATH] [--csv PATH]

`segment` slides the trained cry CNN over a long recording and saves each
detected cry region as a WAV in data_collection/recordings/unlabeled/.
`label` walks those clips, asks for a cry type, moves the file into the
matching class folder, and appends a row to data_collection/log.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from train_cry_cnn import CryCNN, logmel_spectrogram, spec_from_file
from train_cry_detector import SR, WINDOW, prepare_audio

CLASSES = ["belly_pain", "burping", "cold_hot", "discomfort",
           "hungry", "lonely", "scared", "tired"]
DEFAULT_MODEL = Path("artifacts/cry_cnn.pt")
DEFAULT_DIR = Path("data_collection/recordings")
DEFAULT_CSV = Path("data_collection/log.csv")

HOP_S = 2.5          # window hop in seconds (50% overlap)
MERGE_GAP_S = 5.0    # merge detections separated by less than this
PAD_S = 0.5          # context padding around each detected region


def load_detector(model_path: Path) -> tuple[CryCNN, float]:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = CryCNN()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, float(checkpoint.get("threshold", 0.5))


@torch.no_grad()
def cry_scores(model: CryCNN, audio: np.ndarray) -> np.ndarray:
    """Score overlapping five-second windows of one long waveform."""
    x = prepare_audio(audio, SR)
    win, hop = int(WINDOW * SR), int(HOP_S * SR)
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    scores = []
    for start in range(0, len(x) - win + 1, hop):
        clip = x[start:start + win]
        spec = logmel_spectrogram(clip, SR)
        xb = torch.from_numpy(spec[None, None]).float()
        scores.append(float(torch.sigmoid(model(xb))[0]))
    # Cover the tail if the last window ended before the audio did.
    if (len(x) - win) % hop != 0:
        clip = x[-win:]
        spec = logmel_spectrogram(clip, SR)
        xb = torch.from_numpy(spec[None, None]).float()
        scores.append(float(torch.sigmoid(model(xb))[0]))
    return np.asarray(scores, dtype=np.float32)


def find_regions(scores: np.ndarray, threshold: float,
                 total_s: float) -> list[tuple[float, float, float]]:
    """Return (start_s, end_s, mean_score) regions above threshold."""
    win_s, hop_s = WINDOW, HOP_S
    n = len(scores)
    times = np.minimum(np.arange(n) * hop_s + win_s / 2, total_s)
    above = scores >= threshold
    regions = []
    i = 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (above[j + 1] or times[j + 1] - times[j] <= MERGE_GAP_S + hop_s):
            j += 1
        start = max(0.0, times[i] - win_s / 2 - PAD_S)
        end = min(total_s, times[j] + win_s / 2 + PAD_S)
        regions.append((start, end, float(scores[i:j + 1].mean())))
        i = j + 1
    return regions


def cmd_segment(args: argparse.Namespace) -> None:
    model, threshold = load_detector(args.model)
    rate, audio = wavfile.read(args.audio)
    audio = prepare_audio(audio, rate)
    total_s = len(audio) / SR
    scores = cry_scores(model, audio)
    regions = find_regions(scores, threshold, total_s)

    out_dir = args.dir / "unlabeled"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    baby = args.baby or "unknown"
    print(f"{args.audio.name}: {total_s:.1f}s, {len(scores)} windows, "
          f"threshold {threshold:.2f} -> {len(regions)} cry regions", flush=True)
    for idx, (start, end, mean_score) in enumerate(regions, 1):
        s = int(start * SR)
        e = min(len(audio), int(end * SR))
        clip = audio[s:e]
        name = f"{baby}_{stamp}_{idx:02d}.wav"
        wavfile.write(out_dir / name, SR,
                      (np.clip(clip, -1, 1) * 32767).astype(np.int16))
        print(f"  {name}: {start:6.1f}-{end:6.1f}s  mean score {mean_score:.2f}", flush=True)
    if not regions:
        print("  No cry regions found above threshold.", flush=True)


def cmd_label(args: argparse.Namespace) -> None:
    unlabeled = args.dir / "unlabeled"
    wavs = sorted(unlabeled.glob("*.wav"))
    if not wavs:
        print(f"No unlabeled clips in {unlabeled}")
        return
    print("Classes:", ", ".join(f"{i + 1}={c}" for i, c in enumerate(CLASSES)))
    print("Commands: <1-8 or name> label | s skip | q quit\n")
    fields = ["filename", "class", "baby_id", "date", "duration_s", "device",
              "distance_m", "room", "time_since_feed_min", "annotator",
              "confidence", "verified", "notes"]
    new_file = not args.csv.exists() or args.csv.stat().st_size == 0
    with args.csv.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for path in wavs:
            rate, audio = wavfile.read(path)
            duration = len(audio) / rate
            print(f"{path.name}  ({duration:.1f}s)")
            while True:
                answer = input("  class [1-8/name/s/q]: ").strip().lower()
                if answer in ("q", "quit"):
                    return
                if answer in ("s", "skip"):
                    break
                if answer.isdigit() and 1 <= int(answer) <= len(CLASSES):
                    label = CLASSES[int(answer) - 1]
                elif answer in CLASSES:
                    label = answer
                else:
                    print("    invalid choice")
                    continue
                dest = args.dir / label / path.name
                path.replace(dest)
                parts = path.stem.split("_")
                baby_id = parts[0] if parts else ""
                writer.writerow({
                    "filename": dest.name, "class": label, "baby_id": baby_id,
                    "date": datetime.now().date().isoformat(),
                    "duration_s": f"{duration:.1f}", "device": "", "distance_m": "",
                    "room": "", "time_since_feed_min": "", "annotator": "",
                    "confidence": "", "verified": "", "notes": "",
                })
                csv_file.flush()
                print(f"    -> {label}/")
                break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    seg = sub.add_parser("segment", help="find cry regions in a long recording")
    seg.add_argument("audio", type=Path)
    seg.add_argument("--baby", default=None, help="baby id prefix for filenames")
    seg.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    seg.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    seg.set_defaults(func=cmd_segment)

    lab = sub.add_parser("label", help="label segmented clips interactively")
    lab.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    lab.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    lab.set_defaults(func=cmd_label)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
