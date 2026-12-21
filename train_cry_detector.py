"""Train and evaluate an offline baby-cry / non-cry audio classifier.

Usage: python train_cry_detector.py --data-dir data --output-dir artifacts
Requires scipy, numpy, pandas, scikit-learn, joblib.

This script trains and evaluates the model from saved WAV files. Hardware
integration will need a separate live-audio loop that uses the same sample
rate, clip length, and feature extraction before calling the saved classifier.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
# NumPy handles waveform arrays, spectrogram operations, and feature vectors.
import numpy as np
# Pandas reads ESC-50's CSV file list and sound labels.
import pandas as pd
# SciPy reads WAV files and converts the sample rate when needed.
from scipy.io import wavfile
from scipy.signal import resample_poly
# Scikit-learn supplies preprocessing, the SVM, parameter search, and metrics.
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SR = 16000
N_MELS = 64
WINDOW = 5.0


def mel_filterbank(sr: int = SR, n_fft: int = 512, n_mels: int = N_MELS) -> np.ndarray:
    """Build triangular filters that combine FFT bins into Mel frequency bands."""
    hz_to_mel = lambda x: 2595.0 * np.log10(1.0 + x / 700.0)
    mel_to_hz = lambda x: 700.0 * (10.0 ** (x / 2595.0) - 1.0)
    edges = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * edges / sr).astype(int)
    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1:m + 2]
        for k in range(left, center):
            if center > left:
                bank[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            if right > center and k < bank.shape[1]:
                bank[m - 1, k] = (right - k) / (right - center)
    return bank


FBANK = mel_filterbank()


def prepare_audio(audio: np.ndarray, rate: int) -> np.ndarray:
    """Normalize any waveform to mono floating-point audio at 16 kHz."""
    # Average channels so stereo and mono files use the same feature pipeline.
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        audio = audio.astype(np.float32) / max(abs(info.min), info.max)
    else:
        audio = audio.astype(np.float32)
        peak = np.max(np.abs(audio)) if audio.size else 0
        if peak > 1:
            audio /= peak
    if rate != SR:
        # Resample by an exact rational ratio to avoid unnecessary drift.
        from math import gcd
        divisor = gcd(rate, SR)
        audio = resample_poly(audio, SR // divisor, rate // divisor).astype(np.float32)
    return audio


def read_mono(path: Path) -> np.ndarray:
    """Read one WAV file and normalize it to mono floating-point audio at 16 kHz."""
    rate, audio = wavfile.read(path)
    return prepare_audio(audio, rate)


def features_from_audio(audio: np.ndarray, rate: int = SR) -> np.ndarray:
    """Convert waveform samples into 128 features for training or live inference."""
    x = prepare_audio(audio, rate)
    needed = int(WINDOW * SR)
    # Use a fixed five-second window so every example has the same shape.
    if len(x) < needed:
        x = np.pad(x, (0, needed - len(x)))
    else:
        x = x[:needed]
    # 512 samples is 32 ms at 16 kHz; a 256-sample hop advances 16 ms.
    # The FFT gives a spectrum for each frame, and the Mel bank groups bins.
    n_fft, hop = 512, 256
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    spec = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2
    logmel = np.log(np.maximum(spec @ FBANK.T, 1e-10))
    return np.concatenate([logmel.mean(axis=0), logmel.std(axis=0)]).astype(np.float32)


def features(path: Path) -> np.ndarray:
    """Read a WAV file and convert it to the same 128 features used by the model."""
    rate, audio = wavfile.read(path)
    return features_from_audio(audio, rate)


def collect(data: Path) -> tuple[list[Path], np.ndarray, np.ndarray, np.ndarray]:
    """Collect labeled file paths and make a cross-source train/test split.

    Donate-a-Cry and ESC-50 non-cry clips train the model. Every ESC-50
    crying_baby clip is held out, plus an equal number of ESC-50 non-cry clips.
    """
    cry_root = data / "donateacry_corpus_cleaned_and_updated_data"
    cry_files = sorted(cry_root.rglob("*.wav"))
    meta = pd.read_csv(data / "esc50" / "meta" / "esc50.csv")
    cry_rows = meta[meta.category == "crying_baby"]
    noncry_rows = meta[meta.category != "crying_baby"]
    neg_root = data / "esc50" / "audio"
    neg_files = [neg_root / f for f in noncry_rows.filename.tolist()]
    cross_source_cry = [neg_root / f for f in cry_rows.filename.tolist()]
    if not cry_files or not all(p.exists() for p in neg_files):
        raise FileNotFoundError("Expected Donate-a-Cry WAVs and ESC-50 audio under data/. See README.md.")
    if not all(p.exists() for p in cross_source_cry):
        raise FileNotFoundError("ESC-50 crying_baby WAVs are required for source-held-out evaluation.")
    # Hold out all ESC-50 baby cries. This tests transfer from Donate-a-Cry
    # recordings to a separate corpus instead of mixing its cries into training.
    rng = np.random.default_rng(42)
    test_neg_idx = rng.choice(len(neg_files), size=len(cross_source_cry), replace=False)
    test_neg = [neg_files[int(i)] for i in test_neg_idx]
    train_neg = [p for i, p in enumerate(neg_files) if i not in set(test_neg_idx.tolist())]
    paths = cry_files + train_neg + cross_source_cry + test_neg
    labels = np.array([1] * len(cry_files) + [0] * len(train_neg) +
                      [1] * len(cross_source_cry) + [0] * len(test_neg), dtype=np.int64)
    train_idx = np.arange(len(cry_files) + len(train_neg))
    test_idx = np.arange(len(train_idx), len(paths))
    return paths, labels, train_idx, test_idx


def main() -> None:
    """Run feature extraction, model tuning, testing, and artifact saving."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = ap.parse_args()
    paths, y, train_idx, test_idx = collect(args.data_dir)
    print(f"Extracting features from {len(paths)} clips…", flush=True)
    X = np.vstack([features(p) for p in paths])
    # Scaling matters for SVM distances. The RBF SVM learns a nonlinear boundary;
    # class_weight balances the fewer cry examples against the non-cry examples.
    model = make_pipeline(StandardScaler(), SVC(class_weight="balanced", probability=True,
                                                 random_state=42))
    # Tune C and gamma using only the training split. Test files stay untouched.
    search = GridSearchCV(model, {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01]},
                          scoring="f1", cv=StratifiedKFold(n_splits=3, shuffle=True,
                                                             random_state=42), n_jobs=-1)
    search.fit(X[train_idx], y[train_idx])
    fitted = search.best_estimator_
    # Evaluate once on the held-out ESC-50 set to measure cross-source transfer.
    pred = fitted.predict(X[test_idx])
    prob = fitted.predict_proba(X[test_idx])[:, 1]
    result = {
        "dataset": "Train: Donate-a-Cry (cry) + ESC-50 (non-cry); test: ESC-50 crying_baby + ESC-50 non-cry",
        "evaluation": "Cross-source cry holdout; all 40 ESC-50 crying_baby files excluded from training.",
        "clips_total": int(len(y)), "train_clips": int(len(train_idx)),
        "test_clips": int(len(test_idx)), "best_params": search.best_params_,
        "accuracy": float(accuracy_score(y[test_idx], pred)),
        "precision_cry": float(precision_score(y[test_idx], pred, zero_division=0)),
        "recall_cry": float(recall_score(y[test_idx], pred, zero_division=0)),
        "f1_cry": float(f1_score(y[test_idx], pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y[test_idx], prob)),
        "confusion_matrix_labels_0_noncry_1_cry": confusion_matrix(y[test_idx], pred).tolist(),
        "classification_report": classification_report(y[test_idx], pred,
                                                          target_names=["non-cry", "cry"],
                                                          output_dict=True, zero_division=0),
        "target_accuracy_95pct_reached": bool(accuracy_score(y[test_idx], pred) >= 0.95),
        "note": "Cross-source test set is small and not an independent home-monitor validation.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Save a reusable sklearn pipeline and a JSON metrics report.
    joblib.dump(fitted, args.output_dir / "cry_detector.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
