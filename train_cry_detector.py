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
from scipy.fft import dct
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
N_MFCC = 20
CRY_THRESHOLD = 0.10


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
    """Convert waveform samples into 40 MFCC summary features."""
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
    # DCT converts log-Mel bands into compact MFCC coefficients, often less
    # sensitive to recording-device frequency response than raw Mel bands.
    mfcc = dct(logmel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    return np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0)]).astype(np.float32)


def features(path: Path) -> np.ndarray:
    """Read a WAV file and convert it to the same 128 features used by the model."""
    rate, audio = wavfile.read(path)
    return features_from_audio(audio, rate)


def collect(data: Path) -> tuple[list[Path], np.ndarray, np.ndarray]:
    """Collect labeled files and ESC-50 fold IDs for source-aware CV."""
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
    # Donate-a-Cry clips are always available for training. ESC-50 fold IDs
    # let evaluation withhold each group of ESC-50 recordings in turn.
    esc_files = [data / "esc50" / "audio" / f for f in meta.filename.tolist()]
    paths = cry_files + esc_files
    labels = np.array([1] * len(cry_files) +
                      [int(category == "crying_baby") for category in meta.category],
                      dtype=np.int64)
    folds = np.array([-1] * len(cry_files) + meta.fold.astype(int).tolist(), dtype=np.int64)
    return paths, labels, folds


def main() -> None:
    """Run feature extraction, model tuning, testing, and artifact saving."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = ap.parse_args()
    paths, y, folds = collect(args.data_dir)
    print(f"Extracting features from {len(paths)} clips…", flush=True)
    X = np.vstack([features(p) for p in paths])
    # Cross-validate on ESC-50 folds. Each fold contributes its eight cry clips
    # and eight randomly selected non-cry clips to a balanced evaluation set.
    # Donate-a-Cry remains training data in every fold.
    rng = np.random.default_rng(42)
    cv_true: list[int] = []
    cv_scores: list[float] = []
    for fold in sorted(set(folds) - {-1}):
        train_idx = np.where((folds == -1) | (folds != fold))[0]
        test_cry_idx = np.where((folds == fold) & (y == 1))[0]
        test_noncry_pool = np.where((folds == fold) & (y == 0))[0]
        test_noncry_idx = rng.choice(test_noncry_pool, size=len(test_cry_idx), replace=False)
        test_idx = np.concatenate([test_cry_idx, test_noncry_idx])
        fold_pipeline = make_pipeline(
            StandardScaler(),
            SVC(class_weight="balanced", probability=True, random_state=42),
        )
        fold_search = GridSearchCV(
            fold_pipeline,
            {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01]},
            scoring="f1",
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            n_jobs=-1,
        )
        fold_search.fit(X[train_idx], y[train_idx])
        fold_model = fold_search.best_estimator_
        cv_true.extend(y[test_idx].tolist())
        test_scores = fold_model.predict_proba(X[test_idx])[:, 1]
        cv_scores.extend(test_scores.tolist())
        detected = int((test_scores[:len(test_cry_idx)] >= CRY_THRESHOLD).sum())
        print(f"Fold {fold}: detected {detected}/{len(test_cry_idx)} held-out cries", flush=True)

    cv_true_array = np.asarray(cv_true, dtype=np.int64)
    cv_scores_array = np.asarray(cv_scores, dtype=np.float64)
    cv_pred = (cv_scores_array >= CRY_THRESHOLD).astype(np.int64)
    # Train the deployable model on all available examples after fold evaluation.
    # Scaling matters for SVM distances. The RBF SVM learns a nonlinear boundary;
    # class_weight balances the fewer cry examples against the non-cry examples.
    model = make_pipeline(StandardScaler(), SVC(class_weight="balanced", probability=True,
                                                 random_state=42))
    # Tune and fit the final pipeline using all available labeled clips.
    search = GridSearchCV(model, {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01]},
                          scoring="f1", cv=StratifiedKFold(n_splits=3, shuffle=True,
                                                             random_state=42), n_jobs=-1)
    search.fit(X, y)
    fitted = search.best_estimator_
    result = {
        "dataset": "Donate-a-Cry plus ESC-50 cry and non-cry recordings",
        "evaluation": "Nested five-fold ESC-50 evaluation; each outer fold is excluded from its fold model. Eight held-out non-cry clips are matched to eight held-out cries per fold.",
        "clips_total": int(len(y)), "training_clips_final_model": int(len(y)),
        "cross_validated_test_predictions": int(len(cv_true_array)),
        "cry_threshold": CRY_THRESHOLD, "best_params": search.best_params_,
        "accuracy": float(accuracy_score(cv_true_array, cv_pred)),
        "precision_cry": float(precision_score(cv_true_array, cv_pred, zero_division=0)),
        "recall_cry": float(recall_score(cv_true_array, cv_pred, zero_division=0)),
        "f1_cry": float(f1_score(cv_true_array, cv_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(cv_true_array, cv_scores_array)),
        "confusion_matrix_labels_0_noncry_1_cry": confusion_matrix(cv_true_array, cv_pred).tolist(),
        "classification_report": classification_report(cv_true_array, cv_pred,
                                                          target_names=["non-cry", "cry"],
                                                          output_dict=True, zero_division=0),
        "target_accuracy_95pct_reached": bool(accuracy_score(cv_true_array, cv_pred) >= 0.95),
        "note": "Small fold-held-out ESC-50 evaluation; not an independent home-monitor validation. Threshold favors cry recall and may increase false alarms.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Save a reusable sklearn pipeline and a JSON metrics report.
    joblib.dump(fitted, args.output_dir / "cry_detector.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
