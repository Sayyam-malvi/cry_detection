"""Train a separate five-class model for the suspected reason of a cry.

Usage:
    python train_cry_reasons.py --data-dir data --output-dir artifacts

Classes are the labels supplied by Donate-a-Cry: hungry, burping, belly_pain,
discomfort, and tired. These are not medical diagnoses and do not include anger.
The evaluation holds recording-app IDs out together to reduce source leakage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.io import wavfile
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train_cry_detector import N_MFCC, SR, WINDOW, FBANK, prepare_audio
from scipy.fft import dct


def reason_features(path: Path) -> np.ndarray:
    """Extract 20 MFCC mean/std values plus 10 acoustic summary values."""
    rate, audio = wavfile.read(path)
    x = prepare_audio(audio, rate)
    needed = int(WINDOW * SR)
    x = np.pad(x, (0, max(0, needed - len(x))))[:needed]

    n_fft, hop = 512, 256
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    windowed = frames * np.hanning(n_fft)
    spectrum = np.abs(np.fft.rfft(windowed, axis=1))
    power = spectrum ** 2
    logmel = np.log(np.maximum(power @ FBANK.T, 1e-10))
    mfcc = dct(logmel, type=2, axis=1, norm="ortho")[:, :N_MFCC]

    # Add loudness, zero-crossing rate, spectral centroid, bandwidth and
    # flatness. These can describe changes in intensity and timbre over time.
    eps = 1e-10
    rms = np.sqrt(np.mean(windowed ** 2, axis=1) + eps)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
    frequencies = np.fft.rfftfreq(n_fft, 1 / SR)
    magnitude_sum = np.maximum(spectrum.sum(axis=1), eps)
    centroid = (spectrum @ frequencies) / magnitude_sum
    bandwidth = np.sqrt((spectrum * (frequencies[None, :] - centroid[:, None]) ** 2).sum(axis=1) / magnitude_sum)
    flatness = np.exp(np.mean(np.log(spectrum + eps), axis=1)) / np.maximum(spectrum.mean(axis=1), eps)
    extra = np.column_stack([np.log(rms + eps), zcr, centroid / (SR / 2),
                             bandwidth / (SR / 2), flatness])
    return np.concatenate([mfcc.mean(axis=0), mfcc.std(axis=0),
                           extra.mean(axis=0), extra.std(axis=0)]).astype(np.float32)


def load_dataset(data_dir: Path) -> tuple[list[Path], np.ndarray, np.ndarray]:
    """Read labeled cry clips and derive group IDs from the recording UUID."""
    root = data_dir / "donateacry_corpus_cleaned_and_updated_data"
    paths: list[Path] = []
    labels: list[str] = []
    groups: list[str] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(class_dir.glob("*.wav")):
            paths.append(path)
            labels.append(class_dir.name)
            groups.append(path.stem[:36])
    if not paths:
        raise FileNotFoundError(f"No labeled WAV files found under {root}")
    return paths, np.asarray(labels), np.asarray(groups)


def make_search() -> GridSearchCV:
    """Build a scaled, class-balanced RBF SVM search for five classes."""
    model = make_pipeline(
        StandardScaler(),
        SVC(class_weight="balanced", probability=True, random_state=42),
    )
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    return GridSearchCV(
        model,
        {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01]},
        scoring="f1_macro", cv=inner, n_jobs=-1,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    paths, y, groups = load_dataset(args.data_dir)
    classes = sorted(set(y.tolist()))
    print(f"Extracting features from {len(paths)} cry clips…", flush=True)
    X = np.vstack([reason_features(path) for path in paths])

    # Out-of-fold predictions keep clips from one recording-app UUID together.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_true: list[str] = []
    oof_pred: list[str] = []
    for fold, (train_idx, test_idx) in enumerate(outer.split(X, y, groups), start=1):
        search = make_search()
        search.fit(X[train_idx], y[train_idx], groups=groups[train_idx])
        pred = search.best_estimator_.predict(X[test_idx])
        oof_true.extend(y[test_idx].tolist())
        oof_pred.extend(pred.tolist())
        print(f"Fold {fold}: macro-F1 {f1_score(y[test_idx], pred, average='macro', labels=classes, zero_division=0):.3f}; params {search.best_params_}", flush=True)

    # Fit the production candidate on all available class-labeled cry clips.
    final_search = make_search()
    final_search.fit(X, y, groups=groups)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_search.best_estimator_, args.output_dir / "cry_reason_detector.joblib")

    counts = {label: int(np.sum(y == label)) for label in classes}
    result = {
        "dataset": "Donate-a-Cry cleaned categorized corpus",
        "clips": int(len(y)),
        "classes": classes,
        "class_counts": counts,
        "recording_groups": int(len(set(groups.tolist()))),
        "evaluation": "5-fold StratifiedGroupKFold; recording-app UUIDs are kept within one fold.",
        "features": "20 MFCC means/stds plus mean/std of log-RMS, zero-crossing rate, spectral centroid, bandwidth and flatness (50 total).",
        "best_params_final_model": final_search.best_params_,
        "accuracy": float(accuracy_score(oof_true, oof_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(oof_true, oof_pred)),
        "macro_f1": float(f1_score(oof_true, oof_pred, average="macro", labels=classes, zero_division=0)),
        "target_accuracy_95pct_reached": bool(accuracy_score(oof_true, oof_pred) >= 0.95),
        "confusion_matrix_labels_in_order": classes,
        "confusion_matrix": confusion_matrix(oof_true, oof_pred, labels=classes).tolist(),
        "classification_report": classification_report(oof_true, oof_pred, labels=classes,
                                                          target_names=classes, output_dict=True,
                                                          zero_division=0),
        "note": "Small, imbalanced, caregiver-suspected labels; not verified needs or medical diagnoses. Anger is not a dataset class.",
    }
    (args.output_dir / "cry_reason_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
