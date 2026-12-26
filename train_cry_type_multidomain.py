"""Train and evaluate a multi-domain (Time + Frequency + Wavelet) cry-type classifier.

Usage:
    python train_cry_type_multidomain.py --project-dir . --output-dir artifacts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.fftpack import dct
from scipy.io import wavfile
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train_cry_type_cnn import FBANK, HOP, N_FFT, N_MELS, SR, WINDOW, load_cry_type_data


def _haar_dwt_features(x: np.ndarray, levels: int = 5) -> list[float]:
    """Compute 5-level Haar Discrete Wavelet Transform subband statistics."""
    feats: list[float] = []
    cur = x.copy()
    total_energy = float(np.sum(cur ** 2)) + 1e-10
    for _ in range(levels):
        if len(cur) < 2:
            feats.extend([0.0, 0.0, 0.0, 0.0])
            continue
        even = cur[: len(cur) - (len(cur) % 2)]
        a = (even[0::2] + even[1::2]) / np.sqrt(2.0)
        d = (even[0::2] - even[1::2]) / np.sqrt(2.0)
        d_energy = float(np.sum(d ** 2))
        feats.extend([
            float(np.mean(np.abs(d))),
            float(np.std(d)),
            d_energy / total_energy,
            float(np.log1p(d_energy)),
        ])
        cur = a
    a_energy = float(np.sum(cur ** 2))
    feats.extend([
        float(np.mean(np.abs(cur))),
        float(np.std(cur)),
        a_energy / total_energy,
        float(np.log1p(a_energy)),
    ])
    return feats


def extract_multidomain_features(path: Path) -> np.ndarray:
    rate, audio = wavfile.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    max_val = float(np.max(np.abs(audio)))
    if max_val > 0:
        audio = audio / max_val
    if rate != SR:
        target_len = int((len(audio) / rate) * SR)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    needed = int(WINDOW * SR)
    if len(audio) < needed:
        audio = np.pad(audio, (0, needed - len(audio)))
    else:
        audio = audio[:needed]

    # 1. Time-domain features
    rms_all = float(np.sqrt(np.mean(audio ** 2)))
    zcr_all = float(np.mean(np.abs(np.diff(np.signbit(audio)))))
    peak = float(np.max(np.abs(audio)))
    crest = peak / (rms_all + 1e-8)
    time_feats = [rms_all, float(np.std(audio)), zcr_all, crest]
    for seg in np.array_split(audio, 4):
        s_rms = float(np.sqrt(np.mean(seg ** 2)))
        s_zcr = float(np.mean(np.abs(np.diff(np.signbit(seg)))))
        time_feats.extend([s_rms, s_zcr])

    # 2. Frequency-domain features (MFCC + deltas + spectral shape)
    frames = np.lib.stride_tricks.sliding_window_view(audio, N_FFT)[::HOP]
    spec = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1)) ** 2
    logmel = np.log(np.maximum(spec @ FBANK.T, 1e-10))
    mfcc = dct(logmel, type=2, axis=1, norm="ortho")[:, :20]
    dmfcc = np.diff(mfcc, axis=0)

    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
    spec_sum = np.sum(spec, axis=1, keepdims=True) + 1e-10
    probs = spec / spec_sum
    centroid = np.sum(probs * freqs, axis=1)
    bandwidth = np.sqrt(np.sum(probs * ((freqs - centroid[:, None]) ** 2), axis=1))
    flatness = np.exp(np.mean(np.log(np.maximum(spec, 1e-10)), axis=1)) / (np.mean(spec, axis=1) + 1e-10)
    cumsum = np.cumsum(probs, axis=1)
    rolloff_idx = np.argmax(cumsum >= 0.85, axis=1)
    rolloff = freqs[rolloff_idx]

    freq_feats = np.concatenate([
        mfcc.mean(axis=0),
        mfcc.std(axis=0),
        mfcc.max(axis=0),
        mfcc.min(axis=0),
        dmfcc.mean(axis=0),
        dmfcc.std(axis=0),
        [
            float(centroid.mean()), float(centroid.std()),
            float(bandwidth.mean()), float(bandwidth.std()),
            float(flatness.mean()), float(flatness.std()),
            float(rolloff.mean()), float(rolloff.std()),
        ],
    ])

    # 3. Wavelet-domain features (5-level Haar DWT)
    wave_feats = np.array(_haar_dwt_features(audio, levels=5), dtype=np.float32)

    return np.concatenate([np.array(time_feats, dtype=np.float32), freq_feats.astype(np.float32), wave_feats])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    paths, labels, groups = load_cry_type_data(args.project_dir, merge_broad=False)
    classes = sorted(set(labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_to_idx[c] for c in labels], dtype=np.int64)
    groups_arr = np.array(groups)

    print(f"Extracting Time + Frequency + Wavelet features for {len(paths)} clips...")
    X = np.stack([extract_multidomain_features(p) for p in paths], axis=0)
    print(f"Feature matrix shape: {X.shape}")

    candidates = {
        "extra_trees_multidomain": ExtraTreesClassifier(n_estimators=400, random_state=42, n_jobs=-1),
        "random_forest_multidomain": RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1),
        "rbf_svm_multidomain": Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(C=10.0, gamma="scale", probability=True, random_state=42)),
        ]),
    }

    sgkf = StratifiedGroupKFold(n_splits=3)
    best_name = ""
    best_acc = -1.0
    results: dict[str, dict] = {}

    for name, clf in candidates.items():
        oof_preds = np.zeros(len(y), dtype=np.int64)
        for tr_idx, va_idx in sgkf.split(X, y, groups_arr):
            clf.fit(X[tr_idx], y[tr_idx])
            oof_preds[va_idx] = clf.predict(X[va_idx])
        acc = float(accuracy_score(y, oof_preds))
        bal = float(balanced_accuracy_score(y, oof_preds))
        mf1 = float(f1_score(y, oof_preds, average="macro"))
        print(f"{name}: accuracy={acc:.4f}, balanced_accuracy={bal:.4f}, macro_f1={mf1:.4f}")
        results[name] = {
            "accuracy": acc,
            "balanced_accuracy": bal,
            "macro_f1": mf1,
            "confusion_matrix": confusion_matrix(y, oof_preds).tolist(),
            "classification_report": classification_report(y, oof_preds, target_names=classes, output_dict=True, zero_division=0),
        }
        if acc > best_acc:
            best_acc = acc
            best_name = name

    best_model = candidates[best_name]
    best_model.fit(X, y)
    joblib.dump({"model": best_model, "classes": classes}, args.output_dir / "cry_type_multidomain.joblib")

    summary = {
        "best_model": best_name,
        "best_accuracy": best_acc,
        "clips": len(y),
        "feature_dim": int(X.shape[1]),
        "classes": classes,
        "evaluation": "3-fold StratifiedGroupKFold by recording UUID",
        "candidates": results,
    }
    (args.output_dir / "cry_type_multidomain_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved best model ({best_name}, acc={best_acc:.4f}) to {args.output_dir / 'cry_type_multidomain.joblib'}")


if __name__ == "__main__":
    main()
