"""Train and evaluate a CNN baby-cry / non-cry classifier on log-Mel spectrograms.

Usage:
    python train_cry_cnn.py --data-dir data --project-dir . --output-dir artifacts

This complements train_cry_detector.py (MFCC + SVM). It pools every available
labeled source, removes exact-duplicate audio, and evaluates with
StratifiedGroupKFold so clips from the same recording/baby never cross a
train/test boundary. Audio-domain augmentation (gain, SpecAugment-style
frequency/time masks, noise) is applied during CNN training only.

Requires torch, scipy, numpy, pandas, scikit-learn, joblib.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import wavfile
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

try:
    from train_cry_detector import FBANK, SR, WINDOW, prepare_audio
except ImportError:
    SR = 16000
    WINDOW = 5.0

    def _build_fbank(n_mels: int = 64, n_fft: int = 512, sr: int = SR) -> np.ndarray:
        def _hz_to_mel(hz: float) -> float:
            return 2595.0 * np.log10(1.0 + hz / 700.0)

        def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

        mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2.0), n_mels + 2)
        bins = np.floor((n_fft + 1) * _mel_to_hz(mel_pts) / sr).astype(int)
        fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
        for m in range(1, n_mels + 1):
            f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
            if f_center > f_left:
                fb[m - 1, f_left:f_center] = (
                    np.arange(f_left, f_center) - f_left
                ) / (f_center - f_left)
            if f_right > f_center:
                fb[m - 1, f_center:f_right] = (
                    f_right - np.arange(f_center, f_right)
                ) / (f_right - f_center)
        return fb

    FBANK = _build_fbank()

    def prepare_audio(audio: np.ndarray, rate: int = SR) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = x.reshape(-1)
        if rate != SR and len(x) > 0:
            new_len = int(round(len(x) * SR / rate))
            x = np.interp(
                np.linspace(0, len(x) - 1, new_len, dtype=np.float32),
                np.arange(len(x), dtype=np.float32),
                x,
            ).astype(np.float32)
        target = int(SR * WINDOW)
        if len(x) < target:
            x = np.pad(x, (0, target - len(x)))
        elif len(x) > target:
            x = x[:target]
        return x
from train_supplied_datasets import load_binary_data

N_FFT = 512
HOP = 512
CNN_THRESHOLD = 0.5


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def logmel_spectrogram(audio: np.ndarray, rate: int = SR) -> np.ndarray:
    """Return a (64, T) float32 log-Mel spectrogram for one mono clip."""
    x = prepare_audio(audio, rate)
    needed = int(WINDOW * SR)
    if len(x) < needed:
        x = np.pad(x, (0, needed - len(x)))
    else:
        x = x[:needed]
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    spec = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1)) ** 2
    logmel = np.log(np.maximum(spec @ FBANK.T, 1e-10))
    return logmel.T.astype(np.float32)  # (n_mels, frames)


def spec_from_file(path: Path) -> np.ndarray:
    rate, audio = wavfile.read(path)
    return logmel_spectrogram(audio, rate)


class CryCNN(nn.Module):
    """Small 2D CNN over a single-channel log-Mel spectrogram."""

    def __init__(self) -> None:
        super().__init__()

        def block(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 16), block(16, 32),
                                      block(32, 64), block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(1)


def collect_binary(project_dir: Path, data_dir: Path,
                   include_enes: bool) -> tuple[list[Path], np.ndarray, np.ndarray]:
    """Pool cry/non-cry clips from every local source with source-aware groups."""
    paths: list[Path] = []
    labels: list[int] = []
    groups: list[str] = []
    seen: set[str] = set()

    def add(path: Path, label: int, group: str) -> None:
        digest_value = digest(path)
        if digest_value in seen:
            return
        seen.add(digest_value)
        paths.append(path)
        labels.append(label)
        groups.append(group)

    # Supplied Dataset/cry + Dataset/not_cry (WAV only), grouped so numeric
    # filename pairs and Donate-a-Cry UUID copies stay in one fold.
    type_root = project_dir / "Baby Cry Sence Dataset"
    binary_root = project_dir / "Dataset"
    if binary_root.is_dir():
        b_paths, b_labels, b_groups, _ = load_binary_data(binary_root, type_root)
        label_map = {"cry": 1, "not_cry": 0}
        for path, label, group in zip(b_paths, b_labels, b_groups):
            add(path, label_map[label], f"supplied:{group}")

    # Donate-a-Cry cleaned corpus: every clip is a cry; group by recording UUID.
    cry_root = data_dir / "donateacry_corpus_cleaned_and_updated_data"
    if cry_root.is_dir():
        for path in sorted(cry_root.rglob("*.wav")):
            add(path, 1, f"dacc:{path.stem[:36].lower()}")

    # ESC-50: crying_baby is a positive; all other categories are negatives.
    esc_meta = data_dir / "esc50" / "meta" / "esc50.csv"
    esc_audio = data_dir / "esc50" / "audio"
    if esc_meta.is_file():
        meta = pd.read_csv(esc_meta)
        for row in meta.itertuples(index=False):
            path = esc_audio / row.filename
            if not path.exists():
                continue
            label = int(row.category == "crying_baby")
            add(path, label, f"esc50:{row.filename}")

    # EnesBabyCries merged subset: parent-labeled cry clips grouped by baby.
    enes_root = data_dir / "enesbabycries" / "merged_samples"
    if include_enes and enes_root.is_dir():
        for folder in sorted(p for p in enes_root.iterdir() if p.is_dir()):
            for baby_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
                for path in sorted(baby_dir.glob("*.wav")):
                    add(path, 1, f"enes:{baby_dir.name}")

    if not paths:
        raise FileNotFoundError("No labeled WAV clips found; check --project-dir/--data-dir.")
    y = np.asarray(labels, dtype=np.int64)
    return paths, y, np.asarray(groups)


def augment_batch(specs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply light augmentation to a batch of (B, 1, mel, T) spectrograms."""
    out = specs.copy()
    b, _, n_mels, n_frames = out.shape
    for i in range(b):
        s = out[i, 0]
        if rng.random() < 0.8:  # gain / level shift in log domain
            s += rng.uniform(-1.0, 1.0)
        if rng.random() < 0.5:  # frequency mask (SpecAugment)
            width = int(rng.integers(2, 13))
            start = int(rng.integers(0, max(1, n_mels - width)))
            s[start:start + width, :] = s.min()
        if rng.random() < 0.5:  # time mask
            width = int(rng.integers(4, 41))
            start = int(rng.integers(0, max(1, n_frames - width)))
            s[:, start:start + width] = s.min()
        if rng.random() < 0.4:  # sensor noise in log domain
            s += rng.normal(0.0, 0.05, size=s.shape).astype(np.float32)
    return out


def train_one(X: np.ndarray, y: np.ndarray, epochs: int, seed: int,
              device: torch.device) -> CryCNN:
    torch.manual_seed(seed)
    model = CryCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    # Mild positive weighting only if cry clips are the minority.
    pos = int(y.sum())
    neg = int(len(y) - pos)
    pos_weight = torch.tensor([min(max(neg / max(pos, 1), 0.5), 2.0)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    n = len(y)
    bs = 32
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            batch = augment_batch(X[idx], rng)
            xb = torch.from_numpy(batch).to(device)
            yb = torch.from_numpy(y[idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        if epoch % 5 == 4 or epoch == epochs - 1:
            print(f"    epoch {epoch + 1}/{epochs} loss {total / n:.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model: CryCNN, X: np.ndarray, device: torch.device,
                  bs: int = 64) -> np.ndarray:
    probs = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), bs):
        xb = torch.from_numpy(X[start:start + bs]).to(device)
        probs[start:start + bs] = torch.sigmoid(model(xb)).cpu().numpy()
    return probs


def evaluate_folds(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   folds: int, epochs: int, seed: int,
                   device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return out-of-fold probabilities and labels for every clip."""
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), 1):
        print(f"Fold {fold}/{folds}: train {len(train_idx)}, test {len(test_idx)}", flush=True)
        model = train_one(X[train_idx], y[train_idx], epochs, seed + fold, device)
        oof[test_idx] = predict_proba(model, X[test_idx], device)
        acc = accuracy_score(y[test_idx], (oof[test_idx] >= CNN_THRESHOLD).astype(int))
        print(f"  fold {fold} test accuracy @{CNN_THRESHOLD}: {acc:.3f}", flush=True)
    return oof, y.copy()


def metrics_dict(y_true: np.ndarray, scores: np.ndarray, threshold: float,
                 extra: dict) -> dict:
    pred = (scores >= threshold).astype(int)
    result = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision_cry": float(precision_score(y_true, pred, zero_division=0)),
        "recall_cry": float(recall_score(y_true, pred, zero_division=0)),
        "f1_cry": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "confusion_matrix_labels_0_noncry_1_cry": confusion_matrix(y_true, pred).tolist(),
        "classification_report": classification_report(
            y_true, pred, target_names=["non-cry", "cry"],
            output_dict=True, zero_division=0),
        "cry_threshold": threshold,
        "target_accuracy_95pct_reached": bool(accuracy_score(y_true, pred) >= 0.95),
    }
    result.update(extra)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    ap.add_argument("--include-enes", action=argparse.BooleanOptionalAction, default=True,
                    help="include merged EnesBabyCries cry clips (default: on)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    paths, y, groups = collect_binary(args.project_dir, args.data_dir, args.include_enes)
    print(f"Collected {len(paths)} clips: {int(y.sum())} cry, {int((y == 0).sum())} non-cry, "
          f"{len(set(groups.tolist()))} recording groups", flush=True)

    print("Extracting log-Mel spectrograms…", flush=True)
    specs = [spec_from_file(p) for p in paths]
    X = np.stack([s[None, :, :] for s in specs]).astype(np.float32)  # (N,1,mel,T)
    del specs

    oof, y_eval = evaluate_folds(X, y, groups, args.folds, args.epochs, args.seed, device)

    extra = {
        "dataset": "supplied Dataset + Donate-a-Cry + ESC-50 + EnesBabyCries (deduplicated)",
        "model": "CryCNN on 64-bin log-Mel spectrograms",
        "clips_total": int(len(y)),
        "class_counts": {"non_cry": int((y == 0).sum()), "cry": int(y.sum())},
        "recording_groups": int(len(set(groups.tolist()))),
        "evaluation": f"{args.folds}-fold StratifiedGroupKFold by recording/baby source; "
                      "spec augment during training only",
        "include_enes": bool(args.include_enes),
        "epochs_per_fold": args.epochs,
    }
    result = metrics_dict(y_eval, oof, CNN_THRESHOLD, extra)
    result["out_of_fold_scores_file"] = "cry_cnn_oof_scores.npy"

    # Train the deployable model on all clips.
    print("Training final model on all clips…", flush=True)
    final_model = train_one(X, y, args.epochs, args.seed + 999, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": final_model.state_dict(),
        "n_mels": int(FBANK.shape[0]),
        "n_fft": N_FFT,
        "hop": HOP,
        "sr": SR,
        "window": WINDOW,
        "threshold": CNN_THRESHOLD,
    }, args.output_dir / "cry_cnn.pt")
    np.save(args.output_dir / "cry_cnn_oof_scores.npy", oof)
    (args.output_dir / "cry_cnn_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k != "classification_report"}
    print(json.dumps(summary, indent=2), flush=True)
    cm = np.asarray(result["confusion_matrix_labels_0_noncry_1_cry"])
    print("\nConfusion matrix (rows = actual, cols = predicted):", flush=True)
    print(f"{'':>10} {'pred non-cry':>14} {'pred cry':>10}", flush=True)
    print(f"{'actual non-cry':>15} {cm[0, 0]:>14} {cm[0, 1]:>10}", flush=True)
    print(f"{'actual cry':>15} {cm[1, 0]:>14} {cm[1, 1]:>10}", flush=True)


if __name__ == "__main__":
    main()
