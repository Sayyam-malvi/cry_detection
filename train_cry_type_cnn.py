"""Train and evaluate a CNN for baby cry-type classification on log-Mel spectrograms.

Usage:
    python train_cry_type_cnn.py --project-dir . --output-dir artifacts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.io import wavfile
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
import re
from torch.utils.data import DataLoader, TensorDataset

UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")

BROAD_CLASS_MAP = {
    "hungry": "hungry",
    "belly_pain": "discomfort_pain",
    "discomfort": "discomfort_pain",
    "cold_hot": "discomfort_pain",
    "tired": "soothing_needed",
    "lonely": "soothing_needed",
    "scared": "soothing_needed",
    "burping": "soothing_needed",
}


def load_cry_type_data(project_dir: Path, merge_broad: bool = False) -> tuple[list[Path], list[str], list[str]]:
    """Load WAV clips and recording groups from audio/ (4-class) or fallback datasets."""
    paths: list[Path] = []
    labels: list[str] = []
    groups: list[str] = []

    audio_dir = project_dir / "audio"
    if audio_dir.exists():
        for cls_dir in sorted(p for p in audio_dir.iterdir() if p.is_dir()):
            lbl = cls_dir.name.replace(" ", "_")
            for wav in sorted(cls_dir.glob("*.wav")):
                m = UUID_RE.search(wav.stem)
                grp = m.group(0).lower() if m else f"audio_{wav.stem}"
                paths.append(wav)
                labels.append(lbl)
                groups.append(grp)
        return paths, labels, groups

    for ds_name in ("Baby Cry Dataset", "Baby Cry Sence Dataset"):
        ds_dir = project_dir / ds_name
        if not ds_dir.exists():
            continue
        for cls_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            raw_name = cls_dir.name.replace(" ", "_")
            lbl = BROAD_CLASS_MAP.get(raw_name, raw_name) if merge_broad else raw_name
            for wav in sorted(cls_dir.glob("*.wav")):
                m = UUID_RE.search(wav.stem)
                grp = m.group(0).lower() if m else f"{ds_name}_{wav.stem}"
                paths.append(wav)
                labels.append(lbl)
                groups.append(grp)

    enes_dir = project_dir / "data" / "EnesBabyCries"
    if enes_dir.exists():
        for cls_dir in sorted(p for p in enes_dir.iterdir() if p.is_dir()):
            raw_name = cls_dir.name.replace(" ", "_")
            lbl = BROAD_CLASS_MAP.get(raw_name, raw_name) if merge_broad else raw_name
            for wav in sorted(cls_dir.glob("*.wav")):
                paths.append(wav)
                labels.append(lbl)
                groups.append(f"enes_{wav.stem}")

    return paths, labels, groups

SR = 16000
WINDOW = 7.0
N_FFT = 512
HOP = 256
N_MELS = 64


def _mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    fmin, fmax = 50.0, sr / 2.0
    mmin = 2595.0 * np.log10(1.0 + fmin / 700.0)
    mmax = 2595.0 * np.log10(1.0 + fmax / 700.0)
    mels = np.linspace(mmin, mmax, n_mels + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


FBANK = _mel_filterbank()


def load_logmel(path: Path) -> np.ndarray:
    rate, audio = wavfile.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    if rate != SR:
        # Simple linear resample if needed
        duration = len(audio) / rate
        target_len = int(duration * SR)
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
    frames = np.lib.stride_tricks.sliding_window_view(audio, N_FFT)[::HOP]
    spec = np.abs(np.fft.rfft(frames * np.hanning(N_FFT), axis=1)) ** 2
    logmel = np.log(np.maximum(spec @ FBANK.T, 1e-10))
    # Per-clip standardization
    mean = logmel.mean()
    std = logmel.std() + 1e-6
    return ((logmel - mean) / std).T.astype(np.float32)


class CryTypeCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def spec_augment(x: torch.Tensor) -> torch.Tensor:
    # x: (B, 1, M, T)
    b, _, m, t = x.shape
    out = x.clone()
    for i in range(b):
        if torch.rand(1).item() < 0.5:
            f = int(torch.randint(1, 9, (1,)).item())
            f0 = int(torch.randint(0, max(1, m - f), (1,)).item())
            out[i, :, f0 : f0 + f, :] = 0.0
        if torch.rand(1).item() < 0.5:
            w = int(torch.randint(1, 25, (1,)).item())
            t0 = int(torch.randint(0, max(1, t - w), (1,)).item())
            out[i, :, :, t0 : t0 + w] = 0.0
    return out


def train_one_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    num_classes: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[CryTypeCNN, np.ndarray]:
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
    # Cap extreme weights so rare classes don't destabilize gradients
    weights = np.clip(weights, 0.5, 10.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    model = CryTypeCNN(num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ds = TensorDataset(
        torch.from_numpy(X_train[:, None, :, :]),
        torch.from_numpy(y_train).long(),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = spec_augment(xb)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    val_ds = TensorDataset(torch.from_numpy(X_val[:, None, :, :]))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for (xb,) in val_loader:
            logits = model(xb.to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return model, np.concatenate(preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    paths, labels, groups = load_cry_type_data(args.project_dir)
    classes = sorted(set(labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_to_idx[c] for c in labels], dtype=np.int64)
    groups_arr = np.array(groups)

    print(f"Extracting log-Mel spectrograms for {len(paths)} clips...")
    X = np.stack([load_logmel(p) for p in paths], axis=0)
    print(f"Spectrogram tensor shape: {X.shape}")

    sgkf = StratifiedGroupKFold(n_splits=3)
    oof_preds = np.zeros(len(y), dtype=np.int64)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups_arr), start=1):
        _, fold_preds = train_one_fold(
            X[tr_idx], y[tr_idx], X[va_idx], len(classes), args.epochs, args.batch_size, device
        )
        oof_preds[va_idx] = fold_preds
        fold_acc = accuracy_score(y[va_idx], fold_preds)
        fold_bal = balanced_accuracy_score(y[va_idx], fold_preds)
        print(f"Fold {fold}: accuracy={fold_acc:.4f}, balanced_accuracy={fold_bal:.4f}")

    acc = float(accuracy_score(y, oof_preds))
    bal_acc = float(balanced_accuracy_score(y, oof_preds))
    macro_f1 = float(f1_score(y, oof_preds, average="macro"))
    report = classification_report(y, oof_preds, target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, oof_preds).tolist()

    print(f"\nOverall OOF: accuracy={acc:.4f}, balanced_accuracy={bal_acc:.4f}, macro_f1={macro_f1:.4f}")

    # Train final model on all data
    final_model, _ = train_one_fold(
        X, y, X[:1], len(classes), args.epochs, args.batch_size, device
    )
    torch.save(
        {
            "state_dict": final_model.state_dict(),
            "classes": classes,
            "sr": SR,
            "window": WINDOW,
            "n_fft": N_FFT,
            "hop": HOP,
            "n_mels": N_MELS,
        },
        args.output_dir / "cry_type_cnn.pt",
    )

    metrics = {
        "model": "CryTypeCNN on 64-bin log-Mel spectrograms",
        "clips": len(y),
        "classes": classes,
        "evaluation": "3-fold StratifiedGroupKFold by recording UUID",
        "epochs": args.epochs,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "target_accuracy_95pct_reached": acc >= 0.95,
        "confusion_matrix_labels_in_order": classes,
        "confusion_matrix": cm,
        "classification_report": report,
    }
    (args.output_dir / "cry_type_cnn_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved {args.output_dir / 'cry_type_cnn.pt'} and {args.output_dir / 'cry_type_cnn_metrics.json'}")


if __name__ == "__main__":
    main()
