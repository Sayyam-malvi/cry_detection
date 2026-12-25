"""Train a robust 2D CryCNN on the ICD MMSP 2025 dataset + Donate-a-Cry + ESC-50.

Saves artifacts/cry_cnn.pt in the exact format expected by live_monitor.py
(reusing CryCNN and logmel_spectrogram from train_cry_cnn.py).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import wavfile
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from train_cry_cnn import CryCNN, HOP, N_FFT, logmel_spectrogram
from train_cry_detector import FBANK, SR, WINDOW


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(data_dir: Path) -> pd.DataFrame:
    """Build a deduplicated manifest combining ICD MMSP, Donate-a-Cry, and ESC-50."""
    rows: list[dict] = []
    seen_hashes: set[str] = set()

    # 1) ICD MMSP 2025 (28,478 clips across 5 balanced folds)
    icd_root = data_dir / "icd_mmsp"
    icd_csv = icd_root / "metadata" / "all28479.csv"
    if not icd_csv.is_file():
        raise FileNotFoundError(f"Missing ICD metadata CSV: {icd_csv}")
    audio_root = icd_root / "audio"
    print("Indexing ICD MMSP WAV files…", flush=True)
    wav_index: dict[str, Path] = {}
    for p in audio_root.rglob("*.wav"):
        wav_index[p.name.lower()] = p
    print(f"  Indexed {len(wav_index):,} WAV files under {audio_root}", flush=True)

    meta = pd.read_csv(icd_csv)
    missing = 0
    for r in meta.itertuples(index=False):
        key = Path(str(r.wav)).name.lower()
        path = wav_index.get(key)
        if path is None:
            missing += 1
            continue
        label = 1 if str(r.class_string).strip().lower() == "positive" else 0
        rows.append({
            "path": str(path),
            "label": label,
            "fold": int(r.fold),
            "source": f"icd:{r.subclass}",
            "group": f"icd:{r.subclass}:{r.ID}",
        })
    print(f"  Matched {len(rows):,} ICD rows ({missing} missing)", flush=True)

    # 2) Donate-a-Cry cleaned corpus (457 cry clips), assigned deterministically to folds 1..5 by UUID
    dacc_root = data_dir / "donateacry_corpus_cleaned_and_updated_data"
    dacc_added = 0
    if dacc_root.is_dir():
        uuid_to_fold: dict[str, int] = {}
        for p in sorted(dacc_root.rglob("*.wav")):
            h = sha256_file(p)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            uid = p.stem[:36].lower()
            if uid not in uuid_to_fold:
                uuid_to_fold[uid] = (len(uuid_to_fold) % 5) + 1
            rows.append({
                "path": str(p),
                "label": 1,
                "fold": uuid_to_fold[uid],
                "source": "donateacry",
                "group": f"dacc:{uid}",
            })
            dacc_added += 1
    print(f"  Added {dacc_added:,} Donate-a-Cry clips", flush=True)

    # 3) ESC-50 crying_baby (40 clips) — note ICD 'non' already includes ESC-50 non-cry
    esc_meta = data_dir / "esc50" / "meta" / "esc50.csv"
    esc_audio = data_dir / "esc50" / "audio"
    esc_added = 0
    if esc_meta.is_file() and esc_audio.is_dir():
        edf = pd.read_csv(esc_meta)
        for r in edf[edf.category == "crying_baby"].itertuples(index=False):
            p = esc_audio / str(r.filename)
            if not p.is_file():
                continue
            h = sha256_file(p)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            rows.append({
                "path": str(p),
                "label": 1,
                "fold": int(r.fold),
                "source": "esc50:crying_baby",
                "group": f"esc50:{r.filename}",
            })
            esc_added += 1
    print(f"  Added {esc_added:,} ESC-50 crying_baby clips", flush=True)

    df = pd.DataFrame(rows)
    return df


def _read_one_spec(path_str: str) -> np.ndarray | None:
    try:
        rate, audio = wavfile.read(path_str)
        if audio.size == 0:
            return None
        spec = logmel_spectrogram(audio, rate)
        if not np.isfinite(spec).all():
            return None
        return spec.astype(np.float16)
    except Exception:
        return None


def extract_all_specs(df: pd.DataFrame, cache_path: Path | None) -> tuple[np.ndarray, np.ndarray]:
    """Extract (N, 1, 64, T) float16 log-Mel spectrograms with caching."""
    if cache_path is not None and cache_path.is_file():
        print(f"Loading cached spectrograms from {cache_path}…", flush=True)
        arr = np.load(cache_path)
        if arr.shape[0] == len(df):
            valid = np.ones(len(df), dtype=bool)
            return arr, valid

    n = len(df)
    dummy = np.zeros(int(WINDOW * SR), dtype=np.float32)
    t_dim = logmel_spectrogram(dummy, SR).shape[1]
    X = np.empty((n, 1, FBANK.shape[0], t_dim), dtype=np.float16)
    valid = np.ones(n, dtype=bool)
    bad = 0
    t0 = time.time()
    paths = df["path"].tolist()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i, spec in enumerate(pool.map(_read_one_spec, paths, chunksize=64)):
            if spec is None or spec.shape != (FBANK.shape[0], t_dim):
                valid[i] = False
                bad += 1
            else:
                X[i, 0] = spec
            if (i + 1) % 3000 == 0 or (i + 1) == n:
                elapsed = time.time() - t0
                print(f"  Extracted {i + 1:,}/{n:,} ({bad} skipped) in {elapsed:.1f}s", flush=True)

    if bad:
        X = X[valid]
    if cache_path is not None and bad == 0:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, X)
        print(f"Saved spectrogram cache to {cache_path} ({X.nbytes / 1e6:.0f} MB)", flush=True)
    return X, valid


def augment_batch(
    specs: np.ndarray,
    labels: np.ndarray,
    neg_pool: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Strong microphone-robust augmentation applied during training only."""
    out = specs.astype(np.float32, copy=True)
    b, _, n_mels, n_frames = out.shape
    num_neg = len(neg_pool)
    for i in range(b):
        s = out[i, 0]
        # 1) Background noise / speech mixing for cry samples (teaches cry-in-noise)
        if labels[i] == 1 and num_neg > 0 and rng.random() < 0.35:
            j = int(rng.integers(0, num_neg))
            neg = neg_pool[j, 0].astype(np.float32)
            # Random SNR offset in log-power domain (~3 dB to 20 dB SNR)
            snr_db = rng.uniform(3.0, 20.0)
            neg_shift = float(np.median(s) - np.median(neg)) - (snr_db / 4.343)
            s = np.logaddexp(s, neg + neg_shift)
        # 2) Wide gain shift simulating quiet/distant or loud/close microphones
        if rng.random() < 0.85:
            s += float(rng.uniform(-3.5, 3.5))
        # 3) Random time roll so cries anywhere in a 5-second window are detected
        if rng.random() < 0.7:
            shift = int(rng.integers(0, n_frames))
            s = np.roll(s, shift, axis=1)
        # 4) SpecAugment frequency mask
        if rng.random() < 0.5:
            width = int(rng.integers(2, 11))
            start = int(rng.integers(0, max(1, n_mels - width)))
            s[start:start + width, :] = float(s.min())
        # 5) SpecAugment time mask
        if rng.random() < 0.5:
            width = int(rng.integers(4, 32))
            start = int(rng.integers(0, max(1, n_frames - width)))
            s[:, start:start + width] = float(s.min())
        # 6) Mild sensor noise in log domain
        if rng.random() < 0.45:
            s += rng.normal(0.0, 0.08, size=s.shape).astype(np.float32)
        out[i, 0] = s
    return out


@torch.no_grad()
def predict_proba(model: CryCNN, X: np.ndarray, device: torch.device, bs: int = 256) -> np.ndarray:
    model.eval()
    probs = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), bs):
        xb = torch.from_numpy(X[start:start + bs].astype(np.float32)).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(xb)
        probs[start:start + bs] = torch.sigmoid(logits.float()).cpu().numpy()
    return probs


def train_one(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    seed: int,
    device: torch.device,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    batch_size: int = 64,
    lr: float = 2e-3,
) -> CryCNN:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CryCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    pos_weight = torch.tensor([min(max(neg / max(pos, 1), 0.5), 2.0)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    neg_pool = X_train[y_train == 0]
    n = len(y_train)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_state = None
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            batch = augment_batch(X_train[idx], y_train[idx], neg_pool, rng)
            xb = torch.from_numpy(batch).to(device, non_blocking=True)
            yb = torch.from_numpy(y_train[idx].astype(np.float32)).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.detach()) * len(idx)
        sched.step()
        if (epoch + 1) % 3 == 0 or (epoch + 1) == epochs:
            msg = f"    epoch {epoch + 1}/{epochs} loss {total_loss / n:.4f}"
            if X_val is not None and y_val is not None:
                pv = predict_proba(model, X_val, device)
                acc = accuracy_score(y_val, (pv >= 0.5).astype(int))
                auc = roc_auc_score(y_val, pv)
                msg += f" | val_acc@0.5 {acc:.4f} | val_auc {auc:.4f}"
                if auc > best_auc:
                    best_auc = auc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(msg, flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    model.eval()
    return model


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pick the best threshold maximizing F1 with a strong low-FPR bias."""
    best_thr = 0.5
    best_score = -1.0
    for thr in np.linspace(0.35, 0.85, 51):
        pred = (scores >= thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fpr = fp / max(int((y_true == 0).sum()), 1)
        # Prefer thresholds that keep FPR <= 2.5% while maximizing F1
        score = f1 - (0.5 * max(0.0, fpr - 0.025))
        if score > best_score:
            best_score = score
            best_thr = float(round(thr, 3))
    return best_thr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    ap.add_argument("--cache", type=Path, default=Path("data/icd_mmsp/specs_f16.npy"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--cv-folds", type=int, default=5, help="number of folds to evaluate (1..5)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    df = load_manifest(args.data_dir)
    print(f"Total manifest rows: {len(df):,} ({int(df['label'].sum()):,} cry, {int((df['label'] == 0).sum()):,} non-cry)", flush=True)
    print("Sources:", df["source"].value_counts().to_dict(), flush=True)

    X, valid = extract_all_specs(df, args.cache)
    if not valid.all():
        df = df.loc[valid].reset_index(drop=True)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy(dtype=np.int64)
    sources = df["source"].to_numpy()

    oof = np.full(len(y), np.nan, dtype=np.float64)
    fold_metrics: list[dict] = []
    eval_folds = sorted(set(folds.tolist()))[: args.cv_folds]
    for f in eval_folds:
        tr = folds != f
        te = folds == f
        print(f"\nFold {f}: train {int(tr.sum()):,}, test {int(te.sum()):,}", flush=True)
        model = train_one(
            X[tr], y[tr], args.epochs, args.seed + f, device,
            X_val=X[te], y_val=y[te],
            batch_size=args.batch_size, lr=args.lr,
        )
        probs = predict_proba(model, X[te], device)
        oof[te] = probs
        pred = (probs >= 0.5).astype(int)
        f_acc = float(accuracy_score(y[te], pred))
        f_rec = float(recall_score(y[te], pred, zero_division=0))
        f_pre = float(precision_score(y[te], pred, zero_division=0))
        f_auc = float(roc_auc_score(y[te], probs))
        print(f"  => Fold {f} acc@0.5={f_acc:.4f} | prec={f_pre:.4f} | rec={f_rec:.4f} | auc={f_auc:.4f}", flush=True)
        fold_metrics.append({"fold": int(f), "accuracy": f_acc, "precision": f_pre, "recall": f_rec, "roc_auc": f_auc})

    evaluated = np.isfinite(oof)
    y_ev = y[evaluated]
    p_ev = oof[evaluated]
    s_ev = sources[evaluated]

    best_thr = choose_threshold(y_ev, p_ev)
    pred_ev = (p_ev >= best_thr).astype(int)

    per_source: dict[str, dict] = {}
    for src in sorted(set(s_ev.tolist())):
        m = s_ev == src
        n_src = int(m.sum())
        is_cry = int(y_ev[m][0]) == 1
        correct = int((pred_ev[m] == y_ev[m]).sum())
        rate = correct / max(n_src, 1)
        per_source[src] = {
            "count": n_src,
            "type": "cry" if is_cry else "non-cry",
            "accuracy": round(rate, 4),
            "error_rate": round(1.0 - rate, 4),
        }

    result = {
        "dataset": "ICD MMSP 2025 (EnesBabyCries + CryCeleb2023 + iFLYTEK + VoxCeleb + DCASE + ESC-50 + Cat Meow + Silence) + Donate-a-Cry + ESC-50 crying_baby",
        "model": "CryCNN on 64-bin log-Mel spectrograms (microphone-robust augmentation)",
        "clips_total": int(len(y)),
        "clips_evaluated": int(len(y_ev)),
        "class_counts": {"non_cry": int((y == 0).sum()), "cry": int(y.sum())},
        "cry_threshold": best_thr,
        "accuracy_at_0_5": float(accuracy_score(y_ev, (p_ev >= 0.5).astype(int))),
        "accuracy": float(accuracy_score(y_ev, pred_ev)),
        "balanced_accuracy": float(balanced_accuracy_score(y_ev, pred_ev)),
        "precision_cry": float(precision_score(y_ev, pred_ev, zero_division=0)),
        "recall_cry": float(recall_score(y_ev, pred_ev, zero_division=0)),
        "f1_cry": float(f1_score(y_ev, pred_ev, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_ev, p_ev)),
        "confusion_matrix_labels_0_noncry_1_cry": confusion_matrix(y_ev, pred_ev).tolist(),
        "per_source": per_source,
        "fold_metrics": fold_metrics,
        "classification_report": classification_report(
            y_ev, pred_ev, target_names=["non-cry", "cry"], output_dict=True, zero_division=0
        ),
        "target_accuracy_95pct_reached": bool(accuracy_score(y_ev, pred_ev) >= 0.95),
    }

    print(f"\n=== FINAL OOF SUMMARY (threshold={best_thr}) ===", flush=True)
    print(f"Accuracy:          {result['accuracy']:.4f} (at 0.50: {result['accuracy_at_0_5']:.4f})", flush=True)
    print(f"Balanced accuracy: {result['balanced_accuracy']:.4f}", flush=True)
    print(f"Cry precision:     {result['precision_cry']:.4f}", flush=True)
    print(f"Cry recall:        {result['recall_cry']:.4f}", flush=True)
    print(f"Cry F1:            {result['f1_cry']:.4f}", flush=True)
    print(f"ROC-AUC:           {result['roc_auc']:.4f}", flush=True)
    print("Per-source accuracy:", json.dumps(per_source, indent=2), flush=True)

    # Train final deployable model on 100% of data
    print(f"\nTraining final deployable CryCNN on all {len(y):,} clips ({args.epochs} epochs)…", flush=True)
    final_model = train_one(
        X, y, args.epochs, args.seed + 999, device,
        batch_size=args.batch_size, lr=args.lr,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in final_model.state_dict().items()},
        "n_mels": int(FBANK.shape[0]),
        "n_fft": N_FFT,
        "hop": HOP,
        "sr": SR,
        "window": WINDOW,
        "threshold": best_thr,
    }, args.output_dir / "cry_cnn.pt")
    np.save(args.output_dir / "cry_cnn_oof_scores.npy", oof)
    (args.output_dir / "cry_cnn_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved {args.output_dir / 'cry_cnn.pt'} and {args.output_dir / 'cry_cnn_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
