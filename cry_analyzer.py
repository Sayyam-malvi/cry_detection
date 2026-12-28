"""Acoustic cry-intensity analyzer.

Computes measurable cry characteristics — loudness, fundamental frequency
(pitch), pitch variability, and spectral centroid — and maps them to a
gross LOW / MEDIUM / HIGH intensity grade.

This is a signal-analysis module, NOT a trained classifier: intensity is
derived from calibrated acoustic thresholds, so there is no accuracy claim.
Cry *cause* remains undetermined; this describes how the cry sounds.
"""
from __future__ import annotations

import numpy as np

try:
    from train_cry_detector import SR, prepare_audio
except ImportError:
    from train_cry_cnn import SR, prepare_audio

# Calibration constants (see artifacts/intensity_calibration.json for the
# measured distributions they were derived from).
LOUD_QUIET_DB = -38.0    # below -> contributes "low"
LOUD_LOUD_DB = -22.0     # above -> contributes "high"
PITCH_LOW_HZ = 250.0
PITCH_HIGH_HZ = 500.0
PITCH_RANGE_HZ = 120.0   # std above this -> "high arousal"


def _rms_dbfs(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    return 20.0 * np.log10(max(rms, 1e-8))


def _pitch_hz(audio: np.ndarray, sr: int = SR,
              fmin: float = 80.0, fmax: float = 800.0) -> tuple[float, float]:
    """Estimate median fundamental frequency and its std via autocorrelation.

    Returns (median_hz, std_hz); (0.0, 0.0) when no clear pitch is found.
    """
    # Work on 40 ms frames with 50% hop over at most ~2 s of audio.
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    n_frames = max(1, min(len(audio) // hop, int(2.0 * sr) // hop))
    window = np.hanning(frame)
    lag_min, lag_max = int(sr / fmax), int(sr / fmin)
    pitches = []
    for i in range(n_frames):
        seg = audio[i * hop:i * hop + frame]
        if len(seg) < frame:
            break
        seg = seg * window
        energy = float(np.dot(seg, seg))
        if energy < 1e-6:
            continue
        corr = np.correlate(seg, seg, mode="full")[frame - 1:]
        corr = corr / max(energy, 1e-12)
        # Unbiased normalization: divide by the overlapping energy at each lag
        # so short lags do not win purely from having more overlap.
        overlap = np.arange(len(corr), 0, -1, dtype=np.float64)
        corr = corr * (frame / overlap)
        if len(corr) <= lag_max:
            continue
        # Normalized autocorrelation peak within the pitch lag range.
        window_corr = corr[lag_min:lag_max + 1]
        peak_lag = int(np.argmax(window_corr)) + lag_min
        if corr[peak_lag] < 0.3:  # too weak to trust
            continue
        pitches.append(sr / peak_lag)
    if len(pitches) < 3:
        return 0.0, 0.0
    arr = np.asarray(pitches)
    return float(np.median(arr)), float(np.std(arr))


def _spectral_centroid(audio: np.ndarray, sr: int = SR) -> float:
    spec = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    freqs = np.fft.rfftfreq(len(audio), 1.0 / sr)
    total = spec.sum()
    return float((spec * freqs).sum() / total) if total > 0 else 0.0


def analyze_intensity(audio: np.ndarray, rate: int = SR) -> dict:
    """Return acoustic cry descriptors and a LOW/MEDIUM/HIGH grade."""
    x = prepare_audio(audio, rate)
    if len(x) < int(0.25 * SR):  # too short to analyze
        return {"grade": "UNKNOWN", "rms_dbfs": -120.0, "pitch_hz": 0.0,
                "pitch_std_hz": 0.0, "spectral_centroid_hz": 0.0}
    db = _rms_dbfs(x)
    pitch, pitch_std = _pitch_hz(x)
    centroid = _spectral_centroid(x)

    loud_score = 0 if db < LOUD_QUIET_DB else (2 if db > LOUD_LOUD_DB else 1)
    pitch_score = 0
    if pitch > 0:
        pitch_score = 0 if pitch < PITCH_LOW_HZ else (2 if pitch > PITCH_HIGH_HZ else 1)
    var_score = 1 if pitch_std > PITCH_RANGE_HZ else 0
    total = loud_score + pitch_score + var_score
    grade = "LOW" if total <= 2 else ("MEDIUM" if total <= 4 else "HIGH")
    return {
        "grade": grade,
        "rms_dbfs": round(db, 1),
        "pitch_hz": round(pitch, 1),
        "pitch_std_hz": round(pitch_std, 1),
        "spectral_centroid_hz": round(centroid, 1),
    }
