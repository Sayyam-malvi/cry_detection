"""Desktop/Raspberry Pi live microphone screen for the cry detector.

Train the classifier first with train_cry_detector.py, then run:
    python live_monitor.py

This prototype analyzes non-overlapping five-second microphone windows. It is
not an infant-care alarm: the current evaluation detected 0/40 held-out cries.
"""
from __future__ import annotations

import argparse
import threading
import tkinter as tk
from pathlib import Path

try:
    import winsound
except ImportError:  # Linux/macOS fallback uses Tk's default bell.
    winsound = None

import joblib
import numpy as np
import sounddevice as sd

from train_cry_detector import CRY_THRESHOLD, SR, WINDOW, features_from_audio
from cry_analyzer import analyze_intensity

try:
    import torch
    from train_cry_cnn import CryCNN, logmel_spectrogram
except ImportError:  # torch optional: fall back to the joblib SVM pipeline
    torch = None
    CryCNN = None
    logmel_spectrogram = None

CONFIRM_WINDOWS = 2  # consecutive cry-scored windows required before alerting


class CryMonitor:
    """Small Tkinter UI that displays predictions from live microphone audio."""

    def __init__(self, root: tk.Tk, model_path: Path,
                 cnn_path: Path | None = None) -> None:
        self.root = root
        self.model_path = model_path
        self.cnn_path = cnn_path
        self.model = None
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.closing = False
        self.alert_active = False
        self.cry_streak = 0
        self.cnn_model = None
        self.cnn_threshold = CRY_THRESHOLD

        root.title("Automated Cradle | Cry Detection Monitor")
        root.geometry("640x400")
        root.configure(bg="#101820")
        root.minsize(560, 360)

        tk.Label(root, text="AUTOMATED CRADLE", bg="#101820", fg="#9fb3c8",
                 font=("Segoe UI", 12, "bold")).pack(pady=(22, 4))
        tk.Label(root, text="Baby Cry Detection", bg="#101820", fg="white",
                 font=("Segoe UI", 25, "bold")).pack()

        self.result = tk.Label(root, text="READY", bg="#23303c", fg="#dce7f0",
                               font=("Segoe UI", 27, "bold"), width=22, pady=18)
        self.result.pack(pady=18)
        self.score = tk.Label(root, text="Cry score: --", bg="#101820", fg="#dce7f0",
                              font=("Segoe UI", 12))
        self.score.pack()
        self.level = tk.Label(root, text="Microphone level: -- dBFS", bg="#101820",
                              fg="#9fb3c8", font=("Segoe UI", 10))
        self.level.pack(pady=(4, 0))
        self.intensity = tk.Label(root, text="Cry intensity: --", bg="#101820",
                                  fg="#9fb3c8", font=("Segoe UI", 10))
        self.intensity.pack()
        self.status = tk.Label(root, text="Checking for trained model…", bg="#101820",
                               fg="#9fb3c8", font=("Segoe UI", 10))
        self.status.pack(pady=6)
        self.warning = tk.Label(
            root,
            text="PROTOTYPE ONLY — cross-validation is small; test in the target room.",
            bg="#101820", fg="#ffbf69", font=("Segoe UI", 10, "bold"), wraplength=580,
        )
        self.warning.pack(pady=(5, 12))

        buttons = tk.Frame(root, bg="#101820")
        buttons.pack()
        self.start_button = tk.Button(buttons, text="Start listening", command=self.start,
                                      font=("Segoe UI", 11, "bold"), padx=16, pady=8)
        self.start_button.pack(side=tk.LEFT, padx=6)
        self.stop_button = tk.Button(buttons, text="Stop", command=self.stop,
                                     font=("Segoe UI", 11), padx=16, pady=8, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=6)
        tk.Label(root, text="Analyzes 5-second microphone windows at 16 kHz",
                 bg="#101820", fg="#74899b", font=("Segoe UI", 9)).pack(pady=14)

        if cnn_path is not None and cnn_path.exists() and torch is not None:
            try:
                checkpoint = torch.load(cnn_path, map_location="cpu", weights_only=True)
                self.cnn_model = CryCNN()
                self.cnn_model.load_state_dict(checkpoint["state_dict"])
                self.cnn_model.eval()
                self.cnn_threshold = float(checkpoint.get("threshold", 0.5))
                self.model = True  # marker: a classifier is available
                self.status.configure(
                    text=f"Model loaded: {cnn_path} (CNN)", fg="#8bd49c")
            except Exception as exc:
                self.status.configure(text=f"Could not load CNN model: {exc}", fg="#ff7b72")
                self.start_button.configure(state=tk.DISABLED)
        elif model_path.exists():
            try:
                self.model = joblib.load(model_path)
                self.status.configure(text=f"Model loaded: {model_path}", fg="#8bd49c")
            except Exception as exc:
                self.status.configure(text=f"Could not load model: {exc}", fg="#ff7b72")
                self.start_button.configure(state=tk.DISABLED)
        else:
            self.status.configure(
                text="Model not found. Train first: python train_cry_detector.py",
                fg="#ff7b72",
            )
            self.start_button.configure(state=tk.DISABLED)

        root.protocol("WM_DELETE_WINDOW", self.close)

    def start(self) -> None:
        """Start microphone capture on a worker thread so the UI stays responsive."""
        if self.model is None or (self.worker and self.worker.is_alive()):
            return
        self.stop_event.clear()
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.status.configure(text="Listening… analyzing five-second windows", fg="#8bd49c")
        self.worker = threading.Thread(target=self.listen_loop, daemon=True)
        self.worker.start()

    def listen_loop(self) -> None:
        """Record five-second clips and send each clip through the trained pipeline."""
        frames = int(SR * WINDOW)
        while not self.stop_event.is_set():
            try:
                audio = sd.rec(frames, samplerate=SR, channels=1, dtype="float32", blocking=True)
                if self.stop_event.is_set():
                    break
                rms = float(np.sqrt(np.mean(np.square(audio))))
                cry_score = self.score_audio(np.asarray(audio))
                intensity = analyze_intensity(np.asarray(audio).reshape(-1))
                prediction = int(cry_score >= self.active_threshold())
                self.root.after(0, self.show_prediction, prediction, cry_score,
                                rms, intensity)
            except Exception as exc:
                if not self.closing:
                    self.root.after(0, self.show_error, str(exc))
                break
        if not self.closing:
            self.root.after(0, self.listening_stopped)

    def active_threshold(self) -> float:
        return self.cnn_threshold if self.cnn_model is not None else CRY_THRESHOLD

    def score_audio(self, audio: np.ndarray) -> float:
        """Return the cry probability for one five-second mono clip."""
        if self.cnn_model is not None:
            spec = logmel_spectrogram(audio, SR)
            xb = torch.from_numpy(spec[None, None]).float()
            with torch.no_grad():
                return float(torch.sigmoid(self.cnn_model(xb))[0])
        vector = features_from_audio(audio, SR).reshape(1, -1)
        return float(self.model.predict_proba(vector)[0, 1])

    def show_prediction(self, prediction: int, cry_score: float, rms: float,
                        intensity: dict | None = None) -> None:
        """Update the visible label after the worker finishes one audio window."""
        threshold = self.active_threshold()
        if cry_score >= threshold:
            self.cry_streak += 1
        else:
            self.cry_streak = 0
        confirmed = self.cry_streak >= CONFIRM_WINDOWS
        if confirmed:
            self.result.configure(text="CRY DETECTED", bg="#632d32", fg="#ffe6e6")
            if not self.alert_active:
                self.play_alert()
            self.alert_active = True
        elif self.cry_streak == 1:
            self.result.configure(text="POSSIBLE CRY", bg="#4d3a1e", fg="#ffe9c9")
            self.alert_active = False
        else:
            self.result.configure(text="NO CRY DETECTED", bg="#244c3a", fg="#e6ffed")
            self.alert_active = False
        streak_note = f" | streak {self.cry_streak}/{CONFIRM_WINDOWS}" if self.cry_streak else ""
        self.score.configure(
            text=f"Cry score: {cry_score:.1%} | threshold: {threshold:.0%}{streak_note}"
        )
        level_dbfs = 20 * np.log10(max(rms, 1e-8))
        self.level.configure(text=f"Microphone level: {level_dbfs:.1f} dBFS")
        if intensity is not None and intensity.get("grade") != "UNKNOWN":
            self.intensity.configure(
                text=f"Cry intensity: {intensity['grade']} "
                     f"({intensity['rms_dbfs']:.0f} dBFS, "
                     f"pitch {intensity['pitch_hz']:.0f} Hz)")
        else:
            self.intensity.configure(text="Cry intensity: --")

    def play_alert(self) -> None:
        """Play one system notification sound when a cry is first detected."""
        try:
            if winsound is not None:
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            else:
                self.root.bell()
        except Exception:
            # Keep the UI usable if the operating system blocks its sound device.
            self.root.bell()

    def show_error(self, detail: str) -> None:
        """Show microphone or inference errors without crashing the application."""
        self.status.configure(text=f"Audio error: {detail}", fg="#ff7b72")

    def listening_stopped(self) -> None:
        """Restore buttons after Stop or a recording error."""
        self.start_button.configure(state=tk.NORMAL if self.model is not None else tk.DISABLED)
        self.stop_button.configure(state=tk.DISABLED)
        if not self.stop_event.is_set():
            self.status.configure(text="Listening stopped after an audio error", fg="#ff7b72")
        else:
            self.status.configure(text="Stopped", fg="#9fb3c8")

    def stop(self) -> None:
        """Ask the worker to stop after its current five-second recording finishes."""
        self.stop_event.set()
        self.status.configure(text="Stopping after current audio window…", fg="#ffbf69")
        self.stop_button.configure(state=tk.DISABLED)

    def close(self) -> None:
        """Stop capture and close the window."""
        self.closing = True
        self.stop_event.set()
        sd.stop()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Show live baby-cry classification on screen.")
    parser.add_argument("--model", type=Path, default=Path("artifacts/cry_detector.joblib"),
                        help="Path to the trained joblib SVM model")
    parser.add_argument("--cnn-model", type=Path, default=Path("artifacts/cry_cnn.pt"),
                        help="Path to the trained PyTorch CNN model (preferred when present)")
    args = parser.parse_args()
    root = tk.Tk()
    CryMonitor(root, args.model, args.cnn_model)
    root.mainloop()


if __name__ == "__main__":
    main()
