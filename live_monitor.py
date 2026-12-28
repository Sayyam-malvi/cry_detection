"""Desktop/Raspberry Pi live microphone screen for the cry detector.

Train the classifier first with train_cry_detector.py, then run:
    python live_monitor.py

This prototype analyzes non-overlapping five-second microphone windows. It is
not an infant-care alarm: the current evaluation detected 0/40 held-out cries.
"""
from __future__ import annotations

import argparse
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk
from pathlib import Path
from scipy.io import wavfile

try:
    import winsound
except ImportError:  # Linux/macOS fallback uses Tk's default bell.
    winsound = None

import joblib
import numpy as np
import sounddevice as sd

try:
    from train_cry_detector import CRY_THRESHOLD, SR, WINDOW, features_from_audio
except ImportError:
    CRY_THRESHOLD = 0.5
    SR = 16000
    WINDOW = 5.0
    features_from_audio = None
from cry_analyzer import analyze_intensity

try:
    import torch
    from train_cry_cnn import CryCNN, logmel_spectrogram
except ImportError:  # torch optional: fall back to the joblib SVM pipeline
    torch = None
    CryCNN = None
    logmel_spectrogram = None

try:
    from train_cry_type_cnn import (
        CryTypeCNN,
        FBANK as TYPE_FBANK,
        HOP as TYPE_HOP,
        N_FFT as TYPE_N_FFT,
        WINDOW as TYPE_WINDOW,
    )
except ImportError:
    CryTypeCNN = None
    TYPE_FBANK = None
    TYPE_HOP = 256
    TYPE_N_FFT = 512
    TYPE_WINDOW = 7.0

CONFIRM_WINDOWS = 1  # cry-scored windows required before alerting


class CryMonitor:
    """Small Tkinter UI that displays predictions from live microphone audio."""

    def __init__(self, root: tk.Tk, model_path: Path,
                 cnn_path: Path | None = None,
                 device: int | None = None) -> None:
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
        self.type_model = None
        self.type_classes: list[str] = []
        self.cry_since: float | None = None   # time.monotonic() when cry began
        self.cry_since_wall: float | None = None
        self.peak_score = 0.0
        self.event_log = Path("artifacts/cry_events.csv")

        root.title("Automated Cradle | Cry Detection Monitor")
        root.geometry("640x520")
        root.configure(bg="#101820")
        root.minsize(560, 480)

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
        self.cry_type_label = tk.Label(root, text="Cry type: --", bg="#101820",
                                       fg="#9fb3c8", font=("Segoe UI", 10, "bold"))
        self.cry_type_label.pack()
        self.duration = tk.Label(root, text="Cry duration: --", bg="#101820",
                                 fg="#9fb3c8", font=("Segoe UI", 10, "bold"))
        self.duration.pack()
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
        self.test_button = tk.Button(buttons, text="Test WAV file", command=self.test_wav,
                                     font=("Segoe UI", 11), padx=16, pady=8)
        self.test_button.pack(side=tk.LEFT, padx=6)

        mic_frame = tk.Frame(root, bg="#101820")
        mic_frame.pack(pady=(10, 0))
        tk.Label(mic_frame, text="Microphone:", bg="#101820", fg="#9fb3c8",
                 font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 6))
        self.input_devices = [
            (i, d["name"]) for i, d in enumerate(sd.query_devices())
            if d.get("max_input_channels", 0) > 0
        ]
        self.mic_var = tk.StringVar()
        mic_labels = [f"{i}: {name}" for i, name in self.input_devices]
        default_in = device if device is not None else sd.default.device[0]
        selected_label = next(
            (f"{i}: {name}" for i, name in self.input_devices if i == default_in),
            mic_labels[0] if mic_labels else "",
        )
        self.mic_var.set(selected_label)
        self.mic_menu = ttk.Combobox(
            mic_frame, textvariable=self.mic_var, values=mic_labels,
            state="readonly", width=48,
        )
        self.mic_menu.pack(side=tk.LEFT)

        thresh_frame = tk.Frame(root, bg="#101820")
        thresh_frame.pack(pady=(8, 0))
        tk.Label(thresh_frame, text="Sensitivity threshold:", bg="#101820", fg="#9fb3c8",
                 font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(0, 6))
        self.threshold_var = tk.DoubleVar(value=0.30)
        self.threshold_scale = tk.Scale(
            thresh_frame, from_=0.10, to=0.90, resolution=0.05,
            orient=tk.HORIZONTAL, variable=self.threshold_var,
            bg="#101820", fg="#dce7f0", highlightthickness=0, length=200,
        )
        self.threshold_scale.pack(side=tk.LEFT)

        tk.Label(root, text="Analyzes 5-second microphone windows at 16 kHz",
                 bg="#101820", fg="#74899b", font=("Segoe UI", 9)).pack(pady=10)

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
                type_path = cnn_path.parent / "cry_type_cnn.pt"
                if type_path.exists() and CryTypeCNN is not None:
                    try:
                        t_ckpt = torch.load(type_path, map_location="cpu", weights_only=True)
                        self.type_classes = list(t_ckpt["classes"])
                        self.type_model = CryTypeCNN(num_classes=len(self.type_classes))
                        self.type_model.load_state_dict(t_ckpt["state_dict"])
                        self.type_model.eval()
                    except Exception:
                        self.type_model = None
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

    def _selected_device(self) -> int | None:
        val = self.mic_var.get()
        if ":" in val:
            try:
                return int(val.split(":", 1)[0])
            except ValueError:
                return None
        return None

    def listen_loop(self) -> None:
        """Record five-second clips and send each clip through the trained pipeline."""
        frames = int(SR * WINDOW)
        device_idx = self._selected_device()
        while not self.stop_event.is_set():
            try:
                audio = sd.rec(frames, samplerate=SR, channels=1, dtype="float32",
                               blocking=True, device=device_idx)
                if self.stop_event.is_set():
                    break
                rms = float(np.sqrt(np.mean(np.square(audio))))
                cry_score = self.score_audio(np.asarray(audio))
                intensity = analyze_intensity(np.asarray(audio).reshape(-1))
                prediction = int(cry_score >= self.active_threshold())
                cry_type = self.predict_cry_type(np.asarray(audio)) if prediction else None
                self.root.after(0, self.show_prediction, prediction, cry_score,
                                rms, intensity, cry_type)
            except Exception as exc:
                if not self.closing:
                    self.root.after(0, self.show_error, str(exc))
                break
        if not self.closing:
            self.root.after(0, self.listening_stopped)

    def active_threshold(self) -> float:
        if hasattr(self, "threshold_var"):
            return float(self.threshold_var.get())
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

    def predict_cry_type(self, audio: np.ndarray) -> tuple[str, float] | None:
        """Classify the cry type using the Stage 2 CryTypeCNN if loaded."""
        if self.type_model is None or TYPE_FBANK is None or torch is None:
            return None
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        max_val = float(np.max(np.abs(x))) if len(x) else 0.0
        if max_val > 0:
            x = x / max_val
        needed = int(TYPE_WINDOW * SR)
        if len(x) < needed:
            x = np.pad(x, (0, needed - len(x)))
        else:
            x = x[:needed]
        frames = np.lib.stride_tricks.sliding_window_view(x, TYPE_N_FFT)[::TYPE_HOP]
        spec = np.abs(np.fft.rfft(frames * np.hanning(TYPE_N_FFT), axis=1)) ** 2
        logmel = np.log(np.maximum(spec @ TYPE_FBANK.T, 1e-10))
        logmel = ((logmel - logmel.mean()) / (logmel.std() + 1e-6)).T.astype(np.float32)
        xb = torch.from_numpy(logmel[None, None]).float()
        with torch.no_grad():
            probs = torch.softmax(self.type_model(xb), dim=1)[0]
            idx = int(torch.argmax(probs))
            return self.type_classes[idx], float(probs[idx])

    def show_prediction(self, prediction: int, cry_score: float, rms: float,
                        intensity: dict | None = None,
                        cry_type: tuple[str, float] | None = None) -> None:
        """Update the visible label after the worker finishes one audio window."""
        threshold = self.active_threshold()
        now = time.monotonic()
        if cry_score >= threshold:
            self.cry_streak += 1
            if self.cry_since is None:
                self.cry_since = now
                self.cry_since_wall = time.time()
            self.peak_score = max(self.peak_score, cry_score)
        else:
            self.cry_streak = 0
        confirmed = self.cry_streak >= CONFIRM_WINDOWS
        if confirmed:
            elapsed = now - (self.cry_since or now)
            if elapsed >= 120:
                status = "ESCALATING CRY"
            elif elapsed >= 30:
                status = "PROLONGED CRY"
            else:
                status = "CRY DETECTED"
            self.result.configure(text=status, bg="#632d32", fg="#ffe6e6")
            if not self.alert_active:
                self.play_alert()
            self.alert_active = True
        elif self.cry_streak == 1:
            self.result.configure(text="POSSIBLE CRY", bg="#4d3a1e", fg="#ffe9c9")
            self.alert_active = False
        else:
            if self.cry_since is not None:
                self._log_cry_event(now)
                self.cry_since = None
                self.cry_since_wall = None
                self.peak_score = 0.0
            self.result.configure(text="NO CRY DETECTED", bg="#244c3a", fg="#e6ffed")
            self.alert_active = False
        streak_note = f" | streak {self.cry_streak}/{CONFIRM_WINDOWS}" if self.cry_streak else ""
        self.score.configure(
            text=f"Cry score: {cry_score:.1%} | threshold: {threshold:.0%}{streak_note}"
        )
        if self.cry_since is not None:
            self.duration.configure(
                text=f"Cry duration: {now - self.cry_since:.0f}s "
                     f"(peak score {self.peak_score:.0%})")
        else:
            self.duration.configure(text="Cry duration: --")
        level_dbfs = 20 * np.log10(max(rms, 1e-8))
        self.level.configure(text=f"Microphone level: {level_dbfs:.1f} dBFS")
        if intensity is not None and intensity.get("grade") != "UNKNOWN":
            self.intensity.configure(
                text=f"Cry intensity: {intensity['grade']} "
                     f"({intensity['rms_dbfs']:.0f} dBFS, "
                     f"pitch {intensity['pitch_hz']:.0f} Hz)")
        else:
            self.intensity.configure(text="Cry intensity: --")
        if cry_type is not None:
            label, conf = cry_type
            self.cry_type_label.configure(
                text=f"Cry type: {label.replace('_', ' ')} ({conf:.0%})", fg="#ffe6e6")
        else:
            self.cry_type_label.configure(text="Cry type: --", fg="#9fb3c8")

    def _log_cry_event(self, ended_monotonic: float) -> None:
        """Append a completed cry episode to artifacts/cry_events.csv."""
        if self.cry_since is None:
            return
        try:
            self.event_log.parent.mkdir(parents=True, exist_ok=True)
            new_file = not self.event_log.exists() or self.event_log.stat().st_size == 0
            with self.event_log.open("a", encoding="utf-8") as f:
                if new_file:
                    f.write("start_iso,end_iso,duration_s,peak_score\n")
                start_iso = time.strftime("%Y-%m-%dT%H:%M:%S",
                                          time.localtime(self.cry_since_wall or time.time()))
                end_iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())
                f.write(f"{start_iso},{end_iso},{ended_monotonic - self.cry_since:.1f},"
                        f"{self.peak_score:.3f}\n")
        except Exception:
            pass  # logging must never break the monitor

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

    def test_wav(self) -> None:
        """Load a WAV file and run it through the cry detector."""
        if self.model is None:
            return
        path = filedialog.askopenfilename(
            title="Select a WAV file to test",
            filetypes=[("WAV files", "*.wav"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            rate, data = wavfile.read(path)
            audio = np.asarray(data, dtype=np.float32)
            if np.issubdtype(data.dtype, np.integer):
                audio = audio / float(np.iinfo(data.dtype).max)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if rate != SR and len(audio) > 0:
                new_len = int(round(len(audio) * SR / rate))
                audio = np.interp(
                    np.linspace(0, len(audio) - 1, new_len, dtype=np.float32),
                    np.arange(len(audio), dtype=np.float32),
                    audio,
                ).astype(np.float32)
            rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
            cry_score = self.score_audio(audio)
            intensity = analyze_intensity(audio.reshape(-1))
            prediction = int(cry_score >= self.active_threshold())
            cry_type = self.predict_cry_type(audio) if prediction else None
            self.status.configure(text=f"Tested file: {Path(path).name}", fg="#8bd49c")
            self.show_prediction(prediction, cry_score, rms, intensity, cry_type)
        except Exception as exc:
            self.show_error(f"WAV test failed: {exc}")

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
    parser.add_argument("--device", type=int, default=None,
                        help="Input audio device index (optional)")
    args = parser.parse_args()
    root = tk.Tk()
    CryMonitor(root, args.model, args.cnn_model, args.device)
    root.mainloop()


if __name__ == "__main__":
    main()
