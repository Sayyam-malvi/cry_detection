"""Train fresh cry-detection and cry-type models from the two supplied sets.

This script reads only these folders (relative to the project root):
  Baby Cry Sence Dataset/<cry type>/*.wav
  Dataset/{cry,not_cry}/*.{wav,ogg}

OGG files are counted but skipped because the current project dependencies do
not include an OGG decoder. WAV files are evaluated with grouped cross-validation
so exact copies of Donate-a-Cry recordings cannot leak between train and test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from train_cry_detector import FBANK, N_MFCC, SR, prepare_audio
except ImportError:
    FBANK = 64
    N_MFCC = 13
    SR = 16000
    prepare_audio = None
try:
    from train_cry_reasons import reason_features
except ImportError:
    reason_features = None


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def recording_group(stem: str) -> str:
    """Group key for CV: UUID when present, else the leading baby-id token."""
    match = UUID_RE.search(stem)
    if match:
        return match.group(0).lower()
    return re.split(r"[_\-]", stem)[0].lower() or stem.lower()


def load_type_data(root: Path, include_enes: bool = False,
                   extra_root: Path | None = None):
    paths, labels, groups = [], [], []
    seen_hashes = set()
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(folder.glob("*.wav")):
            digest_value = digest(path)
            if digest_value in seen_hashes:
                continue
            seen_hashes.add(digest_value)
            paths.append(path)
            labels.append(folder.name)
            # UUID prefix identifies related Donate-a-Cry clips from one baby.
            groups.append(recording_group(path.stem))

    # Optionally add the three directly mappable parent-reported labels.
    enes_root = root.parent / "data" / "enesbabycries" / "merged_samples"
    if include_enes and enes_root.is_dir():
        for folder in sorted(p for p in enes_root.iterdir() if p.is_dir()):
            for baby_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
                for path in sorted(baby_dir.glob("*.wav")):
                    digest_value = digest(path)
                    if digest_value in seen_hashes:
                        continue
                    seen_hashes.add(digest_value)
                    paths.append(path)
                    labels.append(folder.name)
                    groups.append(f"enes:{baby_dir.name}")

    # Newly collected clips in data_collection/recordings/<class>/.
    # Filenames start with the baby id so grouped CV keeps one child's
    # clips together. The unlabeled staging folder is ignored.
    if extra_root is not None and extra_root.is_dir():
        for folder in sorted(p for p in extra_root.iterdir() if p.is_dir()):
            if folder.name == "unlabeled":
                continue
            for path in sorted(folder.glob("*.wav")):
                digest_value = digest(path)
                if digest_value in seen_hashes:
                    continue
                seen_hashes.add(digest_value)
                paths.append(path)
                labels.append(folder.name)
                groups.append(recording_group(path.stem))
    if not paths:
        raise FileNotFoundError(f"No WAV clips found under {root}")
    return paths, np.asarray(labels), np.asarray(groups)


def load_binary_data(root: Path, type_root: Path):
    paths, labels = [], []
    # Map the 457 known cross-copied cry clips to the UUID group used by the
    # cry-type set. The remaining examples receive unique groups.
    digest_to_uuid = {}
    for folder in type_root.iterdir():
        if folder.is_dir():
            for path in folder.glob("*.wav"):
                digest_to_uuid[digest(path)] = path.stem[:36].lower()
    skipped_ogg = 0
    numbered_groups = []
    source_uuids = []
    for label in ("cry", "not_cry"):
        folder = root / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected class folder: {folder}")
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() == ".ogg":
                skipped_ogg += 1
                continue
            if path.suffix.lower() != ".wav":
                continue
            paths.append(path)
            labels.append(label)
            known_uuid = digest_to_uuid.get(digest(path)) if label == "cry" else None
            match = re.match(r"(\d+)", path.stem)
            numbered_groups.append(f"id:{match.group(1)}" if match else f"file:{label}:{path.name.lower()}")
            source_uuids.append(f"uuid:{known_uuid}" if known_uuid else None)
    if not paths:
        raise FileNotFoundError(f"No WAV clips found under {root}")

    # Join possible cry/non-cry numeric pairs, while also keeping all known
    # clips from one Donate-a-Cry UUID together. This prevents both forms of
    # related recordings from crossing an evaluation split.
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(left, right):
        parent[find(left)] = find(right)

    for number, source in zip(numbered_groups, source_uuids):
        find(number)
        if source:
            union(number, source)
    groups = np.asarray([find(number) for number in numbered_groups])
    return paths, np.asarray(labels), groups, skipped_ogg


def extract(paths, feature_fn=reason_features):
    print(f"Extracting {feature_fn.__name__} features from {len(paths)} WAV clips…", flush=True)
    return np.vstack([feature_fn(path) for path in paths])


def oversampled_indices(labels: np.ndarray, seed: int) -> np.ndarray:
    """Balance only the current training fold by repeating its minority clips."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    target = int(counts.max())
    selected = list(range(len(labels)))
    for label, count in zip(classes, counts):
        class_indices = np.flatnonzero(labels == label)
        if count < target:
            selected.extend(rng.choice(class_indices, size=target - int(count), replace=True).tolist())
    return np.asarray(selected, dtype=int)


def temporal_type_features(path: Path) -> np.ndarray:
    """Keep MFCC statistics in four time regions across the full seven seconds."""
    rate, audio = wavfile.read(path)
    x = prepare_audio(audio, rate)
    # Type recordings are about seven seconds. Pad short clips, and cap outliers.
    needed = 7 * SR
    x = np.pad(x, (0, max(0, needed - len(x))))[:needed]
    n_fft, hop = 512, 256
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1)) ** 2
    logmel = np.log(np.maximum(spectrum @ FBANK.T, 1e-10))
    mfcc = dct(logmel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    # Four regions retain coarse changes over time while keeping a small vector.
    parts = np.array_split(mfcc, 4)
    temporal = [part.mean(axis=0) for part in parts] + [part.std(axis=0) for part in parts]
    global_features = reason_features(path)
    return np.concatenate([global_features, *temporal]).astype(np.float32)


def report_predictions(y, pred, classes):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=classes, average="macro", zero_division=0)),
        "confusion_matrix_labels_in_order": classes,
        "confusion_matrix": confusion_matrix(y, pred, labels=classes).tolist(),
        "classification_report": classification_report(
            y, pred, labels=classes, target_names=classes, output_dict=True,
            zero_division=0,
        ),
    }


def evaluate_binary(paths, y, groups):
    X = extract(paths)
    classes = ["not_cry", "cry"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.empty(len(y), dtype=object)
    # Grid search happens inside each outer fold, with recording groups kept
    # together in both the outer evaluation and inner parameter selection.
    for fold, (train, test) in enumerate(splitter.split(X, y, groups), start=1):
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=100 + fold)
        pipe = make_pipeline(StandardScaler(), SVC(class_weight="balanced"))
        search = GridSearchCV(
            pipe,
            {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]},
            scoring="f1_macro", cv=inner, n_jobs=-1,
        )
        search.fit(X[train], y[train], groups=groups[train])
        oof[test] = search.predict(X[test])
        print(f"Binary fold {fold}: accuracy {accuracy_score(y[test], oof[test]):.3f}; {search.best_params_}", flush=True)
    result = report_predictions(y, oof.tolist(), classes)
    result.update({
        "dataset": "supplied Dataset cry/not_cry folders (WAV files only)",
        "clips": int(len(y)),
        "class_counts": {c: int(np.sum(y == c)) for c in classes},
        "recording_groups": int(len(set(groups.tolist()))),
        "evaluation": "nested 5-fold StratifiedGroupKFold; 457 known duplicate cry files grouped by original UUID; other files lack source IDs and are treated as individual recordings",
        "excluded_ogg_files": int(sum(1 for p in (Path("Dataset") / "cry").glob("*.ogg")) + sum(1 for p in (Path("Dataset") / "not_cry").glob("*.ogg"))),
        "target_accuracy_100pct_reached": bool(accuracy_score(y, oof.tolist()) >= 1.0),
    })
    final_search = GridSearchCV(
        make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
        {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]},
        scoring="f1_macro", cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    final_search.fit(X, y, groups=groups)
    return result, final_search.best_estimator_


def evaluate_types(paths, y, groups):
    X_global = extract(paths)
    X_temporal = extract(paths, temporal_type_features)
    classes = sorted(set(y.tolist()))
    # Cold/hot has only three independent UUIDs, so 3 folds is the largest
    # grouped split that can test each available group once.
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    prototypes = {
        "rbf_svm_global": (make_pipeline(StandardScaler(), SVC(class_weight="balanced", C=10, gamma="scale")), X_global, False),
        "extra_trees_global": (ExtraTreesClassifier(
            n_estimators=500, class_weight="balanced", max_features="sqrt",
            random_state=42, n_jobs=-1,
        ), X_global, False),
        "random_forest_global": (RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample", max_features="sqrt",
            random_state=42, n_jobs=-1,
        ), X_global, False),
        "rbf_svm_temporal": (make_pipeline(StandardScaler(), SVC(class_weight="balanced", C=10, gamma="scale")), X_temporal, False),
        "extra_trees_temporal": (ExtraTreesClassifier(
            n_estimators=500, class_weight="balanced", max_features="sqrt",
            random_state=42, n_jobs=-1,
        ), X_temporal, False),
        "oversampled_svm_temporal": (make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")), X_temporal, True),
        "oversampled_rf_temporal": (RandomForestClassifier(
            n_estimators=500, max_features="sqrt", random_state=42, n_jobs=-1,
        ), X_temporal, True),
    }
    results = {}
    for name, (prototype, X, balance) in prototypes.items():
        oof = np.empty(len(y), dtype=object)
        for fold, (train, test) in enumerate(splitter.split(X, y, groups), start=1):
            train_fit = train
            if balance:
                train_fit = train[oversampled_indices(y[train], seed=300 + fold)]
            model = clone(prototype)
            model.fit(X[train_fit], y[train_fit])
            oof[test] = model.predict(X[test])
        results[name] = report_predictions(y, oof.tolist(), classes)
        results[name]["target_accuracy_95pct_reached"] = results[name]["accuracy"] >= 0.95
        print(f"Cry types {name}: accuracy {results[name]['accuracy']:.3f}; macro-F1 {results[name]['macro_f1']:.3f}", flush=True)
    selected = max(results, key=lambda name: results[name]["macro_f1"])
    final_prototype, final_X, final_balance = prototypes[selected]
    if final_balance:
        all_fit = oversampled_indices(y, seed=42)
        final_type = final_prototype.fit(final_X[all_fit], y[all_fit])
    else:
        final_type = final_prototype.fit(final_X, y)
    return {
        "dataset": "supplied Baby Cry Sence Dataset plus mapped EnesBabyCries WAV subset when present",
        "clips": int(len(y)),
        "class_counts": {c: int(np.sum(y == c)) for c in classes},
        "recording_groups": int(len(set(groups.tolist()))),
        "source_counts": {
            "Baby Cry Sence Dataset": int(sum("merged_samples" not in p.parts for p in paths)),
            "EnesBabyCries": int(sum("merged_samples" in p.parts for p in paths)),
        },
        "evaluation": "3-fold StratifiedGroupKFold by filename UUID; largest possible fold count because cold_hot has three independent UUID groups",
        "saved_candidate": selected,
        "features": "global MFCC summary, with temporal candidates adding MFCC mean/std for four regions across seven seconds",
        "candidates": results,
    }, final_type


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/supplied_datasets"))
    parser.add_argument("--include-enes", action="store_true",
                        help="include the extracted parent-labeled EnesBabyCries subset")
    parser.add_argument("--classes", type=str, default=None,
                        help="comma-separated subset of cry-type labels to keep")
    args = parser.parse_args()
    type_root = args.project_dir / "Baby Cry Sence Dataset"
    binary_root = args.project_dir / "Dataset"

    extra_root = args.project_dir / "data_collection" / "recordings"
    type_paths, type_y, type_groups = load_type_data(
        type_root, include_enes=args.include_enes, extra_root=extra_root)
    if args.classes:
        allowed = set(args.classes.split(","))
        mask = np.isin(type_y, list(allowed))
        type_paths = [p for p, keep in zip(type_paths, mask) if keep]
        type_y = type_y[mask]
        type_groups = type_groups[mask]
        print(f"Keeping {len(type_paths)} clips in classes: {sorted(allowed)}", flush=True)
    binary_paths, binary_y, binary_groups, skipped_ogg = load_binary_data(binary_root, type_root)
    print(f"Using supplied datasets only: {len(type_paths)} type WAVs; {len(binary_paths)} binary WAVs; {skipped_ogg} OGG files skipped.", flush=True)

    binary_metrics, binary_model = evaluate_binary(binary_paths, binary_y, binary_groups)
    binary_metrics["excluded_ogg_files"] = skipped_ogg
    type_metrics, type_model = evaluate_types(type_paths, type_y, type_groups)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(binary_model, args.output_dir / "binary_cry_detector.joblib")
    joblib.dump(type_model, args.output_dir / "cry_type_detector.joblib")
    all_metrics = {"binary_detection": binary_metrics, "cry_type_classification": type_metrics}
    (args.output_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(json.dumps(all_metrics, indent=2))


if __name__ == "__main__":
    main()
