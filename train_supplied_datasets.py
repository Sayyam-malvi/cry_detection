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
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train_cry_reasons import reason_features


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_type_data(root: Path):
    paths, labels, groups = [], [], []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(folder.glob("*.wav")):
            paths.append(path)
            labels.append(folder.name)
            # UUID prefix identifies related Donate-a-Cry clips from one baby.
            groups.append(path.stem[:36].lower())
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


def extract(paths):
    print(f"Extracting 50 audio features from {len(paths)} WAV clips…", flush=True)
    return np.vstack([reason_features(path) for path in paths])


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
    X = extract(paths)
    classes = sorted(set(y.tolist()))
    # Cold/hot has only three independent UUIDs, so 3 folds is the largest
    # grouped split that can test each available group once.
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    candidates = {
        "rbf_svm": make_pipeline(StandardScaler(), SVC(class_weight="balanced", C=10, gamma="scale")),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=500, class_weight="balanced", max_features="sqrt",
            random_state=42, n_jobs=-1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample", max_features="sqrt",
            random_state=42, n_jobs=-1,
        ),
    }
    results = {}
    for name, prototype in candidates.items():
        oof = np.empty(len(y), dtype=object)
        for train, test in splitter.split(X, y, groups):
            model = clone(prototype)
            model.fit(X[train], y[train])
            oof[test] = model.predict(X[test])
        results[name] = report_predictions(y, oof.tolist(), classes)
        results[name]["target_accuracy_95pct_reached"] = results[name]["accuracy"] >= 0.95
        print(f"Cry types {name}: accuracy {results[name]['accuracy']:.3f}; macro-F1 {results[name]['macro_f1']:.3f}", flush=True)
    # ExtraTrees was strongest on this grouped comparison, so save it as the
    # cry-type candidate. The SVM and forest comparisons remain in the report.
    final_type = candidates["extra_trees"].fit(X, y)
    return {
        "dataset": "supplied Baby Cry Sence Dataset class folders (WAV files)",
        "clips": int(len(y)),
        "class_counts": {c: int(np.sum(y == c)) for c in classes},
        "recording_groups": int(len(set(groups.tolist()))),
        "evaluation": "3-fold StratifiedGroupKFold by filename UUID; largest possible fold count because cold_hot has three independent UUID groups",
        "saved_candidate": "extra_trees",
        "candidates": results,
    }, final_type


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/supplied_datasets"))
    args = parser.parse_args()
    type_root = args.project_dir / "Baby Cry Sence Dataset"
    binary_root = args.project_dir / "Dataset"

    type_paths, type_y, type_groups = load_type_data(type_root)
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
