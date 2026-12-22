# Automated Cradle Cry Detection

This project classifies 5-second mono audio clips as **cry** or **non-cry** for the microphone branch of the Automated Cradle shown in the supplied product concept. It uses MFCC audio summary features and an RBF support vector machine, with fold-held-out evaluation and an evaluation report. The current Python trainer is for offline training and evaluation; the live monitor reads a computer/Raspberry Pi microphone but does not control the cradle.

## Dataset

- **Cry:** [Donate-a-Cry corpus](https://github.com/gveres/donateacry-corpus), 457 manually reviewed cry recordings in the cleaned subset. Its README describes the sound types removed during cleaning.
- **Cry:** the 40 ESC-50 `crying_baby` clips are included as additional cry examples and evaluated in five folds. Each fold is kept out while its model is evaluated.
- **Non-cry:** the other ESC-50 environmental sound recordings. Eight non-cry clips from each held-out fold are matched with that fold's eight baby-cry clips, producing 80 cross-validated predictions.
- This small fold-held-out check uses one cry source and is not an independent home-monitor test, so its score does not establish performance in a real cradle environment.

The ICSD research dataset is a stronger task-specific option, but its official repository says access requires approval from its Hugging Face dataset page. See [ICSD](https://github.com/QingyuLiu0521/ICSD).

## Get the data

From PowerShell in this folder:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
git clone --depth 1 https://github.com/gveres/donateacry-corpus.git data/donateacry-source
git clone --depth 1 https://github.com/karolpiczak/ESC-50.git data/esc50
```

The training script expects the cleaned Donate-a-Cry folder at `data/donateacry_corpus_cleaned_and_updated_data`. Move or copy that folder from `data/donateacry-source` into `data/` after cloning. The ESC-50 repository already has the expected `audio/` and `meta/esc50.csv` paths.

## Train and evaluate

```powershell
python -m pip install -r requirements.txt
python train_cry_detector.py --data-dir data --output-dir artifacts
```

Outputs:

- `artifacts/cry_detector.joblib`: fitted classifier
- `artifacts/metrics.json`: held-out accuracy, precision, recall, F1, ROC-AUC and confusion matrix

## Live detection screen

After training the model and connecting a microphone to the computer or Raspberry Pi, run:

```powershell
python live_monitor.py
```

The Tkinter window listens to five-second windows and shows the current class, raw cry score, and microphone level. When the output changes from non-cry to cry, it plays one system notification sound; another sound can play after a non-cry window re-arms the alert. It includes a prototype warning because the classifier can still miss cries and produce false alarms. The screen and beep are host-side demo behavior; the app does not yet send decisions to an Arduino, cradle buzzer, or LCD.

## Current evaluation

The current five-fold evaluation scored **87.5% accuracy** (70/80) and **80% cry recall** (32/40 ESC-50 baby-cry clips detected). It missed 8 cries and produced 2 false alarms among 40 non-cry clips. The cry threshold is 10% to favor detection, which can increase false alarms. The model **did not meet the 95% target** and is not ready to drive an alert. `artifacts/metrics.json` contains the full report.

To reach a credible 95% result, the next step is to obtain permission for the larger [ICSD dataset](https://huggingface.co/datasets/QingyuLiu1/ICSD) and train/test its official real-data splits, then validate on microphone recordings from the intended cradle environment. The 40 ESC-50 crying-baby clips are too few to establish a reliable 95% result on their own.

The requested 95% accuracy is an evaluation target, not a guaranteed result. The script records whether the fold-held-out evaluation reached 95%. The live monitor uses the same MFCC preprocessing and a 10% cry-score threshold.

## CNN cry detector (current best)

`train_cry_cnn.py` trains a small 2D CNN on 64-bin log-Mel spectrograms and pools every local labeled source: the supplied `Dataset/` cry/not-cry WAVs, the cleaned Donate-a-Cry corpus, ESC-50 (`crying_baby` vs all other categories), and the merged EnesBabyCries clips (`--no-include-enes` to exclude them). Exact-duplicate audio is removed by SHA-256, and evaluation uses 5-fold `StratifiedGroupKFold` keyed on recording UUIDs / ESC-50 filenames / EnesBabyCries baby IDs, so clips from the same recording or baby never appear in both train and test. SpecAugment-style frequency/time masks, gain shifts, and noise are applied during training only.

```powershell
python train_cry_cnn.py --include-enes --output-dir artifacts
```

Current result on 5,741 deduplicated clips (3,565 cry / 2,176 non-cry, 2,329 recording groups): **99.1% out-of-fold accuracy**, 99.1% cry recall, 0.999 ROC-AUC at a 0.5 threshold — the 95% target is reached on this grouped evaluation (`artifacts/cry_cnn_metrics.json`). Per-fold accuracies ranged 98.6–99.7%. This is still a dataset evaluation, not a cradle-microphone validation; record test clips on the target hardware before trusting alerts.

`live_monitor.py` automatically prefers `artifacts/cry_cnn.pt` when present (falling back to the joblib SVM), and now requires **two consecutive** cry-scored five-second windows before showing CRY DETECTED and sounding the alert, with a POSSIBLE CRY state in between to reduce false alarms.

## Cry-reason experiment (research baseline)

`train_cry_reasons.py` is a separate, offline five-class experiment. It predicts the caregiver-assigned Donate-a-Cry categories `belly_pain`, `burping`, `discomfort`, `hungry`, and `tired`; these are weakly labeled suspected reasons, not verified causes. The corpus has only 457 clips across 221 recording groups and is highly imbalanced (382 hungry, but only 8 burping). There is no official anger class, and `discomfort` must not be relabeled as anger. “Food” can be described as the dataset's `hungry` label.

The model uses 50 audio summary features (MFCC statistics plus energy, zero-crossing and spectral statistics) and an RBF SVM. Five-fold grouped evaluation keeps clips from the same recording-app UUID together. Current results: **79.9% accuracy**, but only **19.1% balanced accuracy** and **0.178 macro-F1**. The high plain accuracy mostly reflects the majority `hungry` class; the model failed to identify the four minority classes in held-out folds. It is not suitable for displaying a cry reason in the live cradle screen, and it did not meet the 95% target. The detailed results are written to `artifacts/cry_reason_metrics.json` when the script is run.

```powershell
python train_cry_reasons.py --data-dir data --output-dir artifacts
```

For a larger binary cry/non-cry dataset, the official [HomeBank deBarbaro Cry Corpus](https://talkbank.org/homebank/access/Password/deBarbaroCry.html) is relevant: it contains 44,129 five-second segments from 22 infants, with cry/fuss versus non-cry labels. Access is gated by a usage survey and membership and includes data-use conditions. The project has not downloaded or trained on it. The user must apply through the [official access survey](https://docs.google.com/forms/d/1CaGGMRwyltQD-tglIwtaZmegS2twr_QGKxev7LW1bdQ/viewform?edit_requested=true) and supply the permitted files before it can be evaluated. It does not contain cry-reason labels, so it cannot solve the five-class task.

## Hardware integration

The **model and core audio feature method can be reused**, but a hardware version will need additional software around them. The `live_monitor.py` desktop/Raspberry Pi screen already captures microphone audio, buffers five-second clips, converts them to mono 16 kHz audio, and calls the saved classifier. To display the result on the cradle's physical LCD, the host still needs a link to the microcontroller (for example, serial or I²C) and controller-side display code. A shorter window would also require validation because the current model was trained with five-second clips.

Whether the trained SVM can run directly depends on the chosen board and runtime. A Raspberry Pi can run the Python/scikit-learn pipeline; a smaller microcontroller may need a converted or reimplemented feature/model pipeline. The live microphone path must be tested on the target device, and the model needs evaluation on recordings from the intended cradle environment before it is used for alerts.

## Dataset attribution

Donate-a-Cry states that its data is released under ODbL and contains third-party recordings. ESC-50 is distributed under CC BY-NC 3.0. Review the source licenses before redistributing the audio or using this project commercially. The model and metrics can be shared separately from the audio files.

## Fresh models from the supplied datasets

`train_supplied_datasets.py` builds a cry/non-cry model and an eight-category cry-type model from `Dataset/` and `Baby Cry Sence Dataset/`. By default it excludes the older ESC-50 and Donate-a-Cry folders and the optional EnesBabyCries merge. Run the supplied-data baseline with:

```powershell
python train_supplied_datasets.py --project-dir . --output-dir artifacts/supplied_datasets/base
```

The current binary WAV evaluation reached **100% accuracy** across grouped five-fold cross-validation on 741 WAVs (525 cry and 216 non-cry). The 457 cry files shared with the type dataset were grouped by original recording UUID; numeric filename IDs were also grouped so paired cry/non-cry names stay in one fold. This score applies to these WAV files and labels; it is not a guarantee on new cradle recordings. All 148 OGG files were excluded because no OGG decoder was available.

For the eight cry types, the supplied-data baseline's best accuracy candidate scored **79.3% accuracy**, **29.2% balanced accuracy**, and **0.318 macro-F1** under three-fold grouped evaluation (511 unique WAVs after exact-duplicate removal). It did not reach 95%. The high hungry count means plain accuracy alone hides poor minority-class recognition. The model uses MFCC and spectral summary features; temporal candidates add MFCC statistics over four regions of the full seven seconds. The artifacts are separate from `live_monitor.py`, which has not been adapted to their 50- or 210-feature inputs.

## Optional EnesBabyCries merge

The public [EnesBabyCries OSF project](https://osf.io/ru7na/) has parent-reported cause labels and audio from multiple babies. The project metadata contains many rows, but only three labels map directly to the existing classes: `hunger` to `hungry`, `discomfort` to `discomfort`, and `loneliness` to `lonely`. The labels do not provide equivalent examples for belly pain, burping, cold/hot, scared, or tired; pain, other, and unknown labels are excluded rather than guessed. The dataset is described in the [published study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11332224/).

This project downloaded and merged 1,000 parent-labeled WAVs for each of those three classes, sampled across 23–24 baby IDs and deduplicated against the supplied clips. Audio stays local under `data/enesbabycries/`, which is ignored by Git. To reproduce the merge:

```powershell
python download_enes_audio.py --project-dir .
python merge_enesbabycries.py --project-dir . --per-class 1000
python train_supplied_datasets.py --project-dir . --include-enes --output-dir artifacts/supplied_datasets/enes_merged
```

The merged evaluation contains 3,511 unique clips. Its best accuracy candidate scored **39.3% accuracy**; the best macro-F1 candidate scored **38.8% accuracy**, **29.9% balanced accuracy**, and **0.310 macro-F1**. This lower accuracy is measured on a much more balanced test mix than the supplied-only baseline, so the two accuracy values are not directly comparable. The merged test still does not approach 95%; the source and labeling differences require further study. The evaluation groups by infant ID for EnesBabyCries and by recording UUID for the supplied set. Model selection is exploratory, since candidates were compared on the same folds.
