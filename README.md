# Automated Cradle Cry Detection

This project classifies 5-second mono audio clips as **cry** or **non-cry** for the microphone branch of the Automated Cradle shown in the supplied product concept. It uses log-Mel spectrogram summary features and an RBF support vector machine, with a cross-source test split and an evaluation report. The current Python script is for offline training and evaluation; it does not yet read a live hardware microphone or control the cradle.

## Dataset

- **Cry:** [Donate-a-Cry corpus](https://github.com/gveres/donateacry-corpus), 457 manually reviewed cry recordings in the cleaned subset. Its README describes the sound types removed during cleaning.
- **Non-cry:** [ESC-50](https://github.com/karolpiczak/ESC-50), environmental sound recordings. The `crying_baby` category is excluded from negatives; the remaining categories provide varied background sounds.
- All 40 ESC-50 `crying_baby` clips are held out as a separate cry source. The test also uses 40 held-out ESC-50 non-cry clips. This is a small cross-source check, not an independent home-monitor test, so its score does not establish production performance.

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

The Tkinter window listens to five-second windows and shows the current class and raw cry score. It includes a prototype warning because the current model did not detect held-out cries. The screen is a host-side demo; it does not yet send decisions to an Arduino or the cradle LCD.

## Current evaluation

The current cross-source holdout scored **50% accuracy** (40/80), with **0% cry recall** (0/40 ESC-50 baby-cry clips detected). The model predicted every test clip as non-cry, so it **did not meet the 95% target** and is not suitable to drive an alert yet. This large drop from an ordinary random clip split shows a source/domain mismatch between the cry recordings and the held-out corpus. `artifacts/metrics.json` contains the full report.

To reach a credible 95% result, the next step is to obtain permission for the larger [ICSD dataset](https://huggingface.co/datasets/QingyuLiu1/ICSD) and train/test its official real-data splits, then validate on microphone recordings from the intended cradle environment. The 40 ESC-50 crying-baby clips are too few to establish a reliable 95% result on their own.

The requested 95% accuracy is an evaluation target, not a guaranteed result. The script records whether the cross-source holdout reached 95%. To use the model on new audio, install the requirements and call `features(path)` and `predict_proba` from `train_cry_detector.py`; the model expects the same 5-second preprocessing.

## Hardware integration

The **model and core audio feature method can be reused**, but a hardware version will need additional software around them. The `live_monitor.py` desktop/Raspberry Pi screen already captures microphone audio, buffers five-second clips, converts them to mono 16 kHz audio, and calls the saved classifier. To display the result on the cradle's physical LCD, the host still needs a link to the microcontroller (for example, serial or I²C) and controller-side display code. A shorter window would also require validation because the current model was trained with five-second clips.

Whether the trained SVM can run directly depends on the chosen board and runtime. A Raspberry Pi can run the Python/scikit-learn pipeline; a smaller microcontroller may need a converted or reimplemented feature/model pipeline. The live microphone path must be tested on the target device, and the model needs evaluation on recordings from the intended cradle environment before it is used for alerts.

## Dataset attribution

Donate-a-Cry states that its data is released under ODbL and contains third-party recordings. ESC-50 is distributed under CC BY-NC 3.0. Review the source licenses before redistributing the audio or using this project commercially. The model and metrics can be shared separately from the audio files.
