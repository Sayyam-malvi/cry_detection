# Cry-Type Data Collection

Goal: collect balanced, labeled cry clips to improve the 8-class cry-type classifier.
Target: ~100+ clips per class, recorded on the same kind of microphone as deployment.

## Folder layout

```
data_collection/
  log.csv                     <- one row per labeled clip (auto-filled by label.py)
  recordings/
    hungry/  tired/  discomfort/  belly_pain/
    burping/ cold_hot/ lonely/  scared/
    unlabeled/                  <- segmented clips waiting for a label
```

## Workflow

1. **Record** long audio (30 s – a few minutes) on your phone or the cradle mic,
   near the baby (~1–2 m). Note baby_id, device, room in `log.csv` context.
2. **Segment** cry regions automatically:

   ```powershell
   python segment_and_label.py segment "C:\path\to\recording.wav" --baby baby01
   ```

   This slides a 5-second window through the file, scores each with the trained
   cry CNN (`artifacts/cry_cnn.pt`), and saves each detected cry region as a WAV
   into `recordings/unlabeled/`.

3. **Label** interactively — for each clip you pick the cry type; the script
   moves the file into `recordings/<class>/` and appends a row to `log.csv`:

   ```powershell
   python segment_and_label.py label
   ```

4. **Verify** a sample of labels with a second person when possible. Confidence
   1–5 and `verified=yes/no` are recorded in the CSV.

5. **Train** — `train_supplied_datasets.py` automatically includes
   `data_collection/recordings/<class>/*.wav` (the `unlabeled/` folder is
   skipped). Grouped CV keeps all clips from the same `baby_id` prefix together.

   ```powershell
   python train_supplied_datasets.py --project-dir . --output-dir artifacts/supplied_datasets/v2
   ```

## Labeling rules

- Label at the moment of recording; do not guess later from memory.
- `discomfort` = generic fussing/irritation without a clearer cause.
- Do not force rare classes (`belly_pain`, `cold_hot`): capture what naturally
  occurs. Missing clips are better than wrong labels.
- Name convention handled automatically; keep `baby_id` consistent per child
  so grouped evaluation stays honest.
