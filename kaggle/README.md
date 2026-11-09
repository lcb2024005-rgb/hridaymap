# Training on Kaggle

The laptop has no NVIDIA GPU, so training runs on a free Kaggle GPU. The notebook runs the same
code, model and settings as the rest of this repo; only the machine changes.

Measured on Kaggle in November 2026: Tesla T4 x2 (15.6 GB each), 4 CPUs, 34 GB RAM, about 1 TB of scratch
disk, about 75 s per scan to preprocess (without chambers), 59 MB per stored scan, 0.09 s per U-Net training
step on the GPU and 0.27 s for the residual U-Net with clDice. A real training step took about 0.85 s with
every scan in RAM, because the data loading is slower than the GPU.

Limits to check in Kaggle's own Session options, since they change: about 30 GPU hours a week, about
9 hours a session, about 20 GB of saved output per run.

## Set up once

1. Verify your phone number in Kaggle settings. GPU and internet access need it.
2. On the laptop run `python kaggle/make_code_zip.py`, then upload `hridaymap-code.zip` as a new
   **private** dataset named `hridaymap-code`. Upload a new version whenever the code changes.
3. Create a notebook with **File > Import Notebook**, using `hridaymap_kaggle.ipynb`. Keep it
   **private**, because its outputs contain processed scans.
4. In the notebook's Session options choose **GPU T4 x2** and turn **Internet on**. Do not pick P100:
   Kaggle's current PyTorch cannot use it.
5. Use **Add Input** to attach `hridaymap-code`.

Never put a password, licence key or API token in the notebook itself. The TotalSegmentator key goes in
**Add-ons > Secrets** as `TOTALSEG_LICENSE`.

## Run

Set `MODE` in the settings cell, then **Save Version > Save & Run All**.

| Step | `MODE` | Needs attached | Repeat |
|---|---|---|---|
| 1 Prove it works | `smoke` | code | twice: see below |
| 2 Look at the data | `inspect` | code, ImageCAS | once |
| 3 Prepare scans | `preprocess` | code, ImageCAS, every earlier preprocessing dataset | until it prints `ALL DONE` |
| 4 Check the data | `report` | code, all preprocessing datasets | once |
| 5 Train | `train` | code, all preprocessing datasets, and from session 2 this notebook's latest output | until the last epoch |
| 6 Score | `evaluate` | code, all preprocessing datasets, this notebook's latest output | for `val`, then `test` |

**Step 1.** After the first run, attach this notebook's own output with **Add Input > Your Work** and run
it again. The log should say `An earlier output of this notebook is attached: True`. Training cannot
continue across sessions without this, so check it before spending GPU hours.

**The split.** The notebook uses the official ImageCAS split, fold 1 (`FOLD`): 700 training, 50 validation
and 250 test scans.

**Step 3.** Each session handles one part of ImageCAS and saves a single `cases.tar`, because Kaggle may
limit how many files an output can hold. After each session open the **Output** tab and choose
**New Dataset**, naming them `hridaymap-processed-1`, `-2` and so on, then attach that dataset for the next
session. If a session stops early, the next one carries on where it stopped.

To save clicks, run one notebook per part instead: set `PART = "1-200"`, `"201-400"` and so on, one copy of
the notebook each, and run them side by side. Each part takes about 6 GPU hours (one session), so all five
use about 28 of the weekly 30. Their outputs can be attached to the training notebook directly with
**Add Input > Your Work**, without making datasets first.

**Step 5.** Use one notebook for each model: **File > Copy** it, and name the copies `hridaymap-unet` and
`hridaymap-resunet`, so one model's output never replaces the other's. Set `FIRST_SESSION = False` from the
second session of each. Each session saves `runs/<RUN>/last.pt`, and the next one picks up from it.

The notebook stops with a message rather than carrying on if the wrong GPU is assigned, a preprocessing
dataset is missing, a split is empty, a scan is not in the official split, too many scans failed, or the
settings or data changed partway through a run.

## Differences from running on a local GPU

These save GPU hours or disk, and none changes what the model learns from:

- `CHAMBERS_FOR = "test"`: chamber masks are made for the held-out test scans only. Training reads the
  CT and the artery label, never the chambers. Use `"all"` to make them for every scan.
- `SAVE_CASES = 5`: `evaluate` keeps the predictions of 5 scans to view in 3D Slicer, and scores all of
  them. Saving every scan would pass the output limit.
- Scans are stored in whole HU, which is what scanners record, instead of the fractional values left by
  resampling. This makes them about 2.5 times smaller on disk.

## ASOCA

Keep ASOCA on the laptop unless its licence allows uploading it to a private Kaggle dataset. Testing the
trained model on ASOCA works on the laptop CPU, only more slowly. Week 3's optional fine-tuning needs a
GPU, so it needs that permission.

## Bringing a model back

Download `best.pt` from the notebook's output into `runs/<RUN>/` on the laptop, then run:

```bash
python -m hridaymap.seg.infer --checkpoint runs/unet/best.pt --processed data/asoca --split test
```
