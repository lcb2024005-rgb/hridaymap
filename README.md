# HridayMap

An AI 3D coronary artery map from a heart CT scan (CT coronary angiogram). HridayMap segments
the coronary arteries, builds an anatomy-labelled vessel tree, measures % narrowing below voxel
size, classifies plaque with scan-calibrated thresholds, and shows a browser workstation where a
rotating 3D map is linked to straightened-artery (CPR) and cross-section views, with a warning
wherever the system is unsure.

> **Research prototype - not for diagnosis or treatment decisions.** Clinical use in India would
> need clinical validation and CDSCO approval as software as a medical device.

Implements `HridayMap_Project_Plan_v1.1.docx` (in this folder).

## Pipeline

```
 CCTA (DICOM / NIfTI)
   │ 1 Load and crop ─── resample to equal spacing, heart / aorta / chamber masks (TotalSegmentator), crop
   │ 2 Segment ──────── 3D U-Net, sliding window, flip TTA → probability map + disagreement map
   │ 3 Vessel tree ──── gap bridging → skeleton graph → spur pruning → B-splines → LAD / LCX / RCA by chamber grooves
   │ 4 Narrowing ────── rotation-minimising frames, soft sampling of the probability map on a 0.1 mm grid, CPR views
   │ 5 Plaque + risk ── wall region vs reference vessel, scan-calibrated thresholds; high-risk plaque
   │                    features, plaque burden, pericoronary fat attenuation, CAD-RADS 2.0 / Leiden
   │ 6 Present ──────── coloured glTF meshes, confidence flags, HTML report, workstation (FastAPI + three.js)
   ▼
 results/<case>/  stage1 … stage6, results.json, report.html
```

Every stage writes to disk (`stage1/` … `stage6/`) so each can be checked on its own.

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu    # training runs on Kaggle: see kaggle/README.md
pip install -r requirements.txt
pytest                                                   # 59 tests, ~10 min on CPU
```

Run the whole pipeline on a synthetic heart CT (no data needed):

```bash
python -m hridaymap.pipeline --demo --out results/demo
python -m hridaymap.pipeline --demo --checkpoint oracle --out results/demo_oracle   # perfect segmenter
```

Start the workstation, then open http://localhost:8000 and press **Run synthetic demo**:

```bash
uvicorn hridaymap.web.app:app --port 8000
```

Click a red hotspot or any vessel in the 3D map and the CPR jumps to that point. Clicking on the
CPR (or pressing ↑/↓, Shift for 10 steps) moves along the artery. Set `HRIDAYMAP_CHECKPOINT` to a
trained model to use it for uploads.

## Heart-attack risk markers

Beyond narrowing, HridayMap reports the CCTA features that outcome studies have linked to future
heart attack or cardiac death. **These are markers, not a prediction.** They mark higher risk in groups
of patients, and no public CCTA dataset has the outcome labels needed to train or validate a
per-patient prediction.

| Marker | Rule used here | Source |
|---|---|---|
| High-risk plaque (HRP), **experimental** | 2 or more features in one plaque: low-attenuation core (<30 HU), positive remodelling (outer diameter > 1.1 x mean of proximal/distal reference), spotty calcium (< 3 mm). Napkin-ring not assessed. | CAD-RADS 2.0 (Cury 2022); Motoyama JACC 2009; Williams JACC 2019 |
| Low-attenuation plaque burden | > 4% of the vessel volume of plaque-containing segments | SCOT-HEART, Williams Circulation 2020 |
| Total plaque volume | >= 238.5 mm³ | SCOT-HEART, Lin Lancet Digit Health 2022 |
| Pericoronary fat attenuation | mean HU of fat (-190 to -30 HU) from the outer wall out to one vessel diameter; RCA 10-50 mm >= -70.1 HU, LAD 0-40 mm >= -79.1 HU; 100 kVp values / 1.11485 | CRISP-CT, Oikonomou Lancet 2018 |
| CAD-RADS 2.0 | stenosis category incl. 4A/4B (left main >= 50% or 3-vessel >= 70%), P1-P4 from the segment involvement score, N modifier (HRP left out until validated) | Cury 2022 |
| SIS, SSS, Leiden score | per SCCT segment; Leiden weights 1.1/1.2/1.3 (composition) x Leaman location x 1.4/1.0 (stenosis), right dominance assumed | Min 2014; van Rosendael JACC CV Imaging 2019 |

The workstation's **Plaque risk** view colours the tree (grey: no plaque, amber: plaque, purple:
high-risk plaque) and draws the pericoronary fat region (red where it looks inflamed). Clicking a
plaque lists its features; the side panel shows the CAD-RADS string and every marker with its
threshold and source.

On the synthetic heart, the planted high-risk LAD plaque is found with all three features in any
orientation. The ordinary plaques are not flagged, inflamed vs healthy RCA fat reads -66 vs -90 HU,
and healthy hearts come out CAD-RADS 0 with no markers present (`tests/test_risk.py`).

## Working with the real data (weeks 1-3)

Training uses a free Kaggle GPU: follow [kaggle/README.md](kaggle/README.md). The commands below
are what its notebook runs, and they also work on any machine with a CUDA GPU.

```bash
# week 1: one command preprocesses a dataset (needs TotalSegmentator; chambers need its free licence)
python -m hridaymap.data.preprocess --dataset imagecas --root D:/ImageCAS --out data/imagecas \
       --split-file imagecas_split.csv          # official split: CSV with columns id,split
python -m hridaymap.data.report --processed data/imagecas --out results/data_report

# week 2: baseline U-Net (96³ patches, Dice+CE, AMP, batch 2)
python -m hridaymap.seg.train --processed data/imagecas --out runs/unet
# week 3: residual U-Net + clDice, then the external ASOCA test and fine-tuning
python -m hridaymap.seg.train --processed data/imagecas --out runs/resunet --arch resunet --cldice 0.3
python -m hridaymap.seg.infer --checkpoint runs/resunet/best.pt --processed data/asoca --split test
python -m hridaymap.seg.train --processed data/asoca --init runs/resunet/best.pt --out runs/asoca_ft

# any scan, end to end
python -m hridaymap.pipeline --input scan.nii.gz --checkpoint runs/resunet/best.pt --out results/case1
```

No real data yet? `python -m hridaymap.phantom.make_dataset --n 6 --out data/synthetic` writes
synthetic cases in the same layout, so `train.py` / `infer.py` can be exercised first.

## Results so far (synthetic only)

**Phantom (week 5):** known 50% narrowing, 0.4 mm voxels, scanner-like blur, 12 random orientations
(`python -m hridaymap.phantom.evaluate --n 12`):

| Method | Mean abs error | Max abs error | Diameter RMSE | Jitter |
|---|---|---|---|---|
| Naive (binary voxels, raw skeleton) | 3.03 pp | 6.50 pp | 0.068 mm | 0.077 mm |
| Upgraded (spline + RMF + soft sampling) | **0.82 pp** | **1.80 pp** | **0.029 mm** | **0.047 mm** |

![phantom profile](results/phantom/phantom_profile.png)

**Synthetic heart CT** (`results/demo*`): chambers, aorta, LAD / LCX / RCA with side branches,
three narrowings of known size, plaque, dye fading along each artery, blur and noise.

| Narrowing | Truth | Oracle segmenter | Intensity baseline |
|---|---|---|---|
| LAD, non-calcified | 60% | 60.4% | 51.2% |
| RCA, mixed | 75% | 76.8% (flagged: bridged gap) | 47.0% |
| LCX, calcified | 30% | 32.4% (flagged: calcium blooming) | missed |

The oracle column shows that the measurement chain (tree → frames → soft sampling → reference
fit) is accurate when the probability map is good. The baseline column shows why the trained U-Net
matters: a plain intensity threshold underestimates narrowings. Artery labels stay correct under
random heart rotations (tests), and the deliberately poorly-filled LAD stretch is bridged and flagged.

Run time on CPU: about 17 s with the oracle and 34 s with the baseline (8 s / 10 s of that is
segmentation and tree). Timing a real U-Net per stage is week 7-8 work, on a Kaggle T4 GPU. On the
laptop CPU the U-Net alone is estimated at 7-8 minutes per scan (0.25 s per 96³ window, 448 windows,
4 flips), so the under-5-minute target applies to the GPU figure.

## Project status

| Week | Status here |
|---|---|
| 0 Setup | Repo layout as in Appendix C, environment, tests. **To do:** request ImageCAS / ASOCA / TotalSegmentator licence; run the `smoke` mode of the Kaggle notebook. The laptop has no NVIDIA GPU, so training runs on Kaggle. |
| 1 Data pipeline | Loaders (ImageCAS, ASOCA, DICOM/NIfTI/NRRD), resampling, TotalSegmentator wrapper, crop, data report. Untested on real scans. |
| 2-3 Segmentation | MONAI U-Net / residual U-Net, Dice+CE, soft clDice, AMP, pos/neg patch sampling, sliding window, flip TTA + disagreement map, Dice/HD95/clDice/fragments. Smoke-trained on synthetic data only: **no trained weights yet**. |
| 4 Vessel tree | Done and tested (rotation-robust labels, long-axis fallback, label confidence, gap bridging). ASOCA centreline comparison pending data. |
| 5 Narrowing | Done: phantom, naive vs upgraded, CPR + cross-sections, CAD-RADS-style bands. Manual ASOCA checks pending. |
| 6 Plaque | Done: calibrated + fixed thresholds side by side, poor-contrast and contrast-gradient flags. ASOCA calcium-score correlation pending. |
| 7 Workstation | Done: upload / demo → background job → live WebSocket progress → linked 3D + CPR + cross-section → report. |
| 8 Speed, write-up | Per-stage timing is recorded; the experimental 1D flow estimate is included and labelled. ONNX/TensorRT only if profiling shows the U-Net is the bottleneck. |

## Reliability verdict

Every result gets a verdict: **usable**, **limited** or **unreliable**. It comes from checks for
impossible anatomy (a main artery longer than 250 mm or wandering back on itself, many bridged gaps),
arteries that start outside the contrast, a segmentation model below the 0.75 validation Dice target,
and how much of the tree is non-diagnostic. An unreliable result keeps its numbers for checking but
withholds CAD-RADS and the risk markers. On real ImageCAS scans, 12 of 12 expert-label runs came out
usable and 3 of 3 runs of a weak trial model (Dice 0.35) came out unreliable.

## Known limitations

- **High-risk plaque and plaque volumes are not validated on real scans.** With expert artery labels on
  12 ImageCAS scans, positive remodelling still fires on about 98% of plaques, and 10 of 12 scans show a
  high-risk plaque. No public dataset here has plaque labels to check against (ImageCAS has none, ASOCA
  has calcium scores only). High-risk plaque is therefore shown as experimental and left out of the
  CAD-RADS line; plaque volume, LAP burden and the Leiden score depend on the same plaque detection and
  are equally unvalidated.
- Narrowing precision is limited by the scanner's own blur (~0.5 mm), not by this method.
- Plaque wall region = where healthy lumen should be; outward (positively remodelled) plaque is missed.
- Fixed vs calibrated calcium threshold is a genuine trade-off. Calibration stops bright lumen-edge
  voxels being called calcium. But the synthetic data (calcium a fixed 900 HU) shows it can
  under-call calcium when the dye is very bright. The plan settles this on ASOCA calcium scores in week 6.
- A narrowing that breaks the segmentation shows up as a bridged gap. It is measured, but flagged as
  possibly an artefact, and kept out of the flow estimate.
- The 1D flow ratio is experimental: no public pressure-wire data exists to validate it.
- Risk markers follow published definitions, but the cut-offs were derived with other software
  (e.g. CRISP-CT's proprietary fat weighting). Values here approximate them and are not
  interchangeable with clinical products. The marker positive predictive values in the source
  studies are low (e.g. ~6-7% for high pericoronary fat).
- Outer-wall (remodelling) measurement cannot resolve walls thinner than about twice the scanner
  blur (~0.7 mm). Arteries lying directly on muscle have fewer usable rays.
- Small plaques with no narrowing and no remodelling (< 5 mm³) are ignored, to suppress partial-volume
  false positives. Coronary dominance is assumed right (most people) for the Leiden weights.
- The synthetic heart is a geometric toy, not a model of any patient.

## Layout

```
hridaymap/
  data/      loaders, preprocessing, TotalSegmentator masks, packed cases, data report
  seg/       model, losses (clDice), train, infer (flip TTA), metrics, intensity baseline
  tree/      skeleton graph, gap bridging, B-splines, anatomy labels
  measure/   frames, sampling, stenosis, cpr, plaque, calibration, flags, risk (heart-attack
             risk markers), flow_1d (experimental)
  phantom/   artery phantom + evaluation, synthetic heart CT, synthetic dataset writer
  viz/       glTF meshes, HTML report
  web/       FastAPI app + three.js workstation
  pipeline.py  the six stages
kaggle/      notebook and instructions for training on a free cloud GPU
tests/       59 tests (geometry, phantom, tree, pipeline, risk markers, segmentation, training, web)
results/     phantom table and demo outputs
```
