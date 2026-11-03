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
   │ 5 Plaque ───────── wall region vs reference vessel, thresholds scaled to this scan's aortic blood pool
   │ 6 Present ──────── coloured glTF meshes, confidence flags, HTML report, workstation (FastAPI + three.js)
   ▼
 results/<case>/  stage1 … stage6, results.json, report.html
```

Every stage writes to disk (`stage1/` … `stage6/`) so each can be checked on its own.

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows; use WSL2/Linux for GPU training
pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA build for the RTX 4060
pip install -r requirements.txt
pytest                                                   # 26 tests, ~5 min on CPU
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

## Working with the real data (weeks 1-3)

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
segmentation and tree). Measuring on the RTX 4060 with a real U-Net is week 7-8 work.

## Project status

| Week | Status here |
|---|---|
| 0 Setup | Repo layout as in Appendix C, environment, tests. **To do:** request ImageCAS / ASOCA / TotalSegmentator licence; CUDA PyTorch (Windows reported no `nvidia-smi`, so check the NVIDIA driver, or use WSL2 as the plan suggests). |
| 1 Data pipeline | Loaders (ImageCAS, ASOCA, DICOM/NIfTI/NRRD), resampling, TotalSegmentator wrapper, crop, data report. Untested on real scans. |
| 2-3 Segmentation | MONAI U-Net / residual U-Net, Dice+CE, soft clDice, AMP, pos/neg patch sampling, sliding window, flip TTA + disagreement map, Dice/HD95/clDice/fragments. Smoke-trained on synthetic data only: **no trained weights yet**. |
| 4 Vessel tree | Done and tested (rotation-robust labels, long-axis fallback, label confidence, gap bridging). ASOCA centreline comparison pending data. |
| 5 Narrowing | Done: phantom, naive vs upgraded, CPR + cross-sections, CAD-RADS-style bands. Manual ASOCA checks pending. |
| 6 Plaque | Done: calibrated + fixed thresholds side by side, poor-contrast and contrast-gradient flags. ASOCA calcium-score correlation pending. |
| 7 Workstation | Done: upload / demo → background job → live WebSocket progress → linked 3D + CPR + cross-section → report. |
| 8 Speed, write-up | Per-stage timing is recorded; the experimental 1D flow estimate is included and labelled. ONNX/TensorRT only if profiling shows the U-Net is the bottleneck. |

## Known limitations

- Narrowing precision is limited by the scanner's own blur (~0.5 mm), not by this method.
- Plaque wall region = where healthy lumen should be; outward (positively remodelled) plaque is missed.
- Fixed vs calibrated calcium threshold is a genuine trade-off. Calibration stops bright lumen-edge
  voxels being called calcium. But the synthetic data (calcium a fixed 900 HU) shows it can
  under-call calcium when the dye is very bright. The plan settles this on ASOCA calcium scores in week 6.
- A narrowing that breaks the segmentation shows up as a bridged gap. It is measured, but flagged as
  possibly an artefact, and kept out of the flow estimate.
- The 1D flow ratio is experimental: no public pressure-wire data exists to validate it.
- The synthetic heart is a geometric toy, not a model of any patient.

## Layout

```
hridaymap/
  data/      loaders, preprocessing, TotalSegmentator masks, data report
  seg/       model, losses (clDice), train, infer (flip TTA), metrics, intensity baseline
  tree/      skeleton graph, gap bridging, B-splines, anatomy labels
  measure/   frames, sampling, stenosis, cpr, plaque, calibration, flags, flow_1d (experimental)
  phantom/   artery phantom + evaluation, synthetic heart CT, synthetic dataset writer
  viz/       glTF meshes, HTML report
  web/       FastAPI app + three.js workstation
  pipeline.py  the six stages
tests/       26 tests (geometry, phantom, tree, pipeline, segmentation, web)
results/     phantom table and demo outputs
```
