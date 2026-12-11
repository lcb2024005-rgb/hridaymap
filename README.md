# HridayMap

HridayMap is a research workstation for coronary CT angiograms. It traces a labelled
vessel tree, links a 3D map to straightened and cross-sectional images, and reports
experimental narrowing and plaque measurements alongside quality checks.

> **For research and education only. Do not use for diagnosis, prognosis or treatment decisions.**

See the [revised project plan](HridayMap_Project_Plan_v1.2.docx) for scope, evaluation and limitations.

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

The CLI writes per-stage inspection files. The web worker skips volume exports.
A pipeline run starts from the input image and has no stage-resume mode.
For a scan, supply --out with a new or empty private directory outside version control
and synchronised folders. CLI results can include the source filename and image volumes.
The demo defaults to runs/demo and leaves the reference fixtures in results/ unchanged.

## Quick start

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1                      # Windows PowerShell
pip install torch --index-url https://download.pytorch.org/whl/cpu    # training runs on Kaggle: see kaggle/README.md
pip install -r requirements.txt
python -m pytest -q
```

Run the whole pipeline on a synthetic heart CT (no data needed):

```bash
python -m hridaymap.pipeline --demo --out runs/demo
python -m hridaymap.pipeline --demo --checkpoint oracle --out runs/demo_oracle   # synthetic reference
```

Start the workstation, then open http://127.0.0.1:8000 and press **Run synthetic demo**:

```bash
python -m uvicorn hridaymap.web.app:app --host 127.0.0.1 --port 8000
```

Click a red hotspot or any vessel in the 3D map and the CPR jumps to that point. Clicking on the
CPR (or pressing ↑/↓, Shift for 10 steps) moves along the artery. Set `HRIDAYMAP_CHECKPOINT` to a
trained model to use it for uploads.

### Local workstation boundaries

- Use one server process on loopback. The session cookie scopes job listings, status, files and
  WebSocket access. Users with local disk access can still see derived images. This prototype
  does not provide accounts, encrypted storage or automatic recovery after restart.
- Upload one self-contained .nii, .nii.gz, .mha or .nrrd volume up to 512 MiB. The input and
  planned resampled grids must each fit 160 million voxels. Use the CLI for a single DICOM
  series folder. Only use trusted, de-identified research inputs.
- Real uploads require TotalSegmentator. The CLI also accepts --masks. A trained U-Net
  requires a trusted best.pt file. Without a checkpoint, the demo and uploads use an intensity
  baseline. The oracle is specific to synthetic cases.
- The worker deletes the uploaded input after processing, including on failure. Reports,
  derived images and meshes remain in runs/web_jobs. A crash can leave partial files. Set
  HRIDAYMAP_JOBS to a private local directory outside synchronised folders before using
  research scans. Remove unneeded job folders after stopping the server.
- Four analyses may be queued or running, with one processing at a time. After a lost
  WebSocket the page polls HTTP. If 3D rendering fails, use the artery table and 2D views.
- Three.js 0.160.0 is bundled locally with its MIT licence. The optional browser regression
  requires Chrome and Node with Playwright installed. Run node tests/workstation.cjs from
  the repository root. To rebuild the viewer library, install three@0.160.0 and esbuild@0.25.12
  locally, then run the following command and retain the accompanying licence.

~~~bash
npx esbuild tools/viewer-entry.js --bundle --minify --format=esm --legal-comments=inline --outfile=hridaymap/web/static/viewer-lib.js
~~~

## Experimental research markers

The cutoffs below are study-specific approximations. They cannot predict an individual event.
The implementation uses simplified segment boundaries and branch assignments. It has not
been validated as a clinical reporting system.

| Marker | Rule used here | Source |
|---|---|---|
| High-risk plaque (HRP), **experimental** | 2 or more features in one plaque: low-attenuation core (<30 HU), positive remodelling (outer diameter > 1.1 x mean of proximal/distal reference), spotty calcium (< 3 mm). Napkin-ring not assessed. | CAD-RADS 2.0 (Cury 2022); Motoyama JACC 2009; Williams JACC 2019 |
| Low-attenuation plaque burden | > 4% of the vessel volume of plaque-containing segments | SCOT-HEART, Williams Circulation 2020 |
| Total plaque volume | >= 238.5 mm³ | SCOT-HEART, Lin Lancet Digit Health 2022 |
| Pericoronary fat attenuation | mean HU of fat (-190 to -30 HU) from the outer wall out to one vessel diameter; RCA 10-50 mm >= -70.1 HU, LAD 0-40 mm >= -79.1 HU; 100 kVp values / 1.11485 | CRISP-CT, Oikonomou Lancet 2018 |
| CAD-RADS 2.0 | stenosis category incl. 4A/4B (left main >= 50% or 3-vessel >= 70%), P1-P4 from the segment involvement score, N modifier (HRP left out until validated) | Cury 2022 |
| SIS, SSS, Leiden score | per SCCT segment; Leiden weights 1.1/1.2/1.3 (composition) x Leaman location x 1.4/1.0 (stenosis), right dominance assumed | Min 2014; van Rosendael JACC CV Imaging 2019 |

The workstation's **Plaque risk** view colours the tree (grey: no plaque, amber: plaque, purple:
high-risk plaque) and draws the pericoronary fat region (red above the configured cutoff, grey when unassessable). Clicking a
plaque lists its features; the side panel shows the CAD-RADS string and every marker with its
threshold and source.

The synthetic tests check the planted LAD plaque in two orientations. The ordinary plaques are not flagged, inflamed vs healthy RCA fat reads -66 vs -90 HU,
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
# Prepare one frozen, patient-disjoint split among the labelled ASOCA cases.
python -m hridaymap.data.preprocess --dataset asoca --root D:/ASOCA-labelled --out data/asoca \
       --split-file asoca_split.csv
# week 3: residual U-Net + clDice, then external scoring and optional adaptation
python -m hridaymap.seg.train --processed data/imagecas --out runs/resunet --arch resunet --cldice 0.3
python -m hridaymap.seg.infer --checkpoint runs/resunet/best.pt --processed data/asoca --split test
python -m hridaymap.seg.train --processed data/asoca --arch resunet --init runs/resunet/best.pt --out runs/asoca_ft

# any scan, end to end
python -m hridaymap.pipeline --input scan.nii.gz --checkpoint runs/resunet/best.pt --out D:/private/case1
```

No real data yet? `python -m hridaymap.phantom.make_dataset --n 6 --out data/synthetic` writes
synthetic cases in the same layout, so `train.py` / `infer.py` can be exercised first.

### Evaluation and retries

Use the official ImageCAS split for the chosen fold. Keep all parts on the same manifest.
For ASOCA, separate annotated cases from unlabelled challenge images. Adapt and tune on
designated train and validation cases only. Select cleanup settings on validation data
and reserve the test set for a frozen comparison. Record exclusions and failed cases.

Write packed parts to fresh directories and pass earlier parts via --done-from. Training needs
both train and validation data. Changing split membership or worker count invalidates a resume.
Checkpoints from before the split-aware resume key require a new run or an explicit warm start
from best.pt. Only resume a last.pt you trust, as it contains Python state.
For evaluation, use a separate output directory per experiment. Resume checks the checkpoint
digest, case IDs, configuration and TTA setting. Recompute older metrics without a matching
manifest. Turning on --sweep during a resume fills missing cleanup rows.

## Historical synthetic results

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
| 1 Data pipeline | Loaders (ImageCAS, ASOCA, DICOM/NIfTI/NRRD), resampling, TotalSegmentator wrapper, crop, data report. Full external evaluation pending. |
| 2-3 Segmentation | MONAI U-Net / residual U-Net, Dice+CE, soft clDice, AMP, pos/neg patch sampling, sliding window, flip TTA + disagreement map, Dice/HD95/clDice/fragments. No validated checkpoint is distributed with the project. |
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

An engineering guard skips tree construction when the retained foreground exceeds 48,000 mm³.
This configurable resource limit has no clinical interpretation. Unknown voltage, incomplete
coverage or an affected measurement interval prevents fat-threshold interpretation.
The synthetic generator explicitly uses a 120 kVp reference. A verdict of usable only means
that internal checks passed. It does not certify accuracy.

## Known limitations

- **High-risk plaque and plaque volumes are not validated on real scans.** With expert artery labels on
  12 ImageCAS scans, positive remodelling still fires on about 98% of plaques, and 10 of 12 scans show a
  high-risk plaque. No public dataset here has plaque labels to check against (ImageCAS has none, ASOCA
  has calcium scores only). High-risk plaque is therefore shown as experimental and left out of the
  CAD-RADS line; plaque volume, LAP burden and the Leiden score depend on the same plaque detection and
  are equally unvalidated.
- A fine grid cannot remove scanner blur, segmentation error or reference-fit uncertainty.
- Wall estimates use the reference radius and extend to measured bulges where possible. The outer boundary remains uncertain.
- Fixed vs calibrated calcium threshold is a genuine trade-off. Calibration stops bright lumen-edge
  voxels being called calcium. But the synthetic data (calcium a fixed 900 HU) shows it can
  under-call calcium when the dye is very bright. Calcium-score association is exploratory and cannot establish plaque accuracy.
- A narrowing that breaks the segmentation shows up as a bridged gap. It is measured, but flagged as
  possibly an artefact. Affected segments are excluded from grading and the incomplete artery has no flow estimate.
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
tests/       regression tests (geometry, phantom, tree, pipeline, risk markers, segmentation, training, web)
results/     phantom table and demo outputs
```
