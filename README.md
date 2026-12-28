# HridayMap | Test results and interactive demo

**December 2026 · Research prototype**  
HridayMap traces coronary arteries in CT scans and links a 3D vessel map to diameter profiles, straightened views and cross-sections. The evaluation below measures segmentation quality and software performance. The experimental grades and plaque estimates have no independent clinical validation.

**[Download the offline demo and summary (ZIP)](https://github.com/lcb2024005-rgb/hridaymap/archive/refs/heads/evaluation-demo.zip)** · [Public pipeline source](https://github.com/lcb2024005-rgb/hridaymap/tree/real-scan-checks)

## Try the demo

Extract the ZIP and open **HridayMap.html** in a desktop browser. Choose **LCX**, select a narrowing candidate and move the position slider. The four views follow the same point. Select **Project notes** to see how the example was built.

The demo replays synthetic anatomy with known geometry. It runs offline and contains no patient scans, trained weights or individual evaluation records.

## Held-out ImageCAS results

The training log records 1,000 preprocessed CT scans on the official fold 1 split. The MONAI 3D U-Net used 700 for training and 50 for validation. Across seven Kaggle T4 sessions, validation Dice rose from 0.497 at epoch 10 to 0.7525 at epoch 190. The epoch-190 checkpoint was evaluated on **250 held-out scans**.

| Segmentation metric | Mean | Median |
| --- | ---: | ---: |
| Dice | **0.779** | 0.785 |
| clDice | **0.853** | 0.864 |
| HD95 | 10.1 mm | **7.3 mm** |

These statistics were recalculated from 250 distinct test records. Dice measures overlap of artery masks, clDice measures agreement along vessel centrelines, and HD95 measures the 95th percentile of surface distances. Two scans scored below 0.60 Dice and 29 had HD95 above 20 mm. The evaluation covers one dataset and one split.

## Engineering checks

| Experiment | Observation |
| --- | --- |
| Post-processing on 50 validation scans | Compared with no cleanup, the selected settings lowered HD95 from 17.4 to 9.69 mm and reduced the mean number of connected components from 22.7 to 7.6 per scan. Tighter filtering removed short segments needed to flag gaps. The test scores above use the original defaults. |
| CPU tracing on two development cases | Sparse surface-distance queries made the tracing stage 4.0 to 5.6 times faster in individual comparisons. Both runs reproduced the saved paths. End-to-end time improved in only one case. These two scans were already part of the 250-scan test set. |
| Synthetic vessel with 50% narrowing | Across 12 orientations, spline centreline fitting, aligned cross-sections and soft sampling reduced mean absolute error from 3.03 to 0.82 percentage points. [Synthetic experiment results](https://github.com/lcb2024005-rgb/hridaymap/blob/main/results/phantom/phantom_results.md) |
| Failure handling | When reliability checks fail, the workstation withholds experimental grades and keeps measurements available for inspection. |

## Software verification

The December development build includes 129 pytest cases and a GitHub Actions workflow for Python and Playwright checks. The aggregate-results test passed locally. A separate Playwright check ran the offline demo with network access blocked and verified the 3D model, linked views, report and narrow-screen layout.

This branch contains only the summary and the synthetic viewer. The linked public source is an earlier snapshot of the pipeline.
