"""Data report: slice counts, spacing, HU ranges, label volumes, crop coverage.

    python -m hridaymap.data.report --processed data/processed --out results/data_report
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .datasets import read_index
from .io import load_volume
from .packed import case_folder


def case_stats(case_dir):
    case_dir = Path(case_dir)
    meta = json.loads((case_dir / "meta.json").read_text())
    ct, sp, _ = load_volume(case_dir / "ct.nii.gz")
    row = {"id": case_dir.name, "slices": ct.shape[0],
           "orig_spacing": "x".join(f"{s:.2f}" for s in meta["original_spacing"]),
           "hu_p1": float(np.percentile(ct, 1)), "hu_p99": float(np.percentile(ct, 99))}
    if (case_dir / "label.nii.gz").exists():
        lab = load_volume(case_dir / "label.nii.gz")[0] > 0.5
        row["label_mm3"] = float(lab.sum() * np.prod(sp))
        row["label_fraction_pct"] = float(100 * lab.mean())
        row["label_kept_after_crop"] = meta.get("label_kept_fraction", 1.0)
    if (case_dir / "aorta.nii.gz").exists():
        ao = load_volume(case_dir / "aorta.nii.gz")[0] > 0.5
        row["aorta_mean_hu"] = float(ct[ao].mean()) if ao.any() else float("nan")
    row["has_chambers"] = all((case_dir / f"{c}.nii.gz").exists() for c in ("LV", "RV", "LA", "RA"))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True, nargs="+")
    ap.add_argument("--out", default="results/data_report")
    args = ap.parse_args()
    index = read_index(args.processed)
    rows = []
    for c in index:
        with case_folder(c) as d:
            rows.append(dict(case_stats(d), id=c["id"], split=c["split"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = ["# Data report", "", f"Cases: {len(rows)}", ""]
    for k in ("slices", "hu_p1", "hu_p99", "label_mm3", "label_fraction_pct",
              "label_kept_after_crop", "aorta_mean_hu"):
        vals = np.array([r[k] for r in rows if k in r], float)
        if len(vals):
            lines.append(f"- {k}: mean {np.nanmean(vals):.2f}, min {np.nanmin(vals):.2f}, "
                         f"max {np.nanmax(vals):.2f}")
    lost = [r["id"] for r in rows if r.get("label_kept_after_crop", 1) < 0.999]
    lines += ["", f"Cases losing artery label in the crop: {lost or 'none'}"]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
