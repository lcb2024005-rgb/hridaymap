"""Heart, aorta and chamber masks from TotalSegmentator.

The free "total" task gives heart + aorta. The four chambers come from the
"heartchambers_highres" task, which needs the free non-commercial licence
(`totalseg_set_license -l KEY`). Without chambers, artery labelling falls back
to the heart long axis + ostium rule (see tree/labels.py).
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .io import aligned_mask, load_volume

CHAMBERS = ("LV", "RV", "LA", "RA")
# TotalSegmentator v2 file names -> our names
TS_NAMES = {
    "heart": "heart",
    "aorta": "aorta",
    "heart_ventricle_left": "LV",
    "heart_ventricle_right": "RV",
    "heart_atrium_left": "LA",
    "heart_atrium_right": "RA",
}


def totalsegmentator_available():
    return shutil.which("TotalSegmentator") is not None


def run_totalsegmentator(image_path, out_dir, chambers=True, fast=False):
    """Run TotalSegmentator on one scan. Writes one NIfTI per class into out_dir."""
    if not totalsegmentator_available():
        raise RuntimeError("TotalSegmentator is not installed (pip install TotalSegmentator)")
    out_dir = Path(out_dir)
    cmd = ["TotalSegmentator", "-i", str(image_path), "-o", str(out_dir / "total"),
           "--roi_subset", "heart", "aorta"]
    if fast:
        cmd.append("--fast")
    subprocess.run(cmd, check=True)
    if chambers:
        # fails without the licence; that is fine, we fall back later
        r = subprocess.run(["TotalSegmentator", "-i", str(image_path), "-o",
                            str(out_dir / "chambers"), "-ta", "heartchambers_highres"])
        if r.returncode != 0:
            print("heartchambers_highres failed (licence missing?) - using fallback labelling")


def load_masks(mask_dir, shape=None, grid=None):
    """Collect masks written by TotalSegmentator (or by us) from a folder tree.

    Returns dict name -> bool array; chambers present only if found.
    """
    mask_dir = Path(mask_dir)
    masks = {}
    # the chambers task also writes an aorta: heart and aorta always come from the total task
    for f in sorted(mask_dir.rglob("*.nii*"), key=lambda p: ("chambers" in p.relative_to(mask_dir).parts, str(p))):
        stem = f.name.split(".")[0]
        name = TS_NAMES.get(stem, stem if stem in ("heart", "aorta") + CHAMBERS else None)
        if name is None or name in masks:
            continue
        if grid is not None:
            masks[name] = aligned_mask(f, grid)
            continue
        arr, _, _ = load_volume(f)
        if shape is not None and arr.shape != tuple(shape):
            raise ValueError(f"{f} has shape {arr.shape}, expected {shape}")
        masks[name] = arr > 0.5
    if "heart" not in masks and all(c in masks for c in CHAMBERS):
        masks["heart"] = np.logical_or.reduce([masks[c] for c in CHAMBERS])
    return masks


def has_chambers(masks):
    return all(c in masks and masks[c].any() for c in CHAMBERS)
