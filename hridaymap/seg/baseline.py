"""Intensity baseline segmenter, used when no trained U-Net checkpoint is given.

It turns contrast-filled lumen brightness into a soft probability and keeps the
pieces that connect to the aorta. It works on the synthetic scans and lets the
rest of the pipeline run end to end; on real CT it will also pick up other
contrast-filled vessels, which is exactly what the trained U-Net is for.
"""
import numpy as np
from scipy import ndimage

from ..config import DEFAULT


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def intensity_probability(ct, spacing, masks, blood_hu, cfg=DEFAULT):
    """Soft lumen probability = rises half-way between fat and blood, falls at calcium."""
    lo = 0.5 * (blood_hu + (-80.0))          # half-way contour between fat and lumen
    hi = cfg.ca_lower_frac * blood_hu         # calcium is not lumen
    width = max(0.08 * blood_hu, 10.0)
    prob = _sigmoid((ct - lo) / width) * (1.0 - _sigmoid((ct - hi) / width))
    # remove the big blood pools; arteries are outside them
    blocked = masks["aorta"].copy()
    for c in ("LV", "RV", "LA", "RA"):
        if c in masks:
            blocked |= masks[c]
    dist = ndimage.distance_transform_edt(~blocked, sampling=spacing)
    prob = np.where(dist < 1.0, 0.0, prob)
    if "heart" in masks:
        near_heart = ndimage.distance_transform_edt(~masks["heart"], sampling=spacing) < 15.0
        prob = np.where(near_heart, prob, 0.0)
    return prob.astype(np.float32)


def keep_aorta_connected(prob, spacing, aorta, cfg=DEFAULT, reach_mm=None):
    """Keep components touching the aorta, plus fragments close to them (for gap bridging)."""
    reach_mm = cfg.bridge_mm if reach_mm is None else reach_mm
    mask = prob > 0.5
    lab, n = ndimage.label(mask, np.ones((3, 3, 3)))
    if n == 0:
        return prob * 0, mask
    sizes = np.bincount(lab.ravel())
    voxel_mm3 = float(np.prod(spacing))
    near_aorta = ndimage.distance_transform_edt(~aorta, sampling=spacing) < cfg.ostium_max_mm
    roots = set(np.unique(lab[near_aorta & mask])) - {0}
    roots = {r for r in roots if sizes[r] * voxel_mm3 > 20.0}
    kept = set(roots)
    keep = np.isin(lab, list(kept))
    for _ in range(4):   # fragments can chain: each pass adds pieces near what is kept
        if not keep.any():
            break
        close = ndimage.distance_transform_edt(~keep, sampling=spacing) < reach_mm
        frags = set(np.unique(lab[close & mask])) - {0} - kept
        frags = {f for f in frags if sizes[f] * voxel_mm3 >= cfg.min_component_mm3}
        if not frags:
            break
        kept |= frags
        keep = np.isin(lab, list(kept))
    # zero out probability belonging to dropped components (keep soft edges near kept ones)
    region = ndimage.binary_dilation(keep, iterations=2)
    return np.where(region, prob, 0.0).astype(np.float32), keep
