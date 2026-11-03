"""Per-scan plaque thresholds from the aortic blood pool (section 6.4).

Contrast-dependent thresholds (top of non-calcified plaque, bottom of calcium) scale
with this scan's blood brightness. The low-attenuation cut (~30 HU) stays FIXED: it
reflects fatty tissue density, not dye.
"""
import numpy as np
from scipy import ndimage

from ..config import DEFAULT


def aortic_blood_pool(ct, aorta, spacing, cfg=DEFAULT):
    """Mean / spread of brightness inside the shrunken aorta (edges excluded)."""
    idx = np.argwhere(aorta)
    if len(idx) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    lo, hi = np.maximum(idx.min(0) - 2, 0), idx.max(0) + 3
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    inner = ndimage.distance_transform_edt(aorta[sl], sampling=spacing) > cfg.aorta_erode_mm
    if inner.sum() < 50:
        inner = aorta[sl]
    vals = ct[sl][inner]
    return {"mean": float(vals.mean()), "std": float(vals.std()), "n": int(vals.size)}


def thresholds(blood_hu, cfg=DEFAULT, mode="calibrated"):
    if mode == "fixed":
        return {"mode": "fixed", "fat_floor": cfg.fat_floor_hu, "lap": cfg.lap_hu,
                "nc_upper": cfg.fixed_nc_upper_hu, "ca_lower": cfg.fixed_ca_lower_hu}
    return {"mode": "calibrated", "fat_floor": cfg.fat_floor_hu, "lap": cfg.lap_hu,
            "nc_upper": round(cfg.nc_upper_frac * blood_hu, 1),
            "ca_lower": round(cfg.ca_lower_frac * blood_hu, 1)}


def centreline_hu(ct, spacing, points):
    return ndimage.map_coordinates(ct, (np.asarray(points) / np.asarray(spacing)).T, order=1,
                                   mode="nearest")


def proximal_lumen_hu(ct, spacing, points, s, lo_mm=3.0, hi_mm=15.0):
    """Lumen brightness near the start of an artery (dye fades distally)."""
    sel = (s >= lo_mm) & (s <= hi_mm)
    if sel.sum() < 3:
        sel = slice(None)
    return float(np.median(centreline_hu(ct, spacing, points[sel])))


def contrast_checks(blood, proximal_by_artery, cfg=DEFAULT):
    flags = []
    if blood["mean"] < cfg.poor_contrast_hu:
        flags.append({"kind": "poor_contrast",
                      "message": f"Poor contrast (aorta {blood['mean']:.0f} HU), verify"})
    per_artery = {}
    for name, hu in proximal_by_artery.items():
        ratio = hu / blood["mean"] if blood["mean"] else np.nan
        if abs(ratio - 1) > cfg.contrast_gradient_tol:
            per_artery[name] = {"kind": "contrast_gradient",
                                "message": f"Proximal {name} lumen {hu:.0f} HU vs aorta "
                                           f"{blood['mean']:.0f} HU: thresholds less certain"}
    return flags, per_artery
