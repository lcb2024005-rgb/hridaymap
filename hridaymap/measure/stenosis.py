"""% narrowing along an artery (section 6.1).

Upgraded method: smooth spline centreline -> rotation-minimising frames -> trilinear
sampling of the U-Net *probability map* on a 0.1 mm grid -> lumen area = sum of
probabilities x pixel area -> equivalent diameter 2*sqrt(area/pi).

Naive method (for the phantom comparison): raw voxel skeleton path, finite-difference
tangents, nearest-neighbour sampling of the *binary mask* -> whole-voxel staircase.

Honest limit: this removes counting noise, it does not beat the scanner's own blur.
"""
import numpy as np
from scipy import ndimage

from ..config import DEFAULT
from .frames import finite_difference_frames, rotation_minimising_frames
from .sampling import central_component, plane_grid, sample_planes

BANDS = [(0.005, "0%", 0), (0.25, "1-24%", 1), (0.50, "25-49%", 2), (0.70, "50-69%", 3),
         (1.0, "70-99%", 4), (9.0, "100% (occluded)", 5)]


def reported_pct(fraction):
    """Preserve an open lumen when rounding a fractional narrowing for display."""
    return min(round(100 * float(fraction), 1), 99.9 if fraction < 1 else 100.0)


def cadrads(pct):
    """Simplified CAD-RADS style band for a diameter stenosis fraction (0..1)."""
    for upper, name, cat in BANDS:
        if pct < upper:
            return name, cat
    return BANDS[-1][1], BANDS[-1][2]


def _area_from_planes(planes, step_mm, keep):
    area = (planes * keep).sum((1, 2)) * step_mm ** 2
    empty = ~keep.any((1, 2))
    if empty.any():   # nothing above 0.5 at the centre: near-occlusion, take the soft core
        g = plane_grid((planes.shape[1] // 2) * step_mm, step_mm)
        disk = (g[:, None] ** 2 + g[None, :] ** 2) <= 1.0
        area[empty] = (planes[empty] * disk).sum((1, 2)) * step_mm ** 2
    return area


def soft_profile(prob, spacing, points, tangents, cfg=DEFAULT, r0=None):
    """Upgraded method. Returns dict with diam, area, frames and the sampled planes."""
    r, s = rotation_minimising_frames(points, tangents, r0)
    planes = sample_planes(prob, spacing, points, r, s, cfg.plane_half_mm, cfg.plane_step_mm)
    keep = central_component(planes)
    area = _area_from_planes(planes, cfg.plane_step_mm, keep)
    return {"area": area, "diam": 2 * np.sqrt(area / np.pi), "r": r, "s": s, "planes": planes}


def naive_profile(mask, spacing, voxel_points, cfg=DEFAULT):
    """Naive method on the raw skeleton voxels and the binary mask."""
    t, r, s = finite_difference_frames(voxel_points)
    planes = sample_planes(mask.astype(np.float32), spacing, voxel_points, r, s,
                           cfg.plane_half_mm, cfg.plane_step_mm, order=0)
    keep = central_component(planes, grow_px=0)
    area = _area_from_planes(planes, cfg.plane_step_mm, keep)
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(voxel_points, axis=0), axis=1))])
    return {"area": area, "diam": 2 * np.sqrt(area / np.pi), "s_mm": arc}


def robust_line(s, d, valid, iters=8, band=0.15):
    """Straight-line reference through the healthy parts (drops narrowings and bulges).
    The band is symmetric: an asymmetric one kept points well above the line and biased
    the reference, and so every narrowing, upward."""
    keep = valid.copy()
    fit = np.full_like(d, np.nan)
    for _ in range(iters):
        if keep.sum() < 4:
            break
        coef = np.polyfit(s[keep], d[keep], 1)
        fit = np.polyval(coef, s)
        new = valid & (d > (1 - band) * fit) & (d < (1 + band) * fit)
        if (new == keep).all():
            break
        keep = new
    if np.isnan(fit).all():
        fit = np.full_like(d, np.nanmedian(d[valid]) if valid.any() else np.nan)
    return np.maximum(fit, 1e-3), keep


def analyse_profile(s, d, cfg=DEFAULT, start_mm=None, junctions=()):
    """Find narrowings in a diameter profile.

    % stenosis = 1 - (minimum diameter / reference diameter), with the reference a straight
    line through the healthy stretch before and after each narrowing. Each lesion records
    how many sides had a healthy reference: a narrowing at a vessel end has only one, and
    natural taper there reads as narrowing, so it is reported but not graded.
    Branch mouths (junctions, mm) widen the lumen and are left out of the reference.
    """
    s, d = np.asarray(s, float), np.asarray(d, float)
    lo = s[0] + (cfg.trim_mm if start_mm is None else start_mm)
    valid = (s >= lo) & (s <= s[-1] - cfg.trim_mm) & np.isfinite(d)
    fit_ok = valid.copy()
    for j in junctions:
        fit_ok &= np.abs(s - j) > 2.0
    ref, _ = robust_line(s, d, fit_ok if fit_ok.sum() >= 4 else valid)
    # Too short to fit a reference. Keep the display finite but never grade these points.
    if not valid.any():
        ref = np.where(np.isfinite(d), np.maximum(d, 1e-3), 1e-3)
    ratio = d / ref
    pct_point = np.where(valid, np.clip(1 - ratio, 0, 1), 0.0)

    lab, n = ndimage.label(valid & (ratio < cfg.lesion_drop))
    lesions = []
    step = np.median(np.diff(s)) if len(s) > 1 else 0.5
    for k in range(1, n + 1):
        idx = np.flatnonzero(lab == k)
        a, b = idx[0], idx[-1]
        while a > 0 and valid[a - 1] and ratio[a - 1] < 0.95:
            a -= 1
        while b < len(s) - 1 and valid[b + 1] and ratio[b + 1] < 0.95:
            b += 1
        if lesions and a <= lesions[-1]["end_idx"]:
            continue        # already covered by the previous (extended) lesion
        if (b - a + 1) * step < 1.0:
            continue
        i_min = a + int(np.argmin(d[a:b + 1]))
        healthy = fit_ok & (ratio >= 0.92)
        before = healthy & (s < s[a]) & (s >= s[a] - cfg.healthy_window_mm)
        after = healthy & (s > s[b]) & (s <= s[b] + cfg.healthy_window_mm)
        both = before | after
        if before.sum() >= 3 and after.sum() >= 3:
            d_ref = float(np.polyval(np.polyfit(s[both], d[both], 1), s[i_min]))
        elif both.sum() >= 2:
            d_ref = float(np.mean(d[both]))
        else:
            d_ref = float(ref[i_min])
        pct = float(np.clip(1 - d[i_min] / d_ref, 0, 1))
        reported = reported_pct(pct)
        band, cat = cadrads(reported / 100)
        sides = int(before.sum() >= 2) + int(after.sum() >= 2)
        # an ostial narrowing (left main, ostial RCA) has nothing healthy before it by
        # anatomy: grade it against the distal side, as readers do
        ostial = start_mm is None and s[a] - lo <= 2.0 and after.sum() >= 2
        graded = sides == 2 or ostial
        if graded:
            pct_point[a:b + 1] = np.clip(1 - d[a:b + 1] / d_ref, 0, 1)
        lesions.append({"start_idx": int(a), "end_idx": int(b), "min_idx": int(i_min),
                        "s_mm": float(s[i_min]), "length_mm": float(s[b] - s[a]),
                        "d_min_mm": float(d[i_min]), "d_ref_mm": d_ref,
                        "stenosis_pct": reported, "band": band, "cadrads": cat,
                        "reference_sides": sides, "ostial": bool(ostial), "graded": bool(graded)})
    return {"ref": ref, "pct_point": pct_point, "lesions": lesions, "valid": valid}


def worst_lesion(lesions):
    """Worst graded narrowing (one-sided ones are shown but not graded)."""
    graded = [l for l in lesions if l.get("graded", True)]
    return max(graded, key=lambda l: l["stenosis_pct"]) if graded else None
