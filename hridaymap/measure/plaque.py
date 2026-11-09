"""Plaque type and volume per segment (week 6).

Wall region: voxels outside the lumen but within the *reference* (healthy) vessel radius
at the nearest centreline point - i.e. where lumen should be but is not - extended to the
measured outer wall where the vessel bulges outward (positive remodelling, see
risk.outer_profile), plus a small outer reach for calcium, which blooms. Approximate where
the outer wall cannot be measured (arteries lying on muscle).
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..config import DEFAULT

TYPES = ("low_attenuation", "noncalcified", "calcified")


def analyse_plaque(ct, lumen, spacing, arteries, thr_by_artery, masks, cfg=DEFAULT):
    """arteries: list of dicts with name, points, tangents, d_ref (per point), segment (per point).
    thr_by_artery: name -> thresholds dict. Returns per-segment volumes (mm^3) and voxel labels."""
    sp = np.asarray(spacing, float)
    voxel_mm3 = float(np.prod(sp))
    if not arteries:
        return {"segments": {}, "labels": np.zeros(lumen.shape, np.uint8), "voxels": None}
    reach = max(float(np.max(a["d_ref"])) / 2 for a in arteries) + cfg.calcium_reach_mm + 0.5
    dist_lumen = ndimage.distance_transform_edt(~lumen, sampling=sp)
    blocked = masks["aorta"].copy()
    for c in ("LV", "RV", "LA", "RA"):
        if c in masks:
            blocked |= masks[c]
    cand = (dist_lumen > 0) & (dist_lumen <= reach) & ~ndimage.binary_dilation(blocked, iterations=2)
    vox = np.argwhere(cand)
    out_segments, labels = {}, np.zeros(lumen.shape, np.uint8)
    if len(vox) == 0:
        return {"segments": out_segments, "labels": labels, "voxels": None}

    # "own" drops points another artery already covers (the LCX path's left main), so each
    # voxel has exactly one owner
    own = [np.asarray(a.get("own", np.ones(len(a["points"]), bool))) for a in arteries]
    cat = lambda key: np.concatenate([np.asarray(a[key])[o] for a, o in zip(arteries, own)])
    pts, tans, seg = cat("points"), cat("tangents"), cat("segment")
    r_ref = cat("d_ref") / 2
    # soft-plaque wall radius per point: the reference wall, or the measured outer wall
    # where the vessel bulges outward (positive remodelling; see risk.outer_wall)
    r_wall = np.concatenate([np.asarray(a.get("r_wall", a["d_ref"] / 2 - cfg.pv_guard_mm))[o]
                             for a, o in zip(arteries, own)])
    owner = np.concatenate([[a["name"]] * int(o.sum()) for a, o in zip(arteries, own)])
    art_idx = np.concatenate([[i] * int(o.sum()) for i, o in enumerate(own)])
    local_idx = np.concatenate([np.flatnonzero(o) for o in own])
    tree = cKDTree(pts)
    p = vox * sp
    d, k = tree.query(p, distance_upper_bound=reach + 1.0)
    ok = np.isfinite(d)
    vox, p, k = vox[ok], p[ok], k[ok]
    rel = p - pts[k]
    axial = np.abs((rel * tans[k]).sum(1))
    radial = np.linalg.norm(rel - (rel * tans[k]).sum(1)[:, None] * tans[k], axis=1)
    inside_slab = axial <= 0.75 * cfg.step_mm         # beyond the artery ends: not ours
    hu = ct[tuple(vox.T)]
    # soft tissue is classed on a 3x3x3 median: at real noise (40-60 HU) single fat voxels
    # at -70 HU fall in the low-attenuation band about 1 time in 5. Calcium stays voxel-wise
    # (spotty calcium is small).
    hu_s = _median3_at(ct, vox)
    touching = dist_lumen[tuple(vox.T)] <= sp.max() * 1.01

    ca_lower = np.array([thr_by_artery[o]["ca_lower"] for o in owner])[k]
    nc_upper = np.array([thr_by_artery[o]["nc_upper"] for o in owner])[k]
    lap_cut = np.array([thr_by_artery[o]["lap"] for o in owner])[k]
    floor = np.array([thr_by_artery[o]["fat_floor"] for o in owner])[k]
    # healthy lumen edges blur into a thin rim of in-between HU; only count soft plaque
    # clearly inside the wall
    wall = inside_slab & (radial <= r_wall[k])
    ca_zone = inside_slab & (radial <= np.maximum(r_ref[k], r_wall[k]) + cfg.calcium_reach_mm)
    is_ca = ca_zone & (hu >= ca_lower)
    soft = wall & ~is_ca & (hu_s >= floor) & (hu_s < nc_upper)
    is_lap = soft & (hu_s < lap_cut)
    is_nc = soft & ~is_lap

    for t_id, (name, sel) in enumerate(zip(TYPES, (is_lap, is_nc, is_ca)), start=1):
        labels[tuple(vox[sel].T)] = t_id
        for s_name in np.unique(seg[k[sel]]):
            entry = out_segments.setdefault(str(s_name), {t: 0.0 for t in TYPES} | {"ca_touching_lumen": 0.0})
            entry[name] += float((seg[k[sel]] == s_name).sum() * voxel_mm3)
    for s_name in np.unique(seg[k[is_ca & touching]]):
        entry = out_segments.setdefault(str(s_name), {t: 0.0 for t in TYPES} | {"ca_touching_lumen": 0.0})
        entry["ca_touching_lumen"] += float((seg[k[is_ca & touching]] == s_name).sum() * voxel_mm3)
    for v in out_segments.values():
        for key in v:
            v[key] = round(v[key], 2)
    any_plaque = is_lap | is_nc | is_ca
    types = np.select([is_lap, is_nc, is_ca], [1, 2, 3])[any_plaque]
    voxels = {"vox": vox[any_plaque], "type": types, "hu": hu[any_plaque],
              "artery": art_idx[k[any_plaque]], "point": local_idx[k[any_plaque]],
              "touching_lumen": touching[any_plaque],
              "wall_margin": (r_wall[k] - radial)[any_plaque]}   # mm inside the outer wall
    return {"segments": out_segments, "labels": labels, "voxels": voxels}


def _median3_at(ct, vox, chunk=200_000):
    """3x3x3 median of ct at the given voxels only (edges clipped)."""
    offs = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3)
    hi = np.array(ct.shape) - 1
    out = np.empty(len(vox), np.float32)
    for i in range(0, len(vox), chunk):
        nb = np.clip(vox[i:i + chunk, None, :] + offs[None], 0, hi)
        out[i:i + chunk] = np.median(ct[nb[..., 0], nb[..., 1], nb[..., 2]], axis=1)
    return out


def per_artery_totals(segment_volumes, segment_to_artery):
    totals = {}
    for seg_name, vols in segment_volumes.items():
        art = segment_to_artery.get(seg_name, seg_name)
        t = totals.setdefault(art, {k: 0.0 for k in TYPES})
        for k in TYPES:
            t[k] = round(t[k] + vols[k], 2)
    return totals
