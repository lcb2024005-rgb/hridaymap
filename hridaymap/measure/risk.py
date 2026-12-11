"""Heart-attack risk markers on CCTA, as defined in published studies.

These are markers that outcome studies have linked to future heart attack or cardiac
death in groups of patients. They are NOT a prediction for this patient: no public CCTA
dataset has outcome labels to train or validate one. Every marker names its source.

Per plaque (CAD-RADS 2.0 "HRP" = 2 or more high-risk features in one plaque):
  * low-attenuation plaque  <30 HU core
  * positive remodelling    outer diameter > 1.1 x mean(proximal, distal reference)
  * spotty calcium          calcium nodule < 3 mm
  * napkin-ring sign        not assessed (rare, poorly reproducible)
Per patient: CAD-RADS 2.0 category/P/HRP, SIS, SSS, Leiden score, LAP burden, total
plaque volume, pericoronary fat attenuation (RCA, LAD).
"""
import re
import warnings

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from ..config import DEFAULT
from .frames import rotation_minimising_frames
from .sampling import plane_grid, sample_planes
from .stenosis import robust_line

DISCLAIMER = ("Risk markers defined in published studies. They mark higher risk in groups of "
              "patients; they are not a prediction that this patient will have a heart attack.")

SOURCES = {
    "hrp": "CAD-RADS 2.0 (Cury et al., 2022): high-risk plaque = 2 or more high-risk features in one plaque",
    "lap": "Low-attenuation plaque <30 HU (CAD-RADS 2.0; Motoyama, JACC 2009; Puchner, JACC 2014)",
    "pr": "Positive remodelling, outer diameter > 1.1 x mean reference (CAD-RADS 2.0; Williams, JACC 2019)",
    "spotty": "Spotty calcium < 3 mm (Williams, JACC 2019; Puchner, JACC 2014)",
    "lap_burden": "Low-attenuation plaque burden > 4% of vessel volume (SCOT-HEART, Williams, Circulation 2020)",
    "tpv": "Total plaque volume >= 238.5 mm3 (SCOT-HEART, Lin, Lancet Digital Health 2022)",
    "fai_rca": "Pericoronary fat attenuation, RCA 10-50 mm, >= -70.1 HU (CRISP-CT, Oikonomou, Lancet 2018)",
    "fai_lad": "Pericoronary fat attenuation, proximal LAD 0-40 mm, >= -79.1 HU (CRISP-CT letter, JACC 2020)",
    "leiden": "Leiden CCTA risk score; categories 0-5 / 6-20 / >20 (van Rosendael, JACC CV Imaging 2019)",
    "cadrads": "CAD-RADS 2.0 (Cury et al., 2022)",
    "sis": "Segment involvement score; CAD-RADS 2.0 P1 <=2, P2 3-4, P3 5-7, P4 >=8",
    "sss": "Segment stenosis score, 0-3 per segment (Min et al., 2014)",
}

# SCCT segment ids for our segment names
SCCT = {"RCA-prox": 1, "RCA-mid": 2, "RCA-dist": 3, "LM": 5, "LAD-prox": 6, "LAD-mid": 7,
        "LAD-dist": 8, "LCX-prox": 11, "LCX-mid": 13, "LCX-dist": 13}
SCCT_NAMES = {1: "proximal RCA", 2: "mid RCA", 3: "distal RCA", 4: "R-PDA", 5: "left main",
              6: "proximal LAD", 7: "mid LAD", 8: "distal LAD", 9: "D1", 10: "D2",
              11: "proximal LCx", 12: "OM1", 13: "mid/distal LCx", 14: "OM2", 15: "L-PDA",
              16: "R-PLB", 17: "ramus intermedius", 18: "L-PLB"}
# CTA-adapted Leaman location weights (Kolossvary 2017), used by the Leiden score
LEAMAN = {
    "right": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 16: 0.5, 5: 5.0, 6: 3.5, 7: 2.5, 8: 1.0, 9: 1.0,
              10: 0.5, 17: 1.0, 11: 1.5, 12: 1.0, 13: 0.5, 14: 1.0},
    "left": {1: 0.0, 2: 0.0, 3: 0.0, 5: 6.0, 6: 3.5, 7: 2.5, 8: 1.0, 9: 1.0, 10: 0.5, 17: 1.0,
             11: 2.5, 12: 1.0, 13: 1.5, 14: 1.0, 15: 1.0, 18: 0.5},
}
TERRITORY = {"LAD": "LAD", "D": "LAD", "LCX": "LCX", "OM": "LCX", "RCA": "RCA"}

FAT_HU = (-190.0, -30.0)
PR_CUT = 1.1
SPOTTY_MM = 3.0
LAP_MIN_MM3 = 0.5        # smallest low-attenuation cluster counted (ROI-size analogue)
PLAQUE_MIN_AREA = 1.0    # mm2 of plaque in a cross-section (Min et al. 2014: >= 1 mm2)
MIN_PLAQUE_MM3 = 5.0     # a plaque with no narrowing and no remodelling must hold this much:
                         # smaller voxel clusters are partial volume where vessels touch
                         # muscle or chambers (seen on healthy synthetic hearts)
MIN_LESION_PCT = 15.0    # narrowings below this are within measurement noise
# High-risk plaque is not validated on real scans: with expert lumen labels on 12 ImageCAS
# scans, positive remodelling fired on ~98% of plaques and 10 of 12 scans had an HRP. No
# public dataset here has plaque labels to check it. Until it is validated, HRP is shown as
# experimental and is left out of the CAD-RADS string.
HRP_VALIDATED = False


def scct_id(name):
    """Our segment name -> SCCT segment id. RCA-br1/2 -> R-PDA/R-PLB is a guess from branch
    order (longest first), not anatomy."""
    if name in SCCT:
        return SCCT[name]
    m = re.fullmatch(r"(RCA-br|OM|D|Ramus)(\d+)", name)
    if m:
        prefix, k = m.group(1), int(m.group(2))
        return {"RCA-br": (4, 16), "OM": (12, 14), "D": (9, 10), "Ramus": (17, 17)}[prefix][k > 1]
    m = re.fullmatch(r"(.+)-b\d+", name)          # sub-branch: use its parent's segment
    return scct_id(m.group(1)) if m else None


def territory(name):
    for prefix in ("LAD", "LCX", "RCA", "OM", "D"):
        if name.startswith(prefix):
            return TERRITORY[prefix]
    return None


# ---------------------------------------------------------------- outer vessel wall
def _take(a, idx):
    return np.take_along_axis(a, idx[..., None], -1)[..., 0]


def outer_wall(planes_ct, lumen_diam, step_mm, valley_hu=-20.0, n_angles=36, reach_mm=3.0,
               min_valid=0.4, rise_hu=60.0, trim_pct=None,
               calcium_hu=350.0):
    """Outer vessel diameter per cross-section from radial HU profiles.

    Along each of n_angles rays: find the first fat valley outside the lumen (smoothed HU
    below valley_hu), then put the edge half-way in HU between the tissue 0.5 mm inside the
    valley and the valley itself. A fixed -30 HU crossing would sit ~0.4 mm outside a bright
    lumen edge but right at a low-density plaque edge, shrinking remodelled plaques.
    Rays that meet myocardium, a branch or another vessel never reach fat within reach_mm
    and are ignored. Returns (d_outer, valid_fraction); NaN where < min_valid rays found it.
    """
    n, m, _ = planes_ct.shape
    c = (m - 1) / 2
    radii = np.arange(0, m // 2) * step_mm
    ang = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    yy = c + np.cos(ang)[:, None] * radii[None, :] / step_mm
    xx = c + np.sin(ang)[:, None] * radii[None, :] / step_mm
    zz = np.broadcast_to(np.arange(n)[:, None, None], (n,) + yy.shape)
    vals = ndimage.map_coordinates(planes_ct, [zz, np.broadcast_to(yy, zz.shape),
                                               np.broadcast_to(xx, zz.shape)], order=1)
    # CT noise (~20 HU) would make single pixels look like fat: smooth each ray over 0.5 mm
    vals = ndimage.uniform_filter1d(vals, size=max(int(round(0.5 / step_mm)), 1), axis=2,
                                    mode="nearest")
    r_l = np.asarray(lumen_diam)[:, None, None] / 2
    start = np.ceil(0.7 * r_l / step_mm).astype(int)[..., 0] * np.ones(n_angles, int)
    window = (radii >= 0.7 * r_l) & (radii <= r_l + reach_mm)
    fat = (vals < valley_hu) & window
    found = fat.any(2)
    first = np.argmax(fat, axis=2)
    idx = np.arange(len(radii))
    # a ray that falls from the lumen and climbs again before reaching fat has crossed into
    # another bright structure (a vein, a neighbouring artery, a ventricle; a 60 HU rise after
    # 0.5 mm smoothing, which a grazed vein edge gives and noise rarely does): its "outer wall"
    # would be that structure's far side. On real scans this widened the outer wall at
    # plaques by ~40% (12 ImageCAS scans, expert lumen labels).
    past_lumen = (radii >= r_l) & (idx < first[..., None]) & (vals < calcium_hu)
    run_min = np.minimum.accumulate(np.where(past_lumen, vals, np.inf), axis=2)
    crossed = (past_lumen & (vals - run_min > rise_hu)).any(2)
    found &= ~crossed
    # fat level: deepest point within 1 mm past where fat begins
    k = max(int(round(1.0 / step_mm)), 1)
    seg = np.stack([_take(vals, np.minimum(first + j, len(radii) - 1)) for j in range(k + 1)], -1)
    valley = first + np.argmin(seg, -1)
    v_min = seg.min(-1)
    # tissue level: the outermost flat stretch inside the fat - the plaque plateau when there
    # is plaque, otherwise the lumen centre. The edge goes half-way between it and the fat.
    grad = np.abs(np.gradient(vals, axis=2))
    between = idx < first[..., None]
    gmax = np.max(np.where(between, grad, 0), axis=2, keepdims=True)
    flat = between & (grad < 0.25 * gmax)
    inner = len(radii) - 1 - np.argmax(flat[..., ::-1], axis=2)
    inner = np.where(flat.any(2), inner, 0)
    v_in = _take(vals, inner)
    mid = (v_in + v_min) / 2
    above = (vals >= mid[..., None]) & (idx >= inner[..., None]) & (idx <= valley[..., None])
    last = len(radii) - 1 - np.argmax(above[..., ::-1], axis=2)      # last index above mid
    has = above.any(2)
    nxt = np.minimum(last + 1, len(radii) - 1)
    v0, v1 = _take(vals, last), _take(vals, nxt)
    frac = np.clip((v0 - mid) / np.maximum(v0 - v1, 1e-6), 0, 1)
    r_edge = radii[last] + frac * step_mm
    low_contrast = (v_in - v_min) < 30.0
    r_edge = np.where(low_contrast | ~has, radii[first], r_edge)
    valid = found.mean(1)
    r = np.where(found, r_edge, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # area-equivalent diameter over the rays, leaving out the widest fifth (rays that
        # still slipped along a neighbour)
        if trim_pct is not None:
            r = np.where(r <= np.nanpercentile(r, trim_pct, axis=1, keepdims=True), r, np.nan)
        d = 2 * np.sqrt(np.nanmean(r ** 2, axis=1))
    d[valid < min_valid] = np.nan
    return d, valid


def outer_profile(planes_ct, diam, ref, s, cfg=DEFAULT, start_mm=0.0, junctions=()):
    """Outer diameter, its healthy reference line, the partial-volume offset of a healthy
    wall, and the soft-plaque wall radius per point (follows bulges outward)."""
    d_out, valid = outer_wall(planes_ct, diam, cfg.plane_step_mm)
    ok = np.isfinite(d_out) & (s >= max(start_mm, cfg.trim_mm)) & (s <= s[-1] - cfg.trim_mm)
    near_junction = np.zeros(len(s), bool)
    for j in junctions:
        near_junction |= np.abs(s - j) <= 3.0
    ok_fit = ok & ~near_junction
    if ok_fit.sum() >= 6:
        line, _ = robust_line(s, np.where(ok_fit, d_out, 0.0), ok_fit)
        pv_offset = max(float(np.median((d_out - diam)[ok_fit]) / 2), 0.0)
    else:
        line, pv_offset = ref + 0.8, 0.4
    ratio = np.where(ok, d_out / line, np.nan)
    bulge = ok_fit & (ratio > 1.05)
    r_wall = ref / 2 - cfg.pv_guard_mm
    r_wall = np.where(bulge, np.maximum(r_wall, d_out / 2 - pv_offset), r_wall)
    return {"d_outer": d_out, "valid": valid, "line": line, "ratio": ratio,
            "pv_offset": pv_offset, "r_wall": r_wall, "near_junction": near_junction}


# ---------------------------------------------------------------- plaques and features
def _components(vox, spacing):
    """Connected components (26-neighbour) of a small voxel set -> list of index arrays."""
    if len(vox) == 0:
        return []
    lo = vox.min(0)
    grid = np.zeros(vox.max(0) - lo + 1, bool)
    grid[tuple((vox - lo).T)] = True
    lab, n = ndimage.label(grid, np.ones((3, 3, 3)))
    ids = lab[tuple((vox - lo).T)]
    return [np.flatnonzero(ids == i) for i in range(1, n + 1)]


def _extent_mm(vox, spacing):
    sp = np.asarray(spacing)
    if len(vox) == 1:
        return float(sp.mean())
    return float(pdist(vox * sp).max() + sp.mean())


def find_plaques(artery, outer, vox_info, spacing, cfg=DEFAULT):
    """Contiguous plaque stretches along one artery, each with its high-risk features.

    A point holds plaque when its cross-section has >= 1 mm2 of plaque voxels, when it is
    inside a narrowing, or when the outer wall bulges > 1.1x away from a branch point.
    """
    s, step = artery["s"], cfg.step_mm
    n = len(s)
    voxel_mm3 = float(np.prod(spacing))
    vol = np.zeros((4, n))
    if vox_info is not None and len(vox_info["point"]):
        for t in (1, 2, 3):
            sel = vox_info["type"] == t
            vol[t] = np.bincount(vox_info["point"][sel], minlength=n)[:n] * voxel_mm3
    area = vol[1:].sum(0) / step
    in_lesion = np.zeros(n, bool)
    for les in artery["lesions"]:
        if les["stenosis_pct"] >= MIN_LESION_PCT:
            in_lesion[les["start_idx"]:les["end_idx"] + 1] = True
    bulge = (outer["ratio"] > PR_CUT) & ~outer["near_junction"]
    by_content = (area >= PLAQUE_MIN_AREA) | in_lesion
    present = by_content | bulge
    skip = s < (artery["lm_mm"] if artery["name"] != "LAD" else 0.0)
    if artery["kind"] == "side":
        skip |= s < artery.get("start_mm", 3.0)
    skip |= (s < cfg.trim_mm) | (s > s[-1] - cfg.trim_mm)
    present &= ~skip
    gap = max(int(round(1.0 / step)), 1)                # join plaques up to 1 mm apart
    present = ndimage.binary_closing(np.pad(present, gap), np.ones(gap + 1))[gap:-gap] & ~skip
    lab, n_runs = ndimage.label(present)
    plaques = []
    for r in range(1, n_runs + 1):
        idx = np.flatnonzero(lab == r)
        a, b = int(idx[0]), int(idx[-1])
        if (b - a + 1) * step < 1.0:
            continue
        p = _assess(artery, outer, vox_info, vol, a, b, present, spacing, cfg)
        if not in_lesion[a:b + 1].any():
            # without a narrowing, a plaque needs real substance: enough plaque voxels, or a
            # 2 mm bulge that is itself remodelled against its neighbours (else wall noise)
            enough_voxels = vol[1:, a:b + 1].sum() >= MIN_PLAQUE_MM3
            real_bulge = bulge[a:b + 1].any() and (b - a + 1) * step >= 2.0 \
                and bool(p["features"]["positive_remodelling"])
            if not (enough_voxels or real_bulge):
                continue
        p["detected_by"] = [why for why, m in (("narrowing", in_lesion), ("plaque voxels", area >= PLAQUE_MIN_AREA),
                                               ("outer-wall bulge", bulge)) if m[a:b + 1].any()]
        plaques.append(p)
    return plaques, vol


def _assess(artery, outer, vox_info, vol, a, b, present, spacing, cfg):
    s = artery["s"]
    sp = np.asarray(spacing)
    voxel_mm3 = float(np.prod(sp))
    feat = {"low_attenuation": False, "positive_remodelling": None, "spotty_calcium": False,
            "napkin_ring": "not assessed"}
    detail = {}
    if vox_info is not None and len(vox_info["point"]):
        near = (vox_info["point"] >= a - 2) & (vox_info["point"] <= b + 2)
        ca = vox_info["vox"][near & (vox_info["type"] == 3)]
        # partial-volume shells look like low attenuation: skip voxels touching the lumen,
        # the outer wall (plaque blurring into fat) or calcium
        lap = near & (vox_info["type"] == 1) & ~vox_info["touching_lumen"] \
            & (vox_info["wall_margin"] >= 0.75 * sp.max())
        lap_vox = vox_info["vox"][lap]
        if len(ca) and len(lap_vox):    # drop the partial-volume shell next to calcium
            d, _ = cKDTree(ca * sp).query(lap_vox * sp)
            lap_vox = lap_vox[d > sp.max() * 1.01]
        comps = _components(lap_vox, sp)
        biggest = max((len(c) for c in comps), default=0) * voxel_mm3
        feat["low_attenuation"] = biggest >= LAP_MIN_MM3
        detail["lap_cluster_mm3"] = round(biggest, 2)
        ca_comps = [c for c in _components(ca, sp) if len(c) >= 2]
        extents = [_extent_mm(ca[c], sp) for c in ca_comps]
        feat["spotty_calcium"] = any(e < SPOTTY_MM for e in extents)
        detail["calcium_extents_mm"] = [round(e, 2) for e in sorted(extents)]
    # positive remodelling: outer diameter at the plaque vs proximal / distal reference
    d_out = outer["d_outer"]
    # references: measurable, plaque-free, away from branch points (ratio is NaN where the
    # wall is unmeasurable, e.g. a side branch's first mm inside its parent)
    usable = np.isfinite(outer["ratio"]) & ~present & ~outer["near_junction"]
    if artery["kind"] == "side":
        usable &= s >= artery.get("start_mm", 3.0)
    prox = usable & (s >= s[a] - 6) & (s <= s[a] - 1)
    dist = usable & (s >= s[b] + 1) & (s <= s[b] + 6)
    refs = [float(np.median(d_out[m])) for m in (prox, dist) if m.sum() >= 2]
    inside = np.where(outer["near_junction"][a:b + 1], np.nan, d_out[a:b + 1])
    detail["reference_sides"] = len(refs)
    # the index is defined against the mean of a proximal and a distal reference: with one
    # side missing (vessel end, branch origin) it is not assessed rather than guessed
    if np.isfinite(inside).any() and len(refs) == 2:
        av = float(np.nanmax(inside))
        ref = float(np.mean(refs))
        ri = av / ref
        feat["positive_remodelling"] = bool(ri > PR_CUT)
        detail.update(remodelling_index=round(ri, 3), outer_mm=round(av, 2), outer_ref_mm=round(ref, 2))
    n_feat = sum(bool(feat[k]) for k in ("low_attenuation", "positive_remodelling", "spotty_calcium"))
    soft = float(vol[1, a:b + 1].sum() + vol[2, a:b + 1].sum())
    calc = float(vol[3, a:b + 1].sum())
    composition = ("mixed" if soft >= 0.5 and calc >= 0.5 else "calcified" if calc >= 0.5
                   else "noncalcified")
    stenosis = max([l["stenosis_pct"] for l in artery["lesions"]
                    if l["end_idx"] >= a and l["start_idx"] <= b], default=0.0)
    centre = int(a + np.argmax(np.nan_to_num(inside / outer["line"][a:b + 1])))
    return {"artery": artery["name"], "start_idx": a, "end_idx": b, "s0": round(float(s[a]), 1),
            "s1": round(float(s[b]), 1), "length_mm": round(float(s[b] - s[a]), 1),
            "segment": str(artery["segment_arr"][(a + b) // 2]),
            "segments": sorted({str(x) for x in artery["segment_arr"][a:b + 1]}),
            "centre_idx": centre, "position_xyz": artery["points"][centre][::-1].tolist(),
            "features": feat, "n_features": n_feat, "high_risk": n_feat >= 2,
            "composition": composition, "stenosis_pct": stenosis,
            "volume_mm3": {"low_attenuation": round(float(vol[1, a:b + 1].sum()), 2),
                           "noncalcified": round(float(vol[2, a:b + 1].sum()), 2),
                           "calcified": round(calc, 2)},
            **detail}


# ---------------------------------------------------------------- pericoronary fat
def pericoronary_fat(ct, spacing, points, tangents, s, d_vessel, s0, s1, kvp=None):
    """Mean HU of fat (-190..-30 HU) from the outer wall out to one vessel diameter,
    over [s0, s1] mm along the artery (CRISP-CT protocol, open approximation)."""
    sel = (s >= s0) & (s <= s1)
    if sel.sum() < 10:
        return None
    d = np.where(np.isfinite(d_vessel[sel]), d_vessel[sel], np.nanmedian(d_vessel[sel]))
    D = float(np.nanmean(d))
    r_in = d / 2
    step = 0.2
    half = float(min(np.max(r_in) + D + 0.6, 12.0))
    r, s_ = rotation_minimising_frames(points[sel], tangents[sel])
    planes = sample_planes(ct, spacing, points[sel], r, s_, half, step, cval=-1000.0)
    g = plane_grid(half, step)
    rr = np.hypot(g[:, None], g[None, :])[None]
    ring = (rr > r_in[:, None, None]) & (rr <= r_in[:, None, None] + D)
    fat = ring & (planes >= FAT_HU[0]) & (planes <= FAT_HU[1])
    if fat.sum() < 20:
        return {"fai_hu": None, "fat_fraction": float(fat.sum() / max(ring.sum(), 1)),
                "s0": s0, "s1": s1, "reliable": False}
    fai = float(planes[fat].mean())
    comparable, note = False, "tube voltage unknown"
    if kvp is not None and np.isfinite(kvp):
        comparable = True
        if abs(kvp - 100) < 1:
            fai /= 1.11485                          # CRISP-CT 100 -> 120 kVp conversion
            note = "100 kVp, converted to 120 kVp-equivalent"
        elif abs(kvp - 120) >= 1:
            comparable, note = False, f"{kvp:g} kVp: cut-offs validated only at 100/120 kVp"
        else:
            note = "120 kVp"
    if s[0] > s0 or s[-1] < s1:
        comparable, note = False, "incomplete artery coverage"
    frac = float(fat.sum() / ring.sum())
    return {"fai_hu": round(fai, 1), "fat_fraction": round(frac, 3), "s0": s0, "s1": s1,
            "vessel_diameter_mm": round(D, 2), "reliable": bool(frac >= 0.2 and comparable),
            "kvp_note": note}


# ---------------------------------------------------------------- patient-level scores
def cadrads2(segment_rows, plaques, sis, nondiagnostic_segments=(), include_hrp=HRP_VALIDATED):
    """CAD-RADS 2.0 string, e.g. '4A/P2/HRP'. Narrowings in non-diagnostic segments (here:
    bridged gaps) are left out of the category and add the N modifier. The HRP modifier is
    added only when include_hrp (see HRP_VALIDATED)."""
    rows = [r for r in segment_rows if r["name"] not in nondiagnostic_segments]
    worst = max([r["max_stenosis_pct"] for r in rows], default=0.0)
    lm = max([r["max_stenosis_pct"] for r in rows if r["name"] == "LM"], default=0.0)
    terr = {}
    for r in rows:
        t = territory(r["name"])
        if t:
            terr[t] = max(terr.get(t, 0.0), r["max_stenosis_pct"])
    any_plaque = bool(plaques) or worst > 0
    if worst >= 100.0:
        cat = "5"
    elif lm >= 50 or (len(terr) == 3 and min(terr.values()) >= 70):
        cat = "4B"
    elif worst >= 70:
        cat = "4A"
    elif worst >= 50:
        cat = "3"
    elif worst >= 25:
        cat = "2"
    elif any_plaque:
        cat = "1"
    else:
        cat = "0"
    nondiag = bool(nondiagnostic_segments)
    if nondiag and cat in ("0", "1", "2"):
        cat = "N"
    parts = [cat]
    if cat not in ("0", "N"):
        p = 1 if sis <= 2 else 2 if sis <= 4 else 3 if sis <= 7 else 4
        parts.append(f"P{p}")
        if include_hrp and any(pl["high_risk"] for pl in plaques):
            parts.append("HRP")
        if nondiag:
            parts.append("N")
    return "/".join(parts), cat


def segment_scores(segment_rows, plaques, plaque_segments=None, nondiagnostic_segments=(),
                   dominance="right"):
    """SIS, SSS (0-3 per SCCT segment) and the Leiden score over SCCT-mapped segments.

    A plaque counts in every segment it covers (CAD-RADS 2.0: 1 per segment with any
    plaque). Stenosis comes from the segment rows; narrowings in non-diagnostic segments
    (bridged gaps) are not graded. Composition uses the per-segment plaque volumes."""
    by_id = {}

    def entry(sid):
        return by_id.setdefault(sid, {"plaque": False, "pct": 0.0, "soft": 0.0, "calc": 0.0})

    for r in segment_rows:
        sid = scct_id(r["name"])
        if sid is not None and r["name"] not in nondiagnostic_segments:
            e = entry(sid)
            e["pct"] = max(e["pct"], r["max_stenosis_pct"])
    for pl in plaques:
        names = pl.get("segments") or [pl["segment"]]
        for name in names:
            sid = scct_id(name)
            if sid is None:
                continue
            e = entry(sid)
            e["plaque"] = True
            if plaque_segments is not None and name in plaque_segments:
                v = plaque_segments[name]
            elif name == pl["segment"]:
                v = pl["volume_mm3"]
            else:
                continue
            e["soft"] += v["low_attenuation"] + v["noncalcified"]
            e["calc"] += v["calcified"]
    involved = {sid: e for sid, e in by_id.items() if e["plaque"] or e["pct"] > 0}
    sss, leiden = 0, 0.0
    weights = LEAMAN[dominance]
    for sid, e in involved.items():
        sss += 3 if e["pct"] >= 70 else 2 if e["pct"] >= 50 else 1
        comp = 1.3 if (e["soft"] >= 0.5 and e["calc"] >= 0.5) else 1.1 if e["calc"] >= 0.5 else 1.2
        leiden += comp * weights.get(sid, 0.0) * (1.4 if e["pct"] >= 50 else 1.0)
    return {"sis": min(len(involved), 16), "sss": sss, "leiden": round(leiden, 2),
            "segments": {SCCT_NAMES[k]: v for k, v in sorted(by_id.items())},
            "dominance": dominance}


def summarise(segment_rows, plaques, plaque_segments, vessel_by_segment, pcat,
              nondiagnostic_segments=(), excluded_branches=()):
    """vessel_by_segment: segment name -> vessel volume (mm3, inside the outer wall).
    LAP burden uses the vessel volume of the plaque-containing segments (SCOT-HEART);
    percent atheroma volume uses all analysed segments (PARADIGM).

    Plaques touching a non-diagnostic segment are listed but not scored: across a bridged
    gap there is no lumen, so all tissue inside the reference tube would read as plaque."""
    # A dim trace may be a poorly filled vessel. Keep it non-diagnostic for CAD-RADS
    # even though its stenosis and plaque measurements cannot be scored.
    nd = set(nondiagnostic_segments) | set(excluded_branches)
    for p in plaques:
        p["scored"] = not (set(p.get("segments") or [p["segment"]]) & nd)
        if not p["scored"]:
            p["unscored_reason"] = "non-diagnostic segment"
    excluded = [p for p in plaques if not p["scored"]]
    plaques = [p for p in plaques if p["scored"]]
    plaque_segments = {k: v for k, v in (plaque_segments or {}).items() if k not in nd}
    vessel_by_segment = {k: v for k, v in vessel_by_segment.items() if k not in nd}
    scores = segment_scores(segment_rows, plaques, plaque_segments, nd)
    cadrads, cat = cadrads2(segment_rows, plaques, scores["sis"], nd)
    # volumes from the accepted plaques only (voxel specks rejected as noise are left out)
    tpv = sum(sum(p["volume_mm3"].values()) for p in plaques)
    lap = sum(p["volume_mm3"]["low_attenuation"] for p in plaques)
    total_vessel = float(sum(vessel_by_segment.values()))
    with_plaque = {seg for p in plaques for seg in p.get("segments", [p["segment"]])}
    plaque_vessel = float(sum(v for k, v in vessel_by_segment.items() if k in with_plaque))
    lap_burden = 100 * lap / plaque_vessel if plaque_vessel > 0 else 0.0
    pav = 100 * tpv / total_vessel if total_vessel > 0 else 0.0
    vessel_volume_mm3 = total_vessel
    hrp = [p for p in plaques if p["high_risk"]]

    def marker(key, name, value, display, status, threshold, note=None):
        return {"key": key, "name": name, "value": value, "display": display,
                "status": status, "threshold": threshold, "source": SOURCES[key], "note": note}

    markers = [
        marker("hrp", "High-risk plaque (experimental)", len(hrp),
               f"{len(hrp)} plaque(s) with 2+ high-risk features" if hrp else "none",
               ("present" if hrp else "absent") if HRP_VALIDATED else "experimental",
               ">= 2 of: low-attenuation, remodelling, spotty calcium",
               None if HRP_VALIDATED else "not validated on real scans; left out of CAD-RADS"),
        marker("lap_burden", "Low-attenuation plaque burden", round(lap_burden, 2),
               f"{lap_burden:.1f}% of vessel volume", "present" if lap_burden > 4 else "absent", "> 4%"),
        marker("tpv", "Total plaque volume", round(tpv, 1), f"{tpv:.0f} mm3",
               "present" if tpv >= 238.5 else "absent", ">= 238.5 mm3"),
    ]
    for key, artery, cut in (("fai_rca", "RCA", -70.1), ("fai_lad", "LAD", -79.1)):
        p = pcat.get(artery)
        if p is None or p.get("fai_hu") is None or not p.get("reliable"):
            markers.append(marker(key, f"Fat inflammation around the {artery}", None,
                                  "not assessed" if p is None else "unreliable measurement",
                                  "not_assessed", f">= {cut} HU", p and p.get("kvp_note")))
        else:
            markers.append(marker(key, f"Fat inflammation around the {artery}", p["fai_hu"],
                                  f"{p['fai_hu']:.1f} HU", "present" if p["fai_hu"] >= cut else "absent",
                                  f">= {cut} HU", p.get("kvp_note")))
    lcat = "high (>20)" if scores["leiden"] > 20 else "intermediate (6-20)" if scores["leiden"] > 5 \
        else "low (0-5)"
    markers.append(marker("leiden", "Leiden CCTA risk score", scores["leiden"],
                          f"{scores['leiden']:.1f}: {lcat}",
                          "present" if scores["leiden"] > 5 else "absent", "> 5 (6-20), > 20 high"))
    assessed = [m for m in markers if m["status"] in ("present", "absent")]
    return {
        "disclaimer": DISCLAIMER,
        "cadrads": cadrads, "cadrads_category": cat, "cadrads_source": SOURCES["cadrads"],
        "sis": scores["sis"], "sss": scores["sss"], "leiden": scores["leiden"],
        "dominance_assumed": scores["dominance"],
        "burden": {"total_plaque_mm3": round(tpv, 1), "lap_mm3": round(lap, 1),
                   "vessel_mm3": round(vessel_volume_mm3, 1),
                   "plaque_segment_vessel_mm3": round(plaque_vessel, 1),
                   "lap_burden_pct": round(lap_burden, 2), "percent_atheroma_volume": round(pav, 2),
                   "excluded_plaque_mm3": round(sum(sum(p["volume_mm3"].values()) for p in excluded), 1)},
        "pcat": pcat, "plaques": plaques + excluded, "markers": markers, "reportable": True,
        "summary": f"{sum(m['status'] == 'present' for m in assessed)} of {len(assessed)} "
                   f"assessed risk markers present",
        "segments_scct": scores["segments"],
    }


def withhold(risk, reasons):
    """An unreliable result keeps its numbers for checking, but loses its clinical summary."""
    risk = dict(risk)
    risk["unverified"] = {k: risk[k] for k in ("cadrads", "cadrads_category", "markers", "summary")}
    risk["reportable"] = False
    risk["cadrads"], risk["cadrads_category"] = "Not reportable", None
    risk["markers"] = [dict(m, value=None, note=None, status="not_assessed", display="withheld: result unreliable")
                       for m in risk["markers"]]
    risk["summary"] = "Withheld because the result is unreliable: " + "; ".join(reasons)
    return risk
