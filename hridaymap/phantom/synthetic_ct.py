"""A synthetic CT coronary angiogram with known answers.

Four chambers, an aortic root, LAD / LCX / RCA with side branches running in the
anatomical grooves, narrowings with known % and plaque of known type, dye that fades
along each artery, scanner blur and noise. The heart can be rotated arbitrarily to
test that artery labelling follows anatomy, not coordinates.

Heart frame: u = base -> apex, v = right -> left, w = posterior -> anterior (mm).
Not a model of any real patient.
"""
import numpy as np
from scipy import ndimage

from .geometry import random_rotation, rotation_matrix, smooth_curve, tube_fraction

CHAMBERS = {  # centre (u, v, w), cavity semi-axes, wall thickness
    "LV": ((12, 12, -2), (28, 13, 13), 8.0),
    "RV": ((6, -12, 8), (25, 10, 12), 4.0),
    "LA": ((-30, 10, -14), (12, 13, 11), 2.5),
    "RA": ((-28, -16, -4), (13, 12, 12), 2.5),
}
AORTA = (np.array([-22.0, -1.0, 6.0]), np.array([-55.0, -3.0, 10.0]), 12.0)

VESSELS = {  # name -> (control points, proximal radius, distal radius, parent)
    "LAD": ([(-22, 7, 12), (-20, 11, 15.5), (-18, 14.5, 18), (-10, 8.5, 20.5), (2, 2.5, 19.5),
             (15, 0.5, 17), (28, 1, 12.5), (38, 2, 7), (46, 4, 0.5)], 2.0, 0.85, None),
    "LCX": ([(-18, 14.5, 18), (-17.5, 20, 14), (-17, 25, 7), (-16, 28, -2), (-14, 28, -11),
             (-9, 24, -19)], 1.7, 0.9, "LAD"),
    "RCA": ([(-22, -7, 14), (-20, -12.5, 17.5), (-17, -20, 16), (-15, -27, 10), (-13, -30.5, 1),
             (-12, -29, -9), (-9, -22, -17.5), (-2, -12, -21.5), (6, -4, -21.5)], 1.9, 1.0, None),
    "D1": ([(2, 2.5, 19.5), (10, 9.5, 19.5), (19, 15.5, 16.5), (28, 20, 11.5)], 1.1, 0.7, "LAD"),
    "OM1": ([(-16, 28, -2), (-7, 32, -4.5), (3, 33.5, -6.5), (13, 32, -8)], 1.1, 0.7, "LCX"),
    "RV1": ([(-13, -30.5, 1), (-4, -28.5, 5.5), (6, -25.5, 9)], 1.0, 0.7, "RCA"),
}

# vessel, position (fraction of length), % diameter stenosis, length, plaque type.
# Optional: "remodel" = outer wall / reference radius at the lesion centre (positive
# remodelling when > 1.1), "spotty" = add a small (<3 mm) calcium nodule.
DEFAULT_LESIONS = [
    # high-risk plaque: low-attenuation core + positive remodelling + spotty calcium
    {"vessel": "LAD", "at": 0.30, "pct": 60.0, "length_mm": 7.0, "plaque": "lowattenuation",
     "remodel": 1.35, "spotty": True},
    {"vessel": "RCA", "at": 0.45, "pct": 75.0, "length_mm": 8.0, "plaque": "mixed"},
    {"vessel": "LCX", "at": 0.50, "pct": 30.0, "length_mm": 5.0, "plaque": "calcified"},
]

HU = {"lung": -750.0, "fat": -90.0, "myocardium": 110.0, "noncalcified": 55.0,
      "lowattenuation": 5.0, "calcified": 900.0, "inflamed_fat": -62.0}
CALCIUM_RADIUS = {"calcified": 1.6, "mixed": 0.8, "spotty": 0.9}   # mm (spotty: <3 mm across)


def _ellipsoid_value(q, centre, axes):
    return (((q - np.asarray(centre)) / np.asarray(axes)) ** 2).sum(-1)


def _segment_distance(q, a, b):
    ab = b - a
    t = np.clip(((q - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(q - (a + t[..., None] * ab), axis=-1)


def default_rotation():
    return rotation_matrix((0.4, 1.0, 0.3), 35.0)


def generate(seed=0, spacing=0.5, rotation=None, blood_hu=450.0, noise_hu=18.0,
             psf_sigma_mm=0.35, lesions=None, gap=False, inflamed=False):
    """Returns dict(ct, spacing, label, masks, truth). rotation: None | 'random' | 3x3.
    inflamed=True raises the fat around the proximal RCA (10-50 mm) to -62 HU, as seen
    around inflamed arteries (pericoronary fat attenuation)."""
    rng = np.random.default_rng(seed)
    lesions = DEFAULT_LESIONS if lesions is None else lesions
    if rotation is None:
        R = default_rotation()
    elif isinstance(rotation, str):
        R = random_rotation(rng)
    else:
        R = np.asarray(rotation, float)

    # ---- vessels in the heart frame ----
    vessels = {}
    for name, (ctrl, r0, r1, parent) in VESSELS.items():
        pts, tan, s = smooth_curve(ctrl, step=0.1)
        r_ref = r0 + (r1 - r0) * s / s[-1]
        vessels[name] = {"pts": pts, "tan": tan, "s": s, "r_ref": r_ref, "r": r_ref.copy(),
                         "r_outer": r_ref.copy(), "parent": parent,
                         "plaque": np.zeros(len(s), "U16")}
    truth_lesions = []
    for les in lesions:
        v = vessels[les["vessel"]]
        s0 = les["at"] * v["s"][-1]
        L = les["length_mm"]
        bump = np.where(np.abs(v["s"] - s0) < L / 2, np.cos(np.pi * (v["s"] - s0) / L) ** 2, 0)
        v["r"] = v["r"] * (1 - les["pct"] / 100 * bump)
        remodel = les.get("remodel", 1.0)
        v["r_outer"] = np.maximum(v["r_outer"], v["r_ref"] * (1 + (remodel - 1) * bump))
        v["plaque"][bump > 0.02] = les["plaque"]
        i0 = int(np.argmin(np.abs(v["s"] - s0)))
        truth_lesions.append({**les, "s_mm": float(s0), "point_heart": v["pts"][i0].tolist()})

    # ---- grid that holds the rotated heart ----
    extreme = [AORTA[0] + d * AORTA[2] for d in np.eye(3)] + [AORTA[0] - d * AORTA[2] for d in np.eye(3)]
    extreme += [AORTA[1] + d * AORTA[2] for d in np.eye(3)] + [AORTA[1] - d * AORTA[2] for d in np.eye(3)]
    for c, ax, wall in CHAMBERS.values():
        for d in np.vstack([np.eye(3), -np.eye(3)]):
            extreme.append(np.asarray(c) + d * (np.asarray(ax) + wall + 6))
    for v in vessels.values():
        extreme += list(v["pts"])
    ext = np.asarray(extreme) @ R.T
    margin = 6.0
    t_shift = -ext.min(0) + margin
    sp = np.full(3, spacing)
    shape = tuple(np.ceil((ext.max(0) + t_shift + margin) / sp).astype(int))

    ct = np.full(shape, HU["lung"], np.float32)
    masks = {k: np.zeros(shape, bool) for k in ("heart", "aorta", "LV", "RV", "LA", "RA")}
    zz = np.arange(shape[0])
    yx = np.stack(np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij"), -1) * sp[1:]
    for z in zz:   # slab by slab keeps memory small
        p = np.concatenate([np.full(yx.shape[:2] + (1,), z * sp[0]), yx], -1)
        q = (p - t_shift) @ R
        envelope = np.zeros(yx.shape[:2], bool)
        myo = np.zeros_like(envelope)
        for name, (c, ax, wall) in CHAMBERS.items():
            outer = np.asarray(ax) + wall
            envelope |= _ellipsoid_value(q, c, outer + 7) < 1
            myo |= _ellipsoid_value(q, c, outer) < 1
        d_ao = _segment_distance(q, AORTA[0], AORTA[1])
        envelope |= d_ao < AORTA[2] + 5
        sl = ct[z]
        sl[envelope] = HU["fat"]
        sl[myo] = HU["myocardium"]
        masks["heart"][z] = myo
        for name, (c, ax, wall) in CHAMBERS.items():
            cav = _ellipsoid_value(q, c, ax) < 1
            sl[cav] = blood_hu if name in ("LV", "LA") else 0.85 * blood_hu
            masks[name][z] = cav
        ao = (d_ao < AORTA[2]) & ~masks["heart"][z]
        sl[ao] = blood_hu
        masks["aorta"][z] = ao

    # ---- vessels: fat sleeve, plaque, then partial-volume lumen ----
    label_frac = np.zeros(shape, np.float32)
    truth_vessels = {}
    calc_spheres = []
    for les in truth_lesions:
        v = vessels[les["vessel"]]
        i0 = int(np.argmin(np.abs(v["s"] - les["s_mm"])))
        normal = np.cross(v["tan"][i0], [0.3, 0.5, 0.8])
        normal /= np.linalg.norm(normal)
        nodules = []
        if les["plaque"] in ("calcified", "mixed"):
            rad = CALCIUM_RADIUS[les["plaque"]]
            nodules.append((normal, v["r_ref"][i0] * 0.95 + max(0.0, rad - 1.0), rad))
        if les.get("spotty"):
            rad = CALCIUM_RADIUS["spotty"]
            nodules.append((-normal, v["r_outer"][i0] - rad, rad))  # inside the plaque
        for direction, offset, rad in nodules:
            calc_spheres.append(((v["pts"][i0] + direction * offset) @ R.T + t_shift, rad))
    cavities = masks["aorta"] | masks["LV"] | masks["RV"] | masks["LA"] | masks["RA"]
    tubes = {}
    for name, v in vessels.items():
        pts = v["pts"] @ R.T + t_shift
        extra = float(v["r_outer"].max() - v["r"].min()) + (7.0 if inflamed and name == "RCA" else 0.0)
        tubes[name] = (pts,) + tube_fraction(shape, sp, pts, v["r"], margin=2.0, extra=extra)
    # three passes so one vessel's fat sleeve never paints over another's lumen
    for name, v in vessels.items():
        _, sl, frac, dist, near = tubes[name]
        sub = ct[sl]
        sleeve = (dist < v["r_outer"][near] + 1.2) & ~cavities[sl]
        sub[sleeve & (sub > HU["fat"])] = HU["fat"]
    if inflamed:
        _, sl, frac, dist, near = tubes["RCA"]
        v = vessels["RCA"]
        sub = ct[sl]
        zone = (dist <= v["r_outer"][near] + 6.0) & (v["s"][near] >= 8) & (v["s"][near] <= 52)
        sub[zone & (sub == HU["fat"])] = HU["inflamed_fat"]
    for name, v in vessels.items():
        _, sl, frac, dist, near = tubes[name]
        sub = ct[sl]
        ptype = v["plaque"][near]
        in_wall = (dist > v["r"][near]) & (dist <= v["r_outer"][near] + 0.15) & (ptype != "") \
            & ~cavities[sl]
        lowatt = ptype == "lowattenuation"
        sub[in_wall & ~lowatt] = HU["noncalcified"]   # calcified lesions get a soft rim; Ca below
        sub[in_wall & lowatt] = HU["lowattenuation"]
    for name, v in vessels.items():
        pts, sl, frac, dist, near = tubes[name]
        sub = ct[sl]
        cav = cavities[sl]
        lumen_hu = blood_hu * (1 - 0.12 * v["s"] / v["s"][-1])
        if gap and name == "LAD":
            s_gap = 0.72 * v["s"][-1]
            lumen_hu = np.where(np.abs(v["s"] - s_gap) < 0.9, 0.18 * blood_hu, lumen_hu)
        f = np.where(cav, 0, frac)
        sub[:] = sub * (1 - f) + lumen_hu[near] * f
        label_frac[sl] = np.maximum(label_frac[sl], f)
        truth_vessels[name] = {"points": pts.tolist(), "s": v["s"].tolist(),
                               "r_ref": v["r_ref"].tolist(), "r": v["r"].tolist(),
                               "r_outer": v["r_outer"].tolist(), "parent": v["parent"]}
    if calc_spheres:
        for centre, rad in calc_spheres:
            lo = np.maximum(np.floor((centre - rad - 1) / sp).astype(int), 0)
            hi = np.minimum(np.ceil((centre + rad + 1) / sp).astype(int) + 1, shape)
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            g = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1) * sp
            inside = (np.linalg.norm(g - centre, axis=-1) <= rad) & (label_frac[sl] < 0.5)
            ct[sl][inside] = HU["calcified"]

    ct = ndimage.gaussian_filter(ct, psf_sigma_mm / spacing)
    ct += rng.normal(0, noise_hu, shape).astype(np.float32)
    label = (label_frac >= 0.5) & ~masks["aorta"]
    # what a perfectly trained network would output: the blurred true lumen fraction.
    # Lets tests check measurement separately from segmentation.
    oracle = np.where(masks["aorta"], 0, ndimage.gaussian_filter(label_frac, psf_sigma_mm / spacing))
    for les in truth_lesions:
        les["point"] = (np.asarray(les.pop("point_heart")) @ R.T + t_shift).tolist()
    return {"ct": ct.astype(np.float32), "spacing": tuple(sp), "label": label, "masks": masks,
            "oracle_prob": oracle.astype(np.float32), "kvp": 120.0,
            "truth": {"vessels": truth_vessels, "lesions": truth_lesions, "rotation": R.tolist(),
                      "blood_hu": blood_hu, "inflamed_rca": bool(inflamed),
                      "calcium_spheres": [(c.tolist(), r) for c, r in calc_spheres]}}
