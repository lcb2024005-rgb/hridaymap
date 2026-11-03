"""Synthetic artery phantom (section 7.3): a curved, tapering tube with a known narrowing,
on a 0.4 mm grid, blurred like a scanner. The only real ground truth for % narrowing."""
import numpy as np
from scipy import ndimage

from .geometry import random_rotation, smooth_curve, tube_fraction


def make_tube_phantom(seed=0, spacing=0.4, length_mm=40.0, d_prox=3.0, d_dist=2.0,
                      stenosis=0.5, lesion_mm=6.0, psf_sigma_mm=0.25, noise=0.03,
                      rotate=True):
    rng = np.random.default_rng(seed)
    # gently curved 3D path in a local frame
    t = np.linspace(0, 1, 15)
    bend = rng.uniform(15, 30)
    ctrl = np.stack([length_mm * t, bend * (1 - np.cos(1.2 * t)) * 0.5,
                     3.0 * np.sin(2 * np.pi * t * rng.uniform(0.5, 1.0))], 1)
    pts, tan, s = smooth_curve(ctrl, step=0.05)
    L = s[-1]
    s0 = 0.5 * L
    d_ref = d_prox + (d_dist - d_prox) * s / L
    bump = np.where(np.abs(s - s0) < lesion_mm / 2, np.cos(np.pi * (s - s0) / lesion_mm) ** 2, 0)
    diam = d_ref * (1 - stenosis * bump)
    R = random_rotation(rng) if rotate else np.eye(3)
    pts = pts @ R.T
    tan = tan @ R.T
    margin = 4.0
    pts = pts - pts.min(0) + margin
    sp = np.full(3, spacing)
    shape = tuple(np.ceil((pts.max(0) + margin) / sp).astype(int) + 1)
    sl, frac, _, _ = tube_fraction(shape, sp, pts, diam / 2, margin=1.0, supersample=3)
    occ = np.zeros(shape, np.float32)
    occ[sl] = frac
    image = ndimage.gaussian_filter(occ, psf_sigma_mm / spacing)
    image = image + rng.normal(0, noise, shape).astype(np.float32)
    return {
        "image": image.astype(np.float32),
        # intensity calibrated so 1 = lumen, 0 = wall: the half-way contour is the edge
        "prob": np.clip(image, 0, 1).astype(np.float32),
        "mask": image > 0.5,
        "spacing": tuple(sp),
        "truth": {"points": pts, "tangents": tan, "s": s, "diam": diam, "d_ref": d_ref,
                  "stenosis_pct": 100 * stenosis, "lesion_s": s0},
    }
