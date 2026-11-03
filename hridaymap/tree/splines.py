"""Smoothing cubic B-spline per branch, resampled by arc length."""
import numpy as np
from scipy.interpolate import splev, splprep


def fit_spline(points_mm, smooth_mm, step_mm=0.5):
    """Fit through skeleton points; return points / unit tangents / arc length every step_mm."""
    pts = np.asarray(points_mm, float)
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6]
    pts = pts[keep]
    if len(pts) < 2:
        return {"points": pts, "tangents": np.tile([1.0, 0, 0], (len(pts), 1)),
                "s": np.zeros(len(pts)), "tck": None}
    if len(pts) < 5:
        return _polyline(pts, step_mm)
    tck, _ = splprep(pts.T, s=len(pts) * smooth_mm ** 2, k=3)
    dense = np.linspace(0, 1, max(400, 10 * len(pts)))
    p = np.array(splev(dense, tck)).T
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    target = np.arange(0, arc[-1] + 1e-9, step_mm)
    u = np.interp(target, arc, dense)
    out = np.array(splev(u, tck)).T
    tan = np.array(splev(u, tck, der=1)).T
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    return {"points": out, "tangents": tan, "s": target,
            "tck": [tck[0].tolist(), [c.tolist() for c in tck[1]], int(tck[2])]}


def _polyline(pts, step_mm):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    target = np.arange(0, arc[-1] + 1e-9, step_mm)
    out = np.array([np.interp(target, arc, pts[:, k]) for k in range(3)]).T
    tan = np.gradient(out, axis=0) if len(out) > 1 else np.tile(pts[-1] - pts[0], (len(out), 1))
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    return {"points": out, "tangents": tan, "s": target, "tck": None}
