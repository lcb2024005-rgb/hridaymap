"""Rotation-minimising frames by the double-reflection method
(Wang, Juettler, Zheng, Liu: ACM Transactions on Graphics 2008).

Cross-section planes and straightened (CPR) images built from these frames do
not twist along the artery.
"""
import numpy as np


def _any_perpendicular(t):
    a = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    r = a - np.dot(a, t) * t
    return r / np.linalg.norm(r)


def rotation_minimising_frames(points, tangents, r0=None):
    """points, tangents: (n, 3). Returns (r, s): two unit normals per point, each (n, 3),
    with (t, r, s) right-handed and orthonormal."""
    pts = np.asarray(points, float)
    t = np.asarray(tangents, float)
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    n = len(pts)
    r = np.empty((n, 3))
    r[0] = _any_perpendicular(t[0]) if r0 is None else r0 - np.dot(r0, t[0]) * t[0]
    r[0] /= np.linalg.norm(r[0])
    for i in range(n - 1):
        v1 = pts[i + 1] - pts[i]
        c1 = v1 @ v1
        if c1 < 1e-12:
            r[i + 1] = r[i]
            continue
        r_l = r[i] - (2.0 / c1) * (v1 @ r[i]) * v1
        t_l = t[i] - (2.0 / c1) * (v1 @ t[i]) * v1
        v2 = t[i + 1] - t_l
        c2 = v2 @ v2
        r_next = r_l if c2 < 1e-12 else r_l - (2.0 / c2) * (v2 @ r_l) * v2
        r_next -= (r_next @ t[i + 1]) * t[i + 1]       # remove round-off drift
        r[i + 1] = r_next / np.linalg.norm(r_next)
    s = np.cross(t, r)
    return r, s


def finite_difference_frames(points):
    """The naive approach: tangents from neighbouring voxels, an arbitrary normal per point."""
    pts = np.asarray(points, float)
    t = np.gradient(pts, axis=0)
    if len(pts) >= 5:   # +-2 neighbours, like most quick implementations
        t[2:-2] = pts[4:] - pts[:-4]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    r = np.array([_any_perpendicular(ti) for ti in t])
    return t, r, np.cross(t, r)
