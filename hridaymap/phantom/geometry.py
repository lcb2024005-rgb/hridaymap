"""Shared helpers: rotations, smooth curves, tube rasterisation with partial volume."""
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree


def rotation_matrix(axis, degrees):
    axis = np.asarray(axis, float)
    axis /= np.linalg.norm(axis)
    a = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def smooth_curve(ctrl, step=0.2):
    """Interpolating spline through control points, resampled every `step` mm."""
    ctrl = np.asarray(ctrl, float)
    k = min(3, len(ctrl) - 1)
    tck, _ = splprep(ctrl.T, s=0, k=k)
    dense = np.linspace(0, 1, 4000)
    p = np.array(splev(dense, tck)).T
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    target = np.arange(0, arc[-1], step)
    u = np.interp(target, arc, dense)
    pts = np.array(splev(u, tck)).T
    tan = np.array(splev(u, tck, der=1)).T
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    return pts, tan, target


def tube_fraction(shape, spacing, centre_pts, radii, margin=1.5, extra=None, supersample=1):
    """Partial-volume occupancy of a tube with per-sample radius.

    Returns (slices, frac, dist, nearest) restricted to the tube's bounding box.
    supersample > 1 averages sub-voxel points (exact-ish fraction, slower).
    """
    sp = np.asarray(spacing, float)
    rmax = float(np.max(radii)) + margin + (extra or 0)
    lo = np.maximum(np.floor((centre_pts.min(0) - rmax) / sp).astype(int), 0)
    hi = np.minimum(np.ceil((centre_pts.max(0) + rmax) / sp).astype(int) + 1, shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1)
    pts = grid.reshape(-1, 3) * sp
    tree = cKDTree(centre_pts)
    dist, nearest = tree.query(pts, distance_upper_bound=rmax)
    far = ~np.isfinite(dist)
    nearest = np.where(far, 0, nearest)
    dist = np.where(far, rmax, dist)
    signed = dist - radii[nearest]
    if supersample > 1:
        frac = np.zeros(len(pts))
        edge = np.abs(signed) < sp.max()
        offs = (np.stack(np.meshgrid(*[np.arange(supersample)] * 3, indexing="ij"), -1)
                .reshape(-1, 3) + 0.5) / supersample - 0.5
        e_pts = pts[edge]
        acc = np.zeros(len(e_pts))
        for o in offs:
            d2, n2 = tree.query(e_pts + o * sp)
            acc += d2 <= radii[n2]
        frac[edge] = acc / len(offs)
        frac[~edge] = (signed[~edge] < 0).astype(float)
    else:
        frac = np.clip(0.5 - signed / sp.mean(), 0, 1)
    shp = tuple(hi - lo)
    return sl, frac.reshape(shp), dist.reshape(shp), nearest.reshape(shp)
