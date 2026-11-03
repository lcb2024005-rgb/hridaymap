"""Sample cross-section planes along a centreline in one vectorised call per chunk."""
import numpy as np
from scipy import ndimage


def plane_grid(half_mm, step_mm):
    n = int(round(half_mm / step_mm))
    return np.arange(-n, n + 1) * step_mm


def sample_planes(volume, spacing, centres, r, s, half_mm=6.0, step_mm=0.1, order=1,
                  cval=0.0, chunk=64):
    """Returns (n_planes, m, m) samples; axis 1 runs along r, axis 2 along s.

    order=1 is trilinear (soft probability / CT), order=0 is nearest (naive binary).
    """
    g = plane_grid(half_mm, step_mm).astype(np.float32)
    sp = np.asarray(spacing, np.float32)
    vol = np.asarray(volume, np.float32)
    out = np.empty((len(centres), len(g), len(g)), np.float32)
    for a in range(0, len(centres), chunk):
        c = np.asarray(centres[a:a + chunk], np.float32)
        rr = np.asarray(r[a:a + chunk], np.float32)
        ss = np.asarray(s[a:a + chunk], np.float32)
        pts = (c[:, None, None, :] + g[None, :, None, None] * rr[:, None, None, :]
               + g[None, None, :, None] * ss[:, None, None, :])
        idx = (pts / sp).reshape(-1, 3).T
        vals = ndimage.map_coordinates(vol, idx, order=order, mode="constant", cval=cval,
                                       prefilter=False)
        out[a:a + chunk] = vals.reshape(len(c), len(g), len(g))
    return out


def central_component(planes, threshold=0.5, grow_px=6):
    """Per plane, the connected region above threshold that contains (or is nearest to) the
    centre, grown by grow_px so the soft partial-volume edge is kept. Excludes neighbouring
    vessels that happen to cross the plane. Returns a boolean (n, m, m) mask."""
    n, m, _ = planes.shape
    c = m // 2
    in_plane = np.zeros((3, 3, 3), bool)
    in_plane[1] = ndimage.generate_binary_structure(2, 1)
    lab, _ = ndimage.label(planes > threshold, in_plane)
    yy, xx = np.mgrid[:m, :m]
    dist2 = (yy - c) ** 2 + (xx - c) ** 2
    keep = np.zeros_like(lab, bool)
    for i in range(n):
        li = lab[i]
        val = li[c, c]
        if val == 0:
            cand = li[(li > 0) & (dist2 <= (m // 6) ** 2)]
            if cand.size == 0:
                continue
            # nearest labelled pixel to the centre
            sel = np.where(li > 0, dist2, np.inf)
            val = li.flat[np.argmin(sel)]
        keep[i] = li == val
    if grow_px:
        keep = ndimage.binary_dilation(keep, in_plane, iterations=grow_px)
    return keep
