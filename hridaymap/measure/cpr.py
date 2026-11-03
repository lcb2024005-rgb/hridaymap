"""Straightened artery views (curved planar reformation) and cross-sections (section 6.2).

Built from the same planes used for measurement: the centre line of each plane stacked
along the artery is the CPR image; the plane itself is the cross-section.
"""
import numpy as np
from PIL import Image


def window(hu, level=200.0, width=800.0):
    lo = level - width / 2
    return (np.clip((hu - lo) / width, 0, 1) * 255).astype(np.uint8)


def cpr_from_planes(planes_ct):
    """planes_ct: (n, m, m) HU. Returns two orthogonal straightened views (n, m) and the
    windowed cross-section stack (n, m, m) as uint8."""
    m = planes_ct.shape[1] // 2
    xsec = window(planes_ct)
    return {"cpr_r": xsec[:, :, m], "cpr_s": xsec[:, m, :], "xsec": xsec}


def save_cpr_png(img, path, row_mm, col_mm, px_mm=0.2):
    """Save with square pixels of px_mm (rows run along the artery, top = ostium)."""
    h = max(1, int(round(img.shape[0] * row_mm / px_mm)))
    w = max(1, int(round(img.shape[1] * col_mm / px_mm)))
    Image.fromarray(img).resize((w, h), Image.BILINEAR).save(path)
    return {"width": w, "height": h, "px_mm": px_mm}


def xsec_png(xsec_stack, i, path=None, scale=3):
    im = Image.fromarray(xsec_stack[int(np.clip(i, 0, len(xsec_stack) - 1))])
    im = im.resize((im.width * scale, im.height * scale), Image.BILINEAR)
    if path:
        im.save(path)
    return im
