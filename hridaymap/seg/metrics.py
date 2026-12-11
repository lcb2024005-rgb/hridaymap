"""Segmentation metrics: Dice, HD95 (mm), clDice, number of fragments."""
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    s = pred.sum() + gt.sum()
    return 1.0 if s == 0 else float(2 * (pred & gt).sum() / s)


def _surface(m):
    return m & ~ndimage.binary_erosion(m)


def hd95(pred, gt, spacing):
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() or not gt.any():
        return float("inf")
    sp, sg = _surface(pred), _surface(gt)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))


def cldice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() or not gt.any():
        return 0.0
    # Thinning can erase even-width structures in both masks.
    if np.array_equal(pred, gt):
        return 1.0
    sk_p, sk_g = skeletonize(pred) > 0, skeletonize(gt) > 0
    tprec = (sk_p & gt).sum() / max(sk_p.sum(), 1)
    tsens = (sk_g & pred).sum() / max(sk_g.sum(), 1)
    return float(2 * tprec * tsens / max(tprec + tsens, 1e-8))


def n_fragments(mask, min_voxels=10):
    lab, n = ndimage.label(mask, np.ones((3, 3, 3)))
    if n == 0:
        return 0
    sizes = np.bincount(lab.ravel())[1:]
    return int((sizes >= min_voxels).sum())


def all_metrics(pred, gt, spacing):
    return {"dice": dice(pred, gt), "hd95_mm": hd95(pred, gt, spacing),
            "cldice": cldice(pred, gt), "fragments": n_fragments(pred),
            "fragments_gt": n_fragments(gt)}
