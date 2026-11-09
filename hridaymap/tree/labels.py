"""Label LAD / LCX / RCA by heart anatomy, not by fixed directions (section 6.3).

  * left vs right tree: the ostium each tree starts from, decided by which grooves it follows
  * LAD runs in the groove between LV and RV (interventricular)
  * LCX runs in the groove between LA and LV (left atrioventricular)
  * RCA runs in the groove between RA and RV (right atrioventricular)

A branch is scored by max(distance to chamber A, distance to chamber B) along it: small
only when it sits between both. Fallback without chamber masks: heart long axis + ostium
rule. Uncertain labels get a low confidence and are flagged, never forced silently.
"""
import numpy as np
from scipy import ndimage

GROOVES = {"LAD": ("LV", "RV"), "LCX": ("LA", "LV"), "RCA": ("RA", "RV")}
SIDE_PREFIX = {"LAD": "D", "LCX": "OM", "RCA": "RCA-br", "LM": "Ramus"}


def _sig(x):
    return float(1 / (1 + np.exp(-x)))


def chamber_distance_maps(masks, spacing):
    return {c: ndimage.distance_transform_edt(~masks[c], sampling=spacing).astype(np.float32)
            for c in ("LV", "RV", "LA", "RA")}


def _sample(dmap, pts, spacing):
    return ndimage.map_coordinates(dmap, (np.asarray(pts) / np.asarray(spacing)).T,
                                   order=1, mode="nearest")


def _arc(pts):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]


def groove_costs(pts, dmaps, spacing, skip_mm=5.0):
    """Median max-distance to each groove's two chambers, ignoring the first skip_mm."""
    if len(pts) == 0:
        return {g: np.inf for g in GROOVES}
    d = {c: _sample(m, pts, spacing) for c, m in dmaps.items()}
    arc = _arc(pts)
    sel = arc >= min(skip_mm, arc[-1] * 0.5)
    return {g: float(np.median(np.maximum(d[a], d[b])[sel])) for g, (a, b) in GROOVES.items()}


def _conf(margin_mm, cost_mm):
    # distances are to chamber *cavities*, so ~8-10 mm of myocardium is normal
    near = 1.0 if cost_mm <= 16 else float(np.exp(-(cost_mm - 16) / 6))
    return round(_sig((margin_mm - 1.0) / 1.5) * near, 3)


class _Tree:
    def __init__(self, g, root, paths):
        self.g, self.root, self.paths = g, root, paths
        self.pts = [np.array([g.nodes[n]["pos"] for n in p]) for p in paths]
        self.len = np.array([_arc(p)[-1] if len(p) > 1 else 0 for p in self.pts])

    def candidates(self, frac):
        return [i for i in range(len(self.paths)) if self.len[i] >= frac * self.len.max()]

    def divergent(self, i, main_nodes):
        """Part of path i after it leaves main_nodes (starting at the junction)."""
        p = self.paths[i]
        k = 0
        while k < len(p) and p[k] in main_nodes:
            k += 1
        return max(k - 1, 0), p[max(k - 1, 0):]


def label_trees(g, roots_paths, masks, spacing, cfg):
    """roots_paths: list of (root, paths). Returns a list of artery dicts."""
    trees = [_Tree(g, r, p) for r, p in roots_paths if p]
    if not trees:
        return []
    with_chambers = all(c in masks and masks[c].any() for c in ("LV", "RV", "LA", "RA"))
    if with_chambers:
        dmaps = chamber_distance_maps(masks, spacing)
        sides, side_conf = _sides_by_grooves(trees, dmaps, spacing)
    else:
        dmaps = None
        sides, side_conf = _sides_by_size(trees)
    arteries = []
    for t, side in zip(trees, sides):
        if side == "left":
            arteries += _label_left(t, dmaps, spacing, masks, cfg, side_conf)
        else:
            arteries += _label_right(t, dmaps, spacing, cfg, side_conf)
    for a in arteries:
        a["method"] = "chamber grooves" if with_chambers else "long axis + ostium (fallback)"
    return arteries


def _sides_by_grooves(trees, dmaps, spacing):
    left, right = [], []
    for t in trees:
        cs = [groove_costs(p, dmaps, spacing) for p in t.pts]
        left.append(min(min(c["LAD"], c["LCX"]) for c in cs))
        right.append(min(c["RCA"] for c in cs))
    if len(trees) == 1:
        return (["left"] if left[0] <= right[0] else ["right"]), _sig(abs(left[0] - right[0]) / 2)
    a = left[0] + right[1]
    b = right[0] + left[1]
    sides = ["left", "right"] if a <= b else ["right", "left"]
    sides += ["extra"] * (len(trees) - 2)
    return sides, _sig((abs(a - b) - 1) / 1.5)


def _sides_by_size(trees):
    total = [t.len.sum() for t in trees]
    order = np.argsort(total)[::-1]
    sides = ["extra"] * len(trees)
    sides[order[0]] = "left"            # the left system usually supplies more myocardium
    if len(trees) > 1:
        sides[order[1]] = "right"
        ratio = total[order[0]] / max(total[order[1]], 1e-6)
        return sides, _sig((ratio - 1.2) / 0.2) * 0.8
    return sides, 0.4


def _heart_axis(masks, spacing):
    """Long axis (PCA of the heart mask), oriented from the aortic root towards the apex."""
    sp = np.asarray(spacing)
    pts = np.argwhere(masks["heart"])[::50] * sp
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    axis = vt[0]
    ao = np.argwhere(masks["aorta"])[::50] * sp
    if len(ao) and np.dot(c - ao.mean(0), axis) < 0:
        axis = -axis
    return c, axis


def _label_left(t, dmaps, spacing, masks, cfg, side_conf):
    cand = t.candidates(0.4)
    if dmaps is not None:
        costs = [groove_costs(p, dmaps, spacing) for p in t.pts]
        lad = min(cand, key=lambda i: costs[i]["LAD"])
    else:
        centre, axis = _heart_axis(masks, spacing)
        lad = max(cand, key=lambda i: np.dot(t.pts[i][-1] - centre, axis))
    lad_nodes = set(t.paths[lad])

    lcx, best, lcx_div = None, np.inf, None
    for i in range(len(t.paths)):
        if i == lad:
            continue
        k, div = t.divergent(i, lad_nodes)
        pts = np.array([t.g.nodes[n]["pos"] for n in div])
        if len(pts) < 2 or _arc(pts)[-1] < 15.0:
            continue
        if dmaps is not None:
            score = groove_costs(pts, dmaps, spacing, skip_mm=3.0)["LCX"]
        else:
            d = pts[-1] - pts[0]
            score = abs(np.dot(d / np.linalg.norm(d), axis))  # most perpendicular to long axis
        if score < best:
            lcx, best, lcx_div = i, score, (k, pts)

    arts = []
    lm_nodes = 0
    if lcx is not None:
        lm_nodes = lcx_div[0] + 1
    lad_div = t.pts[lad][max(lm_nodes - 1, 0):]
    if dmaps is not None:
        c_lad = groove_costs(lad_div, dmaps, spacing, skip_mm=3.0)
        lad_conf = _conf(c_lad["LCX"] - c_lad["LAD"], c_lad["LAD"])
        if lcx is not None:
            c_lcx = groove_costs(lcx_div[1], dmaps, spacing, skip_mm=3.0)
            lcx_conf = _conf(c_lcx["LAD"] - c_lcx["LCX"], c_lcx["LCX"])
    else:
        lad_conf, lcx_conf = 0.6, 0.55
    side_c = round(min(1.0, side_conf + 0.3), 3)
    arts.append({"name": "LAD", "kind": "main", "side": "left", "parent": None,
                 "nodes": t.paths[lad], "lm_nodes": lm_nodes,
                 "label_conf": round(min(lad_conf, side_c), 3)})
    if lcx is not None:
        arts.append({"name": "LCX", "kind": "main", "side": "left", "parent": None,
                     "nodes": t.paths[lcx], "lm_nodes": lm_nodes,
                     "label_conf": round(min(lcx_conf, side_c), 3)})
    arts += _side_branches(t, arts, cfg)
    return arts


def _label_right(t, dmaps, spacing, cfg, side_conf):
    cand = t.candidates(0.6)
    if dmaps is not None:
        costs = [groove_costs(p, dmaps, spacing) for p in t.pts]
        # the RCA trunk runs on past its branches to the crux: the longest path that still
        # follows the right AV groove (branches toward the RV free wall are shorter)
        best = min(costs[i]["RCA"] for i in cand)
        rca = max((i for i in cand if costs[i]["RCA"] <= best + 5.0), key=lambda i: t.len[i])
        c = costs[rca]
        conf = _conf(min(c["LAD"], c["LCX"]) - c["RCA"], c["RCA"])
    else:
        rca = int(np.argmax(t.len))
        conf = 0.6
    arts = [{"name": "RCA", "kind": "main", "side": "right", "parent": None,
             "nodes": t.paths[rca], "lm_nodes": 0,
             "label_conf": round(min(conf, min(1.0, side_conf + 0.3)), 3)}]
    return arts + _side_branches(t, arts, cfg)


def _side_branches(t, mains, cfg):
    """Every other leaf path: the part that leaves the already-claimed vessels."""
    claimed = {}
    for a in mains:
        for k, n in enumerate(a["nodes"]):
            owner = "LM" if k < a.get("lm_nodes", 0) - 1 else a["name"]
            claimed.setdefault(n, (owner, k))
    order = sorted(range(len(t.paths)), key=lambda i: -t.len[i])
    counters, out = {}, []
    for i in order:
        k, div = t.divergent(i, claimed)
        if len(div) < 3:
            continue
        pts = np.array([t.g.nodes[n]["pos"] for n in div])
        if _arc(pts)[-1] < cfg.min_side_branch_mm:
            continue
        parent = claimed[div[0]][0]
        root_parent = parent.split("-")[0] if parent not in SIDE_PREFIX else parent
        prefix = SIDE_PREFIX.get(root_parent, parent + "-b")
        counters[prefix] = counters.get(prefix, 0) + 1
        name = f"{prefix}{counters[prefix]}"
        confs = {a["name"]: a["label_conf"] for a in mains + out}
        # a Ramus hangs off the left main: as sure as the less certain of LAD and LCX
        parent_conf = confs.get(parent, min(confs.get("LAD", 0.5), confs.get("LCX", 0.5)))
        out.append({"name": name, "kind": "side", "side": mains[0]["side"], "parent": parent,
                    "nodes": div, "lm_nodes": 0, "label_conf": round(parent_conf, 3)})
        for j, n in enumerate(div[1:], 1):
            claimed.setdefault(n, (name, j))
    return out
