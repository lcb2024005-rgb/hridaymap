"""Mask -> labelled, smooth centreline tree (week 4 deliverable: tree.json)."""
import json

import networkx as nx
import numpy as np
from scipy import ndimage

from ..config import DEFAULT
from .graph import (bridge_gaps, bridge_mask, path_length, prune_spurs, rooted_paths,
                    skeleton_graph)
from .labels import label_trees
from .splines import fit_spline


def find_roots(g, aorta, spacing, cfg=DEFAULT):
    """One root per skeleton component: its node closest to the aorta, if close enough.
    Keeps the two longest rooted components (left and right coronary trees)."""
    dist = ndimage.distance_transform_edt(~aorta, sampling=spacing)
    roots = []
    for comp in nx.connected_components(g):
        comp = list(comp)
        d = np.array([dist[g.nodes[n]["vox"]] for n in comp])
        i = int(np.argmin(d))
        if d[i] <= cfg.ostium_max_mm:
            length = sum(w for _, _, w in g.subgraph(comp).edges(data="weight"))
            if length >= 5.0:
                roots.append((length, comp[i], float(d[i])))
    roots.sort(reverse=True)
    return [(r, dd) for _, r, dd in roots[:2]]


def ascending_aorta(masks, spacing):
    """The aorta part beside the heart. The crop can also hold the descending aorta, and
    a root found on it is not a coronary ostium (seen on a real scan)."""
    ao = masks["aorta"]
    lab, n = ndimage.label(ao)
    if n <= 1:
        return ao
    near = masks["LV"] if "LV" in masks and masks["LV"].any() else masks["heart"]
    close = ndimage.distance_transform_edt(~near, sampling=spacing) <= 10.0
    counts = ndimage.sum(close, lab, index=np.arange(1, n + 1))
    return lab == int(np.argmax(counts)) + 1


def build_tree(mask, spacing, masks, cfg=DEFAULT):
    aorta = ascending_aorta(masks, spacing)
    mask, mask_bridges = bridge_mask(mask, aorta, spacing, cfg.bridge_mm, cfg.ostium_max_mm)
    g = skeleton_graph(mask, spacing)
    if g.number_of_nodes() == 0:
        return {"arteries": [], "bridges": [], "warnings": ["empty segmentation"]}
    roots = find_roots(g, aorta, spacing, cfg)
    warnings = []
    if not roots:
        return {"arteries": [], "bridges": [], "warnings": ["no artery reaches the aorta"]}
    if len(roots) < 2:
        warnings.append("only one coronary ostium found")
    root_nodes = [r for r, _ in roots]
    # bridge before pruning: the short stub before a near-occlusion looks like a spur,
    # and pruning it first would leave the distal artery out of bridging reach
    bridges = bridge_gaps(g, root_nodes, cfg.bridge_mm)
    prune_spurs(g, cfg.spur_mm, protect=root_nodes)
    roots_paths = [(r, rooted_paths(g, r)) for r in root_nodes]
    labelled = label_trees(g, roots_paths, masks, spacing, cfg)

    # A bridge shared at a fork still counts if either path is retained.
    by_edge = {frozenset((b["from"], b["to"])): b for b in bridges}
    arteries = []
    for a in labelled:
        pts = np.array([g.nodes[n]["pos"] for n in a["nodes"]])
        sp = fit_spline(pts, cfg.spline_smooth * float(np.mean(spacing)), cfg.step_mm)
        if len(sp["points"]) < 4:
            continue
        lm_mm = 0.0
        if a["lm_nodes"] > 1:
            lm_mm = _arc_at(sp, pts[a["lm_nodes"] - 1])
        bridged_s = []
        for u, v in zip(a["nodes"][:-1], a["nodes"][1:]):
            if g.edges[u, v]["bridged"]:
                by_edge[frozenset((u, v))].setdefault("arteries", []).append(a["name"])
                bridged_s.append(round(_arc_at(sp, 0.5 * (g.nodes[u]["pos"] + g.nodes[v]["pos"])), 2))
        for b in mask_bridges:
            mid = np.asarray(b["mid_mm"])
            if np.min(np.linalg.norm(sp["points"] - mid, axis=1)) <= 2.5:
                b.setdefault("arteries", []).append(a["name"])
                bridged_s.append(round(_arc_at(sp, mid), 2))
        arteries.append({
            "name": a["name"], "kind": a["kind"], "side": a["side"], "parent": a["parent"],
            "label_conf": a["label_conf"], "label_method": a["method"],
            "length_mm": round(float(sp["s"][-1]), 2), "lm_mm": round(lm_mm, 2),
            "bridged_s": bridged_s,
            "points": sp["points"], "tangents": sp["tangents"], "s": sp["s"],
            "tck": sp["tck"], "skeleton_vox": [g.nodes[n]["vox"] for n in a["nodes"]],
            "skeleton_len_mm": round(path_length(g, a["nodes"]), 2),
        })
    ostia = [{"node": int(r), "pos": g.nodes[r]["pos"].tolist(), "dist_to_aorta_mm": round(d, 2)}
             for r, d in roots]
    return {"arteries": arteries, "bridges": mask_bridges + bridges, "ostia": ostia,
            "warnings": warnings}


def _arc_at(sp, point):
    i = int(np.argmin(np.linalg.norm(sp["points"] - point, axis=1)))
    return float(sp["s"][i])


def tree_to_json(tree, path):
    def conv(a):
        out = {}
        for k, v in a.items():
            if k == "skeleton_vox":
                continue
            out[k] = v.tolist() if isinstance(v, np.ndarray) else v
        return out
    data = {"arteries": [conv(a) for a in tree["arteries"]], "ostia": tree.get("ostia", []),
            "bridges": tree["bridges"], "warnings": tree["warnings"]}
    with open(path, "w") as f:
        json.dump(data, f)
