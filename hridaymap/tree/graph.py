"""Skeletonise a vessel mask into a graph, prune spurs, bridge small gaps."""
import itertools

import networkx as nx
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

# 13 of the 26 neighbours: each undirected edge is found once
_OFFSETS = np.array([o for o in itertools.product((-1, 0, 1), repeat=3)
                     if o > (0, 0, 0)])


def skeleton_graph(mask, spacing):
    """Graph over skeleton voxels (26-connected). Node attr 'pos' = mm, edge 'weight' = mm."""
    skel = skeletonize(mask.astype(bool)) > 0
    coords = np.argwhere(skel)
    sp = np.asarray(spacing, float)
    g = nx.Graph()
    if len(coords) == 0:
        return g
    lut = np.full(mask.shape, -1, np.int64)
    lut[tuple(coords.T)] = np.arange(len(coords))
    for i, c in enumerate(coords):
        g.add_node(i, vox=tuple(int(v) for v in c), pos=c * sp)
    shape = np.array(mask.shape)
    for off in _OFFSETS:
        nb = coords + off
        ok = np.all((nb >= 0) & (nb < shape), axis=1)
        j = np.full(len(coords), -1)
        j[ok] = lut[tuple(nb[ok].T)]
        w = float(np.linalg.norm(off * sp))
        for a, b in zip(np.flatnonzero(j >= 0), j[j >= 0]):
            g.add_edge(int(a), int(b), weight=w, bridged=False)
    # skeleton voxels form small cliques at junctions: keep the shortest spanning tree
    return nx.minimum_spanning_tree(g, weight="weight")


def _walk_to_junction(g, leaf):
    path = [leaf]
    prev, cur = None, leaf
    while True:
        nbrs = [n for n in g.neighbors(cur) if n != prev]
        if len(nbrs) != 1:          # dead end or junction
            return path
        prev, cur = cur, nbrs[0]
        path.append(cur)
        if g.degree(cur) != 2:
            return path


def path_length(g, path):
    return sum(g.edges[a, b]["weight"] for a, b in zip(path[:-1], path[1:]))


def prune_spurs(g, spur_mm, protect=()):
    """Remove short terminal branches that end at a junction (skeleton hair)."""
    protect = set(protect)
    changed = True
    while changed:
        changed = False
        for leaf in [n for n in g.nodes if g.degree(n) == 1 and n not in protect]:
            if leaf not in g:
                continue
            path = _walk_to_junction(g, leaf)
            end = path[-1]
            if g.degree(end) >= 3 and path_length(g, path) < spur_mm \
                    and not protect.intersection(path[:-1]):
                g.remove_nodes_from(path[:-1])
                changed = True
    g.remove_nodes_from([n for n in list(g.nodes) if g.degree(n) == 0 and n not in protect])
    return g


def bridge_gaps(g, root_nodes, bridge_mm):
    """Attach fragments to the trees that start at root_nodes when the gap is <= bridge_mm.
    Bridged edges get bridged=True (each one becomes a confidence flag)."""
    bridges = []
    while True:
        comps = list(nx.connected_components(g))
        rooted = [c for c in comps if c & set(root_nodes)]
        loose = [c for c in comps if not c & set(root_nodes)]
        if not rooted or not loose:
            break
        rnodes = np.array([n for c in rooted for n in c])
        tree = cKDTree(np.array([g.nodes[n]["pos"] for n in rnodes]))
        best = None
        for c in loose:
            cn = np.array(list(c))
            d, k = tree.query(np.array([g.nodes[n]["pos"] for n in cn]))
            i = int(np.argmin(d))
            if d[i] <= bridge_mm and (best is None or d[i] < best[0]):
                best = (float(d[i]), int(cn[i]), int(rnodes[k[i]]))
        if best is None:
            break
        dist, a, b = best
        g.add_edge(a, b, weight=dist, bridged=True)
        bridges.append({"from": a, "to": b, "gap_mm": dist})
    return bridges


def bridge_mask(mask, aorta, spacing, bridge_mm, ostium_mm):
    """Join mask fragments to the aorta-connected trees across gaps <= bridge_mm.

    Done on the mask, before skeletonising, because a skeleton retracts from both sides of
    a thin neck and would make the gap look several mm longer than it is. Returns the
    bridged mask and the bridge midpoints (mm) so every bridge becomes a flag.
    """
    sp = np.asarray(spacing, float)
    mask = mask.copy()
    lab, n = ndimage.label(mask, np.ones((3, 3, 3)))
    if n < 2:
        return mask, []
    near_ao = ndimage.distance_transform_edt(~aorta, sampling=sp) <= ostium_mm
    rooted = set(np.unique(lab[near_ao & mask])) - {0}
    surface = mask & ~ndimage.binary_erosion(mask)
    pts = {c: np.argwhere(surface & (lab == c)) for c in range(1, n + 1)}
    bridges = []
    while True:
        loose = [c for c in range(1, n + 1) if c not in rooted and len(pts[c])]
        if not rooted or not loose:
            break
        rp = np.concatenate([pts[c] for c in rooted])
        tree = cKDTree(rp * sp)
        best = None
        for c in loose:
            d, k = tree.query(pts[c] * sp)
            i = int(np.argmin(d))
            if d[i] <= bridge_mm and (best is None or d[i] < best[0]):
                best = (float(d[i]), c, pts[c][i], rp[k[i]])
        if best is None:
            break
        dist, c, a, b = best
        steps = max(int(np.ceil(dist / sp.min() * 2)), 2)
        line = np.round(a + (b - a) * np.linspace(0, 1, steps)[:, None]).astype(int)
        tube = np.zeros_like(mask)
        tube[tuple(line.T)] = True
        mask |= ndimage.binary_dilation(tube, iterations=1)
        bridges.append({"mid_mm": ((a + b) / 2 * sp).tolist(), "gap_mm": round(dist, 2)})
        rooted.add(c)
    return mask, bridges


def rooted_paths(g, root):
    """All root-to-leaf node paths of the component containing root."""
    comp = g.subgraph(nx.node_connected_component(g, root))
    parents = {child: parent for parent, child in nx.bfs_edges(comp, root)}
    leaves = [n for n in comp.nodes if comp.degree(n) == 1 and n != root]
    paths = []
    for leaf in leaves:
        p = [leaf]
        while p[-1] != root:
            p.append(parents[p[-1]])
        paths.append(p[::-1])
    return paths
