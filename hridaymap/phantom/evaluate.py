"""Week 5 phantom test: naive (binary voxels) vs upgraded (spline + RMF + soft sampling).

    python -m hridaymap.phantom.evaluate --n 12 --out results/phantom
"""
import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from ..config import DEFAULT
from ..measure.stenosis import analyse_profile, naive_profile, soft_profile, worst_lesion
from ..tree.graph import prune_spurs, skeleton_graph
from ..tree.splines import fit_spline
from .phantom import make_tube_phantom


def longest_skeleton_path(mask, spacing):
    g = skeleton_graph(mask, spacing)
    comp = max(nx.connected_components(g), key=len)
    g = g.subgraph(comp).copy()
    prune_spurs(g, 2.0)
    a = next(iter(g.nodes))
    far = lambda n: max(nx.single_source_dijkstra_path_length(g, n).items(), key=lambda kv: kv[1])[0]
    u = far(a)
    v = far(u)
    path = nx.shortest_path(g, u, v, weight="weight")
    return np.array([g.nodes[n]["pos"] for n in path])


def _orient(pts, truth_pts):
    """Make the measured path run in the same direction as the truth."""
    t = cKDTree(truth_pts)
    i0, i1 = t.query(pts[0])[1], t.query(pts[-1])[1]
    return pts if i0 <= i1 else pts[::-1]


def run_case(seed, cfg=DEFAULT, **kw):
    ph = make_tube_phantom(seed, **kw)
    sp, truth = ph["spacing"], ph["truth"]
    vox_pts = _orient(longest_skeleton_path(ph["mask"], sp), truth["points"])
    tt = cKDTree(truth["points"])

    spl = fit_spline(vox_pts, cfg.spline_smooth * float(np.mean(sp)), cfg.step_mm)
    up = soft_profile(ph["prob"], sp, spl["points"], spl["tangents"], cfg)
    up_an = analyse_profile(spl["s"], up["diam"], cfg)
    nv = naive_profile(ph["mask"], sp, vox_pts, cfg)
    nv_an = analyse_profile(nv["s_mm"], nv["diam"], cfg)

    out = {"seed": seed, "truth_pct": truth["stenosis_pct"]}
    for name, pts, s, d, an in (("upgraded", spl["points"], spl["s"], up["diam"], up_an),
                                ("naive", vox_pts, nv["s_mm"], nv["diam"], nv_an)):
        j = tt.query(pts)[1]
        d_true = truth["diam"][j]
        healthy = an["valid"] & (np.abs(truth["s"][j] - truth["lesion_s"]) > 6)
        worst = worst_lesion(an["lesions"])
        pct = worst["stenosis_pct"] if worst else 0.0
        out[name] = {
            "pct": pct,
            "abs_error_pp": abs(pct - truth["stenosis_pct"]),
            "n_lesions": len(an["lesions"]),
            "diam_rmse_mm": float(np.sqrt(np.mean((d - d_true)[an["valid"]] ** 2))),
            "jitter_mm": float(np.std(np.diff(d[healthy]))) if healthy.sum() > 3 else float("nan"),
            "profile": {"s": np.asarray(s).tolist(), "d": np.asarray(d).tolist(),
                        "d_true": d_true.tolist()},
        }
    return out


def summarise(results):
    rows = []
    for m in ("naive", "upgraded"):
        err = np.array([r[m]["abs_error_pp"] for r in results])
        rows.append({"method": m,
                     "mean_abs_error_pp": float(err.mean()), "max_abs_error_pp": float(err.max()),
                     "mean_diam_rmse_mm": float(np.mean([r[m]["diam_rmse_mm"] for r in results])),
                     "mean_jitter_mm": float(np.nanmean([r[m]["jitter_mm"] for r in results])),
                     "false_lesions_per_case": float(np.mean([max(r[m]["n_lesions"] - 1, 0)
                                                              for r in results]))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12, help="number of random orientations")
    ap.add_argument("--out", default="results/phantom")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = [run_case(seed) for seed in range(args.n)]
    rows = summarise(results)
    lines = ["# Phantom test: known 50% narrowing, 0.4 mm voxels, scanner-like blur", "",
             f"{args.n} random orientations. Error = |measured - 50| percentage points.", "",
             "| Method | Mean abs error (pp) | Max abs error (pp) | Diameter RMSE (mm) | "
             "Jitter (mm) | False lesions / case |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['mean_abs_error_pp']:.2f} | {r['max_abs_error_pp']:.2f} | "
                     f"{r['mean_diam_rmse_mm']:.3f} | {r['mean_jitter_mm']:.3f} | "
                     f"{r['false_lesions_per_case']:.2f} |")
    lines += ["", "Per case:", "", "| Seed | Naive % | Upgraded % |", "|---|---|---|"]
    lines += [f"| {r['seed']} | {r['naive']['pct']:.1f} | {r['upgraded']['pct']:.1f} |" for r in results]
    (out / "phantom_results.md").write_text("\n".join(lines))
    (out / "phantom_results.json").write_text(json.dumps({"summary": rows, "cases": results}))
    _plot(results[0], out / "phantom_profile.png")
    print("\n".join(lines[:9]))


def _plot(case, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 3.5))
    up, nv = case["upgraded"]["profile"], case["naive"]["profile"]
    ax.plot(up["s"], up["d_true"], "k-", lw=2, label="truth")
    ax.plot(nv["s"], nv["d"], "-", color="#d9822b", lw=1, label=f"naive ({case['naive']['pct']:.0f}%)")
    ax.plot(up["s"], up["d"], "-", color="#2b6cb0", lw=1.5,
            label=f"upgraded ({case['upgraded']['pct']:.0f}%)")
    ax.set_xlabel("distance along artery (mm)")
    ax.set_ylabel("diameter (mm)")
    ax.set_title("Phantom: known 50% narrowing")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
