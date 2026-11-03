"""Week 5 'done when': the upgraded method clearly beats the naive one on the phantom."""
import numpy as np

from hridaymap.phantom.evaluate import run_case, summarise


def test_upgraded_beats_naive_on_phantom():
    results = [run_case(seed) for seed in range(4)]
    rows = {r["method"]: r for r in summarise(results)}
    up, nv = rows["upgraded"], rows["naive"]
    assert up["mean_abs_error_pp"] < 5.0                   # plan target: under 5 points
    assert up["mean_abs_error_pp"] < nv["mean_abs_error_pp"]
    assert up["mean_diam_rmse_mm"] < nv["mean_diam_rmse_mm"]


def test_thin_artery_phantom():
    # distal-size artery (2.0 -> 1.5 mm): the regime the upgrade is for
    r = run_case(7, d_prox=2.0, d_dist=1.5)
    assert r["upgraded"]["abs_error_pp"] < 8.0
    assert np.isfinite(r["upgraded"]["diam_rmse_mm"])
