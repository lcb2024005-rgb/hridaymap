"""Week 4: anatomy-based labels survive arbitrary heart rotation; fallback still works."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from hridaymap.phantom.synthetic_ct import generate
from hridaymap.tree.build import build_tree


def _label_hits(case, masks=None):
    tree = build_tree(case["label"], case["spacing"], masks or case["masks"])
    found = {}
    for a in tree["arteries"]:
        if a["kind"] != "main":
            continue
        # which true vessel does the distal half of this artery follow?
        pts = a["points"][len(a["points"]) // 2:]
        best, best_d = None, np.inf
        for name in ("LAD", "LCX", "RCA"):
            d = cKDTree(np.array(case["truth"]["vessels"][name]["points"])).query(pts)[0].mean()
            if d < best_d:
                best, best_d = name, d
        found[a["name"]] = (best, a["label_conf"])
    return found, tree


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_labels_follow_anatomy_under_rotation(seed):
    case = generate(seed=seed, spacing=0.6, rotation="random")
    found, _ = _label_hits(case)
    for name in ("LAD", "LCX", "RCA"):
        assert name in found, f"{name} missing: {found}"
        assert found[name][0] == name, f"{name} labelled on the {found[name][0]}"
        assert found[name][1] >= 0.5


def test_fallback_without_chambers_flags_lower_confidence():
    case = generate(seed=0, spacing=0.6)
    masks = {k: case["masks"][k] for k in ("heart", "aorta")}
    found, tree = _label_hits(case, masks)
    assert tree["arteries"][0]["label_method"].startswith("long axis")
    assert found["RCA"][0] == "RCA"
    assert all(conf < 0.7 for _, conf in found.values())


def test_gap_is_bridged_and_recorded(synthetic_case):
    from hridaymap.seg.baseline import intensity_probability, keep_aorta_connected
    c = synthetic_case
    prob = intensity_probability(c["ct"], c["spacing"], c["masks"], 450.0)
    _, keep = keep_aorta_connected(prob, c["spacing"], c["masks"]["aorta"])
    tree = build_tree(keep, c["spacing"], c["masks"])
    lad = next(a for a in tree["arteries"] if a["name"] == "LAD")
    assert tree["bridges"] and lad["bridged_s"]
    assert any("LAD" in b.get("arteries", []) for b in tree["bridges"])
