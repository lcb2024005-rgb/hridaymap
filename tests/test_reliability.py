"""The system must say when its own result is not believable, and then withhold the clinical
summary. Each rule here comes from a failure seen on real ImageCAS scans."""
import json

import numpy as np
import pytest
import torch
from scipy import ndimage

from hridaymap.config import DEFAULT
from hridaymap.measure.flow_1d import pressure_ratio
from hridaymap.measure.plausibility import (branch_checks, descendants, lumen_checks, model_checks,
                                            tree_checks, verdict)
from hridaymap.measure.risk import outer_wall, summarise, withhold
from hridaymap.measure.stenosis import analyse_profile, worst_lesion
from hridaymap.phantom.synthetic_ct import generate
from hridaymap.pipeline import run_pipeline
from hridaymap.seg.model import build_model


def _art(name, length, kind="main", parent=None, conf=1.0, chord=None):
    s = np.arange(0, length + 0.25, 0.5)
    pts = np.zeros((len(s), 3))
    pts[:, 2] = np.linspace(0, chord if chord else length, len(s))
    return {"name": name, "kind": kind, "parent": parent, "label_conf": conf, "s": s, "points": pts}


def test_impossible_tree_is_not_reportable():
    arts = [_art("RCA", 445, chord=81), _art("LAD", 160), _art("LCX", 90)]
    checks = tree_checks(arts, n_bridges=17, lumen_mm3=15700)
    v = verdict(checks, 0, 600)
    assert v["verdict"] == "unreliable" and not v["reportable"]
    assert {c["code"] for c in checks} >= {"implausible_length", "fragmented", "large_segmentation"}


def test_plausible_tree_is_usable_and_a_missing_artery_is_limited():
    arts = [_art("RCA", 160, chord=80), _art("LAD", 160, chord=110), _art("LCX", 90, chord=60)]
    assert verdict(tree_checks(arts, 1, 6500), 0, 400)["verdict"] == "usable"
    v = verdict(tree_checks(arts[:2], 1, 6500), 0, 300)
    assert v["verdict"] == "limited" and any("LCX not found" in r for r in v["reasons"])


def test_artery_outside_contrast_and_weak_model():
    c = lumen_checks(559.0, {"LAD": 41.0, "LCX": 39.0, "RCA": 596.0})      # seen on a real scan
    assert {x["arteries"][0] for x in c} == {"LAD", "LCX"}
    assert verdict(c, 0, 400)["verdict"] == "unreliable"                 # two mains lost
    assert model_checks({"kind": "unet", "val_dice": 0.35})[0]["level"] == "hard"
    assert model_checks({"kind": "unet", "val_dice": 0.82}) == []
    arts = [_art("LAD", 100), _art("D1", 30, "side", "LAD"), _art("D1-b1", 10, "side", "D1"),
            _art("LCX", 60), _art("Ramus", 20, "side", "LM")]
    assert descendants(arts, {"LAD"}) == {"LAD", "D1", "D1-b1", "Ramus"}


def test_branch_midpoint_tracks_aorta_and_only_excludes_dim_side_paths():
    # Uniform 160 HU is the equal-volume midpoint for 400 HU blood and -80 HU fat.
    ct = np.full((2, 2, 21), 160., dtype=float)
    arts = [_art("LAD", 10), _art("D1", 10, "side", "LAD")]
    sp = (0.5, 0.5, 0.5)
    assert not branch_checks(arts, ct, sp, 400.)
    checks = branch_checks(arts, ct, sp, 420.)
    assert [(c["code"], c["arteries"]) for c in checks] == [("doubtful_branch", ["D1"])]
    assert checks[0]["message"] == ("D1: could not be assessed (poorly opacified; "
                                    "may be a tracing error or a poorly filled vessel)")
    assert verdict(checks, 0, 10)["verdict"] == "usable"


def test_dim_side_branch_is_listed_but_excluded_from_grading(tmp_path):
    case = generate(seed=0, spacing=0.6, lesions=[], gap=False)
    # Preserve the oracle path but replace its lumen with dim tissue beyond the fork.
    branch = case["truth"]["vessels"]["D1"]
    points = np.array(branch["points"])[np.array(branch["s"]) > 4]
    vox = np.rint(points / case["spacing"]).astype(int)
    tube = np.zeros_like(case["ct"], dtype=bool)
    tube[tuple(vox.T)] = True
    case["ct"][ndimage.binary_dilation(tube, iterations=3)] = 40
    del case["label"], case["truth"]

    result = run_pipeline(tmp_path, case=case, checkpoint="oracle", save_volumes=False)
    rel = result["reliability"]
    flags = [c for c in rel["checks"] if c["code"] == "doubtful_branch"]
    assert [c["arteries"] for c in flags] == [["D1"]]
    assert rel["verdict"] == "usable" and rel["nondiagnostic_fraction"] == 0
    row = next(s for s in result["segments"] if s["name"] == "D1")
    assert row["nondiagnostic"] and row["max_stenosis_pct"] is None
    assert any(f["kind"] == "doubtful_branch" for f in row["flags"])
    assert "N" in result["risk"]["cadrads"].split("/")
    assert all(not p["scored"] for p in result["risk"]["plaques"] if p["segment"] == "D1")
    assert flags[0]["message"] in (tmp_path / "report.html").read_text(encoding="utf-8")
    viewer = json.loads((tmp_path / "stage6/viewer.json").read_text())
    assert "doubtful_branch" in next(a for a in viewer["arteries"] if a["name"] == "D1")["flags"]


@pytest.mark.parametrize("lad_pct, expected, sis", [(0.0, "N", 0), (60.0, "3/P1/N", 1)])
def test_doubtful_branch_keeps_n_without_contributing_stenosis_or_plaque(lad_pct, expected, sis):
    rows = [{"name": "LAD-prox", "max_stenosis_pct": lad_pct},
            {"name": "D1", "max_stenosis_pct": 95.0}]
    plaque = {"segment": "D1", "high_risk": True,
              "volume_mm3": {"low_attenuation": 100., "noncalcified": 0., "calcified": 0.}}
    volumes = {"LAD-prox": 500., "D1": 80.}
    risk = summarise(rows, [plaque], {}, volumes, {}, excluded_branches={"D1"})
    assert risk["cadrads"] == expected
    assert risk["sis"] == sis
    assert risk["burden"]["vessel_mm3"] == 500. and not risk["plaques"][0]["scored"]
    risk = summarise(rows, [], {}, volumes, {}, nondiagnostic_segments={"D1", "LAD-prox"},
                     excluded_branches={"D1"})
    assert risk["cadrads"] == "N"


def test_withheld_result_keeps_numbers_but_no_summary():
    rows = [{"name": "LAD-prox", "max_stenosis_pct": 60.0}]
    risk = summarise(rows, [], {}, {"LAD-prox": 100.0}, {})
    w = withhold(risk, ["model below target"])
    assert w["cadrads"] == "Not reportable" and not w["reportable"]
    assert w["unverified"]["cadrads"].startswith("3")
    assert all(m["status"] == "not_assessed" for m in w["markers"])


def test_plaque_in_non_diagnostic_segment_is_listed_not_scored():
    p = {"segment": "RCA-mid", "segments": ["RCA-mid"], "stenosis_pct": 99.0, "high_risk": True,
         "volume_mm3": {"low_attenuation": 150.0, "noncalcified": 30.0, "calcified": 0.0}}
    risk = summarise([{"name": "RCA-mid", "max_stenosis_pct": 99.0}], [p], {}, {"RCA-mid": 500.0}, {},
                     nondiagnostic_segments=["RCA-mid"])
    assert risk["burden"]["total_plaque_mm3"] == 0 and risk["burden"]["excluded_plaque_mm3"] == 180
    assert "HRP" not in risk["cadrads"] and risk["plaques"][0]["scored"] is False


def _profile(dips, length=80.0, d0=3.5, taper=0.0):
    s = np.arange(0, length + 0.25, 0.5)
    d = d0 - taper * s / length
    for at, depth, half in dips:
        d = d * (1 - depth * np.exp(-0.5 * ((s - at) / half) ** 2))
    return s, d


def test_one_sided_narrowings_are_shown_not_graded_but_ostial_ones_are_graded():
    s, d = _profile([(40, 0.5, 1.5)])
    les = analyse_profile(s, d, DEFAULT)["lesions"]
    assert les and les[0]["graded"] and les[0]["reference_sides"] == 2
    # a fade into the vessel end has a reference on one side only
    s, d = _profile([])
    d[s > 70] *= np.linspace(1, 0.35, (s > 70).sum())
    les = analyse_profile(s, d, DEFAULT)["lesions"]
    assert les and not les[-1]["graded"] and worst_lesion(les) is None
    # an ostial narrowing (left main, ostial RCA) is graded against the distal side
    s, d = _profile([(3.5, 0.55, 1.2)])
    les = analyse_profile(s, d, DEFAULT)["lesions"]
    assert les and les[0]["ostial"] and les[0]["graded"] and les[0]["stenosis_pct"] > 40


def _rings(neighbour=False, calcium=False, n=8, step=0.1, half=6.0):
    g = np.arange(-round(half / step), round(half / step) + 1) * step
    yy, xx = np.meshgrid(g, g, indexing="ij")
    rr = np.hypot(yy, xx)
    plane = np.where(rr <= 1.5, 450.0, np.where(rr <= 2.0, 40.0, -90.0))
    if calcium:              # a calcified arc in the wall: plaque, not a neighbour
        plane = np.where((rr > 1.5) & (rr <= 2.0) & (xx > 0.8), 900.0, plane)
    if neighbour:            # a contrast-filled vein 1 mm outside the wall
        plane = np.where(np.hypot(yy - 3.4, xx) <= 1.2, 300.0, plane)
    plane = ndimage.gaussian_filter(plane, 0.35 / step)
    return np.repeat(plane[None], n, 0).astype(np.float32)


def test_outer_wall_ignores_a_neighbouring_vessel_but_not_calcium():
    clean, _ = outer_wall(_rings(), np.full(8, 3.0), 0.1)
    vein, _ = outer_wall(_rings(neighbour=True), np.full(8, 3.0), 0.1)
    old, _ = outer_wall(_rings(neighbour=True), np.full(8, 3.0), 0.1, rise_hu=1e9)
    assert abs(vein.mean() - clean.mean()) < 0.15 < old.mean() - clean.mean()
    _, valid = outer_wall(_rings(calcium=True), np.full(8, 3.0), 0.1)
    assert valid.mean() > 0.9


def test_flow_is_not_computed_when_the_model_breaks_down():
    s = np.arange(0, 60, 0.5)
    d = np.full_like(s, 4.0)
    les = [{"d_min_mm": 0.3, "d_ref_mm": 4.0, "end_idx": 60}]
    assert pressure_ratio(s, d, les)["distal"] is None
    assert pressure_ratio(s, d, [])["distal"] > 0.9


def test_weak_model_result_is_withheld_end_to_end(tmp_path):
    model = build_model("tiny")
    ckpt = tmp_path / "weak.pt"
    torch.save({"model": model.state_dict(), "arch": "tiny", "epoch": 3, "val_dice": 0.35}, ckpt)
    case = generate(seed=1, spacing=0.6)
    res = run_pipeline(tmp_path / "out", case=case, checkpoint=str(ckpt), save_volumes=False)
    assert res["reliability"]["verdict"] == "unreliable"
    assert res["risk"]["cadrads"] == "Not reportable"
    assert res["case"]["model"]["val_dice"] == 0.35
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "NOT reliable" in html and "below the 0.75 target" in html
    viewer = json.loads((tmp_path / "out" / "stage6" / "viewer.json").read_text())
    assert viewer["reliability"]["verdict"] == "unreliable" and viewer["risk"]["sleeves"] == []
    assert not any(p["high_risk"] and p["scored"] for a in viewer["arteries"] for p in a["plaques"])


def test_synthetic_demo_with_oracle_stays_usable(tmp_path):
    res = run_pipeline(tmp_path, case=generate(seed=3, gap=True, inflamed=False), checkpoint="oracle",
                       save_volumes=False)
    assert res["reliability"]["verdict"] in ("usable", "limited")
    assert res["risk"]["reportable"] and res["risk"]["cadrads"] != "Not reportable"
