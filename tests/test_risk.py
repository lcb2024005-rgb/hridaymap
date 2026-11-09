"""Heart-attack risk markers: detection on synthetic hearts with known plaque features, and
the published scoring rules (CAD-RADS 2.0, Leiden, SIS) on hand-made inputs."""
import numpy as np
import pytest
from scipy import ndimage

from hridaymap.measure.risk import (cadrads2, outer_wall, pericoronary_fat, segment_scores,
                                    summarise)
from hridaymap.phantom.synthetic_ct import generate
from hridaymap.pipeline import run_pipeline


def _plaque(risk, artery, segment):
    return [p for p in risk["plaques"] if p["artery"] == artery and p["segment"] == segment]


@pytest.mark.parametrize("rotation", [None, "random"])
def test_high_risk_plaque_found_and_only_there(tmp_path, rotation):
    # LAD lesion: low-attenuation core + remodelling 1.35 + spotty calcium (3 features).
    # RCA: mixed plaque, one feature. LCX: large calcium, no low-attenuation, not spotty.
    case = generate(seed=3, rotation=rotation, gap=True, inflamed=False)
    risk = run_pipeline(tmp_path, case=case, checkpoint="oracle", save_volumes=False)["risk"]
    lad = _plaque(risk, "LAD", "LAD-prox")
    assert lad and lad[0]["high_risk"], risk["plaques"]
    f = lad[0]["features"]
    assert f["low_attenuation"] and f["positive_remodelling"] and f["spotty_calcium"]
    assert lad[0]["remodelling_index"] > 1.1
    assert [p for p in risk["plaques"] if p["high_risk"]] == lad
    lcx = [p for p in risk["plaques"] if p["artery"] == "LCX"]
    assert lcx and not lcx[0]["features"]["spotty_calcium"]        # 3.2 mm: not spotty
    # HRP is experimental: computed and shown, but not in the CAD-RADS line
    assert "HRP" not in risk["cadrads"]
    assert {m["key"]: m["status"] for m in risk["markers"]}["hrp"] == "experimental"


def test_healthy_heart_has_no_high_risk_plaque(tmp_path):
    case = generate(seed=0, lesions=[], inflamed=False)
    risk = run_pipeline(tmp_path, case=case, checkpoint="oracle", save_volumes=False)["risk"]
    assert not any(p["high_risk"] for p in risk["plaques"])
    assert len(risk["plaques"]) <= 1
    assert risk["cadrads"] in ("0", "1/P1")
    assert all(m["status"] != "present" for m in risk["markers"]), risk["markers"]


def test_pericoronary_fat_flags_inflamed_rca(tmp_path):
    markers = {}
    for inflamed in (True, False):
        case = generate(seed=0, inflamed=inflamed, lesions=[])
        risk = run_pipeline(tmp_path / str(inflamed), case=case, checkpoint="oracle",
                            save_volumes=False)["risk"]
        markers[inflamed] = {m["key"]: m for m in risk["markers"]}
    assert markers[True]["fai_rca"]["status"] == "present"
    assert markers[True]["fai_rca"]["value"] > -70.1
    assert markers[False]["fai_rca"]["status"] == "absent"
    assert markers[False]["fai_rca"]["value"] < -80
    assert markers[True]["fai_lad"]["status"] == "absent"   # only the RCA fat was inflamed


def _rows(**pct):
    return [{"name": k.replace("_", "-"), "max_stenosis_pct": v} for k, v in pct.items()]


def test_cadrads_categories_and_4b_rule():
    assert cadrads2([], [], 0)[0] == "0"
    assert cadrads2(_rows(LAD_prox=30), [], 1)[0] == "2/P1"
    assert cadrads2(_rows(LAD_prox=75), [], 1)[1] == "4A"
    assert cadrads2(_rows(LM=55), [], 1)[1] == "4B"                       # left main >= 50%
    assert cadrads2(_rows(LAD_prox=72, LCX_mid=71, RCA_prox=80), [], 3)[1] == "4B"   # 3-vessel
    assert cadrads2(_rows(LAD_prox=72, LCX_mid=71), [], 2)[1] == "4A"     # only 2 vessels
    assert cadrads2(_rows(RCA_mid=100), [], 1)[1] == "5"
    hrp = [{"high_risk": True}]
    assert cadrads2(_rows(LAD_prox=30), hrp, 5, include_hrp=True)[0] == "2/P3/HRP"
    assert cadrads2(_rows(LAD_prox=30), hrp, 5)[0] == "2/P3"          # HRP not validated yet
    assert cadrads2(_rows(LAD_prox=30), [], 8)[0] == "2/P4"
    # a non-diagnostic segment with only mild disease elsewhere -> N
    assert cadrads2(_rows(LAD_prox=30, RCA_mid=80), [], 2, ["RCA-mid"])[0] == "N"
    assert cadrads2(_rows(LAD_prox=60, RCA_mid=80), [], 2, ["RCA-mid"])[0] == "3/P1/N"


def _pl(segment, pct, soft, calc):
    return {"segment": segment, "stenosis_pct": pct, "high_risk": False,
            "volume_mm3": {"low_attenuation": 0.0, "noncalcified": soft, "calcified": calc}}


def test_leiden_score_matches_published_example():
    # van Rosendael 2019: non-calcified >50% mid-RCA 1.2 x 1.4 x 1.0 = 1.68, mixed <50%
    # proximal LAD 1.3 x 1.0 x 3.5 = 4.55, total 6.23
    rows = _rows(RCA_mid=60, LAD_prox=30)
    plaques = [_pl("RCA-mid", 60, 5.0, 0.0), _pl("LAD-prox", 30, 3.0, 2.0)]
    s = segment_scores(rows, plaques)
    assert s["leiden"] == pytest.approx(6.23)
    assert s["sis"] == 2
    assert s["sss"] == 2 + 1          # 50-69% -> 2, <50% -> 1


def test_segment_mapping_and_scoring_regressions():
    from hridaymap.measure.risk import scct_id
    # RCA side branches used to map to nothing and drop out of every score
    assert scct_id("RCA-br1") == 4 and scct_id("RCA-br2") == 16
    assert scct_id("D1") == 9 and scct_id("D2") == 10 and scct_id("OM1") == 12
    assert scct_id("D1-b1") == 9 and scct_id("LCX-mid") == scct_id("LCX-dist") == 13
    # a plaque spanning two segments counts in both (CAD-RADS 2.0 SIS)
    span = dict(_pl("LAD-prox", 0, 5.0, 0.0), segments=["LAD-prox", "LAD-mid"])
    assert segment_scores([], [span])["sis"] == 2
    # a bridged-gap "narrowing" is not graded in SSS / Leiden
    pl = [dict(_pl("RCA-mid", 80, 5.0, 0.0), segments=["RCA-mid"])]
    graded = segment_scores(_rows(RCA_mid=80), pl)
    skipped = segment_scores(_rows(RCA_mid=80), pl, nondiagnostic_segments=["RCA-mid"])
    assert graded["sss"] == 3 and skipped["sss"] == 1
    assert skipped["leiden"] == pytest.approx(1.2 * 1.0)


def test_lap_burden_uses_plaque_containing_segments():
    plaques = [{"segment": "LAD-prox", "segments": ["LAD-prox"], "stenosis_pct": 40, "high_risk": False,
                "volume_mm3": {"low_attenuation": 10.0, "noncalcified": 5.0, "calcified": 0.0}}]
    seg_vol = {"LAD-prox": 200.0, "RCA-prox": 800.0}
    # segment volumes also hold a rejected speck in RCA-prox: it must not count
    vols = {"LAD-prox": {"low_attenuation": 10.0, "noncalcified": 5.0, "calcified": 0.0},
            "RCA-prox": {"low_attenuation": 3.0, "noncalcified": 1.0, "calcified": 0.0}}
    r = summarise(_rows(LAD_prox=40), plaques, vols, seg_vol, {})
    assert r["burden"]["lap_burden_pct"] == pytest.approx(5.0)     # 10 / 200, not 10 / 1000
    assert {m["key"]: m["status"] for m in r["markers"]}["lap_burden"] == "present"
    assert r["burden"]["total_plaque_mm3"] == pytest.approx(15.0)  # accepted plaque only
    assert r["burden"]["percent_atheroma_volume"] == pytest.approx(1.5)


def _ring_planes(r_lumen, r_outer, n=12, step=0.1, half=6.0, inner_hu=450.0, wall_hu=5.0):
    g = np.arange(-round(half / step), round(half / step) + 1) * step
    rr = np.hypot(g[:, None], g[None, :])
    plane = np.where(rr <= r_lumen, inner_hu, np.where(rr <= r_outer, wall_hu, -90.0))
    plane = ndimage.gaussian_filter(plane, 0.35 / step)
    return np.repeat(plane[None], n, 0).astype(np.float32)


def test_outer_wall_finds_low_density_plaque_edge():
    # narrowed 2 mm lumen inside a 4.4 mm low-attenuation plaque (1.2 mm thick), in fat
    d, valid = outer_wall(_ring_planes(1.0, 2.2), np.full(12, 2.0), 0.1)
    assert np.all(valid == 1)
    assert d.mean() == pytest.approx(4.4, abs=0.25)
    # known limit: a wall only ~2x the scanner blur thick (0.7 mm) merges with the lumen
    # edge and reads small - CT cannot resolve it
    thin, _ = outer_wall(_ring_planes(1.5, 2.2), np.full(12, 3.0), 0.1)
    assert 3.0 < thin.mean() < 4.4
    # healthy vessels: the outer edge is the lumen edge, at any size
    for r in (0.7, 1.0, 1.5):
        d0, _ = outer_wall(_ring_planes(r, r), np.full(12, 2 * r), 0.1)
        assert d0.mean() == pytest.approx(2 * r, abs=0.2)


def test_pericoronary_fat_mean_and_kvp_conversion():
    ct = np.full((60, 60, 120), -75.0, np.float32)
    ct[28:33, 28:33, :] = 400.0                              # a 2.5 mm straight vessel
    pts = np.stack([np.full(100, 15.25), np.full(100, 15.25), np.linspace(5, 54.5, 100)], 1)
    tan = np.tile([0, 0, 1.0], (100, 1))
    s = np.linspace(0, 49.5, 100)
    d = np.full(100, 2.5)
    p = pericoronary_fat(ct, (0.5, 0.5, 0.5), pts, tan, s, d, 10, 40)
    assert p["fai_hu"] == pytest.approx(-75, abs=1.5)
    p100 = pericoronary_fat(ct, (0.5, 0.5, 0.5), pts, tan, s, d, 10, 40, kvp=100)
    assert p100["fai_hu"] == pytest.approx(p["fai_hu"] / 1.11485, abs=0.2)
    assert not pericoronary_fat(ct, (0.5, 0.5, 0.5), pts, tan, s, d, 10, 40, kvp=80)["reliable"]
