"""End to end on the synthetic heart: measurement accuracy with a perfect segmenter,
plaque calibration behaviour, flags, and robustness."""
import json

import numpy as np
import pytest

from hridaymap.config import DEFAULT
from hridaymap.measure.calibration import thresholds
from hridaymap.phantom.synthetic_ct import generate
from hridaymap.pipeline import run_pipeline


def test_oracle_measures_known_narrowings(synthetic_case, tmp_path):
    res = run_pipeline(tmp_path, case=synthetic_case, checkpoint="oracle", save_volumes=False)
    truth = {t["vessel"]: t for t in res["truth_lesions"]}
    for v in ("LAD", "RCA", "LCX"):
        assert "measured_pct" in truth[v], f"{v} narrowing not found"
        assert abs(truth[v]["measured_pct"] - truth[v]["pct"]) < 8, truth[v]
    for f in ("report.html", "results.json", "stage3/tree.json", "stage4/cpr_LAD.png",
              "stage6/arteries.glb", "stage6/viewer.json", "stage5/plaque.json"):
        assert (tmp_path / f).exists(), f
    assert len(res["timing"]) == 6
    nd = {s["name"] for s in res["segments"] if s["nondiagnostic"]}
    assert nd
    for segment in res["segments"]:
        if segment["nondiagnostic"]:
            assert segment["max_stenosis_pct"] is None
            assert segment["cadrads"] is None and segment["band"] is None
            values = [l["stenosis_pct"] for l in res["lesions"] if l["segment"] == segment["name"]]
            assert segment["ungraded_max_pct"] == max(values, default=None)
    assert all(not l["graded"] for l in res["lesions"] if l["segment"] in nd)
    assert all(l["cadrads"] is None and l["band"] == "ungraded"
               for l in res["lesions"] if not l["graded"])
    assert all(not a["worst"] or a["worst"]["segment"] not in nd for a in res["arteries"])


def test_flags_raised(synthetic_case, tmp_path):
    res = run_pipeline(tmp_path, case=synthetic_case, save_volumes=False)
    kinds = {f["kind"] for s in res["segments"] for f in s["flags"]}
    assert "bridged_gap" in kinds          # the poorly filled LAD stretch
    assert "calcium_blooming" in kinds     # calcified LCX plaque touches the lumen
    clean = [s for s in res["segments"] if s["name"] in ("D1", "OM1")]
    assert clean and all(not s["flags"] for s in clean)


def test_poor_contrast_flag(tmp_path):
    case = generate(seed=0, spacing=0.6, blood_hu=200.0)
    res = run_pipeline(tmp_path, case=case, checkpoint="oracle", save_volumes=False)
    assert any(f["kind"] == "poor_contrast" for f in res["scan_flags"])


def test_calibration_scales_contrast_thresholds_but_not_lap():
    lo, hi = thresholds(300.0), thresholds(600.0)
    assert hi["ca_lower"] == 2 * lo["ca_lower"]
    assert hi["nc_upper"] == 2 * lo["nc_upper"]
    assert lo["lap"] == hi["lap"] == DEFAULT.lap_hu


def test_calibration_stops_bright_lumen_counting_as_calcium(tmp_path):
    """With bright dye and a slightly under-segmented lumen (typical of a U-Net), lumen-edge
    voxels exceed a fixed 350 HU cut and get called calcium. Calibrated thresholds do not.
    (The opposite trade-off - real calcium that blooms below 1.2x a very bright blood pool -
    is why the plan settles fixed vs calibrated on ASOCA calcium scores, not here.)"""
    lesions = [{"vessel": "LAD", "at": 0.3, "pct": 60.0, "length_mm": 7.0, "plaque": "noncalcified"}]
    case = generate(seed=0, spacing=0.6, blood_hu=650.0, lesions=lesions)
    case["oracle_prob"] = np.clip((case["oracle_prob"] - 0.3) / 0.7, 0, 1)   # under-segment
    run_pipeline(tmp_path, case=case, checkpoint="oracle", save_volumes=False)
    p = json.loads((tmp_path / "stage5/plaque.json").read_text())
    ca_cal = sum(v["calcified"] for v in p["segments"].values())
    ca_fix = sum(v["calcified"] for v in p["segments_fixed"].values())
    assert ca_fix > ca_cal          # there is no calcium in this case at all
    assert ca_cal < 1.0


def test_empty_segmentation_does_not_crash(tmp_path):
    case = generate(seed=0, spacing=0.6)
    case["oracle_prob"] = np.zeros_like(case["oracle_prob"])
    res = run_pipeline(tmp_path, case=case, checkpoint="oracle", save_volumes=False)
    assert res["arteries"] == [] and res["warnings"]
    viewer = json.loads((tmp_path / "stage6/viewer.json").read_text())
    assert not viewer["meshes"]["arteries"] and not viewer["meshes"]["arteries_risk"]
    assert res["reliability"]["verdict"] == "unreliable"
    assert "No narrowing of 25%" not in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_gross_oversegmentation_stops_before_skeletonisation(tmp_path):
    case = generate(seed=0, spacing=1.)
    case["oracle_prob"] = np.ones_like(case["ct"])
    res = run_pipeline(tmp_path, case=case, checkpoint="oracle", save_volumes=False)
    assert not res["reliability"]["reportable"]
    assert any(c["code"] == "excessive_segmentation" for c in res["reliability"]["checks"])
    assert res["arteries"] == []


@pytest.mark.parametrize("args", [
    ["--input", "scan.nii.gz"],
    ["--input", "scan.nii.gz", "--out", "old"],
    ["--input", "scan.nii.gz", "--demo", "--out", "new"],
    ["--input", "scan.nii.gz", "--checkpoint", "oracle", "--out", "new"],
])
def test_cli_rejects_ambiguous_or_unsafe_scan_destinations(args, monkeypatch, tmp_path):
    from hridaymap import pipeline
    monkeypatch.chdir(tmp_path)
    old = tmp_path / "old"
    old.mkdir()
    (old / "report.html").write_text("previous case")
    monkeypatch.setattr("sys.argv", ["hridaymap.pipeline", *args])
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *a, **kw: pytest.fail("started analysis"))
    monkeypatch.setattr("hridaymap.phantom.synthetic_ct.generate", lambda *a, **kw: {})
    with pytest.raises(SystemExit) as exc:
        pipeline.main()
    assert exc.value.code == 2
    assert (old / "report.html").read_text() == "previous case"
    assert not (tmp_path / "new").exists()


def test_cli_demo_leaves_tracked_fixtures_alone(monkeypatch, tmp_path):
    from hridaymap import pipeline
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["hridaymap.pipeline", "--demo"])
    monkeypatch.setattr("hridaymap.phantom.synthetic_ct.generate", lambda *a, **kw: {})
    outputs = []
    monkeypatch.setattr(pipeline, "run_pipeline", lambda out, **kw: outputs.append(str(out)))
    pipeline.main()
    assert outputs == ["runs/demo"]


def test_report_keeps_fractional_stenosis_and_branch_location(tmp_path):
    from hridaymap.viz.report import render_report

    branch = dict(name="D1", kind="side", parent="LAD", length_mm=25., label_conf=.9,
                  label_method="synthetic")
    lesion = dict(artery="D1", segment="D1", stenosis_pct=99.9, s_mm=9.5, band="ungraded",
                  d_min_mm=.001, d_ref_mm=3., graded=False, at_bridged_gap=True)
    report = dict(case={"id": "synthetic", "segmenter": "test"}, timing=[], total_seconds=1.,
                  calibration={"aorta": {"mean": 400., "std": 5.}, "thresholds": thresholds(400.)},
                  scan_flags=[], arteries=[branch], segments=[], lesions=[lesion])
    render_report(report, tmp_path / "report.html", tmp_path)
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "99.9% (ungraded)" in html and "100% (ungraded)" not in html
    assert "9.5 mm from branch origin" in html and "not graded" in html
