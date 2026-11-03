"""End to end on the synthetic heart: measurement accuracy with a perfect segmenter,
plaque calibration behaviour, flags, and robustness."""
import json

import numpy as np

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
