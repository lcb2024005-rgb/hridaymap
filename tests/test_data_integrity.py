"""Input geometry, partition isolation and archive integrity."""
import json
import sys

import numpy as np
import pytest
import SimpleITK as sitk

from hridaymap.data import preprocess
from hridaymap.data.datasets import apply_split, asoca_cases, read_index
from hridaymap.data.io import load_volume
from hridaymap.data.packed import case_folder, pack_cases
from hridaymap.measure.plausibility import model_checks
from hridaymap.measure.risk import cadrads2, summarise, withhold
from hridaymap.measure.stenosis import analyse_profile, cadrads
from hridaymap.viz.report import _risk_section


def volume(path, array, origin=(30., -8., 4.), spacing=(1., 1., 1.)):
    image = sitk.GetImageFromArray(array)
    image.SetOrigin(origin)
    image.SetDirection((-1., 0., 0., 0., 1., 0., 0., 0., -1.))
    image.SetSpacing(spacing)
    sitk.WriteImage(image, str(path))


def test_geometry_survives_crop_and_round_trip(tmp_path):
    from hridaymap.config import Config
    data = np.zeros((12, 13, 14), np.float32)
    data[2:9, 3:10, 4:11] = 1.
    for stem in ("ct", "heart", "aorta", "label"):
        volume(tmp_path / (stem + ".nii.gz"), data)
    case = preprocess.preprocess_case(tmp_path / "ct.nii.gz", tmp_path / "label.nii.gz",
                                      masks_dir=tmp_path, cfg=Config(crop_margin_mm=0, target_spacing=.5))
    preprocess.save_case(case, tmp_path / "out")
    start = [r[0] for r in reversed(case["meta"]["crop"])]
    for name in ("ct", "label", "aorta", "heart"):
        ref = load_volume(tmp_path / "out" / (name + ".nii.gz"))[2]
        assert ref.GetOrigin() == pytest.approx((30 - start[0]*.5, -8 + start[1]*.5, 4 - start[2]*.5))
        assert ref.GetDirection() == pytest.approx((-1., 0., 0., 0., 1., 0., 0., 0., -1.))
        assert ref.GetSpacing() == pytest.approx((.5,) * 3)


def test_masks_and_labels_follow_physical_grid_even_with_same_shape(tmp_path):
    ct = np.ones((12,) * 3, np.float32)
    obj = np.zeros_like(ct)
    obj[2:8, 3:9, 4:7] = 1
    volume(tmp_path / "ct.nii.gz", ct)
    volume(tmp_path / "heart.nii.gz", ct)
    for name in ("aorta", "label"):
        volume(tmp_path / (name + ".nii.gz"), obj, origin=(29., -8., 4.))
    case = preprocess.preprocess_case(tmp_path / "ct.nii.gz", tmp_path / "label.nii.gz",
                                      masks_dir=tmp_path, do_resample=False)
    expected = np.roll(obj, 1, axis=2)
    for mask in (case["label"], case["masks"]["aorta"]):
        np.testing.assert_array_equal(mask, expected)


def test_legacy_crop_masks_are_placed_on_the_original_scan(tmp_path):
    from hridaymap.config import Config
    from hridaymap.data.io import save_volume

    # Legacy save_case wrote crops in local coordinates with no scanner transform.
    raw = np.arange(12 * 13 * 14, dtype=np.float32).reshape(12, 13, 14) + .25
    scan = tmp_path / "image.nii.gz"
    volume(scan, raw)
    legacy = tmp_path / "old"
    box = np.s_[2:10, 3:11, 4:12]
    mask = np.zeros((8, 8, 8), bool)
    mask[1:-1, 1:-1, 1:-1] = True
    save_volume(legacy / "ct.nii.gz", np.rint(raw[box]).astype(np.int16), (1.,) * 3)
    for name in ("heart", "aorta", "LA", "LV", "RA", "RV"):
        save_volume(legacy / f"{name}.nii.gz", mask, (1.,) * 3)
    meta = {"shape": list(mask.shape), "crop": [[s.start, s.stop] for s in box],
            "spacing": [1.] * 3, "original_spacing": [1.] * 3}
    (legacy / "meta.json").write_text(json.dumps(meta))
    cfg = Config(target_spacing=1., crop_margin_mm=1.)
    case = preprocess.preprocess_case(scan, masks_dir=legacy, cfg=cfg, require_chambers=True)
    assert case["meta"]["crop"] == meta["crop"]
    np.testing.assert_array_equal(case["ct"], raw[box])
    assert case["reference"].GetOrigin() == pytest.approx((26., -5., 2.))
    for arr in case["masks"].values():
        np.testing.assert_array_equal(arr, mask)

    # Passing the cropped export itself must not apply the offset twice.
    cropped = preprocess.preprocess_case(legacy / "ct.nii.gz", masks_dir=legacy, cfg=cfg)
    np.testing.assert_array_equal(cropped["masks"]["heart"], mask)

    # A plausible crop offset from a different scan must not be trusted.
    volume(scan, raw + 10)
    with pytest.raises(ValueError, match="does not match"):
        preprocess.preprocess_case(scan, masks_dir=legacy, cfg=cfg)


def test_ambiguous_dicom_directory_is_not_silently_reduced_to_first_series(tmp_path, monkeypatch):
    monkeypatch.setattr(sitk.ImageSeriesReader, "GetGDCMSeriesIDs", lambda *args: ["a", "b"])
    with pytest.raises(ValueError, match="multiple"):
        load_volume(tmp_path)


def test_reject_nonfinite_scan(tmp_path):
    volume(tmp_path / "bad.mha", np.full((3, 3, 3), np.nan, np.float32))
    with pytest.raises(ValueError, match="finite"):
        load_volume(tmp_path / "bad.mha")


def test_asoca_sidecar_is_never_a_scan(tmp_path):
    for name in ("Normal_1.nrrd", "Normal_1_label.nrrd"):
        (tmp_path / name).touch()
    cases = asoca_cases(tmp_path)
    assert [c["id"] for c in cases] == ["asoca_Normal_1"]
    assert cases[0]["label"].endswith("Normal_1_label.nrrd")


def test_duplicate_and_conflicting_partitions_are_rejected(tmp_path):
    f = tmp_path / "split.csv"
    for rows in ("1,train\n1,test", "imagecas_1,test\n1,train"):
        f.write_text("id,split\n" + rows)
        with pytest.raises(ValueError):
            apply_split([{"id": "imagecas_1"}], f)
    with pytest.raises(ValueError):
        apply_split([{"id": "imagecas_1"}] * 2)


def test_archive_never_extracts_outside_case(tmp_path):
    archive = tmp_path / "cases.tar"
    archive.write_bytes(b"abcd")
    target = tmp_path / "escape.nii"
    with pytest.raises(ValueError):
        with case_folder({"tar": str(archive), "packed": {str(target): [0, 4]}}):
            pass
    assert not target.exists()


def test_cannot_overwrite_packed_dataset_on_restart(tmp_path, monkeypatch):
    c = tmp_path / "c1"
    c.mkdir()
    (c / "meta.json").write_text("{}")
    rows = pack_cases(tmp_path, [{"id": "c1", "dir": str(c), "split": "train"}])
    (tmp_path / "index.json").write_text(json.dumps(rows))
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(sys, "argv", ["preprocess", "--out", str(tmp_path), "--dataset",
                                      "synthetic", "--root", str(raw), "--pack"])
    with pytest.raises((SystemExit, ValueError)):
        preprocess.main()
    assert read_index(tmp_path)[0]["id"] == "c1"


def test_zero_lumen_has_no_flow_estimate():
    from hridaymap.measure.flow_1d import pressure_ratio
    lesion = {"d_min_mm": 0., "d_ref_mm": 4., "end_idx": 4}
    result = pressure_ratio(np.arange(10.), np.full(10, 4.), [lesion])
    assert result["distal"] is None


def test_unknown_voltage_or_incomplete_coverage_cannot_be_marked_reliable():
    from hridaymap.measure.risk import pericoronary_fat
    ct = np.full((64, 40, 40), -75., np.float32)
    s = np.arange(60.)
    points = np.column_stack([s, np.full((60, 2), 20.)])
    tangent = np.tile([1., 0., 0.], (60, 1))
    args = (ct, (1.,)*3, points, tangent, s, np.full(60, 3.))
    assert not pericoronary_fat(*args, 10, 50)["reliable"]
    assert not pericoronary_fat(*args, 40, 80, kvp=120)["reliable"]


def test_short_profile_is_not_serialized_as_nan():
    result = analyse_profile(np.arange(0., 2., .5), np.ones(4))
    assert np.isfinite(result["ref"]).all()
    assert not result["valid"].any() and not result["lesions"]


def test_branch_origin_is_not_an_ostium():
    s = np.arange(0., 60., .5)
    d = 3 * (1 - .6 * np.exp(-.5 * ((s - 3.5) / 1.2)**2))
    lesion = analyse_profile(s, d, start_mm=3.)["lesions"][0]
    assert not lesion["ostial"] and not lesion["graded"]


def test_only_total_narrowing_gets_occlusion_category():
    from hridaymap.measure.stenosis import reported_pct
    assert reported_pct(.99997) == 99.9
    assert reported_pct(1.) == 100.
    assert cadrads(.998)[1] == 4
    assert cadrads2([{"name": "RCA-mid", "max_stenosis_pct": 99.8}], [], 1)[1] == "4A"
    assert cadrads(1.)[1] == 5


def test_invalid_validation_metrics_cannot_pass():
    for dice in (float("nan"), float("inf"), 1.1):
        assert model_checks({"val_dice": dice})[0]["level"] == "hard"


def test_withheld_report_does_not_redisplay_grade_or_marker_values():
    risk = summarise([{"name": "LAD-prox", "max_stenosis_pct": 75.}], [], {}, {}, {})
    withheld = withhold(risk, ["failed quality checks"])
    html = _risk_section(withheld)
    assert "4A" not in html and "Leiden score" not in html
    assert all(m["value"] is None for m in withheld["markers"])
    assert withheld["unverified"]["cadrads"].startswith("4A")


def test_kaggle_bundle_excludes_local_data_and_credentials(tmp_path):
    import runpy
    import shutil
    import zipfile
    from pathlib import Path

    script = tmp_path / "kaggle" / "make_code_zip.py"
    script.parent.mkdir()
    shutil.copyfile(Path(__file__).parents[1] / "kaggle" / script.name, script)
    package = tmp_path / "hridaymap"
    package.mkdir()
    for name in ("__init__.py", "weights.pt", "scan.nii.gz", ".env", "index.json", "case.dcm"):
        (package / name).write_text("fixture")
    runpy.run_path(str(script))
    with zipfile.ZipFile(tmp_path / "hridaymap-code.zip") as z:
        assert z.namelist() == ["hridaymap/__init__.py"]
