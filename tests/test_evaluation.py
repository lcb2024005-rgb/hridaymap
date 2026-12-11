"""Training partitions, measurement provenance, and retry-safe evaluation."""
import csv
import json
import sys

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from hridaymap.seg import infer, train
from hridaymap.seg.model import build_model


def test_resume_key_distinguishes_train_and_validation_membership():
    first = [{"id":"a", "split":"train"}, {"id":"b", "split":"val"}]
    second = [dict(c, split="train") for c in first]
    assert train.data_key(first) != train.data_key(second)


def test_empty_training_set_has_actionable_error(tmp_path, monkeypatch):
    (tmp_path / "index.json").write_text("[]")
    monkeypatch.setattr(sys, "argv", ["train", "--processed", str(tmp_path), "--out", str(tmp_path / "run")])
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code != 0
    assert not (tmp_path / "run/log.csv").exists()


def test_sweeps_resume_by_case_and_keep_output_geometry(tmp_path, monkeypatch):
    d = tmp_path / "case1"
    d.mkdir()
    ct = np.zeros((12, 16, 20), np.float32)
    ct[2:10, 6:10, 3:18] = 1
    image = sitk.GetImageFromArray(ct)
    image.SetOrigin((3, 4, 5))
    for name in ("ct", "aorta", "label"):
        sitk.WriteImage(image, str(d / (name + ".nii.gz")))
    idx = [{"id": "case1", "dir": str(d), "split": "val"}]
    (tmp_path / "index.json").write_text(json.dumps(idx))
    weights = tmp_path / "best.pt"
    torch.save({"arch":"tiny", "model":build_model("tiny").state_dict()}, weights)
    out = tmp_path / "eval"
    args = ["infer", "--processed", str(tmp_path), "--checkpoint", str(weights),
            "--split", "val", "--out", str(out)]
    calls = []

    def predict(model, scan, tta):
        calls.append(1)
        return scan, np.zeros_like(scan)

    monkeypatch.setattr(infer, "predict_probability", predict)
    monkeypatch.setattr(sys, "argv", args)
    infer.main()
    monkeypatch.setattr(sys, "argv", args + ["--resume", "--sweep"])
    infer.main()
    infer.main()
    assert len(calls) == 2
    sweep = out / "sweep_val.csv"
    assert {r["cleanup"] for r in csv.DictReader(sweep.read_text().splitlines())} == {
        name for name, _, _ in infer.SWEEP}
    monkeypatch.setattr(sys, "argv", args + ["--sweep"])
    infer.main()
    assert len(sweep.read_text().splitlines()) == 1 + len(infer.SWEEP)
    assert len((out / "metrics_val.csv").read_text().splitlines()) == 2
    for name in ("prob", "disagreement", "mask"):
        assert sitk.ReadImage(str(out / "case1" / (name + ".nii.gz"))).GetOrigin() == (3, 4, 5)
    monkeypatch.setattr(sys, "argv", args + ["--resume", "--no-tta"])
    with pytest.raises(SystemExit):
        infer.main()


def test_bad_checkpoint_metadata_is_rejected(tmp_path):
    weights = tmp_path / "best.pt"
    torch.save({"arch":"tiny", "model":build_model("tiny").state_dict(), "val_dice":float("nan")}, weights)
    with pytest.raises(ValueError, match="Dice"):
        infer.checkpoint_info(weights)
