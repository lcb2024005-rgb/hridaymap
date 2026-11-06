"""Running in sessions (Kaggle) must not change the result: a stopped and resumed training run
matches an unbroken one exactly, and preprocessing in parts gives the same cases."""
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from hridaymap.config import Config
from hridaymap.data import preprocess as prep
from hridaymap.data.datasets import apply_split, read_index
from hridaymap.data.io import load_volume, save_volume
from hridaymap.data.masks import load_masks
from hridaymap.data.packed import case_folder, pack_cases
from hridaymap.seg import infer
from hridaymap.seg.model import build_model
from hridaymap.seg.train import cache_rate_for, evenly_spaced, load_index, transforms


def _case(folder, cid, split, seed):
    rng = np.random.default_rng(seed)
    ct = rng.normal(-50, 30, (56, 56, 56)).astype(np.float32)
    label = np.zeros(ct.shape, np.uint8)
    y, z = rng.integers(10, 40, 2)
    label[:, y:y + 6, z:z + 6] = 1
    ct[label > 0] += 450
    d = folder / cid
    save_volume(d / "ct.nii.gz", ct, (0.5,) * 3)
    save_volume(d / "label.nii.gz", label, (0.5,) * 3)
    save_volume(d / "heart.nii.gz", np.ones(ct.shape, bool), (0.5,) * 3)
    save_volume(d / "aorta.nii.gz", np.ones(ct.shape, bool), (0.5,) * 3)
    return {"id": cid, "split": split, "dir": str(d)}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cases")
    index = [_case(folder, f"c{i}", "val" if i >= 4 else "train", i) for i in range(5)]
    (folder / "index.json").write_text(json.dumps(index))
    return folder


def _train(data, out, *extra, check=True):
    cmd = [sys.executable, "-m", "hridaymap.seg.train", "--processed", str(data), "--out", str(out),
           "--arch", "tiny", "--patch", "32", "--batch-size", "1", "--epochs", "4", "--val-every", "2",
           "--workers", "1", "--device", "cpu", "--seed", "7", *extra]
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def _log(path):
    return path.read_text().splitlines()[1:]


def test_stopped_and_resumed_run_matches_an_unbroken_run(data, tmp_path):
    _train(data, tmp_path / "whole")
    # a tiny limit stops after the first epoch; the next session goes to a new folder, as on Kaggle
    r = _train(data, tmp_path / "s1", "--time-limit-hours", "0.000001")
    assert "time limit: stopped after epoch 1" in r.stdout
    _train(data, tmp_path / "s2", "--resume", str(tmp_path / "s1" / "last.pt"), "--time-limit-hours", "0.000001")
    _train(data, tmp_path / "s3", "--resume", str(tmp_path / "s2" / "last.pt"))

    a = torch.load(tmp_path / "whole" / "last.pt", weights_only=False)
    b = torch.load(tmp_path / "s3" / "last.pt", weights_only=False)
    assert a["epoch"] == b["epoch"] == 4 and a["step"] == b["step"]
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert a["best"] == b["best"]

    whole, parts = _log(tmp_path / "whole" / "log.csv"), _log(tmp_path / "s3" / "log.csv")
    assert [r.split(",")[:4] for r in whole] == [r.split(",")[:4] for r in parts]
    assert (tmp_path / "s3" / "best.pt").exists()


def test_resume_refuses_a_different_experiment(data, tmp_path):
    _train(data, tmp_path / "s1", "--time-limit-hours", "0.000001")
    last = str(tmp_path / "s1" / "last.pt")
    r = _train(data, tmp_path / "s2", "--resume", last, "--lr", "0.001", check=False)
    assert r.returncode != 0 and "settings changed" in r.stderr
    # one preprocessed folder forgotten: fewer cases must not pass silently
    smaller = tmp_path / "smaller"
    smaller.mkdir()
    index = json.loads((data / "index.json").read_text())[1:]
    (smaller / "index.json").write_text(json.dumps(index))
    r = _train(smaller, tmp_path / "s3", "--resume", last, check=False)
    assert r.returncode != 0 and "differ from" in r.stderr


def test_killed_session_keeps_only_checkpointed_log_rows(data, tmp_path):
    _train(data, tmp_path / "s1", "--time-limit-hours", "0.000001")
    log = tmp_path / "s1" / "log.csv"
    log.write_text(log.read_text() + "2,99,0.5,nan,1.0\n")     # row written, checkpoint was not
    _train(data, tmp_path / "s1", "--resume", str(tmp_path / "s1" / "last.pt"), "--time-limit-hours", "0.000001")
    assert [r.split(",")[0] for r in _log(log)] == ["1", "2"] and "99" not in log.read_text()


def test_read_index_finds_moved_and_split_folders(data, tmp_path):
    index = json.loads((data / "index.json").read_text())
    for name, part in (("a", index[:3]), ("b", index[3:])):
        (tmp_path / name).mkdir()
        for c in part:
            (tmp_path / name / c["id"]).mkdir()
        (tmp_path / name / "index.json").write_text(json.dumps(part))
    cases = read_index([tmp_path / "a", tmp_path / "b"])
    assert len(cases) == 5
    assert Path(cases[0]["dir"]) == tmp_path / "a" / "c0"      # not the stale path in index.json
    assert [c["id"] for c in read_index([tmp_path / "a", tmp_path / "b"], "val")] == ["c4"]
    with pytest.raises(ValueError, match="more than one folder"):
        read_index([tmp_path / "a", tmp_path / "a"])


def test_cache_budget_and_validation_subset(data):
    items = [{"image": str(data / f"c{i}" / "ct.nii.gz")} for i in range(5)]
    assert cache_rate_for(items, 1000) == 1.0                  # everything fits
    one_case_gb = 56 ** 3 * 8 / 1e9
    assert cache_rate_for(items, one_case_gb) == pytest.approx(0.2)
    assert evenly_spaced(list(range(10)), 0) == list(range(10))
    assert evenly_spaced(list(range(10)), 3) == [0, 4, 9]


def _preprocess(root, out, *extra):
    cmd = [sys.executable, "-m", "hridaymap.data.preprocess", "--dataset", "synthetic", "--root", str(root),
           "--out", str(out), "--no-chambers", *extra]
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def test_preprocessing_in_parts_covers_every_case_once(data, tmp_path):
    _preprocess(data, tmp_path / "p1", "--max-gb", "0.0000001", "--ct-int16")   # stops after one case
    first = json.loads((tmp_path / "p1" / "status.json").read_text())
    assert first["total"] == 5 and first["done_here"] == 1 and first["stopped"] == "size limit"
    _preprocess(data, tmp_path / "p2", "--done-from", str(tmp_path / "p1"), "--ct-int16")
    assert len(read_index([tmp_path / "p1", tmp_path / "p2"])) == 5

    original, _, _ = load_volume(data / "c0" / "ct.nii.gz")
    stored, _, _ = load_volume(tmp_path / "p1" / "c0" / "ct.nii.gz")
    assert np.abs(stored - original).max() <= 0.5 + 1e-3       # far below scanner noise
    assert json.loads((tmp_path / "p2" / "status.json").read_text())["stopped"] is None


def test_preprocessing_stops_when_every_scan_fails(data, tmp_path):
    # a broken setup, here a missing heart mask, must not look like a finished run
    root = tmp_path / "root"
    for i in range(4):
        d = root / f"c{i}"
        d.mkdir(parents=True)
        for name in ("ct", "label", "aorta"):
            (d / f"{name}.nii.gz").write_bytes((data / f"c{i}" / f"{name}.nii.gz").read_bytes())
    cmd = [sys.executable, "-m", "hridaymap.data.preprocess", "--dataset", "synthetic", "--root", str(root),
           "--out", str(tmp_path / "p"), "--no-chambers"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "failed in a row" in r.stderr
    status = json.loads((tmp_path / "p" / "status.json").read_text())
    assert status["stopped"] == "repeated failures" and len(status["failed"]) == 3


def _asymmetric_scan(folder):
    ct = np.full((70, 60, 50), -100, np.int16)
    ct[10:20, 30:40, 5:45] = 1000
    label = (ct > 0).astype(np.uint8)
    for name, arr in (("ct", ct), ("label", label)):
        nib.save(nib.Nifti1Image(arr, np.diag([.4, .4, .4, 1])), folder / f"{name}.nii.gz")
    return ct


def test_network_sees_scans_the_same_way_in_training_and_inference(tmp_path, monkeypatch):
    """Regression: training gave the network [x, y, z] and inference gave it [z, y, x]."""
    _asymmetric_scan(tmp_path)
    item = {"image": str(tmp_path / "ct.nii.gz"), "label": str(tmp_path / "label.nii.gz")}
    trained_on = transforms((32,) * 3, False)(item)["image"].numpy()[0]
    seen = {}

    def fake_window(x, patch, batch, model, overlap, mode):
        seen.setdefault("x", x[0, 0].numpy().copy())
        return torch.cat([-10 * x, 10 * (x - 0.5)], 1)

    monkeypatch.setattr(infer, "sliding_window_inference", fake_window)
    ct = load_volume(tmp_path / "ct.nii.gz")[0]
    prob, _ = infer.predict_probability(build_model("tiny"), ct, Config(patch_size=(32, 32, 32)), tta=True)
    assert np.allclose(seen["x"], trained_on, atol=1e-5)
    assert prob.shape == ct.shape and np.array_equal(prob > 0.5, ct > 0)    # answer comes back aligned


def test_packed_cases_load_exactly_like_plain_files(data, tmp_path):
    index = json.loads((data / "index.json").read_text())
    folder = tmp_path / "out"
    for c in index:
        (folder / c["id"]).mkdir(parents=True)
        for f in (data / c["id"]).iterdir():
            (folder / c["id"] / f.name).write_bytes(f.read_bytes())
    packed = pack_cases(folder, [{"id": c["id"], "split": c["split"], "dir": c["dir"]} for c in index])
    (folder / "index.json").write_text(json.dumps(packed))
    assert sorted(p.name for p in folder.iterdir()) == ["cases.tar", "index.json"]

    plain_items, packed_items = load_index(data, "train"), load_index(folder, "train")
    plain, unpacked = transforms((32,) * 3, False), transforms((32,) * 3, False, packed=True)
    for a, b in zip(plain_items, packed_items):
        x, y = plain(a), unpacked(b)
        assert np.array_equal(np.asarray(x["image"]), np.asarray(y["image"]))
        assert np.array_equal(np.asarray(x["label"]), np.asarray(y["label"]))
    assert cache_rate_for(packed_items, 1000) == 1.0
    assert cache_rate_for(packed_items, 56 ** 3 * 8 / 1e9) == pytest.approx(0.25)
    with case_folder(read_index(folder)[0]) as d:
        assert np.array_equal(load_volume(d / "ct.nii.gz")[0], load_volume(data / "c0" / "ct.nii.gz")[0])


def test_official_split_must_list_every_case(tmp_path):
    f = tmp_path / "split.csv"
    f.write_text("id,split\n1,training\n2,Validation\n3,test\n")
    cases = [{"id": f"imagecas_{i}"} for i in (1, 2, 3)]
    assert [c["split"] for c in apply_split(cases, f)] == ["train", "val", "test"]
    with pytest.raises(ValueError, match="imagecas_4"):      # unlisted must not join training
        apply_split(cases + [{"id": "imagecas_4"}], f)


def test_totalsegmentator_gets_the_real_orientation(tmp_path, monkeypatch):
    affine = np.diag([-.4, -.4, .4, 1])
    arr = np.zeros((40, 40, 40), np.int16)
    nib.save(nib.Nifti1Image(arr, affine), tmp_path / "scan.nii.gz")
    seen = {}

    def fake_ts(image, out, chambers=True):
        import SimpleITK as sitk
        seen["direction"] = sitk.ReadImage(str(image)).GetDirection()
        m = np.ones((40, 40, 40), bool)
        save_volume(out / "total" / "heart.nii.gz", m, (.4, .4, .4))
        save_volume(out / "total" / "aorta.nii.gz", m, (.4, .4, .4))

    monkeypatch.setattr(prep, "totalsegmentator_available", lambda: True)
    monkeypatch.setattr(prep, "run_totalsegmentator", fake_ts)
    prep.preprocess_case(tmp_path / "scan.nii.gz", chambers=False)
    original = __import__("SimpleITK").ReadImage(str(tmp_path / "scan.nii.gz")).GetDirection()
    assert seen["direction"] == pytest.approx(original)
    with pytest.raises(RuntimeError, match="chamber masks missing"):
        prep.preprocess_case(tmp_path / "scan.nii.gz", require_chambers=True)


def test_heart_and_aorta_come_from_the_total_task(tmp_path):
    a, b = np.zeros((9, 9, 9), bool), np.ones((9, 9, 9), bool)
    save_volume(tmp_path / "chambers" / "aorta.nii.gz", a, (1, 1, 1))
    save_volume(tmp_path / "total" / "aorta.nii.gz", b, (1, 1, 1))
    assert load_masks(tmp_path)["aorta"].all()


def test_scoring_continues_after_a_stopped_session(data, tmp_path):
    ckpt = tmp_path / "m.pt"
    torch.save({"model": build_model("tiny").state_dict(), "arch": "tiny"}, ckpt)
    index = [dict(c, split="test") for c in json.loads((data / "index.json").read_text())[:2]]
    root = tmp_path / "two"
    root.mkdir()
    (root / "index.json").write_text(json.dumps(index))
    cmd = [sys.executable, "-m", "hridaymap.seg.infer", "--checkpoint", str(ckpt), "--processed", str(root),
           "--out", str(tmp_path / "e"), "--no-tta", "--save-cases", "1"]
    r = subprocess.run(cmd + ["--time-limit-hours", "0.0000001"], check=True, capture_output=True, text=True)
    assert "1 of 2 cases scored" in r.stdout
    subprocess.run(cmd + ["--resume"], check=True, capture_output=True)
    lines = (tmp_path / "e" / "metrics_test.csv").read_text().splitlines()
    assert len(lines) == 3 and {ln.split(",")[0] for ln in lines[1:]} == {"c0", "c1"}
    assert (tmp_path / "e" / "c0" / "prob.nii.gz").exists()
    assert not (tmp_path / "e" / "c1").exists()
