"""Exercise the workstation over HTTP, with isolated jobs and no real scans."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import hridaymap.web.app as web


@pytest.fixture
def clients(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(web, "jobs", {})
    # Stop before the expensive CT pipeline. Tests control the completion boundary.
    monkeypatch.setattr(web._worker, "submit", lambda *args: None)
    return TestClient(web.app), TestClient(web.app)


def create(client):
    return client.post("/api/demo").json()["id"]


def test_only_owner_can_list_watch_or_fetch_job(clients):
    owner, other = clients
    job_id = create(owner)
    job = web.jobs[job_id]
    job["status"] = "done"
    (job["dir"] / "report.html").write_text("demo")
    assert owner.get("/api/jobs").json()[0]["id"] == job_id
    assert other.get("/api/jobs").json() == []
    for path in ("", "/file/report.html", "/xsec/LAD/0.png"):
        assert other.get(f"/api/jobs/{job_id}{path}").status_code == 404
    with other.websocket_connect(f"/ws/jobs/{job_id}") as ws:
        assert ws.receive_json()["type"] == "error"
    assert owner.get(f"/api/jobs/{job_id}/file/report.html").text == "demo"


def test_raw_inputs_and_partial_outputs_are_never_public(clients):
    owner, _ = clients
    jid = create(owner)
    job = web.jobs[jid]
    base = f"/api/jobs/{jid}/file/"
    for name in ("scan.nii", "stage1/ct.nii.gz", "stage4/xsec_LAD.npy", "stage6/foo.html", "report.html"):
        file = job["dir"] / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(b"private")
        assert owner.get(base + name).status_code == 404
    job["status"] = "done"
    for name in ("scan.nii", "stage1/ct.nii.gz", "stage4/xsec_LAD.npy", "stage6/foo.html",
                 "stage4/..%5Cscan.nii", "stage6/..%2Fscan.nii"):
        assert owner.get(base + name).status_code == 404
    response = owner.get(base + "report.html")
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]


def test_cross_origin_requests_cannot_start_jobs(clients):
    owner, _ = clients
    assert owner.post("/api/demo", headers={"origin": "https://other.example"}).status_code == 403
    assert not web.jobs


@pytest.mark.parametrize("name,body", [
    ("scan.mhd", b"ElementDataFile = outside.raw\n"),
    ("scan.mha", b"ObjectType = Image\nElementDataFile = outside.raw\n"),
    ("scan.nrrd", b"NRRD0005\ndata file: outside.raw\n\n"),
    ("scan.nii", b"ObjectType = Image\nElementDataFile = outside.raw\n"),
    ("scan.nii.gz", b""),
])
def test_reject_detached_or_invalid_uploads_before_queueing(clients, name, body):
    owner, _ = clients
    response = owner.post("/api/jobs", files={"file": (name, body)})
    assert response.status_code in (400, 415, 422)
    assert not web.jobs


@pytest.mark.parametrize("suffix", [".nii.gz", ".nii", ".mha", ".nrrd"])
def test_upload_has_opaque_name_and_lifetime_limit(clients, tmp_path, monkeypatch, suffix):
    from hridaymap.data.io import save_volume
    monkeypatch.setattr("hridaymap.data.masks.totalsegmentator_available", lambda: True)
    f = tmp_path / f"original{suffix}"
    save_volume(f, np.ones((12,) * 3, np.float32), (0.4,) * 3)
    owner, _ = clients
    files = {"file": (f"personal-name{suffix}", f.read_bytes())}
    r = owner.post("/api/jobs", files=files)
    assert r.status_code == 200
    job = web.jobs[r.json()["id"]]
    assert "personal-name" not in owner.get("/api/jobs").text
    assert "personal-name" not in str(list(job["dir"].iterdir()))
    monkeypatch.setattr(web, "MAX_UPLOAD_BYTES", 16, raising=False)
    assert owner.post("/api/jobs", files=files).status_code == 413
    assert len(web.jobs) == 1


def test_job_capacity_does_not_grow_without_bound(clients, monkeypatch):
    monkeypatch.setattr(web, "MAX_PENDING", 1, raising=False)
    owner, _ = clients
    jid = create(owner)
    assert owner.post("/api/demo").status_code == 429
    web.jobs[jid]["status"] = "failed"
    assert owner.post("/api/demo").status_code == 200


def test_failure_hides_internal_paths_and_replays_one_terminal_state(clients):
    owner, _ = clients
    jid = create(owner)

    def broken(progress):
        progress({"type": "stage", "index": 0, "status": "running"})
        raise RuntimeError("C:/sensitive/scan.nii")

    web._run(web.jobs[jid], broken)
    status = owner.get(f"/api/jobs/{jid}")
    assert "sensitive" not in status.text
    with owner.websocket_connect(f"/ws/jobs/{jid}") as ws:
        events = [ws.receive_json() for _ in range(3)]
    assert [e["type"] for e in events] == ["stage", "error", "status"]
    assert events[-1]["status"] == "failed" and events[-1]["error"]
    assert "sensitive" not in json.dumps(events)


def test_missing_mask_tool_does_not_accept_a_scan(clients, tmp_path, monkeypatch):
    from hridaymap.data.io import save_volume
    monkeypatch.setattr("hridaymap.data.masks.totalsegmentator_available", lambda: False)
    f = tmp_path / "scan.nii"
    save_volume(f, np.ones((12,) * 3, np.float32), (0.4,) * 3)
    owner, _ = clients
    r = owner.post("/api/jobs", files={"file": (f.name, f.read_bytes())})
    assert r.status_code == 503 and "TotalSegmentator" in r.json()["detail"]
    assert not web.jobs
