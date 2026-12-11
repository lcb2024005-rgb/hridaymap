"""Workstation API: a demo job runs in the background, streams progress, serves results."""
import time

from fastapi.testclient import TestClient


def test_demo_job_end_to_end(tmp_path, monkeypatch):
    import hridaymap.web.app as web
    monkeypatch.setattr(web, "JOBS_DIR", tmp_path)
    client = TestClient(web.app)
    assert "Research prototype" in client.get("/").text
    job_id = client.post("/api/demo", params={"seed": 1, "segmenter": "oracle"}).json()["id"]

    events = []
    with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
        while True:
            e = ws.receive_json()
            events.append(e)
            if e["type"] == "status":
                break
    assert events[-1]["status"] == "done", events[-1]
    done = [e for e in events if e["type"] == "stage" and e["status"] == "done"]
    assert [e["index"] for e in done] == list(range(6))
    assert "worst" not in done[3]["message"]  # segment eligibility is decided later

    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["results"]["arteries"]
    viewer = client.get(f"/api/jobs/{job_id}/file/stage6/viewer.json").json()
    art = viewer["arteries"][0]["name"]
    png = client.get(f"/api/jobs/{job_id}/xsec/{art}/5.png")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    assert client.get(f"/api/jobs/{job_id}/file/stage6/arteries.glb").status_code == 200
    # no escaping the job folder
    assert client.get(f"/api/jobs/{job_id}/file/../../secret.txt").status_code == 404


def test_upload_rejects_wrong_type(tmp_path, monkeypatch):
    import hridaymap.web.app as web
    monkeypatch.setattr(web, "JOBS_DIR", tmp_path)
    client = TestClient(web.app)
    r = client.post("/api/jobs", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
