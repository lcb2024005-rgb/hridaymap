"""Workstation backend: upload starts a background job; stage-by-stage progress streams to
the browser over a WebSocket. A simple in-process worker is enough for a demo.

    uvicorn hridaymap.web.app:app --port 8000
    (optional) set HRIDAYMAP_CHECKPOINT=runs/unet/best.pt to use a trained U-Net
"""
import asyncio
import io
import json
import os
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from ..config import DISCLAIMER
from ..measure.cpr import xsec_png
from ..pipeline import STAGES, run_pipeline

JOBS_DIR = Path(os.environ.get("HRIDAYMAP_JOBS", "runs/web_jobs")).resolve()
CHECKPOINT = os.environ.get("HRIDAYMAP_CHECKPOINT")
STATIC = Path(__file__).parent / "static"
UPLOAD_SUFFIXES = (".nii", ".nii.gz", ".mha", ".mhd", ".nrrd")

app = FastAPI(title="HridayMap", description=DISCLAIMER)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
jobs = {}
_lock = threading.Lock()
_worker = ThreadPoolExecutor(max_workers=1)


def _new_job(kind, label):
    job_id = uuid.uuid4().hex[:10]
    d = JOBS_DIR / job_id
    d.mkdir(parents=True, exist_ok=True)
    with _lock:
        jobs[job_id] = {"id": job_id, "kind": kind, "label": label, "status": "queued",
                        "events": [], "dir": d, "created": time.time(), "error": None}
    return jobs[job_id]


def _emit(job, event):
    with _lock:
        job["events"].append(dict(event, t=round(time.time() - job["created"], 2)))


def _run(job, fn):
    job["status"] = "running"
    try:
        fn(lambda e: _emit(job, e))
        job["status"] = "done"
    except Exception as exc:  # report, never crash the server
        traceback.print_exc()
        job["status"] = "failed"
        job["error"] = f"{type(exc).__name__}: {exc}"
        _emit(job, {"type": "error", "message": job["error"]})


def _public(job):
    out = {k: job[k] for k in ("id", "kind", "label", "status", "error", "events")}
    res = job["dir"] / "results.json"
    if job["status"] == "done" and res.exists():
        out["results"] = json.loads(res.read_text())
    return out


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    from ..data.masks import totalsegmentator_available
    return {"disclaimer": DISCLAIMER, "stages": STAGES, "checkpoint": bool(CHECKPOINT),
            "totalsegmentator": totalsegmentator_available()}


@app.post("/api/demo")
def start_demo(seed: int = 0, rotate: bool = False, segmenter: str = "baseline", gap: bool = True,
               inflamed: bool = True):
    if segmenter not in ("baseline", "oracle", "unet"):
        raise HTTPException(400, "segmenter must be baseline, oracle or unet")
    if segmenter == "unet" and not CHECKPOINT:
        raise HTTPException(400, "no trained checkpoint configured (HRIDAYMAP_CHECKPOINT)")
    job = _new_job("demo", f"Synthetic heart #{seed}{' (rotated)' if rotate else ''}")

    def work(progress):
        from ..phantom.synthetic_ct import generate
        progress({"type": "info", "message": "Generating synthetic CT"})
        case = generate(seed, rotation="random" if rotate else None, gap=gap, inflamed=inflamed)
        ckpt = {"baseline": None, "oracle": "oracle", "unet": CHECKPOINT}[segmenter]
        run_pipeline(job["dir"], case=case, checkpoint=ckpt, progress=progress,
                     case_id=f"synthetic-{seed}")
    _worker.submit(_run, job, work)
    return {"id": job["id"]}


@app.post("/api/jobs")
def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "scan").name
    if not name.lower().endswith(UPLOAD_SUFFIXES):
        raise HTTPException(400, f"upload one of {', '.join(UPLOAD_SUFFIXES)}")
    job = _new_job("upload", name)
    dst = job["dir"] / name
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)

    def work(progress):
        run_pipeline(job["dir"], input_path=dst, checkpoint=CHECKPOINT, progress=progress,
                     case_id=name)
    _worker.submit(_run, job, work)
    return {"id": job["id"]}


def _job(job_id):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return job


@app.get("/api/jobs")
def list_jobs():
    return [{k: j[k] for k in ("id", "label", "status")} for j in jobs.values()]


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return _public(_job(job_id))


@app.get("/api/jobs/{job_id}/file/{path:path}")
def job_file(job_id: str, path: str):
    root = _job(job_id)["dir"].resolve()
    target = (root / path).resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(404, "no such file")
    return FileResponse(target)


@app.get("/api/jobs/{job_id}/xsec/{artery}/{index}.png")
def cross_section(job_id: str, artery: str, index: int):
    root = _job(job_id)["dir"]
    f = (root / "stage4" / f"xsec_{artery}.npy").resolve()
    if root.resolve() not in f.parents or not f.exists():
        raise HTTPException(404, "no such artery")
    stack = np.load(f, mmap_mode="r")
    buf = io.BytesIO()
    xsec_png(np.asarray(stack[int(np.clip(index, 0, len(stack) - 1))])[None], 0, scale=3).save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.websocket("/ws/jobs/{job_id}")
async def job_ws(ws: WebSocket, job_id: str):
    await ws.accept()
    job = jobs.get(job_id)
    if job is None:
        await ws.send_json({"type": "error", "message": "unknown job"})
        await ws.close()
        return
    sent = 0
    try:
        while True:
            with _lock:
                new = job["events"][sent:]
            for e in new:
                await ws.send_json(e)
            sent += len(new)
            if job["status"] in ("done", "failed") and sent >= len(job["events"]):
                await ws.send_json({"type": "status", "status": job["status"], "error": job["error"]})
                break
            await asyncio.sleep(0.2)
    except WebSocketDisconnect:
        return
    await ws.close()
