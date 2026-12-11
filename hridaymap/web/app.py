"""Single-process research workstation. Bind to loopback with one Uvicorn worker."""
import asyncio
import io
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ..config import DISCLAIMER
from ..measure.cpr import xsec_png
from ..pipeline import STAGES, run_pipeline
from .uploads import SUFFIXES, check_grid, check_header

JOBS_DIR = Path(os.environ.get("HRIDAYMAP_JOBS", "runs/web_jobs")).resolve()
CHECKPOINT = os.environ.get("HRIDAYMAP_CHECKPOINT")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 512 * 1024**2
MAX_PENDING = 4
COOKIE = "hridaymap_session"
PUBLIC_FILE = re.compile(
    r"report\.html|stage4/cpr_[a-zA-Z0-9_-]+\.png|"
    r"stage6/(?:viewer\.json|(?:arteries(?:_risk)?|aorta|heart)\.glb)"
)
app = FastAPI(title="HridayMap", description=DISCLAIMER)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
jobs = {}
_lock = threading.Lock()
_worker = ThreadPoolExecutor(max_workers=1)
log = logging.getLogger(__name__)


def _same_origin(connection):
    origin = connection.headers.get("origin")
    scheme = "https" if connection.url.scheme in ("wss", "https") else "http"
    return not origin or origin == f"{scheme}://{connection.headers.get('host')}"


@app.middleware("http")
async def protect(request: Request, call_next):
    if not _same_origin(request):
        return JSONResponse({"detail": "Cross-origin request denied"}, status_code=403)
    if request.method == "POST" and request.url.path.rstrip("/") == "/api/jobs":
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or "transfer-encoding" in request.headers:
            return JSONResponse({"detail": "Content-Length required"}, status_code=411)
        if int(length) > MAX_UPLOAD_BYTES + 65536:
            return JSONResponse({"detail": "Upload too large"}, status_code=413)
    token = request.cookies.get(COOKIE)
    request.state.owner = token if token and re.fullmatch(r"[0-9a-f]{64}", token) else secrets.token_hex(32)
    response = await call_next(request)
    if token != request.state.owner and (request.url.path == "/" or request.method == "POST"):
        response.set_cookie(COOKIE, request.state.owner, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https")
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; connect-src 'self' blob:; frame-ancestors 'none'; "
        "object-src 'none'; base-uri 'none'; form-action 'self'"
    )
    return response


def _new_job(kind, label, owner):
    job_id = uuid.uuid4().hex
    folder = JOBS_DIR / job_id
    with _lock:
        if sum(j["status"] in ("queued", "running") for j in jobs.values()) >= MAX_PENDING:
            raise HTTPException(429, "Analysis queue full. Try again after a job finishes.")
        folder.mkdir(parents=True)
        job = {"id": job_id, "owner": owner, "kind": kind, "label": label, "status": "queued",
               "events": [], "dir": folder, "created": time.monotonic(), "error": None}
        jobs[job_id] = job
        return job


def _emit(job, event):
    with _lock:
        job["events"].append(dict(event, t=round(time.monotonic() - job["created"], 2)))


def _run(job, fn):
    with _lock:
        job["status"] = "running"
    try:
        fn(lambda e: _emit(job, e))
        with _lock:
            job["status"] = "done"
    except Exception as exc:
        # Libraries often include local paths, image metadata or command arguments in exceptions.
        log.error("Analysis %s failed (%s)", job["id"], type(exc).__name__)
        message = "Analysis failed. Check the image, masks and server configuration."
        with _lock:
            job["error"] = message
            job["events"].append({"type": "error", "message": message,
                                  "t": round(time.monotonic() - job["created"], 2)})
            job["status"] = "failed"


def _discard(job):
    with _lock:
        jobs.pop(job["id"], None)
    shutil.rmtree(job["dir"], ignore_errors=True)


def _submit(job, work):
    try:
        _worker.submit(_run, job, work)
    except Exception:
        _discard(job)
        raise HTTPException(503, "Analysis worker unavailable") from None
    return {"id": job["id"]}


def _job(job_id, owner, *, completed=False):
    with _lock:
        job = jobs.get(job_id)
        if not job or job["owner"] != owner or (completed and job["status"] != "done"):
            raise HTTPException(404, "unknown job")
        return job


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    from ..data.masks import totalsegmentator_available
    return {"disclaimer": DISCLAIMER, "stages": STAGES, "checkpoint": bool(CHECKPOINT),
            "totalsegmentator": totalsegmentator_available(), "max_upload_bytes": MAX_UPLOAD_BYTES}


@app.post("/api/demo")
def start_demo(request: Request, seed: int = 0, rotate: bool = False, segmenter: str = "baseline",
               gap: bool = True, inflamed: bool = True):
    if seed < 0 or seed > 2**32 - 1:
        raise HTTPException(400, "Invalid seed")
    if segmenter not in ("baseline", "oracle", "unet"):
        raise HTTPException(400, "segmenter must be baseline, oracle or unet")
    if segmenter == "unet" and not CHECKPOINT:
        raise HTTPException(400, "No trained checkpoint configured")
    job = _new_job("demo", f"Synthetic heart #{seed}{' (rotated)' if rotate else ''}", request.state.owner)

    def work(progress):
        from ..phantom.synthetic_ct import generate
        progress({"type": "info", "message": "Generating synthetic CT"})
        case = generate(seed, rotation="random" if rotate else None, gap=gap, inflamed=inflamed)
        ckpt = {"baseline": None, "oracle": "oracle", "unet": CHECKPOINT}[segmenter]
        run_pipeline(job["dir"], case=case, checkpoint=ckpt, progress=progress,
                     case_id=f"synthetic-{seed}", save_volumes=False)
    return _submit(job, work)


@app.post("/api/jobs")
def upload(request: Request, file: UploadFile = File(...)):
    suffix = next((s for s in SUFFIXES if (file.filename or "").lower().endswith(s)), None)
    if not suffix:
        raise HTTPException(400, f"Upload one of {', '.join(SUFFIXES)}")
    if file.size is None or file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Upload too large")
    check_header(file.file, suffix)
    from ..data.masks import totalsegmentator_available
    if not totalsegmentator_available():
        raise HTTPException(503, "Real uploads require TotalSegmentator on the server.")
    job = _new_job("upload", "Uploaded scan", request.state.owner)
    dst = job["dir"] / ("scan" + suffix)
    try:
        with dst.open("xb") as f:
            shutil.copyfileobj(file.file, f)
        check_grid(dst, suffix)
    except Exception:
        _discard(job)
        raise

    def work(progress):
        try:
            run_pipeline(job["dir"], input_path=dst, checkpoint=CHECKPOINT, progress=progress,
                         case_id=job["id"], save_volumes=False)
        finally:
            dst.unlink(missing_ok=True)
    return _submit(job, work)


@app.get("/api/jobs")
def list_jobs(request: Request):
    with _lock:
        return [{k: j[k] for k in ("id", "label", "status")} for j in jobs.values()
                if j["owner"] == request.state.owner]


@app.get("/api/jobs/{job_id}")
def job_status(request: Request, job_id: str):
    job = _job(job_id, request.state.owner)
    with _lock:
        out = {k: job[k] for k in ("id", "kind", "label", "status", "error")}
        out["events"] = list(job["events"])
    if out["status"] == "done":
        out["results"] = json.loads((job["dir"] / "results.json").read_text())
    return out


@app.get("/api/jobs/{job_id}/file/{path:path}")
def job_file(request: Request, job_id: str, path: str):
    root = _job(job_id, request.state.owner, completed=True)["dir"].resolve()
    if not PUBLIC_FILE.fullmatch(path):
        raise HTTPException(404, "no such file")
    target = (root / path).resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(404, "no such file")
    return FileResponse(target)


@app.get("/api/jobs/{job_id}/xsec/{artery}/{index}.png")
def cross_section(request: Request, job_id: str, artery: str, index: int):
    root = _job(job_id, request.state.owner, completed=True)["dir"].resolve()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", artery):
        raise HTTPException(404, "no such artery")
    f = (root / "stage4" / f"xsec_{artery}.npy").resolve()
    if root not in f.parents or not f.is_file():
        raise HTTPException(404, "no such artery")
    stack = np.load(f, mmap_mode="r", allow_pickle=False)
    if not 0 <= index < len(stack):
        raise HTTPException(404, "no such cross-section")
    buf = io.BytesIO()
    xsec_png(stack, index, scale=3).save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.websocket("/ws/jobs/{job_id}")
async def job_ws(ws: WebSocket, job_id: str):
    if not _same_origin(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        job = _job(job_id, ws.cookies.get(COOKIE))
    except HTTPException:
        await ws.send_json({"type": "error", "message": "unknown job"})
        await ws.close()
        return
    sent = 0
    try:
        while True:
            with _lock:
                new = job["events"][sent:]
                status, error = job["status"], job["error"]
            for event in new:
                await ws.send_json(event)
            sent += len(new)
            if status in ("done", "failed"):
                await ws.send_json({"type": "status", "status": status, "error": error})
                await ws.close()
                return
            await asyncio.sleep(0.2)
    except WebSocketDisconnect:
        return
