"""Loopback-only FastAPI server. Local jobs use isolated, single-use folders."""

import json
import shutil
import subprocess as sp
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import cv2 as cv
import numpy as np
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .api_settings import router as settings_router
from .media import ALTO, HERE, MODEL, metadata

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(settings_router)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
RUNS = HERE / ".runs"
RUNS.mkdir(exist_ok=True)
pool = ThreadPoolExecutor(max_workers=1)
jobs = {}
lock = Lock()
FILES = {
    "original": "motion_original",
    "result": "motion_adfusion_output",
    "tracking": "motion_tracking_preview",
    "mask": "motion_segmentation_preview",
}


@app.middleware("http")
async def local(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and origin != f"http://{request.headers.get('host')}":
        return JSONResponse({"detail": "Local access only"}, 403)
    return await call_next(request)


def find(key):
    if key not in jobs:
        raise HTTPException(404, "This test expired. Upload the clip again.")
    return jobs[key]


def worker(key):
    folder = RUNS / key
    job = jobs[key]
    if job.get("mode") == "agent":
        from .agent_host import supervise

        try:
            supervise(job, folder)
        except Exception:
            job.update(
                state="failed",
                reason="Autonomous worker interrupted. No export released.",
            )
        return
    job.update(
        state="running", started=time.monotonic(), stage="Starting the local engine"
    )
    try:
        with (
            (folder / "process.log").open("w") as log,
            sp.Popen(
                [sys.executable, "-u", "-m", "playground.worker", str(folder)],
                cwd=HERE.parent,
                stdout=sp.PIPE,
                stderr=log,
                text=True,
            ) as proc,
        ):
            last = {}
            for line in proc.stdout:
                if line.startswith("EVENT "):
                    record = json.loads(line[6:])
                    if "state" in record:
                        last = record
                    else:
                        job.update(record)
                else:
                    log.write(line)
            if proc.wait() or not last:
                raise RuntimeError("Worker failed")
        if (folder / "surface.json").exists():
            last["surface"] = json.loads((folder / "surface.json").read_text())
        if (folder / "geometry.json").exists():
            last["geometry"] = json.loads((folder / "geometry.json").read_text())
        last["engine_stage"] = job.get("stage")
        from .direction import evaluate

        def progress(label):
            job.update(stage=label, current=0, total=0)

        summary = evaluate(
            folder,
            last,
            job["mode"] == "luna",
            progress,
            job.get("paid", False),
            job.get("cap", 0),
        )
        last.update(
            direction=summary,
            seconds=time.monotonic() - job["started"],
            stage=last["engine_stage"],
        )
        (folder / "report.json").write_text(
            json.dumps(dict(**last, meta=job["meta"], mode=job["mode"]), indent=2)
        )
        job.update(last)
    except (
        OSError,
        RuntimeError,
        ValueError,
        sp.SubprocessError,
        ImportError,
        KeyError,
    ):
        job.update(
            state="failed",
            reason="The local engine could not finish. Check disk space, model files and stream integrity.",
            seconds=time.monotonic() - job["started"],
        )
        for name in ("surface", "geometry"):
            path = folder / (name + ".json")
            if path.exists():
                try:
                    job[name] = json.loads(path.read_bytes())
                except (OSError, ValueError):
                    pass
        (folder / "report.json").write_text(
            json.dumps({k: v for k, v in job.items() if k != "started"}, indent=2)
        )


@app.post("/api/clips")
def upload(video: UploadFile):
    if not (video.filename or "").lower().endswith(".mp4"):
        raise HTTPException(422, "Choose an MP4 video.")
    key = uuid.uuid4().hex
    folder = RUNS / key
    folder.mkdir()
    path = folder / "motion_original.mp4"
    try:
        with path.open("wb") as stream:
            shutil.copyfileobj(video.file, stream)
        meta = metadata(path, prepare_upload=True)
        (folder / "source.json").write_text(json.dumps(meta))
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(
            422,
            str(exc)
            if isinstance(exc, ValueError)
            else "Unable to store or inspect the video.",
        ) from exc
    jobs[key] = {"state": "ready", "key": key, "meta": meta}
    return jobs[key]


@app.post("/api/clips/{key}/generate")
def generate(
    request: Request,
    key: str,
    art: UploadFile | None = None,
    mode: str = Form("stable"),
    consent: bool = Form(False),
    paid: bool = Form(False),
    spatial: bool = Form(False),
    cap: float = Form(0.5, gt=0, le=100),
    limit: int = Form(10, ge=5, le=16),
):
    if mode not in ("stable", "luna", "agent"):
        raise HTTPException(422, "Choose a wall engine.")
    if mode != "stable" and not consent:
        raise HTTPException(
            422,
            "Confirm permission to send stills to the selected provider for this clip.",
        )
    paid = paid and mode != "stable"
    if paid and (
        request.headers.get("origin") != "http://" + request.headers.get("host", "")
        or request.headers.get("x-adfusion-generate") != "1"
    ):
        raise HTTPException(403, "Paid generation requires a local Playground request.")
    with lock:
        job = find(key)
        if job["state"] != "ready":
            raise HTTPException(409, "This clip has already been submitted.")
        if not MODEL.exists():
            raise HTTPException(503, "Missing local PPHumanSeg model.")
        if art:
            blob = art.file.read()
            if not blob.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8")):
                raise HTTPException(422, "Artwork must be a PNG or JPEG.")
            img = cv.imdecode(np.frombuffer(blob, np.uint8), cv.IMREAD_UNCHANGED)
            if (
                img is None
                or img.dtype != np.uint8
                or (img.ndim == 3 and img.shape[2] == 4 and np.any(img[:, :, 3] != 255))
            ):
                raise HTTPException(
                    422,
                    "Use an opaque 8-bit PNG or JPEG. Transparent artwork is unsupported.",
                )
            if not cv.imwrite(str(RUNS / key / "art.png"), img):
                raise HTTPException(500, "Could not store artwork.")
        if mode == "agent":
            (RUNS / key / "agent-config.json").write_text(
                json.dumps(
                    dict(
                        limit=limit,
                        authorized=consent,
                        spatial=spatial,
                        paid=paid,
                        cap=cap,
                    )
                )
            )
        job.update(
            paid=paid,
            cap=cap,
            mode=mode,
            state="queued",
            stage="Waiting for the local engine",
        )
        pool.submit(worker, key)
    return {"key": key}


@app.post("/api/clips/{key}/stop")
def stop_agent(key: str):
    with lock:
        job = find(key)
        if job.get("mode") != "agent" or job["state"] not in ("running", "queued"):
            raise HTTPException(409, "No active director.")
        job["cancel"] = True
        return {"stopping": True}


@app.get("/api/clips/{key}/evidence/{file}")
def visual(key: str, file: str):
    trace = find(key).get("agent", {})
    checks = trace.get("proofs", []) + trace.get("full_checks", [])
    for check in checks:
        m = check["metrics"]
        if file == m.get("measurements"):
            return FileResponse(RUNS / key / file, filename=file)
        if file in [
            e.get("sheet") for e in [*m.get("anomalies", []), m.get("outside_risk", {})]
        ]:
            return FileResponse(RUNS / key / file, media_type="image/jpeg")
    if file not in {
        im["file"] for item in trace.get("steps", []) for im in item.get("images", [])
    }:
        raise HTTPException(404)
    return FileResponse(RUNS / key / file, media_type="image/jpeg")


@app.get("/api/clips/{key}")
def status(key: str):
    j = find(key).copy()
    if j["state"] == "running":
        j["seconds"] = time.monotonic() - j["started"]
    j.pop("started", None)
    return j


@app.delete("/api/clips/{key}")
def reset(key: str):
    with lock:
        job = find(key)
        if job["state"] in ("queued", "running"):
            raise HTTPException(409, "Processing is still active.")
        folder = RUNS / key
        if folder.resolve().parent != RUNS.resolve() or folder.is_symlink():
            raise HTTPException(400)
        shutil.rmtree(folder)
        del jobs[key]
    return {"removed": True}


@app.get("/api/alto")
def art_default():
    return FileResponse(ALTO)


@app.get("/api/media/{key}/{kind}")
def media(key: str, kind: str, download: bool = False):
    job = find(key)
    if job.get("mode") == "agent" and (
        (kind == "comparison" and job["state"] == "done")
        or (
            kind in ("C1", "C2", "C3")
            and any(
                p["candidate"] == kind for p in job.get("agent", {}).get("proofs", [])
            )
        )
    ):
        return FileResponse(
            RUNS / key / (kind + ".mp4"),
            media_type="video/mp4",
            filename=kind + ".mp4" if download else None,
        )
    info = job.get("direction", {})
    if (
        kind == "report"
        and job.get("mode") == "agent"
        and job["state"] not in ("ready", "queued", "running")
    ):
        return JSONResponse(
            {k: v for k, v in job.items() if k != "started"},
            headers={
                "Content-Disposition": f"attachment; filename=AdFusion-{key[:8]}.json"
            },
        )
    if kind == "report" and (info or job["state"] == "failed"):
        return FileResponse(
            RUNS / key / "report.json", filename=f"AdFusion-{key[:8]}.json"
        )
    if kind == "ranked" and info.get("candidates"):
        return FileResponse(RUNS / key / "ranked.jpg", media_type="image/jpeg")
    if kind == "luna" and job["state"] == "done" and info.get("enabled"):
        name = {
            "original": "motion_original",
            "result": "motion_adfusion_output",
            "directed": "directed",
        }[info["output"]]
        return FileResponse(
            RUNS / key / (name + ".mp4"),
            media_type="video/mp4",
            filename=f"AdFusion-{key[:8]}-Luna-{name}.mp4" if download else None,
        )
    visual_root = RUNS / key
    if job.get("mode") == "agent" and job["state"] == "done":
        visual_root = visual_root / job["agent"]["published"]
    if kind in {"depth", "planes", "orientation", "grid", "quad"} and job.get(
        "geometry"
    ):
        return FileResponse(visual_root / (kind + ".jpg"), media_type="image/jpeg")
    if kind == "surface" and job.get("surface"):
        return FileResponse(visual_root / "surface.png", media_type="image/png")
    if kind not in FILES or (kind != "original" and job["state"] != "done"):
        raise HTTPException(404)
    return FileResponse(
        RUNS / key / (FILES[kind] + ".mp4"),
        media_type="video/mp4",
        filename=f"AdFusion-{key[:8]}.mp4" if download else None,
    )


app.mount(
    "/", StaticFiles(directory=HERE / "dist", html=True, check_dir=False), name="ui"
)
