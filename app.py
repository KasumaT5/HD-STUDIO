"""AutoCut Studio v2 — FastAPI web app.

Upload a video (optionally with a short text brief and a music bed), get
an expert-style automatic edit: silence removal, scene-aware cuts, smart
reframing following the subject, punch-in zooms, AI subtitles, vertical
shorts and a JSON timeline. 100% local: ffmpeg + faster-whisper + OpenCV.
"""
import os
import re
import shutil
import threading
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from editor.pipeline import run_pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE_DIR, "uploads")
OUTPUTS = os.path.join(BASE_DIR, "outputs")
os.makedirs(UPLOADS, exist_ok=True)
os.makedirs(OUTPUTS, exist_ok=True)

app = FastAPI(title="AutoCut Studio")
JOBS = {}
JOBS_LOCK = threading.Lock()
ALLOWED_EXT = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
    ".mp3", ".wav", ".m4a", ".flac", ".ogg",
}
MUSIC_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}
NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def new_job(job_id, filename, options):
    job = {
        "id": job_id,
        "filename": filename,
        "options": options,
        "status": "queued",
        "progress": 0,
        "stage": "En file d'attente",
        "log": [],
        "results": [],
        "stats": {},
        "style": {},
        "error": None,
        "input_info": {},
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    return job


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.post("/api/upload")
async def upload(
    video: bytes = File(...),
    filename: str = Form("video.mp4"),
    music: bytes = File(None),
    music_filename: str = Form(""),
    brief: str = Form(""),
    mode: str = Form("auto"),
    quality: str = Form("balanced"),
    subtitles: bool = Form(True),
    language: str = Form(""),
    model_size: str = Form("small"),
    shorts_count: int = Form(0),
    shorts_duration: float = Form(0),
    crop: str = Form(""),
    remove_silences: bool = Form(True),
):
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Extension non supportée: {ext}")

    job_id = uuid.uuid4().hex[:12]
    safe_name = NAME_RE.sub("_", os.path.basename(filename)) or "video" + ext
    in_path = os.path.join(UPLOADS, f"{job_id}_{safe_name}")

    tmp = in_path + ".part"
    with open(tmp, "wb") as f:
        f.write(video)
    shutil.move(tmp, in_path)

    music_path = None
    if music:
        mext = os.path.splitext(music_filename or "music.mp3")[1].lower()
        if mext in MUSIC_EXT:
            music_path = os.path.join(UPLOADS, f"{job_id}_music{mext}")
            with open(music_path, "wb") as f:
                f.write(music)

    options = {
        "brief": (brief or "")[:600],
        "mode": mode if mode in ("auto", "clean", "highlights", "full") else "auto",
        "quality": quality if quality in ("fast", "balanced", "quality") else "balanced",
        "subtitles": bool(subtitles),
        "language": (language or "").strip().lower()[:8],
        "model_size": model_size if model_size in ("tiny", "base", "small", "medium") else "small",
        "shorts_count": max(0, min(10, int(shorts_count))),
        "shorts_duration": max(0, min(180, float(shorts_duration))),
        "crop": crop if crop in ("", "9:16", "16:9", "1:1") else "",
        "remove_silences": bool(remove_silences),
    }

    job = new_job(job_id, safe_name, options)
    out_dir = os.path.join(OUTPUTS, job_id)
    os.makedirs(out_dir, exist_ok=True)
    thread = threading.Thread(
        target=run_pipeline, args=(job, in_path, out_dir, options, music_path),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id}


@app.get("/api/job/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job inconnu")
    return {
        "id": job["id"],
        "status": job["status"],
        "progress": job["progress"],
        "stage": job["stage"],
        "log": job["log"][-15:],
        "results": job["results"],
        "stats": job["stats"],
        "style": job["style"],
        "error": job["error"],
        "input_info": job["input_info"],
        "filename": job["filename"],
    }


@app.get("/api/jobs")
def jobs_list():
    with JOBS_LOCK:
        jobs = sorted(JOBS.values(), key=lambda j: j["id"], reverse=True)
        return [
            {"id": j["id"], "status": j["status"], "progress": j["progress"],
             "stage": j["stage"], "filename": j["filename"]}
            for j in jobs[:30]
        ]


@app.get("/api/file/{job_id}/{name}")
def get_file(job_id: str, name: str):
    out_dir = os.path.join(OUTPUTS, job_id)
    path = os.path.join(out_dir, name)
    if not os.path.abspath(path).startswith(os.path.abspath(out_dir)):
        raise HTTPException(400, "Chemin invalide")
    if not os.path.exists(path):
        raise HTTPException(404, "Fichier introuvable")
    if name.endswith(".mp4"):
        media = "video/mp4"
    elif name.endswith(".srt"):
        media = "text/plain; charset=utf-8"
    elif name.endswith(".json"):
        media = "application/json"
    else:
        media = "application/octet-stream"
    return FileResponse(path, filename=name, media_type=media)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
