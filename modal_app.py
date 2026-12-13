"""HD STUDIO sur Modal — hébergement du site (backend FastAPI).

Déploiement :
    MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... python deploy_modal.py
"""
import os
import subprocess

import modal

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modal_ctx")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("fontconfig", "libglib2.0-0")
    .pip_install(
        "fastapi>=0.110",
        "uvicorn>=0.29",
        "python-multipart>=0.0.9",
        "numpy>=1.26",
        "imageio-ffmpeg>=0.4.9",
        "faster-whisper>=1.0",
        "opencv-python-headless>=4.9",
        "av==14.2.0",
    )
    .add_local_dir(APP_DIR, "/app", copy=True)
)

app = modal.App("hd-studio")


@app.function(
    image=image,
    cpu=2,
    memory=8192,
    timeout=3600,
    scaledown_window=300,
    max_containers=1,
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=7860, startup_timeout=180)
def serve():
    subprocess.Popen(
        [
            "uvicorn", "app:app",
            "--host", "0.0.0.0", "--port", "7860",
            "--proxy-headers", "--timeout-graceful-shutdown", "30",
        ],
        cwd="/app",
    )
