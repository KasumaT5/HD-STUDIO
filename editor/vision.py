"""Computer-vision analysis on sampled frames.

- motion_curve: per-sample frame difference + motion centroid (numpy)
- face_track: optional OpenCV Haar-cascade face tracking (graceful fallback)
- quality flags: near-black / frozen frames
- build_reframe_track: fuses face + motion centroids into a smooth crop
  target; rendered as an ffmpeg `sendcmd` script driving an animated crop
"""
import os
import subprocess
import urllib.request

import numpy as np

from .ffmpeg_utils import FFMPEG

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def _ensure_yunet():
    path = os.path.join(MODELS_DIR, "face_detection_yunet.onnx")
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return path
    os.makedirs(MODELS_DIR, exist_ok=True)
    try:
        with urllib.request.urlopen(YUNET_URL, timeout=60) as resp:
            data = resp.read()
        if len(data) > 10000:
            with open(path, "wb") as f:
                f.write(data)
            return path
    except Exception:
        pass
    return None


def _decode_frames(path, fps=2.0, width=160, height=90, timeout=3600):
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-vf", f"fps={fps},scale={width}:{height}",
        "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    frame_size = width * height * 3
    n = len(proc.stdout) // frame_size
    if n < 2:
        return None
    frames = np.frombuffer(
        proc.stdout[: n * frame_size], dtype=np.uint8
    ).reshape(n, height, width, 3)
    return frames, fps


def motion_curve(path, fps=2.0, width=160, height=90):
    """Frame-difference motion signal + motion centroid per sample."""
    decoded = _decode_frames(path, fps, width, height)
    if decoded is None:
        return None
    frames, fps = decoded
    gray = frames.mean(axis=3)
    n, h, w = gray.shape

    diffs = np.abs(np.diff(gray, axis=0))
    motion = diffs.reshape(n - 1, -1).mean(axis=1) / 255.0
    motion = np.clip(motion * 12.0, 0.0, 1.0)

    flat = diffs.reshape(n - 1, -1)
    weights = flat.sum(axis=1)
    cy = np.full(n - 1, 0.5)
    cx = np.full(n - 1, 0.5)
    if weights.max() > 0:
        good = weights > weights.max() * 0.05
        if good.any():
            ys, xs = np.mgrid[0:h, 0:w]
            ys_f = ys.ravel().astype(np.float64)
            xs_f = xs.ravel().astype(np.float64)
            cx[good] = (flat[good] * xs_f).sum(1) / weights[good] / w
            cy[good] = (flat[good] * ys_f).sum(1) / weights[good] / h

    mean_luma = frames.reshape(n, -1).mean(axis=1) / 255.0
    times = (np.arange(n - 1) + 0.5) / fps
    quality = {
        "black_ratio": float(np.mean(mean_luma < 0.06)),
        "frozen_ratio": float(np.mean(motion < 0.005)),
        "mean_luma": float(np.mean(mean_luma)),
        "motion_mean": float(np.mean(motion)),
        "motion_p90": float(np.percentile(motion, 90)),
    }
    return {
        "fps": fps,
        "times": times,
        "motion": motion,
        "cx": cx,
        "cy": cy,
        "quality": quality,
        "width": w,
        "height": h,
    }


def face_track(path, sample_fps=2.0, width=480):
    """Detect the most prominent face per sampled frame with the YuNet DNN
    detector (OpenCV FaceDetectorYN). Model auto-downloads on first use.

    Returns list of {t, cx, cy, size} in 0..1 coords, None if OpenCV is
    unavailable, [] if no faces found.
    """
    try:
        import cv2
    except ImportError:
        return None
    if not hasattr(cv2, "FaceDetectorYN_create"):
        return None
    model_path = _ensure_yunet()
    if not model_path:
        return None

    decoded = _decode_frames(path, sample_fps, width, int(width * 9 / 16))
    if decoded is None:
        return None
    frames, fps = decoded
    h_img, w_img = frames.shape[1], frames.shape[2]

    detector = cv2.FaceDetectorYN_create(
        model_path, "", (w_img, h_img), score_threshold=0.65
    )

    detections = []
    for i in range(frames.shape[0]):
        _, faces = detector.detect(frames[i])
        if faces is None or len(faces) == 0:
            continue
        best = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = best[0], best[1], best[2], best[3]
        detections.append({
            "t": i / fps,
            "cx": (x + w / 2) / w_img,
            "cy": (y + h / 2) / h_img,
            "size": (w * h) / (w_img * h_img),
        })
    return detections


def build_reframe_track(motion, faces=None, smoothing_sec=1.5):
    """Fuse face detections (weighted 80%) and motion centroids into a
    smooth crop-target track. Returns list of (t, cx, cy) keyframes."""
    if motion is None:
        return None
    fps = motion["fps"]
    times = motion["times"]
    cx = motion["cx"].copy()
    cy = motion["cy"].copy()

    if faces:
        f_times = np.array([f["t"] for f in faces])
        f_cx = np.array([f["cx"] for f in faces])
        f_cy = np.array([f["cy"] for f in faces])
        for i, t in enumerate(times):
            idx = np.searchsorted(f_times, t)
            for j in ([idx - 1] if idx > 0 else []) + \
                     ([idx] if idx < len(f_times) else []):
                if abs(f_times[j] - t) <= 0.75:
                    wgt = 1.0 - abs(f_times[j] - t) / 0.75
                    wgt *= min(1.0, faces[j]["size"] / 0.02)
                    cx[i] = cx[i] * (1 - wgt * 0.8) + f_cx[j] * wgt * 0.8
                    cy[i] = cy[i] * (1 - wgt * 0.8) + f_cy[j] * wgt * 0.8
                    break

    win = max(1, int(smoothing_sec * fps))
    kernel = np.ones(win) / win
    cx_s = np.convolve(cx, kernel, mode="same")
    cy_s = np.convolve(cy, kernel, mode="same")

    step = max(1, int(fps))
    return [
        (round(float(times[i]), 3),
         round(float(min(1.0, max(0.0, cx_s[i]))), 4),
         round(float(min(1.0, max(0.0, cy_s[i]))), 4))
        for i in range(0, len(times), step)
    ]


def write_sendcmd_crop(keyframes, crop_w, src_w, src_h, crop_h, duration, path):
    """Write an ffmpeg sendcmd script that animates crop x/y to follow the
    subject (enter/leave pairs are interpolated by ffmpeg)."""
    if not keyframes or src_w <= crop_w:
        return None

    def clamp_x(cxn):
        return int(max(0, min(src_w - crop_w, cxn * src_w - crop_w / 2)))

    def clamp_y(cyn):
        return int(max(0, min(src_h - crop_h, cyn * src_h - crop_h / 2)))

    pts = [
        (t, clamp_x(cx), clamp_y(cy))
        for (t, cx, cy) in keyframes
        if 0 <= t <= duration
    ]
    if not pts:
        return None
    if pts[0][0] > 0.01:
        pts.insert(0, (0.0, pts[0][1], pts[0][2]))
    if pts[-1][0] < duration - 0.01:
        pts.append((duration, pts[-1][1], pts[-1][2]))

    lines = []
    for i in range(len(pts)):
        t, x, y = pts[i]
        x = max(0, min(src_w - crop_w, x))
        y = max(0, min(src_h - crop_h, y))
        lines.append(f"{t:.3f} [enter] crop x {x};")
        lines.append(f"{t:.3f} [enter] crop y {y};")
        if i + 1 < len(pts):
            lines.append(f"{pts[i + 1][0]:.3f} [leave] crop x {x};")
            lines.append(f"{pts[i + 1][0]:.3f} [leave] crop y {y};")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path
