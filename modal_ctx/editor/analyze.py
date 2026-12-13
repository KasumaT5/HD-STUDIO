"""Media analysis: scene changes, audio energy, speech vs silence.

Inspired by PySceneDetect (scene thresholding) and Auto-Editor (audio
loudness based cut detection), but implemented on top of ffmpeg + numpy
so everything runs locally with no external services.
"""
import os
import subprocess
import wave
from dataclasses import dataclass, field

import numpy as np

from .ffmpeg_utils import FFMPEG, extract_audio_wav, make_tmp


@dataclass
class Analysis:
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 25.0
    has_audio: bool = False
    scene_times: list = field(default_factory=list)
    hop: float = 0.5
    energy: list = field(default_factory=list)
    speech: list = field(default_factory=list)
    silence_ratio: float = 0.0


def detect_scenes(path, sample_fps=5.0, width=160, height=90, min_diff=30.0,
                  sensitivity=4.0):
    """Shot-change detection by frame differencing.

    Decodes downscaled grayscale frames through an ffmpeg pipe and flags
    times where the mean absolute difference jumps well above the local
    motion level (PySceneDetect-style content detection, numpy-based so it
    does not depend on the `scene` select expression).
    """
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-vf", f"fps={sample_fps},scale={width}:{height},format=gray",
        "-an", "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=3600)
    except (subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []

    frame_size = width * height
    n = len(proc.stdout) // frame_size
    if n < 4:
        return []
    frames = (
        np.frombuffer(proc.stdout[: n * frame_size], dtype=np.uint8)
        .reshape(n, frame_size)
        .astype(np.float32)
    )
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=1)

    threshold = max(min_diff, float(np.median(diffs) * sensitivity + min_diff * 0.5))
    times = []
    idx = np.where(diffs >= threshold)[0]
    for i in idx:
        t = (int(i) + 1) / sample_fps
        if not times or t - times[-1] > 0.5:
            times.append(round(t, 3))
    return times


def audio_energy_curve(path, sample_rate=16000, hop=0.5):
    """RMS energy per `hop` seconds. Returns (curve, hop)."""
    wav = make_tmp(".wav")
    try:
        extract_audio_wav(path, wav, sample_rate)
        with wave.open(wav, "rb") as w:
            frames = w.readframes(w.getnframes())
            rate = w.getframerate()
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return [], hop
    finally:
        try:
            os.unlink(wav)
        except OSError:
            pass

    win = int(hop * rate)
    if win <= 0 or samples.size < win:
        return [], hop
    n = samples.size // win
    chunks = samples[: n * win].reshape(n, win)
    rms = np.sqrt(np.mean(chunks**2, axis=1))
    return rms.tolist(), hop


def speech_regions(energy, hop, sensitivity=1.0, min_speech=0.25, min_gap=0.35):
    """Split the energy curve into speech vs silence regions.

    sensitivity in 0.2..3.0: lower = cuts more aggressively.
    Auto-Editor style: adaptive threshold relative to loudness distribution.
    Returns (list of (start, end) speech segments, silence_ratio 0..1).
    """
    if not energy:
        return [], 1.0

    e = np.asarray(energy, dtype=np.float32)
    positive = e[e > 1e-5]
    if positive.size < 3:
        return [], 1.0

    median = float(np.median(positive))
    p90 = float(np.percentile(positive, 90))
    ref = max(median, p90 * 0.35, 1e-4)
    threshold = ref * (0.35 / max(sensitivity, 0.05))

    loud = e >= threshold
    silence_ratio = float(np.mean(~loud))

    idx = np.where(loud)[0]
    if idx.size == 0:
        return [], silence_ratio

    regions = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev > max(1, int(min_gap / hop)):
            regions.append((start, prev))
            start = i
        prev = i
    regions.append((start, prev))

    pad = int(min_speech / hop)
    speech = []
    for s, e_i in regions:
        if (e_i - s) >= pad:
            speech.append((s * hop, (e_i + 1) * hop))
    return speech, silence_ratio


def analyze(path, probe, hop=0.5):
    a = Analysis(
        duration=probe["duration"],
        width=probe["width"],
        height=probe["height"],
        fps=probe["fps"],
        has_audio=probe["has_audio"],
    )
    if a.has_audio:
        curve, hop = audio_energy_curve(path, hop=hop)
        a.energy = curve
        a.hop = hop
        a.speech, a.silence_ratio = speech_regions(curve, hop)
    return a
