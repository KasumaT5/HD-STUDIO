"""Thin helpers around the bundled static ffmpeg binary (no ffprobe needed)."""
import json
import os
import re
import subprocess
import tempfile

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def run(args, progress_cb=None, duration=None, timeout=None, env=None):
    """Run ffmpeg with args (list, starting after the binary).

    If progress_cb is given, parses `-progress pipe:1` output and reports
    a normalized 0..1 progress (needs `duration` in seconds).
    """
    cmd = [FFMPEG] + args
    if progress_cb is not None:
        cmd += ["-progress", "pipe:1", "-nostats"]
    cmd += ["-hide_banner", "-y"]

    proc_env = {**os.environ, **env} if env else None
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=proc_env,
    )
    stderr_tail = []

    if progress_cb is not None:
        for line in proc.stdout:
            if line.startswith("out_time_ms=") or line.startswith("out_time_us="):
                try:
                    us = int(line.strip().split("=", 1)[1])
                    if duration and duration > 0:
                        progress_cb(max(0.0, min(1.0, us / 1e6 / duration)))
                except ValueError:
                    pass

    try:
        _, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise RuntimeError("ffmpeg timed out")

    if proc.returncode != 0:
        tail = "\n".join(stderr.splitlines()[-25:])
        raise RuntimeError(f"ffmpeg failed (code {proc.returncode}):\n{tail}")
    return stderr


def probe(path):
    """Probe a media file by parsing `ffmpeg -i` output."""
    proc = subprocess.run(
        [FFMPEG, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        errors="replace",
    )
    info = {
        "duration": 0.0,
        "width": 0,
        "height": 0,
        "fps": 25.0,
        "has_audio": False,
        "video_codec": "",
        "size_bytes": os.path.getsize(path),
    }
    text = proc.stderr

    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", text)
    if m:
        h, mi, s = m.groups()
        info["duration"] = int(h) * 3600 + int(mi) * 60 + float(s)

    vm = re.search(
        r"Stream #0:\d+.*?: Video: (\w+)[^\n]*?, (\d+)x(\d+)", text
    )
    if vm:
        info["video_codec"] = vm.group(1)
        info["width"], info["height"] = int(vm.group(2)), int(vm.group(3))

    fm = re.search(r"(\d+(?:\.\d+)?) fps", text)
    if fm:
        info["fps"] = float(fm.group(1))

    info["has_audio"] = bool(re.search(r"Stream #0:\d+.*?: Audio:", text))
    return info


def extract_audio_wav(path, out_path, sample_rate=16000):
    run([
        "-i", str(path), "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-c:a", "pcm_s16le", str(out_path),
    ])
    return out_path


def make_tmp(suffix=""):
    fd, p = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    os.unlink(p)
    return p


def progress_parser_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
