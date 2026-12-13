"""ffmpeg rendering of an EditPlan: segment extraction, concat, final
pass (loudness normalization, fades, burned subtitles, 9:16 crop) and
shorts rendering.
"""
import io
import os
import shutil
import tempfile
import urllib.request
import zipfile

from .ffmpeg_utils import FFMPEG, run, probe
from .subtitles import write_ass

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
_FONTCONFIG_FILE = None

DEJAVU_ZIP_URL = (
    "https://github.com/dejavu-fonts/dejavu-fonts/releases/download/"
    "version_2_37/dejavu-fonts-ttf-2.37.zip"
)


def ensure_fonts():
    """Make sure at least one TTF is available in FONTS_DIR, downloading the
    free DejaVu fonts on first use if they are missing (offline installs can
    drop their own .ttf files into editor/fonts/ instead)."""
    os.makedirs(FONTS_DIR, exist_ok=True)
    if any(f.lower().endswith(".ttf") for f in os.listdir(FONTS_DIR)):
        return True
    try:
        with urllib.request.urlopen(DEJAVU_ZIP_URL, timeout=60) as resp:
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for name in ("dejavu-fonts-ttf-2.37/ttf/DejaVuSans.ttf",
                         "dejavu-fonts-ttf-2.37/ttf/DejaVuSans-Bold.ttf"):
                with zf.open(name) as src, \
                        open(os.path.join(FONTS_DIR, os.path.basename(name)), "wb") as dst:
                    dst.write(src.read())
        return True
    except Exception:
        return False


def ensure_fontconfig():
    """Provide a minimal fontconfig config pointing at the fonts so libass
    works even on systems without fontconfig installed."""
    global _FONTCONFIG_FILE
    if _FONTCONFIG_FILE:
        return _FONTCONFIG_FILE
    ensure_fonts()
    cache_dir = os.path.join(tempfile.gettempdir(), "autocut-fontconfig-cache")
    os.makedirs(cache_dir, exist_ok=True)
    conf = f"""<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <dir>{FONTS_DIR}</dir>
  <cachedir>{cache_dir}</cachedir>
</fontconfig>
"""
    path = os.path.join(tempfile.gettempdir(), "autocut-fonts.conf")
    with open(path, "w", encoding="utf-8") as f:
        f.write(conf)
    _FONTCONFIG_FILE = path
    return path


def _escape_ass_path(path):
    p = str(path).replace("\\", "/").replace(":", "\\:")
    return p.replace("'", "\\'")


def _filter_graph(width, height, crop_9_16, subs_path, fade_in, fade_out, duration):
    chain = []
    if crop_9_16:
        cw = int(height * 9 / 16) // 2 * 2
        chain.append(f"crop={cw}:{height}:(iw-{cw})/2:0")
        out_w, out_h = cw, height
    else:
        out_w, out_h = width, height
    if subs_path:
        chain.append(f"subtitles=filename='{_escape_ass_path(subs_path)}'")
    if fade_in > 0:
        chain.append(f"fade=t=in:st=0:d={fade_in}")
    if fade_out > 0 and duration > 0:
        chain.append(f"fade=t=out:st={max(0.0, duration - fade_out)}:d={fade_out}")
    return ",".join(chain), out_w, out_h


def render_main(input_path, out_path, cuts, on_progress=None, crop_9_16=False,
                ass_events=None, normalize=True, fades=True):
    """Render the main edited output. Segment-extract + concat, then a
    single finishing pass when extras are needed."""
    info = probe(input_path)
    total_in = sum(e - s for s, e in cuts) or info["duration"]
    tmp_dir = out_path + ".parts"
    os.makedirs(tmp_dir, exist_ok=True)
    ass_file = None
    if ass_events:
        ass_file = os.path.join(tmp_dir, "subs.ass")
        write_ass(ass_events, ass_file,
                  width=info["width"] or 1920, height=info["height"] or 1080)
    try:
        list_path = os.path.join(tmp_dir, "list.txt")
        seg_paths = []
        n = len(cuts)
        encode_share = 0.75 if (ass_events or crop_9_16) else 1.0

        for i, (s, e) in enumerate(cuts):
            seg = os.path.join(tmp_dir, f"seg_{i:05d}.mp4")
            args = [
                "-ss", f"{s:.3f}", "-i", input_path, "-t", f"{e - s:.3f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                "-ar", "48000", "-movflags", "+faststart", seg,
            ]
            base = encode_share * (i / max(n, 1))
            span = encode_share / max(n, 1)
            run(args, progress_cb=lambda p, b=base, sp=span: on_progress(b + p * sp)
                if on_progress else None, duration=e - s)
            seg_paths.append(seg)

        with open(list_path, "w", encoding="utf-8") as f:
            for p in seg_paths:
                f.write(f"file '{p}'\n")

        if not ass_events and not crop_9_16 and not normalize and not fades:
            if n == 1:
                shutil.copy(seg_paths[0], out_path)
            else:
                run(["-f", "concat", "-safe", "0", "-i", list_path,
                     "-c", "copy", "-movflags", "+faststart", out_path])
            if on_progress:
                on_progress(1.0)
            return out_path

        concat_raw = os.path.join(tmp_dir, "concat.mp4")
        if n == 1:
            shutil.copy(seg_paths[0], concat_raw)
        else:
            run(["-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy",
                 concat_raw])

        vf, _, _ = _filter_graph(
            info["width"], info["height"], crop_9_16, ass_file,
            0.3 if fades else 0, 0.5 if fades else 0, total_in,
        )
        args = ["-i", concat_raw]
        if vf:
            args += ["-vf", vf]
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p"]
        if normalize:
            args += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
        args += ["-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out_path]
        env = {"FONTCONFIG_FILE": ensure_fontconfig()} if ass_file else None
        run(args, progress_cb=lambda p: on_progress(encode_share + p * (1 - encode_share))
            if on_progress else None, duration=total_in, env=env)
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def render_shorts(input_path, shorts, out_paths, ass_events_per_short=None,
                  on_progress=None, normalize=True):
    """Render each highlight as a vertical 9:16 clip."""
    info = probe(input_path)
    h = info["height"] or 1080
    cw = int(h * 9 / 16) // 2 * 2

    n = len(shorts)
    for i, sh in enumerate(shorts):
        s, e = sh["start"], sh["end"]
        base = i / max(n, 1)
        if on_progress:
            on_progress(base)

        parts = out_paths[i]
        os.makedirs(os.path.dirname(parts) or ".", exist_ok=True)

        vf = f"crop={cw}:{h}:(iw-{cw})/2:0"
        args = [
            "-ss", f"{s:.3f}", "-i", input_path, "-t", f"{e - s:.3f}",
            "-vf", vf + f",fade=t=in:st=0:d=0.3",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", parts,
        ]
        if normalize:
            args.insert(-1, "-af")
            args.insert(-1, "loudnorm=I=-14:TP=-1.0:LRA=11")
        run(args, progress_cb=lambda p, b=base: on_progress(b + p / max(n, 1))
            if on_progress else None, duration=e - s)

    if on_progress:
        on_progress(1.0)
    return out_paths
