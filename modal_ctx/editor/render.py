"""ffmpeg rendering v2: segment extraction, concat, finishing pass with
optional animated reframe (sendcmd), punch-in zooms (zoompan), styled
subtitle burn-in, music bed with sidechain ducking, and vertical shorts.
"""
import io
import os
import shutil
import tempfile
import urllib.request
import zipfile

from .ffmpeg_utils import FFMPEG, run, probe
from .subtitles import write_ass
from .vision import write_sendcmd_crop

FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
_FONTCONFIG_FILE = None

DEJAVU_ZIP_URL = (
    "https://github.com/dejavu-fonts/dejavu-fonts/releases/download/"
    "version_2_37/dejavu-fonts-ttf-2.37.zip"
)

QUALITY = {
    "fast": {"preset": "ultrafast", "crf": "24"},
    "balanced": {"preset": "veryfast", "crf": "20"},
    "quality": {"preset": "medium", "crf": "18"},
}


def ensure_fonts():
    """Make sure a TTF is available in FONTS_DIR, downloading the free
    DejaVu fonts on first use if missing."""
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
    """Minimal fontconfig config so libass works without a system install."""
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


def _target_dims(src_w, src_h, crop):
    """Crop dimensions + output resolution for a target aspect."""
    if crop == "9:16":
        cw = int(src_h * 9 / 16) // 2 * 2
        return cw, src_h, 720, 1280
    if crop == "1:1":
        cw = ch = min(src_w, src_h) // 2 * 2
        return cw, ch, 720, 720
    return src_w // 2 * 2, src_h // 2 * 2, src_w // 2 * 2, src_h // 2 * 2


def _slice_keyframes(keyframes, cuts):
    """Map reframe keyframes from the original timeline to the edited
    (post-cuts) timeline."""
    if not keyframes:
        return None
    out = []
    acc = 0.0
    for (cs, ce) in cuts:
        inside = [(t, x, y) for (t, x, y) in keyframes if cs - 0.01 <= t <= ce + 0.01]
        if not inside:
            acc += ce - cs
            continue
        before = [k for k in keyframes if k[0] < cs]
        after = [k for k in keyframes if k[0] > ce]
        if before:
            inside.insert(0, (cs, before[-1][1], before[-1][2]))
        if after:
            inside.append((ce, after[0][1], after[0][2]))
        for (t, x, y) in inside:
            out_t = acc + max(0.0, min(ce - cs, t - cs))
            out.append((round(out_t, 3), x, y))
        acc += ce - cs
    if not out:
        return None
    out.sort(key=lambda k: k[0])
    return out


def _punch_zoompan_expr(punches_out, fps, zoom):
    if not punches_out:
        return None
    expr = ""
    depth = 0
    for p in punches_out:
        fa = int(p["start"] * fps)
        fb = int(p["end"] * fps)
        expr += f"if(between(in\\,{fa}\\,{fb})\\,{zoom:.3f}\\,"
        depth += 1
    expr += "1" + ")" * depth
    return expr


def render_main(input_path, out_path, cuts, on_progress=None, crop="original",
                reframe=False, reframe_keyframes=None, ass_events=None,
                sub_style=None, punches=None, music_path=None,
                normalize=True, fades=True, quality="balanced", src_fps=25.0):
    """Render the main edited output."""
    info = probe(input_path)
    src_w = info["width"] or 1280
    src_h = info["height"] or 720
    total_out = sum(e - s for s, e in cuts) or info["duration"]
    q = QUALITY.get(quality, QUALITY["balanced"])
    has_audio = info["has_audio"]

    tmp_dir = out_path + ".parts"
    os.makedirs(tmp_dir, exist_ok=True)
    ass_file = None
    if ass_events:
        ass_file = os.path.join(tmp_dir, "subs.ass")
        write_ass(ass_events, ass_file, width=src_w, height=src_h, style=sub_style)
    try:
        n = len(cuts)
        seg_paths = []
        finishing = bool(ass_events or crop != "original" or punches
                         or music_path or normalize or fades or n > 1)
        encode_share = 0.72 if finishing else 1.0

        for i, (s, e) in enumerate(cuts):
            seg = os.path.join(tmp_dir, f"seg_{i:05d}.mp4")
            base = encode_share * (i / max(n, 1))
            span = encode_share / max(n, 1)
            run([
                "-ss", f"{s:.3f}", "-i", input_path, "-t", f"{e - s:.3f}",
                "-c:v", "libx264", "-preset", q["preset"], "-crf", q["crf"],
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                "-ar", "48000", "-movflags", "+faststart", seg,
            ], progress_cb=(lambda p, b=base, sp=span: on_progress(b + p * sp))
                if on_progress else None, duration=e - s)
            seg_paths.append(seg)

        list_path = os.path.join(tmp_dir, "list.txt")
        with open(list_path, "w", encoding="utf-8") as f:
            for p in seg_paths:
                f.write(f"file '{p}'\n")

        if not finishing:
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

        finish_share = 1.0 - encode_share
        chain = []
        do_crop = crop != "original"
        cw, ch, out_w, out_h = _target_dims(src_w, src_h, crop)
        cmd_file = None

        if do_crop and reframe and reframe_keyframes:
            sliced = _slice_keyframes(reframe_keyframes, cuts)
            if sliced:
                cmd_file = os.path.join(tmp_dir, "crop.cmd")
                if not write_sendcmd_crop(sliced, cw, src_w, src_h, ch,
                                          total_out, cmd_file):
                    cmd_file = None
        if do_crop:
            if cmd_file:
                chain.append(f"sendcmd=f='{cmd_file}'")
            chain.append(f"crop={cw}:{ch}")
            chain.append(f"scale={out_w}:{out_h}")

        if punches and not do_crop:
            zp = _punch_zoompan_expr(punches, src_fps, 1.12)
            if zp:
                chain.append(
                    f"zoompan=z='{zp}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                    f":d=1:s={src_w}x{src_h}:fps={src_fps}"
                )

        if ass_file:
            chain.append(f"subtitles=filename='{_escape_ass_path(ass_file)}'")
        if fades:
            chain.append("fade=t=in:st=0:d=0.3")
            chain.append(f"fade=t=out:st={max(0.0, total_out - 0.5):.3f}:d=0.5")

        vf = ",".join(chain)
        args = ["-i", concat_raw]

        if music_path and os.path.exists(music_path):
            args += ["-stream_loop", "-1", "-i", music_path]
            fade_out_st = max(0.0, total_out - 2.0)
            fgraph = ""
            if vf:
                fgraph += f"[0:v]{vf}[vout];"
            if has_audio:
                fgraph += (
                    f"[1:a]atrim=0:{total_out:.3f},volume=0.32,"
                    f"afade=t=out:st={fade_out_st:.3f}:d=2.0[mus];"
                    f"[mus][0:a]sidechaincompress=threshold=0.02:ratio=12:"
                    f"attack=20:release=400[duck];"
                    f"[0:a][duck]amix=inputs=2:duration=first:dropout_transition=0,"
                    f"loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
                )
            else:
                fgraph += (
                    f"[1:a]atrim=0:{total_out:.3f},volume=0.32,"
                    f"afade=t=out:st={fade_out_st:.3f}:d=2.0,"
                    f"loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
                )
            args += ["-filter_complex", fgraph]
            if vf:
                args += ["-map", "[vout]"]
            else:
                args += ["-map", "0:v"]
            args += ["-map", "[aout]"]
        else:
            if vf:
                args += ["-vf", vf]
            if has_audio and normalize:
                args += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]

        args += [
            "-c:v", "libx264", "-preset", q["preset"], "-crf", q["crf"],
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", out_path,
        ]
        env = {"FONTCONFIG_FILE": ensure_fontconfig()} if ass_file else None
        run(args, progress_cb=lambda p: on_progress(encode_share + p * finish_share)
            if on_progress else None, duration=total_out, env=env)
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _short_crop_cmd(short, keyframes, cw, ch, src_w, src_h, path):
    if not keyframes:
        return None
    local = [(round(t - short["start"], 3), x, y)
             for (t, x, y) in keyframes
             if short["start"] - 0.01 <= t <= short["end"] + 0.01]
    if not local:
        before = [k for k in keyframes if k[0] < short["start"]]
        if not before:
            return None
        local = [(0.0, before[-1][1], before[-1][2])]
    return write_sendcmd_crop(local, cw, src_w, src_h, ch,
                              short["end"] - short["start"], path)


def render_shorts(input_path, shorts, out_paths, keyframes=None, sub_events=None,
                  sub_style=None, ken_burns=False, normalize=True,
                  quality="balanced", src_fps=25.0, on_progress=None):
    """Render each highlight as a vertical 9:16 clip with subject tracking,
    optional subtle zoom and burned subtitles."""
    info = probe(input_path)
    src_w = info["width"] or 1280
    src_h = info["height"] or 720
    q = QUALITY.get(quality, QUALITY["balanced"])

    n = len(shorts)
    for i, sh in enumerate(shorts):
        base = i / max(n, 1)
        if on_progress:
            on_progress(base)
        parts = out_paths[i]
        os.makedirs(os.path.dirname(parts) or ".", exist_ok=True)
        tmp_dir = parts + ".parts"
        os.makedirs(tmp_dir, exist_ok=True)

        ass_file = None
        if sub_events:
            evs = [e for e in sub_events
                   if e["end"] > sh["start"] and e["start"] < sh["end"]]
            if evs:
                local = []
                for e in evs:
                    raw_words = e.get("words") or []
                    words = [
                        (wd["word"], wd["start"], wd["end"])
                        if isinstance(wd, dict) else wd
                        for wd in raw_words
                    ] or [(w, e["start"], e["end"]) for w in e["text"].split()]
                    local.append({
                        "start": max(0.0, e["start"] - sh["start"]),
                        "end": min(sh["end"], e["end"]) - sh["start"],
                        "text": e["text"],
                        "words": [(w, max(0.0, ws - sh["start"]),
                                   max(0.05, min(sh["end"], we) - sh["start"]))
                                  for w, ws, we in words],
                    })
                ass_file = os.path.join(tmp_dir, "subs.ass")
                write_ass(local, ass_file, width=720, height=1280, style=sub_style)

        chain = []
        cw, ch = int(src_h * 9 / 16) // 2 * 2, src_h
        cmd_file = None
        if keyframes:
            cmd_file = _short_crop_cmd(sh, keyframes, cw, ch, src_w, src_h,
                                       os.path.join(tmp_dir, "crop.cmd"))
        if cmd_file:
            chain.append(f"sendcmd=f='{cmd_file}'")
        chain.append(f"crop={cw}:{ch}")
        if ken_burns:
            dur = sh["end"] - sh["start"]
            frames = max(1, int(dur * src_fps))
            chain.append(
                f"zoompan=z='min(1+0.10*on/{frames}\\,1.12)':"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                f":d=1:s=720x1280:fps={src_fps}"
            )
        else:
            chain.append("scale=720:1280")

        if ass_file:
            chain.append(f"subtitles=filename='{_escape_ass_path(ass_file)}'")
        chain.append("fade=t=in:st=0:d=0.3")

        args = ["-ss", f"{sh['start']:.3f}", "-i", input_path,
                "-t", f"{sh['end'] - sh['start']:.3f}",
                "-vf", ",".join(chain),
                "-c:v", "libx264", "-preset", q["preset"], "-crf", q["crf"],
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                "-movflags", "+faststart", parts]
        if normalize and info["has_audio"]:
            args.insert(-1, "-af")
            args.insert(-1, "loudnorm=I=-14:TP=-1.0:LRA=11")
        env = {"FONTCONFIG_FILE": ensure_fontconfig()} if ass_file else None
        run(args, progress_cb=lambda p, b=base: on_progress(b + p / max(n, 1))
            if on_progress else None, duration=sh["end"] - sh["start"], env=env)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if on_progress:
        on_progress(1.0)
    return out_paths
