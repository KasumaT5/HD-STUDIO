"""Automatic subtitles with faster-whisper (local, no cloud).

Words are transcribed on the ORIGINAL timeline, then remapped onto the
edited timeline according to the cut plan so burned-in subs stay in sync.
Also writes a downloadable .srt.
"""
import threading

_MODEL_CACHE = {}
_MODEL_LOCK = threading.Lock()

ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Auto,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00101010,&H7F000000,-1,0,0,0,100,100,0,0,1,3,1,2,60,60,{marginv},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _fmt_ts_srt(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def _fmt_ts_ass(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def get_model(model_size="small", device="cpu"):
    from faster_whisper import WhisperModel

    key = (model_size, device)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = WhisperModel(
                model_size, device=device, compute_type="int8"
            )
        return _MODEL_CACHE[key]


def transcribe(audio_or_video_path, model_size="small", language=None, progress_cb=None):
    """Return list of dicts {start, end, text, words} on the input timeline.

    `words` is a list of {start, end, word} (used for precise sub-clip
    subtitle remapping).
    """
    model = get_model(model_size)
    segments, info = model.transcribe(
        str(audio_or_video_path),
        language=language,
        vad_filter=True,
        word_timestamps=True,
        beam_size=1,
    )
    out = []
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        words = [
            {"start": float(w.start), "end": float(w.end), "word": (w.word or "").strip()}
            for w in (seg.words or [])
            if (w.word or "").strip()
        ]
        out.append({
            "start": float(seg.start),
            "end": float(seg.end),
            "text": text,
            "words": words,
        })
        if progress_cb and info.duration:
            progress_cb(min(1.0, float(seg.end) / float(info.duration)))
    return out


def _word_cut_offsets(word, cuts):
    """Yield (cut_index, word_start_in_cut, word_end_in_cut) overlaps."""
    for i, (cs, ce) in enumerate(cuts):
        s = max(word["start"], cs)
        e = min(word["end"], ce)
        if e - s > 0.01:
            yield i, s - cs, e - cs


def remap_to_cuts(segments, cuts, total_out=0.0, max_event=4.0, max_gap=0.7):
    """Shift subtitle timings from the original timeline to the edited
    timeline (after applying cuts), word by word so text spanning several
    kept regions is split instead of duplicated.
    Returns flat list of events sorted by output time.
    """
    if not cuts:
        return []
    words = []
    for seg in sorted(segments, key=lambda s: s["start"]):
        if seg.get("words"):
            for w in seg["words"]:
                words.append({"start": w["start"], "end": w["end"], "word": w["word"]})
        else:
            words.append({"start": seg["start"], "end": seg["end"],
                          "word": seg["text"], "whole": True})

    placed = []
    for w in words:
        for cut_index, s, e in _word_cut_offsets(w, cuts):
            placed.append({
                "cut": cut_index,
                "start": s,
                "end": e,
                "word": w["word"],
            })
    if not placed:
        return []

    placed.sort(key=lambda p: (p["cut"], p["start"]))

    events = []
    cur = None
    for p in placed:
        same_block = (
            cur is not None
            and p["cut"] == cur["cut"]
            and p["start"] - cur["end"] <= max_gap
            and (p["end"] - cur["start"]) <= max_event
        )
        if same_block:
            cur["end"] = p["end"]
            cur["words"].append(p["word"])
        else:
            if cur is not None:
                events.append(cur)
            cur = {"cut": p["cut"], "start": p["start"], "end": p["end"],
                   "words": [p["word"]]}
    if cur is not None:
        events.append(cur)

    cut_out_start = []
    acc = 0.0
    for cs, ce in cuts:
        cut_out_start.append(acc)
        acc += ce - cs

    return [
        {
            "start": round(ev["start"] + cut_out_start[ev["cut"]], 3),
            "end": round(ev["end"] + cut_out_start[ev["cut"]], 3),
            "text": " ".join(ev["words"]),
        }
        for ev in events
    ]


def write_srt(events, path):
    lines = []
    for i, ev in enumerate(events, 1):
        lines.append(f"{i}")
        lines.append(f"{_fmt_ts_srt(ev['start'])} --> {_fmt_ts_srt(ev['end'])}")
        lines.append(ev["text"])
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def write_ass(events, path, width=1920, height=1080, font_size=None, marginv=60,
              font="DejaVu Sans"):
    size = font_size or max(20, int(height * 0.045))
    with open(path, "w", encoding="utf-8") as f:
        f.write(ASS_HEADER.format(w=width, h=height, size=size, marginv=marginv,
                                  font=font))
        for ev in events:
            text = ev["text"].replace("\n", "\\N")
            f.write(
                "Dialogue: 0,{s},{e},Auto,,0,0,0,,{t}\n".format(
                    s=_fmt_ts_ass(ev["start"]),
                    e=_fmt_ts_ass(ev["end"]),
                    t=text,
                )
            )
    return path
