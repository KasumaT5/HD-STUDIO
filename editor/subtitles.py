"""Automatic subtitles with faster-whisper (local, no cloud).

Word-level transcription -> remapped onto the edited timeline -> styled
ASS events (clean / pop / karaoke) + downloadable .srt.
"""
import threading

_MODEL_CACHE = {}
_MODEL_LOCK = threading.Lock()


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
    """Return list of dicts {start, end, text, words} on the input timeline."""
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
    for i, (cs, ce) in enumerate(cuts):
        s = max(word["start"], cs)
        e = min(word["end"], ce)
        if e - s > 0.01:
            yield i, s - cs, e - cs


def remap_to_cuts(segments, cuts, max_event=4.0, max_gap=0.7):
    """Shift subtitle timings to the edited timeline word by word, then group
    words into subtitle events. Events keep word timings for karaoke styling."""
    if not cuts:
        return []
    words = []
    for seg in sorted(segments, key=lambda s: s["start"]):
        if seg.get("words"):
            for w in seg["words"]:
                words.append({"start": w["start"], "end": w["end"], "word": w["word"]})
        else:
            words.append({"start": seg["start"], "end": seg["end"],
                          "word": seg["text"]})

    placed = []
    for w in words:
        for cut_index, s, e in _word_cut_offsets(w, cuts):
            placed.append({"cut": cut_index, "start": s, "end": e, "word": w["word"]})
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
            cur["words"].append((p["word"], p["start"], p["end"]))
        else:
            if cur is not None:
                events.append(cur)
            cur = {"cut": p["cut"], "start": p["start"], "end": p["end"],
                   "words": [(p["word"], p["start"], p["end"])]}
    if cur is not None:
        events.append(cur)

    cut_out_start = []
    acc = 0.0
    for cs, ce in cuts:
        cut_out_start.append(acc)
        acc += ce - cs

    out = []
    for ev in events:
        shift = cut_out_start[ev["cut"]]
        out.append({
            "start": round(ev["start"] + shift, 3),
            "end": round(ev["end"] + shift, 3),
            "text": " ".join(w for w, _s, _e in ev["words"]),
            "words": [(w, round(s + shift, 3), round(e + shift, 3))
                      for w, s, e in ev["words"]],
        })
    return out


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


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Auto,{font},{size},{primary},{secondary},{outline},&H7F000000,{bold},0,0,0,100,100,0,0,1,{outline_px},1,{align},60,60,{marginv},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _chunks(ev, max_words):
    words = ev.get("words") or [(w, ev["start"], ev["end"])
                                for w in ev["text"].split()]
    for i in range(0, len(words), max_words):
        yield words[i:i + max_words]


def write_ass(events, path, width=1920, height=1080, style=None,
              font="DejaVu Sans"):
    """Render styled ASS. style: editor.styles.SubStyle."""
    from .styles import SubStyle

    st = style or SubStyle()
    size = max(18, int(height * st.font_size_ratio))
    outline_px = max(1, int(height * st.outline_px_ratio))
    marginv = int(height * st.marginv_ratio)
    vertical = height > width
    align = 5 if vertical and st.name in ("pop", "karaoke") else st.alignment

    with open(path, "w", encoding="utf-8") as f:
        f.write(ASS_HEADER.format(
            w=width, h=height, font=font, size=size,
            primary=st.primary, secondary=st.highlight, outline=st.outline,
            bold=st.bold, outline_px=outline_px, align=align, marginv=marginv,
        ))
        for ev in events:
            if st.karaoke and ev.get("words"):
                for part in _chunks(ev, 12):
                    t0, t1 = part[0][1], part[-1][2]
                    parts = []
                    for word, ws, we in part:
                        cs = max(5, int(round((we - ws) * 100)))
                        wtxt = word.upper() if st.uppercase else word
                        parts.append(f"{{\\k{cs}}}{wtxt}")
                    text = " ".join(parts).replace("\n", "\\N")
                    f.write(f"Dialogue: 0,{_fmt_ts_ass(t0)},{_fmt_ts_ass(t1)},Auto,,0,0,0,,{text}\n")
            else:
                for part in _chunks(ev, st.words_per_event):
                    t0, t1 = part[0][1], part[-1][2]
                    text = " ".join(w for w, _s, _e in part)
                    if st.uppercase:
                        text = text.upper()
                    text = text.replace("\n", "\\N")
                    f.write(f"Dialogue: 0,{_fmt_ts_ass(t0)},{_fmt_ts_ass(t1)},Auto,,0,0,0,,{text}\n")
    return path
