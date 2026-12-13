"""The decision engine v2: turns analysis + brief + style into a concrete
edit plan (cuts, punch-ins, shorts, trims). Deterministic and explainable.
"""
from dataclasses import dataclass, field

import numpy as np

from .styles import PRESETS


@dataclass
class EditPlan:
    preset: str = "balanced"
    trims: list = field(default_factory=list)         # intro/outro cuts to drop
    cuts: list = field(default_factory=list)          # [(start,end)] kept regions
    punch_ins: list = field(default_factory=list)     # [{"start","end","zoom"}]
    shorts: list = field(default_factory=list)        # [{"start","end","score"}]
    crop: str = "original"                            # original | 9:16 | 16:9 | 1:1
    reframe_main: bool = False
    reframe_shorts: bool = True
    music_duck: bool = False
    output_duration: float = 0.0
    stats: dict = field(default_factory=dict)


def merge_close(segments, gap=0.6):
    merged = []
    for s, e in segments:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def snap(t, scene_times, window=0.25):
    for st in scene_times or []:
        if abs(st - t) < window:
            return st
    return t


def plan_intro_outro(analysis, motion, lead=2.0, tail=3.0):
    """Drop long dead intros/outros (silence + no motion)."""
    trims = []
    dur = analysis.duration
    if dur <= 0:
        return trims

    start_keep = 0.0
    end_keep = dur

    if analysis.has_audio and analysis.speech:
        first_speech = analysis.speech[0][0]
        if first_speech > lead:
            start_keep = min(first_speech - 1.0, lead)

    if motion is not None:
        times, mo = motion["times"], motion["motion"]
        active = np.where(mo > 0.05)[0]
        if active.size and times[active[0]] > lead:
            start_keep = max(start_keep, min(times[active[0]] - 0.5, lead))
        if active.size and (dur - times[active[-1]]) > tail:
            end_keep = min(end_keep, times[active[-1]] + 1.5)

    if analysis.has_audio and analysis.speech:
        last_speech = analysis.speech[-1][1]
        if dur - last_speech > tail:
            end_keep = min(end_keep, last_speech + 1.5)

    if end_keep - start_keep < dur * 0.5:
        start_keep, end_keep = 0.0, dur
    if start_keep > 0.5:
        trims.append((0.0, round(start_keep, 2)))
    if dur - end_keep > 0.5:
        trims.append((round(end_keep, 2), dur))
    return trims


def plan_clean_cut(analysis, style, scene_times=None):
    """Keep speech (or everything when no audio), cutting dead air; cuts snap
    to scene changes to avoid mid-shot jumps."""
    scene_times = scene_times if scene_times is not None else analysis.scene_times
    dur = analysis.duration

    if not analysis.has_audio or not analysis.speech:
        cuts = [(0.0, dur)] if dur else []
        return cuts, {"silence_removed": 0.0, "segments": 1}

    speech = merge_close(analysis.speech, gap=style.keep_gap)
    cuts = []
    for s, e in speech:
        s = snap(max(0.0, s - style.margin), scene_times)
        e = snap(min(dur, e + style.margin), scene_times)
        if e - s >= 0.4:
            cuts.append((s, e))

    cuts = cuts[:600]
    out_dur = sum(e - s for s, e in cuts)
    stats = {
        "silence_removed": round(max(0.0, dur - out_dur), 2),
        "segments": len(cuts),
        "input_duration": round(dur, 2),
        "output_duration": round(out_dur, 2),
    }
    return cuts, stats


def _energy_at(energy, hop, t):
    i = int(t / hop)
    if energy and 0 <= i < len(energy):
        return float(energy[i])
    return 0.0


def plan_punch_ins(analysis, motion, cuts, style):
    """Pick high-energy moments (audio + motion peaks) for dynamic zooms,
    with minimum spacing, away from cut points."""
    if not style.punch_ins:
        return []
    punches = []
    hop = analysis.hop or 0.5
    min_gap = 8.0
    last = -10.0
    for (cs, ce) in cuts:
        t = cs + 2.0
        best_t, best_score = None, 0.0
        while t < ce - style.punch_len:
            score = _energy_at(analysis.energy, hop, t)
            if motion is not None:
                idx = int(t * motion["fps"])
                if 0 <= idx < len(motion["motion"]):
                    score += float(motion["motion"][idx]) * 0.5
            if score > best_score:
                best_score, best_t = score, t
            t += 1.0
        if best_t is not None and best_score > 0.15 and best_t - last >= min_gap:
            punches.append({
                "start": round(best_t, 2),
                "end": round(best_t + style.punch_len, 2),
                "zoom": style.punch_zoom,
            })
            last = best_t
    return punches[:12]


def plan_highlights(analysis, motion, style, n_clips, clip_duration):
    """Score sliding windows (audio energy + motion + scene density + speech
    coverage) and pick the top non-overlapping windows."""
    dur = analysis.duration
    if dur <= 0:
        return []
    clip_len = min(clip_duration, dur)
    if dur <= clip_len + 2:
        return [{"start": 0.0, "end": dur, "score": 1.0}]

    hop = analysis.hop or 0.5
    step = max(0.5, clip_len / 14.0)
    scene_times = analysis.scene_times or []
    windows = []
    t = 0.0
    while t + clip_len <= dur:
        score = 0.0
        if analysis.energy and hop > 0:
            i0, i1 = int(t / hop), int((t + clip_len) / hop)
            seg = np.asarray(analysis.energy[i0:i1], dtype=np.float32)
            if seg.size:
                score += float(np.mean(seg)) * 40.0
                score += float(np.mean(seg >= max(1e-4, np.mean(seg) * 0.6))) * 10.0
        if motion is not None:
            i0, i1 = int(t * motion["fps"]), int((t + clip_len) * motion["fps"])
            mseg = motion["motion"][i0:i1]
            if mseg.size:
                score += float(np.mean(mseg)) * 25.0
        score += 8.0 * sum(1 for s in scene_times if t < s < t + clip_len)
        center = t + clip_len / 2
        score *= 1.0 + 0.35 * (1.0 - abs(center - dur / 2) / max(dur / 2, 1))
        windows.append((t, t + clip_len, score))
        t += step

    windows.sort(key=lambda w: -w[2])
    picked = []
    for s, e, sc in windows:
        if all(e <= p["start"] + 0.5 or s >= p["end"] - 0.5 for p in picked):
            picked.append({"start": round(s, 2), "end": round(e, 2),
                           "score": round(float(sc), 2)})
        if len(picked) >= n_clips:
            break
    picked.sort(key=lambda p: p["start"])
    return picked


def resolve_crop(brief_crop, brief_platforms, mode):
    if brief_crop:
        return brief_crop
    for p in brief_platforms:
        if p in ("tiktok", "shorts", "reels"):
            return "9:16"
    return "9:16" if mode == "highlights" else "original"


def build_plan(analysis, options, motion=None, brief=None, style=None):
    """options: mode, crop, shorts_count, shorts_duration, music_duck, reframe.
    brief: editor.understanding.Brief. style: editor.styles.EditStyle."""
    plan = EditPlan()
    stats = {}
    mode = options.get("mode", "clean")
    plan.preset = style.key if style else "balanced"

    trims = plan_intro_outro(analysis, motion)
    plan.trims = trims
    if trims:
        stats["intro_outro_trimmed"] = round(sum(e - s for s, e in trims), 2)

    cuts, st = plan_clean_cut(analysis, style)
    if trims:
        kept = []
        for (cs, ce) in cuts:
            s, e = cs, ce
            overlaps = any(not (e <= ts or s >= te) for (ts, te) in trims)
            if overlaps:
                if s < trims[0][1] and e > trims[0][0]:
                    if e > trims[0][1]:
                        kept.append((trims[0][1], e))
                elif e > trims[-1][0] and s < trims[-1][1]:
                    if s < trims[-1][0]:
                        kept.append((s, trims[-1][0]))
            else:
                kept.append((s, e))
        cuts = [(s, e) for (s, e) in kept if e - s > 0.4]
    plan.cuts = cuts
    stats.update(st)

    plan.punch_ins = plan_punch_ins(analysis, motion, cuts, style)
    stats["punch_ins"] = len(plan.punch_ins)

    if mode in ("highlights", "full"):
        n = options.get("shorts_count") or style.shorts_count
        d = options.get("shorts_duration") or style.shorts_duration
        plan.shorts = plan_highlights(analysis, motion, style, int(n), float(d))
        stats["shorts"] = len(plan.shorts)

    platforms = []
    if brief is not None:
        platforms = getattr(brief, "platforms", []) or []
    plan.crop = resolve_crop(options.get("crop", ""), platforms, mode)
    plan.reframe_main = bool(options.get("reframe", True)) and plan.crop != "original"
    plan.reframe_shorts = bool(options.get("reframe", True))
    plan.music_duck = bool(options.get("music_duck", False))

    if plan.cuts:
        plan.output_duration = sum(e - s for s, e in plan.cuts)
    plan.stats = stats
    return plan
