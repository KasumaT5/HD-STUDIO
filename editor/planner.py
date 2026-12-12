"""The decision engine: turns analysis into a concrete edit plan.

This is the "AI editor brain" — heuristics distilled from open-source
projects like Auto-Editor (silence cutting), PySceneDetect (shot aware
cuts) and highlight-detection pipelines used by shorts generators.
Everything is deterministic, explainable and offline.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EditPlan:
    cuts: list = field(default_factory=list)          # [(start,end)] kept on main timeline
    shorts: list = field(default_factory=list)        # [{"start","end"}] highlight windows
    crop_9_16: bool = False
    output_duration: float = 0.0
    stats: dict = field(default_factory=dict)


def _energy_at(energy, hop, t):
    i = int(t / hop)
    if 0 <= i < len(energy):
        return float(energy[i])
    return 0.0


def merge_close(segments, gap=0.6):
    merged = []
    for s, e in segments:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def plan_clean_cut(analysis, sensitivity=1.0, margin=0.15, max_segments=600,
                   min_segment=0.4, keep_gap=0.8):
    """Auto-Editor style: keep speech, cut dead air, snap cuts to scene
    changes when close (<0.25s) to avoid mid-shot jumps."""
    if not analysis.speech:
        cuts = [(0.0, analysis.duration)] if analysis.duration else []
        return cuts, {"silence_removed": 0.0}

    speech = merge_close(analysis.speech, gap=keep_gap)

    scene_times = set(analysis.scene_times or [])
    cuts = []
    for s, e in speech:
        s = max(0.0, s - margin)
        e = min(analysis.duration, e + margin)
        for st in scene_times:
            if abs(st - s) < 0.25:
                s = st
                break
        for st in scene_times:
            if abs(st - e) < 0.25:
                e = st
                break
        if e - s >= min_segment:
            cuts.append((s, e))

    cuts = cuts[:max_segments]
    out_dur = sum(e - s for s, e in cuts)
    removed = max(0.0, analysis.duration - out_dur)
    stats = {
        "silence_removed": round(removed, 2),
        "segments": len(cuts),
        "input_duration": round(analysis.duration, 2),
        "output_duration": round(out_dur, 2),
    }
    return cuts, stats


def plan_highlights(analysis, energy, hop, n_clips=3, clip_duration=30.0):
    """Score sliding windows by audio energy + scene-change density + speech
    coverage and pick the top non-overlapping windows (brief-style)."""
    dur = analysis.duration
    if dur <= 0:
        return []

    clip_len = min(clip_duration, dur)
    if dur <= clip_len:
        return [{"start": 0.0, "end": dur, "score": 1.0}]

    step = max(hop, clip_len / 12.0)
    windows = []
    t = 0.0
    while t + clip_len <= dur:
        score = 0.0
        if energy and hop > 0:
            i0, i1 = int(t / hop), int((t + clip_len) / hop)
            seg = np.asarray(energy[i0:i1], dtype=np.float32)
            if seg.size:
                score += float(np.mean(seg)) * 40.0
                speech_cov = float(np.mean(seg >= max(1e-4, np.mean(seg) * 0.6)))
                score += speech_cov * 10.0
        sc = analysis.scene_times or []
        score += 8.0 * sum(1 for s in sc if t < s < t + clip_len)
        center = t + clip_len / 2
        score *= 1.0 + 0.35 * (1.0 - abs(center - dur / 2) / (dur / 2))
        windows.append((t, t + clip_len, score))
        t += step

    windows.sort(key=lambda w: -w[2])
    picked = []
    for s, e, sc in windows:
        if all(e <= p["start"] + 0.5 or s >= p["end"] - 0.5 for p in picked):
            picked.append({"start": round(s, 2), "end": round(e, 2), "score": round(sc, 2)})
        if len(picked) >= n_clips:
            break
    picked.sort(key=lambda p: p["start"])
    return picked


def build_plan(analysis, options):
    """options keys: mode ('clean'|'highlights'|'full'), sensitivity,
    remove_silences, shorts_count, shorts_duration, crop_9_16, subtitles."""
    mode = options.get("mode", "clean")
    plan = EditPlan()
    stats = {}

    if mode in ("clean", "full"):
        if options.get("remove_silences", True) and analysis.has_audio:
            cuts, st = plan_clean_cut(
                analysis,
                sensitivity=options.get("sensitivity", 1.0),
            )
            plan.cuts = cuts
            stats.update(st)
        if not plan.cuts:
            plan.cuts = [(0.0, analysis.duration)] if analysis.duration else []
        plan.output_duration = sum(e - s for s, e in plan.cuts)

    if mode in ("highlights", "full"):
        plan.shorts = plan_highlights(
            analysis,
            analysis.energy,
            analysis.hop,
            n_clips=int(options.get("shorts_count", 3)),
            clip_duration=float(options.get("shorts_duration", 30)),
        )
        stats["shorts"] = len(plan.shorts)

    plan.crop_9_16 = bool(options.get("crop_9_16", False)) and mode == "highlights"
    plan.stats = stats
    return plan
