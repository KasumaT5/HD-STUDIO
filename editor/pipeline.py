"""End-to-end pipeline v2.

analyze -> vision -> understand brief -> decide style & plan
-> (transcribe) -> render (main + shorts) -> timeline export.
"""
import json
import os
import traceback

from .analyze import analyze, detect_scenes
from .ffmpeg_utils import probe
from .planner import build_plan
from .render import render_main, render_shorts
from .styles import PRESETS, infer_preset, mood_override, resolve_sub_style
from .subtitles import remap_to_cuts, transcribe, write_srt
from .understanding import brief_summary, parse_brief
from .vision import build_reframe_track, face_track, motion_curve


class Progress:
    def __init__(self, job):
        self.job = job

    def stage(self, name, weight=None):
        self.job["stage"] = name
        if weight is not None:
            self.job["progress"] = int(weight)
        self.log(name)

    def log(self, msg):
        self.job["log"].append(msg)
        if len(self.job["log"]) > 400:
            del self.job["log"][: len(self.job["log"]) - 400]


def _decide_mode(brief, analysis, options):
    """Resolve the final mode from brief + analysis when not explicit."""
    mode = options.get("mode", "auto")
    if mode != "auto":
        return mode
    actions = getattr(brief, "actions", []) or []
    if "full_movie" in actions or (analysis.duration or 0) > 600:
        return "full"
    if "shorts" in actions and "clean" not in actions:
        return "highlights"
    return "clean"


def run_pipeline(job, input_path, out_dir, options, music_path=None):
    prog = Progress(job)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(input_path))[0][:40] or "video"
    try:
        job["status"] = "running"
        prog.stage("Analyse du fichier", 2)
        info = probe(input_path)
        if info["duration"] <= 0:
            raise RuntimeError("Fichier vidéo illisible ou durée nulle.")
        job["input_info"] = {
            "duration": round(info["duration"], 1),
            "resolution": f'{info["width"]}x{info["height"]}',
            "fps": round(info["fps"], 2),
        }

        prog.stage("Détection des scènes", 6)
        scene_times = detect_scenes(input_path)
        prog.log(f"{len(scene_times)} plans détectés")

        prog.stage("Analyse audio & parole", 12)
        analysis = analyze(input_path, info)
        analysis.scene_times = scene_times
        if analysis.has_audio:
            prog.log(
                f'{len(analysis.speech)} segments de parole · '
                f'{analysis.silence_ratio * 100:.0f}% de silence'
            )
        else:
            prog.log("Pas de piste audio — montage visuel uniquement")

        prog.stage("Analyse visuelle (mouvement, qualité)", 20)
        motion = motion_curve(input_path)
        faces = None
        if motion:
            q = motion["quality"]
            prog.log(
                f'mouvement moyen {q["motion_mean"] * 100:.0f}% · '
                f'images figées {q["frozen_ratio"] * 100:.0f}%'
            )
            faces = face_track(input_path)
            if faces:
                prog.log(
                    f"Sujet détecté ({len(faces)} visages) — recadrage intelligent"
                )
            else:
                prog.log("Aucun visage — cadrage sur le centre d'action")

        prog.stage("Compréhension de ta demande", 28)
        brief = parse_brief(options.get("brief", ""))
        for part in brief_summary(brief):
            prog.log(f"Intention: {part}")

        preset_key = infer_preset(analysis, motion)
        preset_key = mood_override(preset_key, getattr(brief, "moods", []))
        style = PRESETS[preset_key]
        prog.log(f"Style auto: {style.label}")

        if getattr(brief, "shorts_count", 0):
            options["shorts_count"] = brief.shorts_count
        if getattr(brief, "shorts_duration", 0):
            options["shorts_duration"] = brief.shorts_duration
        if getattr(brief, "crop", ""):
            options["crop"] = brief.crop
        if getattr(brief, "subtitles", "") == "off":
            options["subtitles"] = False
        elif getattr(brief, "subtitles", "") == "on" and analysis.has_audio:
            options["subtitles"] = True

        mode = _decide_mode(brief, analysis, options)
        options["mode"] = mode
        prog.log(f"Mode: {mode}")

        prog.stage("Plan de montage", 34)
        plan = build_plan(analysis, options, motion=motion, brief=brief, style=style)
        prog.log(
            f"Plan: {len(plan.cuts)} segments · {len(plan.shorts)} shorts · "
            f'{len(plan.punch_ins)} punch-ins · format {plan.crop}'
        )
        job["stats"] = plan.stats
        job["style"] = {
            "preset": style.label,
            "sub_style": resolve_sub_style(
                preset_key, getattr(brief, "subtitles", "")
            ).name,
        }

        seg_events = None
        sub_style = resolve_sub_style(preset_key, getattr(brief, "subtitles", ""))
        if options.get("subtitles") and analysis.has_audio:
            prog.stage("Transcription IA (whisper)", 38)
            try:
                raw = transcribe(
                    input_path,
                    model_size=options.get("model_size", "small"),
                    language=options.get("language") or None,
                    progress_cb=lambda p: prog.stage(
                        "Transcription IA (whisper)", 38 + int(p * 22)
                    ),
                )
                seg_events = raw
                prog.log(f"{len(raw)} segments transcrits")
            except Exception as exc:
                prog.log(f"Transcription impossible: {exc}")

        reframe_keyframes = None
        if motion and (plan.reframe_main or plan.reframe_shorts):
            reframe_keyframes = build_reframe_track(motion, faces)

        main_out = os.path.join(out_dir, f"{base}_auto.mp4")
        shorts_out = [os.path.join(out_dir, f"{base}_short_{i}.mp4")
                      for i in range(1, len(plan.shorts) + 1)]

        quality = options.get("quality", "balanced")
        produce_main = mode != "highlights"
        end_main = 35
        if produce_main:
            start_main = 40 if plan.shorts else 30
            main_span = (78 if plan.shorts else 96) - start_main
            prog.stage("Montage du film principal", start_main)

            sub_events_for_main = None
            if seg_events:
                sub_events_for_main = remap_to_cuts(seg_events, plan.cuts) \
                    if plan.cuts else seg_events
                if sub_events_for_main:
                    write_srt(sub_events_for_main,
                              os.path.join(out_dir, f"{base}.srt"))

            crop = plan.crop if plan.reframe_main else "original"
            render_main(
                input_path, main_out, plan.cuts,
                on_progress=lambda p: prog.stage(
                    "Montage du film principal",
                    start_main + int(p * main_span),
                ),
                crop=crop,
                reframe=plan.reframe_main,
                reframe_keyframes=reframe_keyframes if plan.reframe_main else None,
                ass_events=sub_events_for_main,
                sub_style=sub_style,
                punches=plan.punch_ins,
                music_path=music_path,
                normalize=bool(analysis.has_audio),
                fades=style.fades,
                quality=quality,
                src_fps=info["fps"] or 25.0,
            )
            end_main = start_main + main_span

        if plan.shorts:
            prog.stage("Rendu des shorts (9:16)", int(end_main))
            render_shorts(
                input_path, plan.shorts, shorts_out,
                keyframes=reframe_keyframes,
                sub_events=seg_events if options.get("subtitles") else None,
                sub_style=sub_style,
                ken_burns=style.ken_burns,
                normalize=bool(analysis.has_audio),
                quality=quality,
                src_fps=info["fps"] or 25.0,
                on_progress=lambda p: prog.stage(
                    "Rendu des shorts (9:16)", int(end_main + p * (97 - end_main))
                ),
            )

        prog.stage("Export de la timeline", 98)
        timeline = {
            "input": os.path.basename(input_path),
            "style": preset_key,
            "mode": mode,
            "cuts": [list(c) for c in plan.cuts],
            "trims": [list(t) for t in plan.trims],
            "punch_ins": plan.punch_ins,
            "shorts": plan.shorts,
            "crop": plan.crop,
            "stats": plan.stats,
        }
        with open(os.path.join(out_dir, f"{base}_timeline.json"), "w",
                  encoding="utf-8") as f:
            json.dump(timeline, f, indent=2, ensure_ascii=False)

        results = []
        if produce_main and os.path.exists(main_out):
            results.append({"kind": "main", "path": main_out,
                            "name": os.path.basename(main_out)})
        for p in shorts_out:
            if os.path.exists(p):
                results.append({"kind": "short", "path": p,
                                "name": os.path.basename(p)})
        srt = os.path.join(out_dir, f"{base}.srt")
        if os.path.exists(srt):
            results.append({"kind": "subtitles", "path": srt,
                            "name": os.path.basename(srt)})
        results.append({"kind": "timeline",
                        "path": os.path.join(out_dir, f"{base}_timeline.json"),
                        "name": f"{base}_timeline.json"})

        if not results:
            raise RuntimeError("Aucun fichier produit.")

        job["results"] = [
            {"kind": r["kind"], "name": r["name"],
             "url": f"/api/file/{job['id']}/{r['name']}"}
            for r in results
        ]
        job["status"] = "done"
        job["progress"] = 100
        prog.log(f"Terminé: {len(results)} fichier(s) produit(s)")
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        prog.log(f"ERREUR: {exc}")
        traceback.print_exc()
