"""End-to-end pipeline: analyze -> plan -> (transcribe) -> render -> report."""
import os
import traceback

from .analyze import analyze, detect_scenes
from .ffmpeg_utils import probe
from .planner import build_plan
from .render import render_main, render_shorts
from .subtitles import remap_to_cuts, transcribe, write_ass, write_srt


class Progress:
    """Simple named-step progress tracker (0..100 overall)."""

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


def run_pipeline(job, input_path, out_dir, options):
    """Runs in a worker thread. Mutates `job` dict used by the API."""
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
        prog.log(f"{len(scene_times)} scènes détectées")

        prog.stage("Analyse audio", 12)
        analysis = analyze(input_path, info)
        analysis.scene_times = scene_times
        if analysis.has_audio:
            prog.log(
                f'{len(analysis.speech)} segments de parole, '
                f'{analysis.silence_ratio * 100:.0f}% de silence'
            )
        else:
            prog.log("Pas de piste audio détectée")

        prog.stage("Plan de montage", 22)
        plan = build_plan(analysis, options)
        prog.log(f"Plan: {len(plan.cuts)} segments, {len(plan.shorts)} shorts")

        seg_events = None
        if options.get("subtitles") and analysis.has_audio:
            prog.stage("Transcription IA (whisper)", 30)
            try:
                raw = transcribe(
                    input_path,
                    model_size=options.get("model_size", "small"),
                    language=options.get("language") or None,
                    progress_cb=lambda p: prog.stage(
                        "Transcription IA (whisper)", 30 + int(p * 25)
                    ),
                )
                seg_events = raw
                prog.log(f"{len(raw)} segments transcrits")
            except Exception as exc:
                prog.log(f"Transcription impossible: {exc}")

        main_out = os.path.join(out_dir, f"{base}_auto.mp4")
        shorts_out = []
        if plan.shorts:
            for i, _ in enumerate(plan.shorts, 1):
                shorts_out.append(os.path.join(out_dir, f"{base}_short_{i}.mp4"))

        produce_main = options.get("mode") != "highlights"
        end_main = 30
        if produce_main:
            start_main = 40 if plan.shorts else 30
            main_span = (75 if plan.shorts else 95) - start_main
            prog.stage("Montage du film principal", start_main)

            sub_events_for_main = None
            if seg_events and plan.cuts:
                sub_events_for_main = remap_to_cuts(seg_events, plan.cuts)
            elif seg_events:
                sub_events_for_main = seg_events

            ass_path = None
            if sub_events_for_main:
                ass_path = os.path.join(out_dir, f"{base}.ass")
                write_ass(sub_events_for_main, ass_path,
                          width=info["width"] or 1920,
                          height=info["height"] or 1080)
                write_srt(sub_events_for_main,
                          os.path.join(out_dir, f"{base}.srt"))

            crop = False if plan.shorts else bool(options.get("crop_9_16"))
            render_main(
                input_path, main_out, plan.cuts,
                on_progress=lambda p: prog.stage(
                    "Montage du film principal", start_main + int(p * main_span)
                ),
                crop_9_16=crop,
                ass_events=sub_events_for_main,
                normalize=bool(analysis.has_audio),
            )
            end_main = start_main + main_span

        if plan.shorts:
            prog.stage("Rendu des shorts (9:16)", int(end_main))
            render_shorts(
                input_path, plan.shorts, shorts_out,
                on_progress=lambda p: prog.stage(
                    "Rendu des shorts (9:16)", int(end_main + p * (98 - end_main))
                ),
                normalize=bool(analysis.has_audio),
            )

        prog.stage("Finalisation", 99)
        results = []
        if produce_main and os.path.exists(main_out):
            results.append({"kind": "main", "path": main_out,
                            "name": os.path.basename(main_out)})
        for p in shorts_out:
            if os.path.exists(p):
                results.append({"kind": "short", "path": p,
                                "name": os.path.basename(p)})
        cand = os.path.join(out_dir, base + ".srt")
        if os.path.exists(cand):
            results.append({"kind": "subtitles", "path": cand,
                            "name": os.path.basename(cand)})

        if not results:
            raise RuntimeError("Aucun fichier produit.")

        job["results"] = [
            {"kind": r["kind"], "name": r["name"],
             "url": f"/api/file/{job['id']}/{r['name']}"}
            for r in results
        ]
        job["stats"] = plan.stats
        job["status"] = "done"
        job["progress"] = 100
        prog.log(f"Terminé: {len(results)} fichier(s) produit(s)")
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        prog.log(f"ERREUR: {exc}")
        traceback.print_exc()
