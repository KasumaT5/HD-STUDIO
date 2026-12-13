"""HD STUDIO — ligne de commande.

Utilisé par le workflow GitHub Actions (montage sans PC) ou en local :
    python cli.py --input ma_video.mp4 --brief "fais 3 shorts karaoké"
"""
import argparse
import json
import os
import sys

from editor.pipeline import run_pipeline


def build_job(job_id="cli"):
    return {
        "id": job_id,
        "filename": "",
        "options": {},
        "status": "queued",
        "progress": 0,
        "stage": "Initialisation",
        "log": [],
        "results": [],
        "stats": {},
        "style": {},
        "error": None,
        "input_info": {},
    }


def find_video(path):
    if os.path.isfile(path):
        return path
    candidates = []
    for root in ("videos", "sample"):
        if not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")):
                    candidates.append(os.path.join(dirpath, f))
    if not candidates:
        raise SystemExit(
            "Vidéo introuvable. Mets ta vidéo dans le dossier videos/ du dépôt "
            "(ou passe --input avec le chemin exact)."
        )
    return max(candidates, key=os.path.getmtime)


def main():
    p = argparse.ArgumentParser(description="HD STUDIO — monteur IA")
    p.add_argument("--input", default="", help="chemin de la vidéo (vide = auto)")
    p.add_argument("--out", default="outputs", help="dossier de sortie")
    p.add_argument("--brief", default="", help="consigne libre FR/EN")
    p.add_argument("--mode", default="auto",
                   choices=["auto", "clean", "highlights", "full"])
    p.add_argument("--quality", default="balanced",
                   choices=["fast", "balanced", "quality"])
    p.add_argument("--no-subtitles", action="store_true")
    p.add_argument("--language", default="")
    p.add_argument("--model-size", default="small",
                   choices=["tiny", "base", "small", "medium"])
    p.add_argument("--shorts-count", type=int, default=0)
    p.add_argument("--shorts-duration", type=float, default=0)
    p.add_argument("--crop", default="", choices=["", "9:16", "16:9", "1:1"])
    p.add_argument("--keep-silences", action="store_true")
    p.add_argument("--music", default="", help="chemin d'une musique de fond")
    args = p.parse_args()

    video = find_video(args.input) if args.input else find_video("videos")
    print(f"Vidéo sélectionnée: {video}", flush=True)

    job = build_job(os.path.splitext(os.path.basename(video))[0][:12])
    options = {
        "brief": (args.brief or "")[:600],
        "mode": args.mode,
        "quality": args.quality,
        "subtitles": not args.no_subtitles,
        "language": args.language.strip().lower()[:8],
        "model_size": args.model_size,
        "shorts_count": max(0, min(10, args.shorts_count)),
        "shorts_duration": max(0, min(180, args.shorts_duration)),
        "crop": args.crop,
        "remove_silences": not args.keep_silences,
    }

    music_path = args.music if args.music and os.path.isfile(args.music) else None
    if args.music and not music_path:
        print(f"AVERTISSEMENT: musique introuvable: {args.music}", flush=True)

    run_pipeline(job, video, args.out, options, music_path)

    for line in job["log"]:
        print("·", line, flush=True)
    if job["status"] != "done":
        print(f"ERREUR: {job['error']}", file=sys.stderr, flush=True)
        sys.exit(1)
    print("RESULTATS:")
    for r in job["results"]:
        print(f"  {r['kind']}: {r['name']}", flush=True)
    print(json.dumps({"stats": job["stats"], "style": job["style"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
