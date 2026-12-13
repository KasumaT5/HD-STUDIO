"""Déploie HD STUDIO sur Modal et affiche l'URL publique.

Usage:
    MODAL_TOKEN_ID=ak-... MODAL_TOKEN_SECRET=as-... python deploy_modal.py
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CTX = os.path.join(HERE, "modal_ctx")


def build_ctx():
    if os.path.exists(CTX):
        shutil.rmtree(CTX)
    os.makedirs(CTX)
    for f in ("app.py", "cli.py", "requirements.txt"):
        shutil.copy(os.path.join(HERE, f), CTX)
    for d in ("editor", "static"):
        shutil.copytree(
            os.path.join(HERE, d), os.path.join(CTX, d),
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "models"),
        )
    keep = os.path.join(CTX, "editor", "fonts", ".gitkeep")
    open(keep, "w").close()


def main():
    build_ctx()
    env = dict(os.environ)
    for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        if not env.get(k):
            raise SystemExit(f"Variable manquante: {k}")
    res = subprocess.run(
        [sys.executable, "-m", "modal", "deploy", "modal_app.py", "--name", "hd-studio"],
        cwd=HERE, env=env, capture_output=True, text=True,
    )
    print(res.stdout[-3000:])
    if res.returncode != 0:
        print(res.stderr[-3000:], file=sys.stderr)
        raise SystemExit(res.returncode)
    for line in res.stdout.splitlines():
        if "modal.run" in line or "Created" in line:
            print(">>>", line.strip())


if __name__ == "__main__":
    main()
