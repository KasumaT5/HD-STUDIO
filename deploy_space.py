"""Deploy HD STUDIO to a Hugging Face Space.

Usage:
    HF_TOKEN=hf_xxx python deploy_space.py [--space KasumaT5/HD-STUDIO]

Creates the Space if needed, syncs the app files, pushes and reports the URL.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = HERE
SPACE_DIR = os.path.join(HERE, "space")

APP_FILES = ["app.py", "cli.py", "requirements.txt"]


def api(method, path, token, payload=None):
    req = urllib.request.Request(
        "https://huggingface.co" + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]


def whoami(token):
    status, body = api("GET", "/api/whoami-v2", token)
    if status != 200:
        raise SystemExit(f"Token invalide (HTTP {status}): {body}")
    return body["name"]


def create_space(token, space_id):
    owner, name = space_id.split("/")
    status, body = api("POST", "/api/repos/create", token, {
        "type": "space", "name": name, "private": False,
        "sdk": "docker", "existsOk": True,
    })
    print(f"create space: HTTP {status}")
    if status not in (200, 201) and "exists" not in str(body):
        raise SystemExit(f"Création du Space impossible: {body}")


def sync_and_push(token, space_id):
    owner, name = space_id.split("/")
    work = tempfile.mkdtemp(prefix="hfspace_")
    url = f"https://{owner}:{token}@huggingface.co/spaces/{space_id}"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")

    cloned = subprocess.run(
        ["git", "clone", url, work], capture_output=True, text=True, env=env,
    )
    if cloned.returncode != 0:
        raise SystemExit("git clone échoué: " + cloned.stderr[:400])

    # Space metadata + Dockerfile
    for f in ("README.md", "Dockerfile"):
        shutil.copy(os.path.join(SPACE_DIR, f), os.path.join(work, f))

    # App code
    for f in APP_FILES:
        shutil.copy(os.path.join(REPO, f), os.path.join(work, f))
    for d in ("editor", "static"):
        dst = os.path.join(work, d)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(os.path.join(REPO, d), dst,
                        ignore=shutil.ignore_patterns(
                            "__pycache__", "*.pyc", "models", "fonts"))

    git = ["git", "-C", work]
    subprocess.run(git + ["add", "-A"], check=True)
    diff = subprocess.run(git + ["status", "--porcelain"],
                          capture_output=True, text=True).stdout.strip()
    if not diff:
        print("Space déjà à jour, rien à pousser.")
        return
    subprocess.run(git + ["-c", "user.name=hd-studio-bot",
                          "-c", "user.email=bot@huggingface.co",
                          "commit", "-m", "Sync HD STUDIO app"], check=True)
    pushed = subprocess.run(git + ["push", "origin", "main"],
                            capture_output=True, text=True, env=env)
    if pushed.returncode != 0:
        raise SystemExit("git push échoué: " + pushed.stderr[:400])
    print(f"Poussé: {len(diff.splitlines())} fichier(s) modifié(s).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="KasumaT5/HD-STUDIO")
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("Définis HF_TOKEN (token Hugging Face en écriture).")

    user = whoami(token)
    print(f"Connecté à Hugging Face en tant que: {user}")
    if not args.space.startswith(user + "/"):
        print(f"ATTENTION: le token appartient à '{user}' mais le Space cible "
              f"'{args.space}'. La création pourrait échouer.")

    create_space(token, args.space)
    sync_and_push(token, args.space)
    print(f"\n✅ Déploiement lancé.")
    print(f"   Site: https://huggingface.co/spaces/{args.space}")
    print(f"   URL directe: https://{args.space.replace('/', '-').lower()}.hf.space")
    print("   Le build prend 3-8 min la première fois.")


if __name__ == "__main__":
    main()
