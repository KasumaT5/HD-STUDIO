# 🎬 AutoCut Studio

Monteur vidéo IA **100 % local et gratuit** : déposez une vidéo, l'outil l'analyse et la monte comme un monteur — suppression des silences, coupes aux changements de plans, sous-titres automatiques incrustés et extraction des meilleurs moments en shorts verticaux 9:16.

Aucun compte, aucune clé API, aucun envoi dans le cloud : tout tourne sur votre machine avec **ffmpeg + faster-whisper + numpy**.

## ✨ Fonctionnalités

| Fonction | Description |
|---|---|
| 🧹 Nettoyage auto | Coupe les silences et les temps morts (inspiré d'[Auto-Editor](https://github.com/WyattBlue/auto-editor)) |
| ✂️ Coupes intelligentes | Se cale sur les changements de plans (détection de scènes façon [PySceneDetect](https://github.com/Breakthrough/PySceneDetect)) |
| 💬 Sous-titres IA | Transcription locale [faster-whisper](https://github.com/SYSTRAN/faster-whisper), incrustation stylée + fichier `.srt` |
| ⚡ Shorts auto | Détecte les moments les plus forts (énergie audio + activité visuelle) et exporte des clips verticaux 9:16 |
| 🔊 Son propre | Normalisation loudness EBU R128 (`loudnorm`), fondus d'ouverture/fermeture |
| 🖥️ Interface web | Glisser-déposer, progression en direct, aperçu vidéo, téléchargement |

## 🚀 Installation

```bash
pip install -r requirements.txt
```

ffmpeg est embarqué automatiquement via `imageio-ffmpeg` — rien d'autre à installer.
Les polices de sous-titres (DejaVu) et le modèle whisper se téléchargent automatiquement au premier usage.

## ▶️ Utilisation

```bash
python app.py
```

Puis ouvrez **http://127.0.0.1:8000**

1. Déposez votre vidéo (MP4, MOV, MKV, WEBM, AVI…)
2. Choisissez le mode :
   - **Nettoyage auto** — film principal sans silences
   - **Shorts auto** — extraction des meilleurs moments en 9:16
   - **Complet** — les deux
3. Réglez l'agressivité des coupes, activez les sous-titres IA (choix du modèle tiny/base/small), définissez le nombre et la durée des shorts
4. Suivez la progression en direct, prévisualisez et téléchargez les résultats

### API

| Endpoint | Description |
|---|---|
| `POST /api/upload` | multipart : `video`, `filename`, `mode`, `sensitivity`, `subtitles`, `model_size`, `shorts_count`, `shorts_duration`… |
| `GET /api/job/{id}` | statut, progression, étapes, résultats |
| `GET /api/jobs` | liste des travaux récents |
| `GET /api/file/{job}/{name}` | téléchargement des fichiers produits |

## 🧠 Comment ça marche

Le pipeline (`editor/`) enchaîne :

1. **Analyse** — probe ffmpeg, courbe d'énergie RMS audio (fenêtres de 0,5 s), détection de changements de plans par différences d'images (frames réduites décodées via pipe ffmpeg + numpy)
2. **Plan de montage** — moteur de décision déterministe et explicable :
   - segmentation parole/silence avec seuil adaptatif sur la distribution de loudness
   - alignement des coupes sur les plans détectés (± 0,25 s) pour éviter les coupes mid-shot
   - scoring de fenêtres glissantes (énergie audio + densité de plans + couverture parole) pour les shorts
3. **Transcription** (option) — faster-whisper avec timestamps par mot ; les sous-titres sont **re-calés sur la timeline montée** mot par mot (pas de doublons sur les coupes)
4. **Rendu** — extraction des segments (x264 veryfast) + concat, puis passe finale : loudnorm, fondus, incrustation des sous-titres (libass + police embarquée), recadrage 9:16 centré pour les shorts

## 📁 Structure

```
app.py                 API FastAPI + interface web
editor/
  ffmpeg_utils.py      wrapper ffmpeg (progression, probe)
  analyze.py           scènes, énergie audio, régions de parole
  planner.py           moteur de décision (coupes, shorts)
  subtitles.py         whisper, remap temporel, SRT/ASS
  render.py            rendu ffmpeg (segments, concat, passe finale, shorts)
  fonts/               polices pour sous-titres (DejaVu, téléchargées auto au 1er usage)
static/index.html      interface (vanilla JS, zéro dépendance)
```

## 🔒 Confidentialité

Vos vidéos ne quittent jamais votre machine : traitement local, pas de télémétrie, pas de service tiers. Seuls deux téléchargements automatiques ont lieu au premier usage : le modèle whisper (~75 Mo en tiny, ~460 Mo en small, depuis Hugging Face) et les polices libres DejaVu (~1 Mo, depuis GitHub).

## 🙏 Inspirations

[Auto-Editor](https://github.com/WyattBlue/auto-editor) · [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [AutoCut](https://github.com/aelbakh/AutoCut)

Licence : MIT (les polices DejaVu sont sous leur licence libre [Bitstream Vera](https://dejavu-fonts.github.io/License.html)).
