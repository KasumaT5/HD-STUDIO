# HD STUDIO — Monteur vidéo IA (100 % local, gratuit)

Déposez une vidéo, décrivez ce que vous voulez en une phrase — l'IA analyse
le contenu (son, images, visages, mouvement), choisit un style de montage
expert et produit : montage nettoyé, film dynamique, shorts verticaux 9:16,
sous-titres incrustés, musique synchronisée et timeline JSON réimportable.

## Démarrage

```bash
pip install -r requirements.txt
python app.py            # puis ouvrir http://127.0.0.1:8000
```

## Utilisation sans PC (100 % navigateur, idéal mobile)

Aucun terminal, aucune commande — tout se passe sur github.com :

1. **Ajoute ta vidéo** : dépôt → bouton **`+`** (ou *Add file*) → *Upload files*
   → choisis ta vidéo → dans le champ du nom, tape `videos/` devant le nom
   (ex. `videos/mon_film.mp4`) → *Commit changes*
2. **Lance le montage** : onglet **Actions** → **« Montage auto (HD STUDIO) »**
   → **Run workflow** → écris ton brief (ou laisse vide) → **Run workflow**
3. **Récupère les résultats** : quand le run passe au vert (~5–15 min),
   ouvre-le → section **Artifacts** → télécharge **resultats-montage.zip**
   → extrais le ZIP : tes vidéos montées + shorts + sous-titres sont dedans.

> Astuce : essaie d'abord avec `sample/demo.mp4` (vidéo de test incluse)
> — lance juste le workflow sans rien ajouter.

## Utilisation locale (PC)

## 3 étapes, ~30 secondes d'attention

1. **Glissez votre vidéo** dans la zone de dépôt.
2. **(Optionnel)** Écrivez une phrase décrivant ce que vous voulez, ex. :
   - *« Fais 3 shorts punchy avec sous-titres karaoké pour TikTok »*
   - *« Nettoie les silences et fais un film dynamique avec musique de fond »*
   - *« Film cinématique calme avec sous-titres discrets »*
   Vous pouvez aussi ajouter une musique de fond (l'IA la synchronise et
   baisse automatiquement son volume sous la voix).
3. Cliquez **« ✨ Monter automatiquement »** et attendez. C'est tout.

Sans brief, le mode **Auto** décide de tout : type de montage, style,
format, nombre de shorts.

## Ce que l'IA comprend dans votre brief (FR/EN)

- **Plateforme** : TikTok, YouTube, Shorts, Reels, Instagram…
- **Intention** : nettoyer, résumer, shorts, film complet
- **Ambiance** : punchy, dynamique, cinématique, calme, gaming, vlog…
- **Sous-titres** : karaoké, pop, discrets, aucun
- **Musique** : ajouter une musique / garder l'audio d'origine
- **Format** : 9:16, 16:9, 1:1, nombres (« 3 shorts », « 30 secondes »)

## Detections intégrées

| Détection | Usage |
|---|---|
| Voix / silences (énergie adaptative) | Cuts nets, trims d'intro/outro |
| Transcription Whisper (mots horodatés) | Sous-titres, couverture des moments |
| Scènes (diff d'images numpy) | Coupes alignées aux changements de plan |
| Mouvement + centroïde (OpenCV) | Recadrage suivi du sujet (sendcmd) |
| Visages (YuNet) | Reframe prioritaire sur les visages, shorts verticaux |
| Pics d'énergie + mouvement | Punch-ins, sélection des meilleurs moments |

## Styles automatiques

`talking` (interviews, podcasts) · `dynamic` (vlogs, action) ·
`cinematic` (plans larges, fondus, Ken Burns) · `gaming` (punch-ins rapides) ·
`balanced` — inférés à partir des statistiques de la vidéo + du brief,
puis affinés par l'ambiance demandée.

## Sorties

- `*_main.mp4` — montage principal (silences coupés, punch-ins, reframing)
- `*_short_N.mp4` — shorts 720×1280 avec sous-titres incrustés
- `*.srt` — sous-titres exportables
- `*_timeline.json` — plan de montage complet (segments, shorts, styles)

## API (pour automatiser)

```bash
curl -F video=@input.mp4 -F brief="fais 2 shorts karaoké" \
     http://127.0.0.1:8000/api/upload
# -> {"job_id": "..."}
curl http://127.0.0.1:8000/api/job/<job_id>       # statut, progression, résultats
curl -o out.mp4 http://127.0.0.1:8000/api/file/<job_id>/<fichier>
```

## Paramètres (`POST /api/upload`)

| Champ | Défaut | Valeurs |
|---|---|---|
| `video` | — | fichier (mp4, mov, mkv, webm, avi, ou audio seul) |
| `music` | — | fichier audio optionnel (mp3, wav, m4a, flac, ogg) |
| `brief` | `""` | consigne libre FR/EN (≤ 600 caractères) |
| `mode` | `auto` | `auto`, `clean`, `highlights`, `full` |
| `quality` | `balanced` | `fast`, `balanced`, `quality` |
| `subtitles` | `true` | générer + incruster les sous-titres |
| `language` | auto | code langue (fr, en…) |
| `model_size` | `small` | `tiny`, `base`, `small`, `medium` |
| `shorts_count` | `0` (auto) | 0–10 |
| `shorts_duration` | `0` (auto) | secondes, 0–180 |
| `crop` | auto | `""`, `9:16`, `16:9`, `1:1` |
| `remove_silences` | `true` | coupe des silences |

## Architecture

```
app.py                  API FastAPI + jobs en arrière-plan
editor/
  understanding.py      brief en langage naturel -> intentions structurées
  analyze.py            scènes, énergie audio, régions de parole
  vision.py             mouvement, visages YuNet, courbe de reframing
  styles.py             presets de montage + styles de sous-titres
  planner.py            plan de montage (cuts, punch-ins, shorts, crop)
  subtitles.py          Whisper -> SRT + ASS (karaoké/pop/clean)
  render.py             rendu ffmpeg (reframe sendcmd, zoompan, ducking)
  pipeline.py           orchestration complète
static/index.html       interface web
```

## Notes techniques

- ffmpeg statique via `imageio-ffmpeg` (aucune installation système requise).
- Polices DejaVu téléchargées automatiquement au premier rendu sous-titré.
- Modèle YuNet téléchargé automatiquement (détection de visages).
- Whisper tourne en `int8` : ~2 Go de RAM suffisent.
