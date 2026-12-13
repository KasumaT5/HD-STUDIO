"""Brief understanding: turns a free-text instruction (FR or EN) into
structured editing intents.

Rule-based NLP with synonym matching — deterministic, instant, offline.
The planner merges these intents with content analysis so the edit always
reflects what the user asked *and* what the video actually contains.
"""
import re
import unicodedata
from dataclasses import dataclass, field

PLATFORMS = {
    "tiktok": ["tiktok", "ticktok"],
    "shorts": ["shorts", "youtube shorts", "yt shorts"],
    "reels": ["reels", "reel", "instagram", "insta"],
    "youtube": ["youtube", "long format", "long format", "chaine"],
    "podcast": ["podcast", "audio", "interview"],
}

MOODS = {
    "punchy": ["punchy", "dynamique", "dynamic", "rapide", "fast", "energique",
               "energetic", "scale", "hype", "viral", "percute"],
    "calm": ["calme", "calm", "doux", "soft", "slow", "lent", "chill",
             "relax", "cinematique", "cinematic", "documentaire"],
    "pro": ["pro", "professionnel", "corporate", "sobre", "clean", "expert"],
    "fun": ["fun", "funny", "drole", "humour", "meme", "marrant"],
}

SUBTITLE_ORDER = ["off", "on"]

SUBTITLE_WISH = {
    "on": ["sous-titre", "soustitre", "sous titre", "subtitle", "caption",
           "legende", "texte a l'ecran", "texte incruste", "karaoke"],
    "off": ["sans sous-titre", "pas de sous-titre", "no subtitle",
            "without subtitle", "pas de texte"],
}

MUSIC_ORDER = ["keep", "add"]

MUSIC_WISH = {
    "add": ["musique de fond", "ajoute musique", "background music", "music",
            "musique", "bande son", "soundtrack", "son d'ambiance"],
    "keep": ["garde la musique", "keep music", "musique originale"],
}

ACTIONS = {
    "clean": ["nettoie", "clean", "coupe les silences", "remove silence",
              "supprime les silences", "coupe les blancs", "tighten"],
    "shorts": ["short", "shorts", "extrait", "extraits", "moments forts",
               "highlights", "clips", "viral", "meilleurs moments"],
    "full_movie": ["film", "montage complet", "video complete", "video finale",
                   "vlog", "episode"],
}

CROPS = {
    "9:16": ["vertical", "9:16", "portrait", "tiktok", "shorts", "reels",
             "telephone", "mobile"],
    "16:9": ["horizontal", "16:9", "paysage", "landscape", "youtube"],
    "1:1": ["carre", "square", "1:1", "feed"],
}

NUM_WORDS = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5,
    "six": 6, "sept": 7, "huit": 8, "neuf": 9, "dix": 10,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

SEC_WORDS = {
    "s": 1, "sec": 1, "secs": 1, "seconde": 1, "secondes": 1, "second": 1,
    "seconds": 1, "min": 60, "minute": 60, "minutes": 60,
}


@dataclass
class Brief:
    raw: str = ""
    platforms: list = field(default_factory=list)
    moods: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    subtitles: str = ""          # "", "on", "off"
    music: str = ""              # "", "add", "keep"
    crop: str = ""               # "", "9:16", "16:9", "1:1"
    shorts_count: int = 0
    shorts_duration: float = 0.0
    keywords: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _norm(text):
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("'", " ").replace("’", " ")
    text = re.sub(r"[^a-z0-9:.\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _term_re(term):
    return re.compile(rf"\b{re.escape(term)}(?:s|es)?\b")


def _find_any(text, table):
    found = []
    for key, terms in table.items():
        for term in terms:
            if _term_re(term).search(text):
                found.append(key)
                break
    return found


def parse_brief(raw_brief):
    """Extract intents from free text. Returns a Brief (all fields may be
    empty — absence means 'let the analysis decide')."""
    text = _norm(raw_brief or "")
    brief = Brief(raw=raw_brief or "")

    if not text:
        return brief

    brief.platforms = _find_any(text, PLATFORMS)
    brief.moods = _find_any(text, MOODS)
    brief.actions = _find_any(text, ACTIONS)
    brief.crop_candidates = _find_any(text, CROPS)

    for key in SUBTITLE_ORDER:
        if any(_term_re(t).search(text) for t in SUBTITLE_WISH[key]):
            brief.subtitles = key
            break
    for key in MUSIC_ORDER:
        if any(_term_re(t).search(text) for t in MUSIC_WISH[key]):
            brief.music = key
            break

    for key, terms in CROPS.items():
        if any(_term_re(t).search(text) for t in terms):
            brief.crop = key
            break

    m = re.search(r"(\d+)\s*(short|clips?|extraits?|videos?|moments?)", text)
    if m:
        brief.shorts_count = int(m.group(1))
    else:
        for word, num in NUM_WORDS.items():
            if re.search(rf"\b{word}\s+(short|clips?|extraits?)", text):
                brief.shorts_count = num
                break

    m = re.search(r"(\d+)\s*(s|sec|secs|seconde|secondes|second|seconds|min|minutes?)\b", text)
    if m:
        brief.shorts_duration = int(m.group(1)) * SEC_WORDS.get(m.group(2), 1)
    else:
        m = re.search(r"\b(\d+)\s*(s|sec|seconde|secondes)\b", text)
        if m and 5 <= int(m.group(1)) <= 180:
            brief.shorts_duration = int(m.group(1))

    m = re.search(r"(?:sur|about|speak|parle| parle de|talk(?:ing)? about)\s+([\w\s'-]{3,40})", text)
    if m:
        kw = m.group(1).strip()
        if kw and kw not in ("de", "des", "du", "la", "le", "les"):
            brief.keywords = kw.split()[:4]

    return brief


def brief_summary(brief):
    parts = []
    if brief.platforms:
        parts.append(f"plateforme: {', '.join(brief.platforms)}")
    if brief.moods:
        parts.append(f"style: {', '.join(brief.moods)}")
    if brief.actions:
        parts.append(f"actions: {', '.join(brief.actions)}")
    if brief.crop:
        parts.append(f"format: {brief.crop}")
    if brief.subtitles:
        parts.append(f"sous-titres: {brief.subtitles}")
    if brief.music:
        parts.append(f"musique: {brief.music}")
    if brief.shorts_count:
        parts.append(f"{brief.shorts_count} shorts")
    if brief.shorts_duration:
        parts.append(f"{int(brief.shorts_duration)}s par short")
    return parts
