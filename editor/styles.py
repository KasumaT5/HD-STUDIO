"""Edit style presets: platform framing, pacing and subtitle looks.

The planner picks a preset automatically from content analysis
(talking-head vs dynamic footage), or from the user's brief
("punchy pour TikTok", "calme et cinematique", ...).
"""
from dataclasses import dataclass, field


@dataclass
class SubStyle:
    name: str = "clean"
    font_size_ratio: float = 0.045
    marginv_ratio: float = 0.12
    alignment: int = 2              # ASS numpad alignment (2=bottom center)
    primary: str = "&H00FFFFFF"     # white
    highlight: str = "&H0000D7FF"   # warm orange (karaoke fill)
    outline: str = "&H00101010"
    bold: int = -1
    outline_px_ratio: float = 0.0035
    words_per_event: int = 7        # grouping for non-karaoke styles
    karaoke: bool = False
    uppercase: bool = False


@dataclass
class EditStyle:
    key: str
    label: str
    # pacing
    sensitivity: float = 1.0        # silence-cut aggressiveness
    keep_gap: float = 0.8
    margin: float = 0.15
    max_gap_cut: float = 1.5        # silences longer than this are cut
    # looks
    fades: bool = True
    ken_burns: bool = False         # subtle zoom on shorts
    punch_ins: bool = True          # dynamic zooms on energy peaks (16:9)
    punch_zoom: float = 1.10
    punch_len: float = 2.0
    # subtitles
    sub_style: str = "clean"
    # shorts
    shorts_count: int = 3
    shorts_duration: float = 30.0
    min_short: float = 12.0


PRESETS = {
    "talking": EditStyle(
        key="talking", label="Prise de parole / podcast",
        sensitivity=1.15, keep_gap=0.55, margin=0.12,
        fades=False, punch_ins=False,
        sub_style="clean", shorts_count=3, shorts_duration=45,
    ),
    "dynamic": EditStyle(
        key="dynamic", label="Vlog / action",
        sensitivity=1.3, keep_gap=0.7, margin=0.1,
        fades=True, ken_burns=True, punch_ins=True, punch_zoom=1.12,
        sub_style="pop", shorts_count=3, shorts_duration=25,
    ),
    "cinematic": EditStyle(
        key="cinematic", label="Cinématique",
        sensitivity=0.7, keep_gap=1.2, margin=0.3,
        fades=True, punch_ins=False,
        sub_style="minimal", shorts_count=2, shorts_duration=35,
    ),
    "gaming": EditStyle(
        key="gaming", label="Gaming / streams",
        sensitivity=1.4, keep_gap=0.5, margin=0.08,
        fades=False, ken_burns=True, punch_ins=True, punch_zoom=1.15,
        punch_len=1.5, sub_style="pop", shorts_count=4, shorts_duration=20,
    ),
    "balanced": EditStyle(
        key="balanced", label="Équilibré",
        sensitivity=1.0, keep_gap=0.8, margin=0.15,
        fades=True, punch_ins=True,
        sub_style="clean", shorts_count=3, shorts_duration=30,
    ),
}

SUB_STYLES = {
    "clean": SubStyle(name="clean"),
    "pop": SubStyle(
        name="pop", font_size_ratio=0.06, marginv_ratio=0.16,
        highlight="&H0000D7FF", outline_px_ratio=0.005, words_per_event=4,
        uppercase=True,
    ),
    "karaoke": SubStyle(
        name="karaoke", font_size_ratio=0.055, marginv_ratio=0.18,
        highlight="&H0000D7FF", outline_px_ratio=0.005, words_per_event=5,
        karaoke=True,
    ),
    "minimal": SubStyle(
        name="minimal", font_size_ratio=0.036, marginv_ratio=0.08,
        bold=0, outline_px_ratio=0.002, words_per_event=9,
    ),
}


def infer_preset(analysis, motion=None):
    """Pick the best preset from content signals when the user gave no
    explicit style."""
    speech_ratio = 1.0 - analysis.silence_ratio if analysis.has_audio else 0.0
    motion_mean = motion["quality"]["motion_mean"] if motion else 0.1
    frozen = motion["quality"]["frozen_ratio"] if motion else 0.0

    if speech_ratio > 0.55 and motion_mean < 0.18:
        return "talking"
    if motion_mean > 0.4 or (motion_mean > 0.25 and speech_ratio < 0.4):
        return "dynamic"
    if frozen > 0.5 and speech_ratio < 0.3:
        return "cinematic"
    if 0.2 <= speech_ratio <= 0.75 and motion_mean >= 0.18:
        return "gaming" if motion_mean > 0.5 else "dynamic"
    return "balanced"


def resolve_sub_style(preset_key, brief_subtitles):
    style_key = PRESETS[preset_key].sub_style
    if brief_subtitles == "on":
        style_key = "karaoke" if style_key in ("pop",) else style_key
    return SUB_STYLES[style_key]


def mood_override(preset_key, brief_moods):
    """A brief mood can shift the auto-detected preset."""
    if not brief_moods:
        return preset_key
    mood = brief_moods[0]
    if mood in ("punchy",):
        return "dynamic" if preset_key in ("balanced", "talking") else preset_key
    if mood in ("calm",):
        return "cinematic" if preset_key in ("balanced", "dynamic") else preset_key
    if mood in ("pro",):
        return "talking" if preset_key in ("balanced", "dynamic") else preset_key
    if mood in ("fun",):
        return "gaming" if preset_key in ("balanced",) else preset_key
    return preset_key
