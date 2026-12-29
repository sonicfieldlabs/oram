"""oram.command.grammar — text normalization, entity extraction, and rule matching.

implements the deterministic command parser:
1. normalize text
2. extract layer references
3. extract durations
4. match rules
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from oram.command.schemas import (
    VALID_EFFECTS,
    AnalyzeMixAction,
    ApplyEffectAction,
    ClearLayerAction,
    EffectParameters,
    ExportMixAction,
    ForkLayerAction,
    GenerateFromAction,
    GenerateLayerAction,
    KillAudioAction,
    ListenAction,
    MuteLayerAction,
    NameSessionAction,
    OpenSessionAction,
    OramAction,
    OverdubAction,
    QuitAction,
    RecordAction,
    RedoAction,
    RegenerateAction,
    RemoveEffectAction,
    RetriggerAction,
    SaveSessionAction,
    SelectLayerAction,
    SetModeAction,
    SetPanAction,
    SetVolumeAction,
    SoloLayerAction,
    StopRecordingAction,
    UndoAction,
    UnknownAction,
)

# word-to-number mapping for layer references and durations
WORD_NUMBERS: dict[str, float] = {
    "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "sixteen": 16, "twenty": 20, "thirty": 30, "sixty": 60,
    "half": 0.5,  # "volume half", "half speed"
}
NUMBER_WORD_PATTERN = "|".join(sorted(WORD_NUMBERS, key=len, reverse=True))


@dataclass
class ExtractedEntities:
    """entities extracted from normalized text."""

    layer: int | None = None
    duration_seconds: float | None = None
    bars: int | None = None
    semitones: float | None = None
    raw: str = ""


def normalize(text: str) -> str:
    """normalize command text: lowercase, strip punctuation, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s.+-]", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\.+$", "", text).strip()
    return text


def _seconds(text: str) -> float | None:
    """Read the complete token before the unit, including spoken decimals."""
    unit = re.search(r"\bseconds?\b", text)
    if unit is None:
        return None
    prefix = text[:unit.start()].split()
    if not prefix:
        return None
    if "point" in prefix:
        index = prefix.index("point")
        numbers = {**WORD_NUMBERS, "zero": 0}
        digits = [str(numbers.get(word, word)) for word in prefix[index + 1:]]
        if not index or not digits or not all(re.fullmatch(r"\d", digit) for digit in digits):
            return None
        whole = prefix[index - 1]
        token = str(numbers.get(whole, whole)) + "." + "".join(digits)
        prefix = prefix[:index - 1]
    else:
        token = prefix.pop()
    # A layer reference can immediately precede a duration ("layer two eight seconds").
    if len(prefix) > 1 and prefix[-2] == "layer":
        prefix = prefix[:-2]
    if prefix and (prefix[-1] in ("minus", "negative") or _number_from_token(prefix[-1]) is not None):
        return None
    if token not in WORD_NUMBERS and not re.fullmatch(r"\d+(?:\.\d+)?|\.\d+", token):
        return None
    value = _number_from_token(token)
    return value if value is not None and math.isfinite(value) else None


def extract_entities(text: str) -> ExtractedEntities:
    """extract layer references, durations, and semitones from normalized text."""
    entities = ExtractedEntities(raw=text)

    # extract layer reference
    layer_match = re.search(r"layer\s+(\w+)", text)
    if layer_match:
        val = layer_match.group(1)
        if val.isdigit():
            entities.layer = int(val)
        elif val in WORD_NUMBERS and float(WORD_NUMBERS[val]).is_integer():
            entities.layer = int(WORD_NUMBERS[val])

    entities.duration_seconds = _seconds(text)

    # extract bars
    bar_match = re.search(r"(\w+)\s+bars?", text)
    if bar_match:
        val = bar_match.group(1)
        if val.isdigit():
            entities.bars = int(val)
        elif val in WORD_NUMBERS and float(WORD_NUMBERS[val]).is_integer():
            entities.bars = int(WORD_NUMBERS[val])

    # extract semitones
    semi_match = re.search(r"([+-]?\d+(?:\.\d+)?|[a-z]+)\s+(?:semitones?|st)\b", text)
    if semi_match:
        val = _number_from_token(semi_match.group(1))
        if val is not None:
            entities.semitones = val
    elif re.search(r"\bpitch\b", text):
        pitch_num = re.search(
            r"\bpitch\b(?:\s+(?:it|this|to|on|by|layer\s+\w+|up|down|shift))*\s+([+-]?\d+(?:\.\d+)?)\b",
            text,
        )
        if pitch_num:
            entities.semitones = float(pitch_num.group(1))

    # detect "up" / "down" for pitch direction
    if entities.semitones is not None:
        if "down" in text:
            entities.semitones = -abs(entities.semitones)
        elif "up" in text:
            entities.semitones = abs(entities.semitones)
    elif "down" in text and entities.semitones is None:
        # "pitch it down" without explicit semitones
        entities.semitones = -2.0
    elif "pitch" in text and "up" in text and entities.semitones is None:
        entities.semitones = 2.0

    return entities


def _target(entities: ExtractedEntities) -> int | str:
    """resolve target: layer number or 'selected'."""
    return entities.layer if entities.layer is not None else "selected"


def _number_from_token(token: str) -> float | None:
    """parse a numeric token or known number word."""
    token = token.strip()
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        if token in WORD_NUMBERS:
            return float(WORD_NUMBERS[token])
    return None


# --- rule matchers ---
# each returns an action or None


_REMOVE_EFFECT_ALIASES: dict[str, str] = {
    "echo": "delay",
    "low pass": "lowpass",
    "high pass": "highpass",
    "band pass": "bandpass",
    "bit crush": "bitcrush",
    "distort": "distortion",
    "saturation": "distortion",
    "saturate": "distortion",
    "overdrive": "distortion",
    "fuzz": "distortion",
    "fade in": "fade_in",
    "fade out": "fade_out",
    "trim start": "trim_start",
    "trim end": "trim_end",
    "spatial near": "spatial_near",
    "spatial far": "spatial_far",
    "spatial wide": "spatial_wide",
    "stretch breathe": "stretch_breathe",
    "granulate": "granular",
    "normalise": "normalize",
}


def _match_transport(text: str, entities: ExtractedEntities) -> OramAction | None:
    """match transport commands."""
    text = text.rstrip(".")
    if re.fullmatch(r"retrigger(?: layer (?:[1-4]|one|two|three|four))?", text):
        return RetriggerAction(target=_target(entities))

    if re.match(r"stop\s+record", text) or re.match(r"stop(\s+(it|that|the\s+take|overdub))?$", text):
        return StopRecordingAction()

    if re.match(r"(kill|silence|stop\s+all)(?:\s+(?:audio|sound|sounds|all))?$", text):
        return KillAudioAction()

    if re.match(r"(record|rec|overdub)\b", text) and re.search(r"seconds?\b", text):
        if (not entities.duration_seconds or entities.duration_seconds <= 0
                or len(re.findall(r"\bseconds?\b", text)) != 1 or entities.bars is not None):
            return UnknownAction(reason="invalid duration", raw_text=text)

    if re.match(r"(record|rec)\b", text):
        return RecordAction(
            target=_target(entities),
            duration=entities.duration_seconds,
            bars=entities.bars,
        )

    if re.match(r"overdub\b", text):
        return OverdubAction(
            target=_target(entities),
            duration=entities.duration_seconds,
            bars=entities.bars,
        )

    if re.match(r"loop\s+this", text):
        return SetModeAction(mode="loop")

    if re.match(r"(select|switch\s+to)\s+layer", text):
        if entities.layer is not None:
            return SelectLayerAction(target=entities.layer)

    if re.match(r"mute", text):
        target = "all" if re.search(r"\b(all|everything)\b", text) else _target(entities)
        return MuteLayerAction(target=target, state=True if target == "all" else None)

    if re.match(r"unmute", text):
        target = "all" if re.search(r"\b(all|everything)\b", text) else _target(entities)
        return MuteLayerAction(target=target, state=False)

    if re.match(r"solo", text):
        return SoloLayerAction(target=_target(entities))

    if re.match(r"clear", text):
        return ClearLayerAction(target=_target(entities))

    if re.match(r"(save|archive)\b", text):
        return SaveSessionAction()

    if re.match(r"(fork|clone|duplicate)(\s+(it|this|layer\b.*))?$", text):
        return ForkLayerAction(target=_target(entities))

    if re.match(r"export", text):
        return ExportMixAction()

    if re.match(r"quit|exit|bye", text):
        return QuitAction()

    if re.match(r"(regenerate|re-?summon|generate\s+again)$", text):
        return RegenerateAction()

    mode_match = re.match(r"mode\s+(record|listen|loop|shape|summon|sleep)$", text)
    if mode_match:
        return SetModeAction(mode=mode_match.group(1))

    open_match = re.match(
        r"(?:re)?(?:open|load)\s+(?:the\s+)?(?:(?:last|latest|previous)\s+session|session\s+(\S+))$", text,
    )
    if open_match:
        return OpenSessionAction(name=open_match.group(1) or "latest")

    name_match = re.match(r"name\s+(?:session\s+|this\s+|it\s+)?(.+)$", text)
    if name_match:
        return NameSessionAction(name=name_match.group(1).strip()[:64])

    if re.match(
        r"^(?:undo\s+(?:the\s+)?(?:last\s+)?effect|remove\s+(?:the\s+)?(?:last\s+)?effect)"
        r"(?:\s+(?:on|from)?\s*layer\s+\w+)?$",
        text,
    ):
        return RemoveEffectAction(target=_target(entities), effect="last")

    rem_fx = re.match(
        r"^(?:remove|undo)\s+(?:the\s+)?(?:layer\s+\w+\s+)?(.+?)(?:\s+(?:on|from)?\s*layer\s+\w+)?$",
        text,
    )
    if rem_fx:
        raw_fx = rem_fx.group(1).strip()
        canonical = _REMOVE_EFFECT_ALIASES.get(raw_fx, raw_fx.replace(" ", "_"))
        if canonical in VALID_EFFECTS:
            return RemoveEffectAction(target=_target(entities), effect=canonical)

    if re.match(r"undo(\s+(that|last|it))?$", text):
        return UndoAction()

    if re.match(r"redo(\s+(that|last|it))?$", text):
        return RedoAction()

    return None


def _match_mix(text: str, entities: ExtractedEntities) -> OramAction | None:
    """match volume and pan commands."""
    target = _target(entities)
    number = rf"(-?\d+(?:\.\d+)?|{NUMBER_WORD_PATTERN})"

    volume_match = re.search(
        rf"\b(?:set\s+)?(?:volume|gain)\b(?:\s+layer\s+\w+)?\s+{number}\b",
        text,
    )
    if volume_match:
        value = _number_from_token(volume_match.group(1))
        if value is None:
            return None
        # Spoken "50" is treated as 50%; web sliders send 0.0-2.0 directly.
        volume = max(0.0, min(2.0, value / 100.0 if value > 2.0 else value))
        return SetVolumeAction(target=target, volume=volume)

    pan_match = re.search(
        rf"\b(?:set\s+)?pan\b(?:\s+layer\s+\w+)?\s+{number}\b",
        text,
    )
    if pan_match:
        value = _number_from_token(pan_match.group(1))
        if value is None:
            return None
        return SetPanAction(target=target, pan=max(-1.0, min(1.0, value)))

    if "pan" in text and "left" in text:
        return SetPanAction(target=target, pan=-0.75)

    if "pan" in text and "right" in text:
        return SetPanAction(target=target, pan=0.75)

    if "pan" in text and ("center" in text or "centre" in text):
        return SetPanAction(target=target, pan=0.0)

    if re.search(r"\b(softer|quieter|gentler)\b", text):
        soft_target = "all" if re.search(r"\b(all|everything)\b", text) or entities.layer is None else entities.layer
        return SetVolumeAction(target=soft_target, delta=-0.15)

    if re.search(r"\blouder\b", text):
        loud_target = "all" if re.search(r"\b(all|everything)\b", text) or entities.layer is None else entities.layer
        return SetVolumeAction(target=loud_target, delta=0.15)

    return None


# imperative fx phrasing: "apply delay", "add some chorus", "echo it",
# "delay layer 2", "bitcrush this" — anchored so longer descriptive text
# (e.g. "add a delayed choir texture") still falls through to generation.
_FX_PREFIX = r"(?:apply\s+|add\s+|put\s+|give\s+it\s+|make\s+it\s+|)"
_FX_SUFFIX = r"(?:\s+(?:on|to|it|this|the\s+loop|layer\s+\w+))*"
_NUM = r"(-?\d+(?:\.\d+)?)"


def _fx_command(text: str, *nouns: str) -> re.Match | None:
    """match an anchored 1-click fx phrase for the given effect nouns."""
    noun = "|".join(nouns)
    pattern = (
        rf"^{_FX_PREFIX}(?:a\s+|an\s+|some\s+|more\s+|)(?:{noun}){_FX_SUFFIX}"
        rf"(?:\s+(?:at\s+)?{_NUM}\s*(?:ms|hz|hertz|bits?|db)?)?$"
    )
    return re.match(pattern, text)


_DISTORT_FX_RE = re.compile(
    rf"^{_FX_PREFIX}(?:a\s+|an\s+|some\s+|more\s+|)(warm\s+|soft\s+|fuzzy?\s+|)"
    rf"(?:distortion|distort|saturation|saturate|overdrive|fuzz){_FX_SUFFIX}"
    rf"(?:\s+drive\s+{_NUM})?$"
)
_BITCRUSH_FX_RE = re.compile(
    rf"^{_FX_PREFIX}(?:a\s+|an\s+|some\s+|more\s+|)(?:bit\s*crush(?:er|ed)?|crush){_FX_SUFFIX}"
    rf"(?:\s+(?:to\s+)?(\d+)\s*bits?)?$"
)


_PITCH_FX_RE = re.compile(
    rf"^{_FX_PREFIX}(?:a\s+|an\s+|some\s+|more\s+|)?pitch"
    rf"(?:\s+(?:it|this|on|to|by|layer\s+\w+|up|down|shift))*"
    rf"(?:\s+[+-]?\d+(?:\.\d+)?(?:\s*(?:semitones?|st))?)?"
    rf"{_FX_SUFFIX}$"
)
_SPEED_FX_RE = re.compile(
    rf"^{_FX_PREFIX}(?:(?:half|double)\s+speed|speed(?:\s+layer\s+\w+)?(?:\s+ratio)?\s+{_NUM}){_FX_SUFFIX}$"
)
_FILTER_FX_RE = re.compile(
    rf"^{_FX_PREFIX}(?:a\s+|an\s+|some\s+|more\s+|)?"
    rf"(?:filter(?:\s+layer\s+\w+)?\s+)?"
    rf"(?:low[\s-]*pass|high[\s-]*pass|band[\s-]*pass)(?:\s+filter)?"
    rf"{_FX_SUFFIX}"
    rf"(?:\s+(?:at\s+)?{_NUM}(?:\s*(?:hz|hertz))?)?"
    rf"(?:\s+q\s+{_NUM})?"
    rf"{_FX_SUFFIX}$"
)
_REVERSE_FX_RE = re.compile(
    rf"^{_FX_PREFIX}(?:a\s+|an\s+|)?(?:reverse|reversed){_FX_SUFFIX}$"
)


def _is_explicit_fx(text: str) -> bool:
    """True if text is an anchored imperative FX command (e.g. 'add reverb', 'add pitch +2 semitones')."""
    return bool(
        _fx_command(
            text,
            r"ping[\s-]*pong\s+delay", "delay", "echo", "chorus", "flanger?", "phaser?",
            "stutter", "glitch", "reverb",
            r"fade[\s-]+in", r"fade[\s-]+out", r"trim\s+(?:the\s+)?(?:start|beginning|end)",
            r"spatial\s+(?:near|far|wide)", r"stereo\s+wide", r"stretch\s+breathe",
            "granular", "normalize", "normalise",
        )
        or _DISTORT_FX_RE.match(text)
        or _BITCRUSH_FX_RE.match(text)
        or _PITCH_FX_RE.match(text)
        or _SPEED_FX_RE.match(text)
        or _FILTER_FX_RE.match(text)
        or _REVERSE_FX_RE.match(text)
    )


def _match_transform(text: str, entities: ExtractedEntities) -> OramAction | None:
    """match transform / DSP commands."""
    target = _target(entities)

    if _REVERSE_FX_RE.match(text) or re.match(r"^(?:play\s+it\s+)?backwards?(?:\s+layer\s+\w+)?$", text):
        return ApplyEffectAction(target=target, effect="reverse")

    if re.search(r"\bslower\b", text):
        return ApplyEffectAction(
            target=target, effect="speed",
            parameters=EffectParameters(speed=0.5),
        )

    if re.search(r"\bfaster\b", text):
        return ApplyEffectAction(
            target=target, effect="speed",
            parameters=EffectParameters(speed=2.0),
        )

    if re.search(r"\bhalf\s+speed\b", text):
        return ApplyEffectAction(
            target=target, effect="speed",
            parameters=EffectParameters(speed=0.5),
        )

    if re.search(r"\bdouble\s+speed\b", text):
        return ApplyEffectAction(
            target=target, effect="speed",
            parameters=EffectParameters(speed=2.0),
        )

    speed_match = re.search(rf"\bspeed\b(?:\s+layer\s+\w+)?\s+(?:ratio\s+)?{_NUM}\b", text)
    if speed_match:
        ratio = max(0.25, min(4.0, float(speed_match.group(1))))
        return ApplyEffectAction(
            target=target, effect="speed",
            parameters=EffectParameters(speed=ratio),
        )

    if re.search(r"\bpitch\b", text):
        semitones = entities.semitones if entities.semitones is not None else -2.0
        semitones = max(-12.0, min(12.0, semitones))
        return ApplyEffectAction(
            target=target, effect="pitch",
            parameters=EffectParameters(semitones=semitones),
        )

    # --- filters with explicit frequency / resonance ---
    filter_match = re.search(
        rf"\b(?:filter(?:\s+layer\s+\w+)?\s+)?(low[\s-]*pass|high[\s-]*pass|band[\s-]*pass)(?:\s+filter)?\b"
        rf"(?:\s+(?:on|to)\s+layer\s+\w+)?"
        rf"(?:\s+(?:at\s+)?{_NUM}(?:\s*(?:hz|hertz))?)?(?:\s+q\s+{_NUM})?",
        text,
    )
    if filter_match:
        kind = re.sub(r"[\s-]+", "", filter_match.group(1))
        cutoff = float(filter_match.group(2)) if filter_match.group(2) else None
        q = float(filter_match.group(3)) if filter_match.group(3) else None
        if cutoff is not None:
            cutoff = max(20.0, min(20000.0, cutoff))
        if q is not None:
            q = max(0.1, min(12.0, q))
        return ApplyEffectAction(
            target=target, effect=kind,
            parameters=EffectParameters(cutoff_hz=cutoff, q=q),
        )

    # --- 1-click fx vocabulary ---
    delay_match = _fx_command(text, "ping\\s*pong\\s+delay", "delay", "echo")
    if delay_match:
        time_ms = None
        if delay_match.group(1):
            time_ms = max(20.0, min(2000.0, float(delay_match.group(1))))
        pingpong = True if "ping" in text else None
        return ApplyEffectAction(
            target=target, effect="delay",
            parameters=EffectParameters(time_ms=time_ms, pingpong=pingpong),
        )

    if _fx_command(text, "chorus") and not re.search(r"\bchorus\s+of\b", text):
        return ApplyEffectAction(target=target, effect="chorus")

    if _fx_command(text, "flanger?", "flange\\s+it"):
        return ApplyEffectAction(target=target, effect="flanger")

    if _fx_command(text, "phaser?", "phase\\s+it"):
        return ApplyEffectAction(target=target, effect="phaser")

    distort_match = _DISTORT_FX_RE.match(text)
    if distort_match:
        flavor = (distort_match.group(1) or "").strip()
        character = {"warm": "warm", "soft": "soft", "fuzz": "fuzz", "fuzzy": "fuzz"}.get(flavor)
        if character is None and ("fuzz" in text):
            character = "fuzz"
        drive = max(1.0, min(20.0, float(distort_match.group(2)))) if distort_match.group(2) else None
        return ApplyEffectAction(
            target=target, effect="distortion",
            parameters=EffectParameters(character=character, drive=drive),
        )

    bitcrush_match = _BITCRUSH_FX_RE.match(text)
    if bitcrush_match:
        bits = int(bitcrush_match.group(1)) if bitcrush_match.group(1) else None
        if bits is not None:
            bits = max(2, min(16, bits))
        return ApplyEffectAction(
            target=target, effect="bitcrush",
            parameters=EffectParameters(bits=bits),
        )

    if _fx_command(text, "stutter", "glitch"):
        return ApplyEffectAction(target=target, effect="stutter")

    if _fx_command(text, "normali[sz]e") or re.match(r"^normali[sz]e(\s+(it|this|the\s+mix|layer\s+\w+))?$", text):
        return ApplyEffectAction(target=target, effect="normalize")

    if (
        _fx_command(text, "spatial\\s+near")
        or re.match(r"^(?:bring\s+it\s+|make\s+it\s+|)(closer|nearby|intimate|near)(\s+(it|this|layer\s+\w+))?$", text)
    ):
        return ApplyEffectAction(target=target, effect="spatial_near")

    if (
        _fx_command(text, "spatial\\s+wide", "stereo\\s+wide", "wide", "wider")
        or re.match(r"^(?:make\s+it\s+|)(wider|wide|stereo\s+wide|spread(\s+it)?(\s+out)?)$", text)
    ):
        return ApplyEffectAction(target=target, effect="spatial_wide")

    if re.search(r"\bfade\s+(the\s+)?end\b|\bfade[\s-]+out\b", text):
        return ApplyEffectAction(target=target, effect="fade_out")

    if re.search(r"\bfade[\s-]+in\b|\bfade\s+(the\s+)?start\b|\bfade\s+(the\s+)?beginning\b", text):
        return ApplyEffectAction(target=target, effect="fade_in")

    if re.search(r"\btrim\s+(the\s+)?(beginning|start)\b", text):
        return ApplyEffectAction(target=target, effect="trim_start")

    if re.search(r"\btrim\s+(the\s+)?end\b", text):
        return ApplyEffectAction(target=target, effect="trim_end")

    if re.search(r"\bdarker\b|filter\s+the\s+voice\b", text):
        return ApplyEffectAction(target=target, effect="lowpass")

    if re.search(r"\bthinner\b", text):
        return ApplyEffectAction(target=target, effect="highpass")

    if (
        re.search(r"\bgranulat\w*\b", text)
        or _fx_command(text, "granular")
        or re.match(r"granular(\s+layer\s+\d+)?$", text)
    ):
        density = 0.3
        jitter = 0.15
        if "softly" in text or "soft" in text:
            density = 0.3
            jitter = 0.15
        elif "dust" in text or "heavy" in text:
            density = 0.7
            jitter = 0.5
        return ApplyEffectAction(
            target=target, effect="granular",
            parameters=EffectParameters(density=density, jitter=jitter),
        )

    if re.search(r"\bstretch\b.*\bbreath\w*\b", text):
        return ApplyEffectAction(target=target, effect="stretch_breathe")

    if re.search(r"\bturn\s+into\s+dust\b", text):
        return ApplyEffectAction(
            target=target, effect="granular",
            parameters=EffectParameters(density=0.7, jitter=0.5),
        )

    return None


def _match_spatial(text: str, entities: ExtractedEntities) -> OramAction | None:
    """match spatial / reverb commands."""
    target = _target(entities)

    if (
        _fx_command(text, "spatial\\s+far")
        or re.search(r"\bfar\s+away\b|\bdistance\b", text)
        or re.match(r"(make\s+it\s+)?far(\s+layer\s+\d+)?$", text)
    ):
        return ApplyEffectAction(target=target, effect="spatial_far")

    if re.search(r"\bsmall\s+room\b", text):
        return ApplyEffectAction(
            target=target, effect="reverb",
            parameters=EffectParameters(decay="short"),
        )

    if re.search(r"\bwash\b.*\breverb\b|\bdrench\b.*\breverb\b", text):
        return ApplyEffectAction(
            target=target, effect="reverb",
            parameters=EffectParameters(wet=0.8),
        )

    if re.search(r"\bnarrow\w*\b", text):
        return ApplyEffectAction(
            target=target, effect="reverb",
            parameters=EffectParameters(narrow=True),
        )

    if re.search(r"\breverb\b|\broom\b", text):
        return ApplyEffectAction(
            target=target, effect="reverb",
            parameters=EffectParameters(wet=0.4),
        )

    return None


_GEN_SOUND_WORDS = (
    "tone", "drone", "rain", "noise", "ambien", "forest",
    "machine", "recording", "field", "pad", "texture", "synth",
    "bell", "cymbal", "swell", "wind", "water", "percussion",
)


def _match_generative(text: str, entities: ExtractedEntities) -> OramAction | None:
    """match generative / summon commands."""
    if text.startswith("add "):
        if _is_explicit_fx(text):
            return None
        # Only defer anchored effect/spatial commands, not descriptive prompts like
        # "add a reverse guitar riff" or "add a dark ambient drone".
        stripped = re.sub(r"^add\s+(?:(?:a|an|some|more)\s+)?", "", text).strip()
        if stripped != text and _is_explicit_fx(stripped):
            return None

    gen_patterns = [
        r"^add\s+(?:a\s+)?(.+)",
        r"^create\s+(?:a\s+)?(.+)",
        r"^summon\s+(?:a\s+)?(.+)",
        r"^generate\s+(?:a\s+)?(.+)",
        r"^make\s+(?:a\s+)?(?:fake\s+)?(.+recording\w*|.+ambien\w+|.+drone\w*|.+tone\w*|.+field\w*.*)",
    ]

    for pattern in gen_patterns:
        match = re.match(pattern, text)
        if match:
            prompt = match.group(1).strip()
            # don't match transform or spatial phrases as generative
            reject_words = [
                "slower", "faster", "darker", "thinner", "softer",
                "distance", "far away", "narrow",
            ]
            # allow generative prompts with sound-related words even if
            # they contain 'room' or 'reverb' (e.g. 'room tone')
            has_sound_word = any(w in prompt for w in _GEN_SOUND_WORDS)
            if not has_sound_word and any(word in prompt for word in reject_words):
                return None
            if not has_sound_word and any(w in prompt for w in ["reverb", "room"]):
                return None
            # "generate bed|texture|hit …" shapes the request, not the prompt
            kind = re.match(r"(bed|texture|hit)\s+(?:of\s+)?(.+)", prompt)
            if kind:
                if kind.group(1) == "hit":
                    return GenerateLayerAction(
                        prompt=kind.group(2), duration=2.0, loop=False, intent="sound_effect",
                    )
                return GenerateLayerAction(prompt=kind.group(2), intent="texture")
            return GenerateLayerAction(prompt=prompt)

    return None


def _match_listening(text: str, entities: ExtractedEntities) -> OramAction | None:
    """match listening / analysis commands."""
    # listen to a layer, then generate a new layer from it:
    # "generate from layer 2", "summon from this via speculative"
    from_match = re.match(
        r"^(?:generate|summon|answer|respond)\s+(?:from|to)\s+(?:layer\s+\w+|it|this|that)"
        r"(?:\s+(?:via\s+|route\s+)?(spectral|llm|technical|descriptive|speculative|hybrid))?$",
        text,
    )
    if from_match:
        target = entities.layer if entities.layer is not None else "selected"
        return GenerateFromAction(target=target, route=from_match.group(1) or "hybrid")

    # per-layer listening report through a route: "listen", "listen layer 2",
    # "listen via spectral", "listen --route hybrid"
    listen_match = re.match(
        r"^listen(?:\s+to)?(?:\s+layer\s+\w+)?"
        r"(?:\s+(?:--route\s+|via\s+|route\s+))?"
        r"(?:\s*(spectral|llm|technical|descriptive|speculative|hybrid))?$",
        text,
    )
    if listen_match:
        route = listen_match.group(1) or "hybrid"
        target = entities.layer if entities.layer is not None else "selected"
        return ListenAction(target=target, route=route)

    if re.match(r"^listen(?:\s+to)?(?:\s+the)?\s+mix$", text):
        return AnalyzeMixAction()

    if re.search(
        r"\blisten\s+to\b|\bdescribe\b|\bwhat\s+is\b|\bwhat\s+changed\b"
        r"|\bfind\s+speech\b|\banalyze\b|\banalysis\b",
        text,
    ):
        target = entities.layer if entities.layer is not None else None
        focus = None
        if "dense" in text or "density" in text:
            focus = "density"
        elif "speech" in text:
            focus = "speech"
        elif "changed" in text:
            focus = "changes"
        return AnalyzeMixAction(target=target, focus=focus)

    return None


# ── sound-vocabulary catch-all ──
# when no deterministic rule matches, treat descriptive text as a generation
# command if it contains sound-related vocabulary or is long enough to be
# a descriptive prompt.

_SOUND_VOCABULARY = frozenset({
    # textures & materials
    "ambient", "ambience", "ambiance", "drone", "noise", "tone", "pad",
    "texture", "resonance", "oscillation", "pulse", "glitch", "static",
    "feedback", "echo", "shimmer", "ring", "rattle", "scrape", "click",
    "pop", "hiss", "whoosh", "sweep", "loop", "beat", "rhythm", "chord",
    "bass", "treble", "sub", "frequency", "wave", "signal", "hum", "buzz",
    "crackle", "rumble", "thunder", "whisper", "breath", "murmur",
    # natural
    "rain", "wind", "water", "ocean", "forest", "fire", "storm", "bird",
    "insect", "cricket", "river", "stream", "waves", "ice", "snow",
    # materials
    "metal", "glass", "wood", "stone", "concrete", "plastic", "rubber",
    "paper", "fabric", "skin", "bone", "ceramic", "crystal", "steel",
    "iron", "copper", "aluminum", "wire", "string", "membrane",
    # qualities
    "dark", "bright", "warm", "cold", "deep", "soft", "harsh", "gentle",
    "heavy", "light", "thick", "thin", "wet", "dry", "raw", "smooth",
    "rough", "sharp", "dull", "muffled", "crisp", "muddy", "clean",
    "dirty", "distorted", "lo-fi", "lofi", "saturated", "ethereal",
    "dreamy", "haunting", "eerie", "ominous", "peaceful", "chaotic",
    "minimal", "maximal", "sparse", "dense", "hollow", "full",
    # domains
    "industrial", "organic", "synthetic", "mechanical", "digital",
    "analog", "electronic", "acoustic", "electric", "atmospheric",
    "cinematic", "filmic", "spatial", "underwater", "subterranean",
    "aerial", "celestial", "nocturnal", "urban", "rural",
    # technical audio
    "granular", "spectral", "harmonic", "subharmonic", "overtone",
    "fundamental", "formant", "filtered", "modulated", "detuned",
    "bitcrushed", "compressed", "saturated", "clipped",
    # instruments & sources
    "synth", "synthesizer", "piano", "guitar", "violin", "cello",
    "flute", "bell", "gong", "cymbal", "drum", "percussion",
    "machine", "engine", "motor", "generator", "turbine",
    "recording", "field", "foley", "soundscape", "landscape",
})

# words that indicate this is a system command, not a sound prompt
_SYSTEM_WORDS = frozenset({
    "select", "mute", "unmute", "solo", "unsolo", "volume", "gain",
    "pan", "clear", "delete", "remove", "save", "export", "quit",
    "exit", "stop", "record", "overdub", "set", "mode", "help",
    "undo", "redo", "settings", "device", "kill", "make", "loop",
    "listen", "name", "regenerate", "normalize", "normalise",
    "replace", "confirm", "fork", "clone", "retrigger", "open", "load",
})


def _match_sound_prompt(text: str, entities: ExtractedEntities) -> OramAction | None:
    """catch-all: treat descriptive text as a sound generation prompt.

    accepts text that:
    - contains at least one sound-vocabulary word, OR
    - is at least 5 words long (assumes it's a descriptive prompt)

    rejects text that:
    - is very short (< 3 words) with no sound vocabulary
    - starts with a system-command word
    """
    words = text.split()
    if not words:
        return None

    # reject if the first word is a system command
    if words[0] in _SYSTEM_WORDS:
        return None

    # reject single words — too ambiguous
    if len(words) < 2:
        return None

    # check for sound vocabulary
    text_words = set(words)
    sound_hits = text_words & _SOUND_VOCABULARY
    has_sound_word = len(sound_hits) > 0

    # accept if sound vocabulary detected
    if has_sound_word:
        return GenerateLayerAction(prompt=text.strip())

    # accept long descriptive text (5+ words) as a prompt
    if len(words) >= 5:
        return GenerateLayerAction(prompt=text.strip())

    return None


def match_rules(text: str) -> OramAction:
    """run the full deterministic rule chain on normalized text.

    returns the first matching action, or UnknownAction if nothing matches.
    """
    if re.match(r"\s*(record|rec|overdub)\b", text, re.I):
        # Expand explicit seconds units before normalization can join digits.
        if re.search(r"\d[^\w.\s-]+\d", text):
            return UnknownAction(reason="invalid duration", raw_text=text)
        text = re.sub(r"(?<=\d)\s*(?:s|secs?|seconds?)\b", " seconds", text, flags=re.I)
        text = re.sub(r"\bsecs?\b", "seconds", text, flags=re.I)
    normalized = normalize(text)
    entities = extract_entities(normalized)

    # priority order: anchored generative runs before unanchored transform
    # (excluding explicit FX commands like 'add reverb'/'add delay') so
    # prompts like 'generate a reverse cymbal swell' are not misrouted.
    # sound-prompt catch-all is last before unknown.
    matchers = [
        _match_transport,
        _match_mix,
        _match_listening,
        _match_generative,
        _match_transform,
        _match_spatial,
        _match_sound_prompt,
    ]

    for matcher in matchers:
        result = matcher(normalized, entities)
        if result is not None:
            return result

    return UnknownAction(reason="no rule matched", raw_text=text)
