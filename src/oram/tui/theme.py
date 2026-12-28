"""oram.tui.theme — monochrome theme and visual vocabulary."""

from __future__ import annotations

from rich.theme import Theme

# monochrome-first theme
ORAM_THEME = Theme({
    "oram.title": "bold white",
    "oram.mode": "dim white",
    "oram.status": "dim white",
    "oram.layer.active": "white",
    "oram.layer.selected": "bold white",
    "oram.layer.muted": "dim white",
    "oram.layer.empty": "dim white",
    "oram.layer.recording": "bold red",
    "oram.layer.solo": "bold yellow",
    "oram.layer.generated": "dim cyan",
    "oram.meter.low": "dim green",
    "oram.meter.mid": "green",
    "oram.meter.high": "yellow",
    "oram.meter.clip": "bold red",
    "oram.cmd": "dim white",
    "oram.log": "dim white",
    "oram.error": "bold red",
    "oram.summon": "dim magenta",
})
