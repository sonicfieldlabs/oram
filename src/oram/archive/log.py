"""oram.archive.log — JSONL command log and session metadata."""

from __future__ import annotations

import json
from pathlib import Path

from oram.types import CommandLogEntry
from oram_security import redact_mapping, redact_text


def write_command_log(commands: list[CommandLogEntry], path: Path) -> None:
    """write commands as JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for cmd in commands:
            entry = {
                "time": cmd.timestamp.isoformat(),
                "raw": redact_text(cmd.raw_text),
                "action": redact_mapping(cmd.action_json),
                "status": cmd.status,
            }
            if cmd.message:
                entry["message"] = redact_text(cmd.message)
            f.write(json.dumps(entry) + "\n")


def read_command_log(path: Path) -> list[dict]:
    """read a JSONL command log file."""
    entries = []
    if not path.exists():
        return entries
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries
