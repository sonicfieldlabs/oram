"""oram.agent.llm_adapter — LLM fallback via CLI providers.

uses locally available CLI tools that are already authenticated on the
system. no API keys needed.

ORAM_LLM_BACKEND selects the tool:
- "codex": `codex exec --sandbox read-only`.
- "opencode": `opencode run`. opencode has no read-only sandbox flag, so it is
  only used when named explicitly — never picked up just because it is on PATH.

SAFETY:
- user transcript is length-capped and sanitized before embedding in prompt.
- '--' prefixed strings at the start of text are stripped.
- the CLI runs in an empty temporary working directory, so it never starts
  inside the user's project or session folders.
- JSON extraction uses brace-balanced scanning, not greedy regex.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile

from pydantic import TypeAdapter, ValidationError

from oram.command.schemas import VALID_EFFECTS, OramAction, RemoveEffectAction, UnknownAction

_ACTION_ADAPTER: TypeAdapter[OramAction] = TypeAdapter(OramAction)

# max characters from user transcript to embed in the prompt
_MAX_PROMPT_LEN = 2000

# reject text that starts with flag-like patterns
_FLAG_PREFIX = re.compile(r"^--?\w")

# action schema description for LLM prompting
ACTION_SCHEMA_PROMPT = """
Translate this performer command into one ORAM action.
Return only valid JSON.
If the command is unsafe, ambiguous, or outside the allowed actions, return:
{"action":"unknown","reason":"..."}

IMPORTANT: ORAM is a sound material system for generating sound effects, textures,
ambient sounds, drones, and music. It NEVER generates speech, voices, spoken words,
or vocal content. All generation prompts must describe sonic textures, sound effects,
or musical material — never narration, dialogue, or spoken language.
If the user asks for a "voice", interpret it as a vocal texture or vocal-like
sound effect (e.g., "whispered breath texture", "vocal harmonics drone"),
not as text-to-speech.

Allowed actions and their schemas:
- {"action":"record","target":"selected","duration":8.0,"bars":null,"overdub":false}
- {"action":"stop_recording"}
- {"action":"retrigger","target":1}  (retrigger a layer from its start point)
- {"action":"kill_audio"}
- {"action":"overdub","target":"selected","duration":null,"bars":null}
- {"action":"select_layer","target":1}  (target: 1-4)
- {"action":"mute_layer","target":1,"state":null}  (state: true/false/null to toggle; target may be "all")
- {"action":"solo_layer","target":1}
- {"action":"clear_layer","target":1}
- {"action":"replace_layer","source":1,"target":2}
- {"action":"fork_layer","target":1}
- {"action":"set_layer_mode","target":1,"mode":"looper"}  (recorder/looper/sampler)
- {"action":"set_loop_region","target":1,"start_pct":0.0,"end_pct":100.0,"enabled":true}
- {"action":"set_volume","target":1,"volume":0.5}  (0.0-2.0)
- {"action":"set_pan","target":1,"pan":0.0}  (-1.0 to 1.0)
- {"action":"apply_effect","target":1,"effect":"reverse","parameters":{}}
  Effects: reverse, speed, pitch, lowpass, highpass, bandpass, reverb,
  delay, chorus, flanger, phaser, distortion, bitcrush, stutter,
  granular, normalize, fade_in, fade_out, trim_start, trim_end,
  spatial_near, spatial_far, spatial_wide, stretch_breathe
  Parameters: speed(0.25-4.0), semitones(-12 to 12),
  cutoff_hz(20-20000), q(0.1-12), wet(0.0-1.0), decay(short/medium/long),
  time_ms(20-2000), feedback(0-0.95), pingpong(bool),
  rate_hz(0.05-8), depth(0.0-1.0), drive(1-20),
  character(soft/warm/fuzz), bits(2-16), downsample(1-64),
  slice_ms(20-500), repeats(2-16), prob(0.0-1.0), target_db(-24-0),
  density(0.0-1.0), grain_size_ms(10-500), jitter(0.0-1.0)
- {"action":"remove_effect","target":1,"effect":"last"}  (remove the last effect or a named most-recent effect on one layer)
- {"action":"undo"}  (undo the last change to the session)
- {"action":"redo"}
- {"action":"generate_layer","prompt":"...","duration":16}
  The prompt MUST describe a sound effect, texture, or music — NEVER speech or voice.
- {"action":"regenerate"}  (re-run the most recent generation)
- {"action":"listen","target":1,"route":"hybrid"}  (technical/descriptive/speculative/hybrid)
- {"action":"generate_from","target":1,"route":"hybrid","engine":"auto"}
- {"action":"listen_again","target":1,"route":"hybrid","engine":"auto"}
- {"action":"analyze_mix"}
- {"action":"name_session","name":"..."}
- {"action":"save_session"}
- {"action":"open_session","name":"oram_0003"}  (name "latest" for the newest)
- {"action":"export_mix"}
- {"action":"set_mode","mode":"loop"}  (listen/record/loop/shape/summon/sleep)
- {"action":"quit"}

Current context:
"""


def _sanitize_transcript(text: str) -> str:
    """sanitize user transcript for safe embedding in an LLM prompt.

    - strips leading '--' flag-like prefixes
    - caps length at _MAX_PROMPT_LEN
    - strips control characters
    """
    # strip control characters (keep printable + whitespace)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # strip leading flag-like arguments
    text = text.strip()
    while _FLAG_PREFIX.match(text):
        # remove the first word
        text = text.split(None, 1)[-1] if " " in text else ""
        text = text.strip()
    # cap length
    if len(text) > _MAX_PROMPT_LEN:
        text = text[:_MAX_PROMPT_LEN]
    return text


def _extract_json(blob: str) -> str | None:
    """extract the first brace-balanced JSON object from text.

    uses a depth counter instead of greedy regex — handles nested
    objects and arrays correctly.
    """
    decoder = json.JSONDecoder()
    for index, char in enumerate(blob):
        if char == "{":
            try:
                _, length = decoder.raw_decode(blob[index:])
                return blob[index:index + length]
            except ValueError:
                continue
    return None


class LLMCliAdapter:
    """LLM fallback using CLI tools already available on the system."""

    def __init__(self, backend: str = "codex"):
        self._backend = (backend or "codex").strip().lower()
        self._cli_tool = self._detect_tool()

    def _detect_tool(self) -> str | None:
        """return the CLI tool to use, or None when it is not installed.

        opencode runs unsandboxed, so it is used only when explicitly chosen.
        """
        tool = "opencode" if self._backend == "opencode" else "codex"
        return tool if shutil.which(tool) else None

    def _command(self, prompt: str) -> list[str]:
        if self._cli_tool == "codex":
            return ["codex", "exec", "--sandbox", "read-only", "--skip-git-repo-check", prompt]
        return [str(self._cli_tool), "run", prompt]

    def _run(self, prompt: str, timeout: float) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="oram-llm-") as workdir:
            return subprocess.run(
                self._command(prompt),
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=workdir,
            )

    @property
    def is_available(self) -> bool:
        return self._cli_tool is not None

    def parse(self, text: str, context: str = "") -> OramAction | None:
        """ask the LLM to parse a command into an action.

        returns None if the LLM is not available or fails.
        """
        if not self._cli_tool:
            return None

        text = _sanitize_transcript(text)
        if not text:
            return UnknownAction(reason="empty transcript after sanitization")

        prompt = (
            f"{ACTION_SCHEMA_PROMPT}\n{context}\n\n"
            f"Performer command: \"{text}\"\n\nReturn only JSON:"
        )

        try:
            result = self._run(prompt, timeout=15)

            if result.returncode != 0:
                return UnknownAction(reason=f"LLM process exited {result.returncode}")

            output = result.stdout.strip()
            # extract JSON from output using brace-balanced scanner
            json_str = _extract_json(output)
            if not json_str:
                return UnknownAction(reason="no JSON found in LLM output")

            data = json.loads(json_str)

            # validate against our schema
            return self._validate_action(data)

        except subprocess.TimeoutExpired:
            return UnknownAction(reason="LLM timed out after 15s")
        except json.JSONDecodeError as e:
            return UnknownAction(reason=f"invalid JSON from LLM: {e}")
        except KeyboardInterrupt:
            return None
        except Exception as e:
            return UnknownAction(reason=f"LLM error: {e}")

    def complete(self, prompt: str) -> str | None:
        """free-form text completion (for listening routes).

        unlike parse(), this returns the raw text response without
        expecting JSON structure.
        """
        if not self._cli_tool:
            return None

        # cap prompt length for safety
        if len(prompt) > _MAX_PROMPT_LEN * 2:
            prompt = prompt[:_MAX_PROMPT_LEN * 2]

        try:
            # same invocation as parse(): the previous `--quiet -p` flags are
            # not valid for codex or opencode, so completions always failed
            result = self._run(prompt, timeout=30)

            if result.returncode != 0:
                return None

            output = result.stdout.strip()
            return output if output else None

        except subprocess.TimeoutExpired:
            return None
        except KeyboardInterrupt:
            return None
        except Exception:
            return None

    def _validate_action(self, data: dict) -> OramAction | None:
        """validate LLM output against our action schemas."""
        try:
            action = _ACTION_ADAPTER.validate_python(data)

            # extra validation for effects
            if hasattr(action, "effect"):
                allowed = VALID_EFFECTS | {"last"} if isinstance(action, RemoveEffectAction) else VALID_EFFECTS
                if action.effect not in allowed:
                    return UnknownAction(reason=f"invalid effect: {action.effect}")

            return action
        except (ValidationError, Exception):
            return None
