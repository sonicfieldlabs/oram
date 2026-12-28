"""oram.stt.whisper_local — local whisper STT adapter.

Supports optional fast backends (``mlx-whisper`` on Apple Silicon and
``faster-whisper`` via CTranslate2) with automatic fallback to
``openai-whisper``.  Model defaults to ``'small'`` and respects
``ORAM_WHISPER_MODEL``, ``ORAM_WHISPER_LANGUAGE`` and ``ORAM_WHISPER_BACKEND``.

LAZY LOAD (§1.10): model is loaded on first transcribe() call, not at
import time, so cold start is fast even when whisper is selected.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import platform
import threading
from fractions import Fraction

import numpy as np

WHISPER_SAMPLE_RATE = 16000


def _detect_device() -> tuple[str, bool]:
    """detect best available compute device and fp16 capability."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", True
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", False  # MPS doesn't support fp16 for openai-whisper well
    except ImportError:
        pass
    return "cpu", False


def _normalize_backend(value: str | None) -> str:
    raw = (value or os.environ.get("ORAM_WHISPER_BACKEND", "auto")).strip().lower()
    aliases = {
        "": "auto",
        "auto": "auto",
        "mlx": "mlx-whisper",
        "mlx_whisper": "mlx-whisper",
        "mlx-whisper": "mlx-whisper",
        "faster": "faster-whisper",
        "faster_whisper": "faster-whisper",
        "faster-whisper": "faster-whisper",
        "openai": "openai-whisper",
        "openai_whisper": "openai-whisper",
        "openai-whisper": "openai-whisper",
        "whisper": "openai-whisper",
    }
    return aliases.get(raw, raw)


def _mlx_repo_for_model(model_name: str) -> str:
    if "/" in model_name:
        return model_name
    return f"mlx-community/whisper-{model_name}-mlx"


def _resample_to_16k(mono: np.ndarray, sample_rate: int) -> np.ndarray:
    """Polyphase resample mono float32 audio to 16 kHz without FFT edge ringing."""
    if sample_rate == WHISPER_SAMPLE_RATE or sample_rate <= 0 or mono.size == 0:
        return mono.astype(np.float32, copy=False)
    from scipy.signal import resample_poly

    fraction = Fraction(WHISPER_SAMPLE_RATE, int(sample_rate)).limit_denominator(1000)
    resampled = resample_poly(mono, fraction.numerator, fraction.denominator).astype(np.float32, copy=False)
    return resampled


class WhisperLocalAdapter:
    """local whisper speech-to-text adapter with lazy model loading."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        language: str | None = None,
        backend: str | None = None,
        beam_size: int = 1,
    ):
        """initialize whisper adapter (does NOT load model yet).

        model_name: 'tiny', 'base', 'small', 'medium'
        language: ISO language code (default 'en' via ORAM_WHISPER_LANGUAGE;
            pass '' or 'auto' for language auto-detection)
        backend: 'auto', 'mlx-whisper', 'faster-whisper', or 'openai-whisper'
        beam_size: beam search width (default 1 = greedy decoding)
        """
        self._model_name = model_name or os.environ.get("ORAM_WHISPER_MODEL", "small")
        raw_lang = os.environ.get("ORAM_WHISPER_LANGUAGE", "en") if language is None else language
        cleaned_lang = str(raw_lang).strip()
        self._language: str | None = None if cleaned_lang.lower() in {"", "auto", "none"} else cleaned_lang
        self._requested_backend = _normalize_backend(backend)
        self._beam_size = max(1, int(beam_size))
        self._lock = threading.Lock()
        self._model = None  # lazy-loaded on first transcribe()
        self._active_backend: str | None = None
        self._device: str | None = None
        self._fp16: bool | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def backend(self) -> str | None:
        return self._active_backend

    @property
    def language(self) -> str | None:
        return self._language

    def _candidate_backends(self) -> list[str]:
        apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
        default_order = (
            ["mlx-whisper", "faster-whisper", "openai-whisper"]
            if apple_silicon
            else ["faster-whisper", "openai-whisper"]
        )
        if self._requested_backend == "auto":
            return default_order
        ordered = [self._requested_backend]
        for candidate in default_order:
            if candidate not in ordered:
                ordered.append(candidate)
        return ordered

    def _load_backend_unlocked(self, name: str) -> bool:
        if name == "mlx-whisper":
            if importlib.util.find_spec("mlx_whisper") is None:
                return False
            import mlx_whisper

            self._device = "mlx"
            self._fp16 = True
            self._model = (mlx_whisper, _mlx_repo_for_model(self._model_name))
            self._active_backend = "mlx-whisper"
            return True

        if name == "faster-whisper":
            if importlib.util.find_spec("faster_whisper") is None:
                return False
            from faster_whisper import WhisperModel

            device, fp16 = _detect_device()
            ct2_device = "cuda" if device == "cuda" else "cpu"
            compute_type = "float16" if (ct2_device == "cuda" and fp16) else "int8"
            self._device = ct2_device
            self._fp16 = compute_type == "float16"
            self._model = WhisperModel(
                self._model_name,
                device=ct2_device,
                compute_type=compute_type,
            )
            self._active_backend = "faster-whisper"
            return True

        if name == "openai-whisper":
            if importlib.util.find_spec("whisper") is None:
                return False
            import whisper

            self._device, self._fp16 = _detect_device()
            self._model = whisper.load_model(self._model_name, device=self._device)
            self._active_backend = "openai-whisper"
            return True

        return False

    def _ensure_loaded(self) -> None:
        """load the whisper model if not already loaded (caller holds self._lock)."""
        if self._model is not None:
            return

        for candidate in self._candidate_backends():
            try:
                if self._load_backend_unlocked(candidate):
                    return
            except ImportError:
                continue

        raise ImportError(
            "whisper not installed. install with: pip install openai-whisper "
            "(or mlx-whisper / faster-whisper)\n"
            "or run oram with --no-stt for keyboard-only mode."
        )

    def unload(self) -> None:
        """Release the loaded model and any associated device cache."""
        with self._lock:
            self._model = None
            self._active_backend = None
            self._device = None
            self._fp16 = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                mps = getattr(torch, "mps", None)
                if (
                    mps is not None
                    and hasattr(mps, "empty_cache")
                    and getattr(torch.backends, "mps", None)
                    and torch.backends.mps.is_available()
                ):
                    mps.empty_cache()
            except Exception:
                pass

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        """transcribe audio to text using local whisper.

        audio: numpy array, mono or stereo
        sample_rate: sample rate of the audio
        """
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size == 0:
            return ""
        mono = np.mean(arr, axis=1, dtype=np.float32) if arr.ndim > 1 else arr
        mono = _resample_to_16k(mono, sample_rate)

        with self._lock:
            self._ensure_loaded()

            if self._active_backend == "mlx-whisper":
                mlx_whisper, repo = self._model
                kwargs: dict[str, object] = {
                    "path_or_hf_repo": repo,
                    "condition_on_previous_text": False,
                }
                if self._language is not None:
                    kwargs["language"] = self._language
                result = mlx_whisper.transcribe(mono, **kwargs)
                return str(result.get("text", "")).strip()

            if self._active_backend == "faster-whisper":
                segments, _info = self._model.transcribe(
                    mono,
                    language=self._language,
                    beam_size=self._beam_size,
                    condition_on_previous_text=False,
                )
                return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

            # openai-whisper: pass raw mono float32 at 16 kHz directly without pad_or_trim
            result = self._model.transcribe(
                mono,
                language=self._language,
                fp16=self._fp16,
                beam_size=self._beam_size,
                condition_on_previous_text=False,
            )
            return str(result.get("text", "")).strip()
