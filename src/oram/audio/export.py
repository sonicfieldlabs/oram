"""oram.audio.export — PCM export via soundfile.

the mix renderer works on shallow layer proxies with private playheads, so
exporting during a live performance never touches the positions the audio
callback is reading (the old version rewound live layers mid-playback).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from oram.audio.layer import LayerManager, copy_layer
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.audio.publication import publish_audio, stage_audio
from oram.audio.transport import playback_transport, snap_frame
from oram.config import validate_export_format

# Manual PCM exports follow the configured bit depth.
_PCM_SUBTYPES = {16: "PCM_16", 24: "PCM_24", 32: "PCM_32"}


def _render_proxies(layers, sample_rate: int, max_length: int, writer: sf.SoundFile) -> None:
    """render a mix of layer proxies from position zero, region-aware."""
    mixer = Mixer(sample_rate=sample_rate)
    workspace = MixerWorkspace.create(512, channels=2)

    rendered = 0
    while rendered < max_length:
        current_block = min(512, max_length - rendered)
        block = mixer.mix_block_and_advance(layers, current_block, workspace=workspace)
        writer.write(block[:current_block])
        rendered += current_block


def export_mix(
    layer_manager: LayerManager,
    output_path: Path,
    sample_rate: int = 44100,
    bit_depth: int = 24,
) -> Path:
    """export the full mix as a stereo audio file at ``bit_depth`` PCM.

    renders all audible layers through the mixer without disturbing live
    playback state.
    """
    validate_export_format(output_path.suffix[1:].lower(), bit_depth)
    subtype = _PCM_SUBTYPES[bit_depth]
    with layer_manager.edit_lock:
        proxies = [copy_layer(layer) for layer in layer_manager.get_active_layers()]

    if not proxies:
        # write silence
        silence = np.zeros((sample_rate, 2), dtype=np.float32)
        return write_layer_file(output_path, silence, sample_rate, bit_depth)

    max_length = 1
    for proxy in proxies:
        playback = playback_transport(proxy)
        proxy.playhead = playback.start
        proxy._phase = float(playback.start)
        proxy._clock = None
        proxy._ended = False
        layer_manager.refresh_antialias_cache(proxy)
        cycle = (playback.end - playback.start) / playback.speed
        max_length = max(max_length, math.ceil(snap_frame(cycle)))
        proxy._swap_fade = None  # a live post-swap crossfade belongs to playback, not the export

    with stage_audio(output_path) as stage:
        with sf.SoundFile(stage, mode="w", samplerate=sample_rate, channels=2, subtype=subtype) as writer:
            _render_proxies(proxies, sample_rate, max_length, writer)
        return publish_audio(stage, output_path, frames=max_length, rate=sample_rate, channels=2, subtype=subtype)


def write_layer_file(path: Path, audio: np.ndarray, rate: int, bit_depth: int) -> Path:
    validate_export_format(path.suffix[1:].lower(), bit_depth)
    return _write_audio(path, audio, rate, _PCM_SUBTYPES[bit_depth])


def _write_audio(path: Path, audio: np.ndarray, rate: int, subtype: str) -> Path:
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    with stage_audio(path) as stage:
        sf.write(stage, audio, rate, subtype=subtype)
        return publish_audio(stage, path, frames=len(audio), rate=rate, channels=channels, subtype=subtype)


def export_stem(
    layer_manager: LayerManager,
    layer_id: int,
    output_path: Path,
    sample_rate: int | None = None,
) -> Path | None:
    """export a single layer as a WAV file."""
    layer = layer_manager.get_layer(layer_id)
    with layer._buf_lock:
        if layer.is_empty:
            return None
        # A raw stem can exceed 0 dBFS after resampling or loading an older
        # float WAV. Preserve those peaks before the mixer's gain and limiter.
        audio = layer.buffer
        rate = sample_rate if sample_rate is not None else layer.sample_rate

    low, high = float(audio.min()), float(audio.max())
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError("non-finite stem samples")
    subtype = "FLOAT" if low < -1.0 or high > 1.0 - 2**-23 else "PCM_24"
    return _write_audio(output_path, audio, rate, subtype)
