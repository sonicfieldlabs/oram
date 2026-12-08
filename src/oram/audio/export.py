"""oram.audio.export — WAV export via soundfile.

the mix renderer works on shallow layer proxies with private playheads, so
exporting during a live performance never touches the positions the audio
callback is reading (the old version rewound live layers mid-playback).
"""

from __future__ import annotations

import copy
import math
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from oram.audio.layer import LayerManager
from oram.audio.mixer import Mixer, MixerWorkspace

# 24-bit PCM keeps exports compatible with every editor/DAW at full quality
_EXPORT_SUBTYPE = "PCM_24"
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
    """export the full mix as a stereo WAV file at ``bit_depth`` PCM.

    renders all audible layers through the mixer without disturbing live
    playback state.
    """
    subtype = _PCM_SUBTYPES[bit_depth]
    # offline render: build band-limited copies for sped-up layers first so
    # the export matches what live playback sounds like
    layer_manager.refresh_antialias_caches()
    active = layer_manager.get_active_layers()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not active:
        # write silence
        silence = np.zeros((sample_rate, 2), dtype=np.float32)
        sf.write(str(output_path), silence, sample_rate, subtype=subtype)
        return output_path

    # shallow proxies share the audio buffers but own their playhead state
    proxies = []
    for layer in active:
        with layer._buf_lock:
            proxy = copy.copy(layer)
            proxy.looper = copy.copy(layer.looper)
            proxy.sampler = copy.deepcopy(layer.sampler)
        proxy._buf_lock = threading.Lock()
        proxy.playhead = 0
        proxy._phase = 0.0
        proxy._swap_fade = None  # a live post-swap crossfade belongs to playback, not the export
        proxies.append(proxy)

    def cycle_frames(layer):
        _, start, end, speed, _ = layer_manager.overdub_transport(layer)
        return max(1, math.ceil((end - start) / max(0.01, speed)))

    max_length = max(cycle_frames(layer) for layer in proxies)
    with sf.SoundFile(output_path, mode="w", samplerate=sample_rate, channels=2, subtype=subtype) as writer:
        _render_proxies(proxies, sample_rate, max_length, writer)
    return output_path


def write_layer_file(path: Path, audio: np.ndarray, rate: int, bit_depth: int) -> None:
    subtype = _PCM_SUBTYPES[bit_depth]
    if not sf.check_format(path.suffix[1:].upper(), subtype):
        raise ValueError(f"{path.suffix[1:].upper()} does not support {bit_depth}-bit PCM")
    sf.write(path, audio, rate, subtype=subtype)


def export_stem(
    layer_manager: LayerManager,
    layer_id: int,
    output_path: Path,
    sample_rate: int = 44100,
) -> Path | None:
    """export a single layer as a WAV file."""
    layer = layer_manager.get_layer(layer_id)
    if layer.is_empty:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), layer.buffer, sample_rate, subtype=_EXPORT_SUBTYPE)
    return output_path
