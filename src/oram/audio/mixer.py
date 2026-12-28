"""oram.audio.mixer — per-block mixing: mute/solo/volume/pan/sum/limiter.

REALTIME SAFETY: the callback uses mix_block_and_advance() with a pre-allocated
workspace.  It takes short per-layer locks only while reading buffer metadata and
advancing playheads, so DSP workers cannot swap a resized buffer mid-block.

v0.4 engine quality:
- playheads accumulate fractionally (layer._phase), so non-integer speeds no
  longer truncate sub-sample position every block (pitch drift + block-rate
  zipper are gone)
- region reads interpolate with 4-point Catmull-Rom instead of linear
- the output limiter ramps its gain across the block instead of stepping it,
  so limiting no longer clicks at block boundaries

v0.4.4:
- read positions are split into an integer base and a small fractional part
  (float64), so varispeed stays accurate deep into long layers and past
  2**24 samples, where float32 can no longer represent every index
- above unity speed the mixer reads a band-limited copy of the layer
  (built off the audio thread by LayerManager.refresh_antialias_caches), so
  speeding up no longer folds high partials back down as aliases
- the limiter ramps to its target before the first over-threshold sample
  (no flat-topped clipping while attacking) and releases with a time
  constant in seconds, independent of the audio block size
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

# Resolve NumPy's lazy FFT import before any audio callback is possible.
from numpy.fft import irfft, rfft

from oram.audio.transport import (
    LIVE_FILTER_LIMIT,
    PHASE_EPSILON,
    Playback,
    antialias_key,
    playback_transport,
    waiting_for_filter,
)
from oram.types import LayerMode, LoopLayer

# limiter release time constant (seconds): the gain recovers ~63% of the way
# back to unity per LIMITER_RELEASE_SECONDS of below-threshold audio
LIMITER_RELEASE_SECONDS = 0.15


# Source frames per tile, independent of take length. Live cold-cache
# filtering is bounded by LIVE_FILTER_LIMIT (8x); higher speeds use the
# offline prepared cache or grow lazily if invoked offline.
_TILE = 65536
_FFT_MAX = 1 << (_TILE + 3 + 2 * 32 * int(LIVE_FILTER_LIMIT)).bit_length()
# Sample the bilinear frequency mapping once. Every smaller transform
# takes an integer stride through this same table, including Nyquist.
_WARP = np.tan(np.linspace(0, math.pi / 2, _FFT_MAX // 2 + 1)) ** 12
_FFT_OUT = np.lib.NumpyVersion(np.__version__) >= "2.0.0" and os.getenv("ORAM_FAST_FILTER", "1") != "0"


@dataclass
class MixerWorkspace:
    """pre-allocated arrays for the audio callback.

    constructed once at engine start.  the mixer fills these in-place
    instead of allocating per-callback.  Cold-cache FFT buffers are
    allocated lazily on first use (sized for LIVE_FILTER_LIMIT, not 2048x).
    """

    master: np.ndarray   # (max_block, channels), float32
    scratch: np.ndarray  # (max_block, channels), float32
    scratch_prev: np.ndarray   # (max_block, channels), float32 — p0
    scratch_next: np.ndarray   # (max_block, channels), float32 — p2
    scratch_next2: np.ndarray  # (max_block, channels), float32 — p3
    poly_a: np.ndarray   # (max_block, channels), float32 — cubic temp
    poly_b: np.ndarray   # (max_block, channels), float32 — cubic temp
    poly_c: np.ndarray   # (max_block, channels), float32 — cubic temp
    frame_offsets: np.ndarray  # (max_block,), float64
    positions: np.ndarray  # (max_block,), float64 — block-relative read positions
    fractions: np.ndarray  # (max_block,), float64 — floor of positions / fade temp
    interp: np.ndarray  # (max_block,), float32 — Catmull-Rom fraction t
    gains: np.ndarray  # (max_block,), float32
    limiter_scratch: np.ndarray  # (max_block,), float32 — peak abs temp
    over: np.ndarray
    window: np.ndarray | None
    spectrum: np.ndarray | None
    response: np.ndarray | None
    cold: np.ndarray | None
    indices: np.ndarray  # (max_block,), intp
    prev_indices: np.ndarray   # (max_block,), intp
    next_indices: np.ndarray   # (max_block,), intp
    next2_indices: np.ndarray  # (max_block,), intp

    @staticmethod
    def create(max_block: int, channels: int = 2) -> "MixerWorkspace":
        def _f2() -> np.ndarray:
            return np.zeros((max_block, channels), dtype=np.float32)

        def _idx() -> np.ndarray:
            return np.zeros(max_block, dtype=np.intp)

        return MixerWorkspace(
            master=_f2(),
            scratch=_f2(),
            scratch_prev=_f2(),
            scratch_next=_f2(),
            scratch_next2=_f2(),
            poly_a=_f2(),
            poly_b=_f2(),
            poly_c=_f2(),
            frame_offsets=np.arange(max_block, dtype=np.float64),
            positions=np.zeros(max_block, dtype=np.float64),
            fractions=np.zeros(max_block, dtype=np.float64),
            interp=np.zeros(max_block, dtype=np.float32),
            gains=np.zeros(max_block, dtype=np.float32),
            limiter_scratch=np.zeros(max_block, dtype=np.float32),
            over=np.zeros(max_block, dtype=bool),
            cold=None,
            window=None,
            spectrum=None,
            response=None,
            indices=_idx(),
            prev_indices=_idx(),
            next_indices=_idx(),
            next2_indices=_idx(),
        )

    def ensure_cold(self, size: int, width: int, channels: int) -> None:
        """Lazily allocate or grow cold-cache FFT scratch buffers."""
        max_block = self.master.shape[0]
        live_size = min(_TILE, math.ceil(max_block * LIVE_FILTER_LIMIT)) + 4
        live_pad = max(256, math.ceil(32 * LIVE_FILTER_LIMIT))
        live_width = 1 << (live_size + 2 * live_pad - 1).bit_length()
        need_size = max(size, live_size)
        need_width = max(width, live_width)
        if self.cold is None or self.cold.shape[0] < need_size or self.cold.shape[1] != channels:
            self.cold = np.empty((need_size, channels), np.float32)
        if self.window is None or len(self.window) < need_width:
            self.window = np.empty(need_width, np.float64)
            self.spectrum = np.empty(need_width // 2 + 1, np.complex128)
            self.response = np.empty(need_width // 2 + 1, np.float64)


class Mixer:
    """mixes active layers into a stereo output block."""

    def __init__(self, sample_rate: int = 44100, channels: int = 2, *, realtime: bool = False):
        self.realtime = realtime
        self.sample_rate = sample_rate
        self.channels = channels
        self._fast_unity = os.environ.get("ORAM_FAST_UNITY", "1") != "0"
        self._limiter_threshold = 0.95
        self._limiter_gain = 1.0  # smoothed gain state across blocks

    def mix_block(
        self,
        active_layers: list[LoopLayer],
        block_size: int,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """pull the next block from every active layer and mix to stereo.

        1. pull block from each layer at its playhead position
        2. apply volume and pan in-place
        3. sum to master
        4. apply limiter in-place

        if *out* is provided it must be a pre-allocated (>=block_size, channels)
        float32 array — the mixer fills it in-place and returns the slice.
        """
        if out is not None:
            master = out[:block_size]
            master[:] = 0.0
        else:
            # fallback for callers that haven't migrated yet (e.g. MockEngine)
            master = np.zeros((block_size, self.channels), dtype=np.float32)

        for layer in active_layers:
            if layer.is_empty:
                continue

            block = self._pull_block(layer, block_size)
            self._apply_swap_fade(layer, block)
            self._apply_volume_inplace(block, layer.volume)
            self._apply_pan_inplace(block, layer.pan)
            peak = max(float(block.max()), -float(block.min()))
            layer.output_level = peak if math.isfinite(peak) else 0.0
            master += block

        self._apply_limiter_inplace(master)
        return master

    def mix_block_and_advance(
        self,
        layers: list[LoopLayer],
        block_size: int,
        out: np.ndarray | None = None,
        workspace: MixerWorkspace | None = None,
    ) -> np.ndarray:
        """Mix audible layers and advance playheads from one coherent snapshot."""
        if workspace is not None:
            master = workspace.master[:block_size]
            master[:] = 0.0
        elif out is not None:
            master = out[:block_size]
            master[:] = 0.0
        else:
            master = np.zeros((block_size, self.channels), dtype=np.float32)

        any_solo = self._has_active_solo(layers)
        for layer in layers:
            pulled = self._pull_and_advance_if_audible(
                layer,
                block_size,
                any_solo,
                workspace,
            )
            if pulled is None:
                layer.output_level = 0.0
                continue

            block, volume, pan = pulled
            if not self.realtime:
                self._apply_volume_inplace(block, volume)
                self._apply_pan_inplace(block, pan)
            peak = max(float(block.max()), -float(block.min()))
            layer.output_level = peak if math.isfinite(peak) else 0.0
            master += block

        self._apply_limiter_inplace(master, workspace)
        return master

    def _has_active_solo(self, layers: list[LoopLayer]) -> bool:
        for layer in layers:
            lock = getattr(layer, "_buf_lock", None)
            if lock is None:
                if layer.solo and not layer.is_empty:
                    return True
                continue
            with lock:
                if layer.solo and not layer.is_empty:
                    if self.realtime and waiting_for_filter(layer, playback_transport(layer)):
                        continue
                    return True
        return False

    def _pull_and_advance_if_audible(
        self,
        layer: LoopLayer,
        block_size: int,
        any_solo: bool,
        workspace: MixerWorkspace | None = None,
    ) -> tuple[np.ndarray, float, float] | None:
        # Only capture immutable references and commit cursor changes here.
        # NumPy can release the GIL during DSP, even for a small block.
        with layer._buf_lock:
            if layer.is_empty:
                layer.playhead, layer._phase, layer._clock = 0, 0.0, None
                return None
            if layer.one_shot and layer._ended:
                return None
            playback = playback_transport(layer)
            if self.realtime and waiting_for_filter(layer, playback):
                # Keep the first transient in place while the worker rebuilds.
                return None
            valid = min(block_size, playback.remaining()) if layer.one_shot else block_size
            playback.advance(layer, block_size)
            silent = not layer.solo if any_solo else layer.muted
            volume, pan, fade = float(layer.volume), float(layer.pan), layer._swap_fade
            if self.realtime:
                gains = self._advance_gain(layer, 0.0 if silent else volume, pan, block_size)
            if silent and (not self.realtime or not gains[2]):
                layer._swap_fade = None
                return None
            source, filtered, fades = self._source(layer, playback)
            one_shot = layer.one_shot
        block = self._render(source, filtered, fades, playback, block_size, workspace, one_shot)
        if fade is not None and self._blend(fade, block):
            with layer._buf_lock:
                if layer._swap_fade is fade:
                    layer._swap_fade = None
        if self.realtime:
            self._apply_gain(block, gains, workspace)
        if valid < block_size:
            block[valid:] = 0
        return block, volume, pan

    def _advance_gain(self, layer, volume, pan, frames):
        """Snapshot and advance a five millisecond control ramp under the layer lock."""
        theta = (pan + 1) * (math.pi / 4)
        target = (volume * math.cos(theta), volume * math.sin(theta)) if self.channels == 2 else (volume,)
        current, previous, left = layer._gain or (target, target, 0)
        if target != previous:
            left = max(1, round(self.sample_rate * 0.005))
        if left <= frames:
            layer._gain = (target, target, 0)
        else:
            end = tuple(x + (y - x) * frames / left for x, y in zip(current, target, strict=True))
            layer._gain = (end, target, left - frames)
        return current, target, left

    @staticmethod
    def _apply_gain(block, gains, workspace):
        current, target, left = gains
        n = min(len(block), left)
        if n:
            ramp = workspace.gains[:n] if workspace else np.empty(n, "f")
            offsets = workspace.frame_offsets[:n] if workspace else np.arange(n)
        for ch, end in enumerate(target):
            if n:
                step = (end - current[ch]) / left
                np.multiply(offsets, step, out=ramp)
                ramp += current[ch] + step
                block[:n, ch] *= ramp
            block[n:, ch] *= end

    @staticmethod
    def _source(layer, playback):
        cache = layer._aa_cache
        loop = layer.looper
        fades = (loop.fade_in_samples, loop.fade_out_samples) if (
            layer.layer_mode == LayerMode.LOOPER and loop.enabled
            and (loop.fade_in_samples or loop.fade_out_samples)
        ) else None
        if cache is not None and cache.matches(layer, playback):
            return cache.audio, True, fades
        return layer.buffer, False, fades

    def _pull_block(
        self,
        layer: LoopLayer,
        block_size: int,
        workspace: MixerWorkspace | None = None,
        playback: Playback | None = None,
    ) -> np.ndarray:
        """Read without advancing. Preview and callback use the same interpolation."""
        if layer.is_empty or (layer.one_shot and layer._ended):
            return np.zeros((block_size, self.channels), dtype=np.float32)

        playback = playback or playback_transport(layer)
        block = self._render(*self._source(layer, playback), playback, block_size, workspace, layer.one_shot)
        if layer.one_shot:
            block[playback.remaining():] = 0
        return block

    def _render(self, buf, filtered, fades, playback, block_size, workspace, one_shot=False):
        phase, start, end, speed, reverse = playback
        length = end - start
        if workspace is None:
            workspace = MixerWorkspace.create(block_size, channels=buf.shape[1])
        if filtered:
            # A long, strongly transposed sampler may use a smaller
            # periodic grid. Map the reverse origin (last source sample)
            # as well as the forward phase to that grid.
            if len(buf) != length:
                scale = len(buf) / length
                phase = (phase + int(reverse)) * scale - int(reverse)
                speed *= scale
            start, end = 0, len(buf)
        elif speed > 1.001:
            # The same zero-phase low pass runs over a periodic window until
            # the full cache is ready. The source never falls back to raw PCM.
            region = buf[start:end]
            block = self._cold_block(region[::-1] if reverse else region, playback, block_size, workspace, one_shot)
            if fades:
                np.multiply(workspace.frame_offsets[:block_size], speed, out=workspace.positions[:block_size])
                workspace.positions[:block_size] += phase
                self._apply_loop_fades_inplace(block, length, *fades, workspace)
            return block
        block = self._resample_region_into(
            buf, start=start, end=end, phase=phase, speed=speed, block_size=block_size,
            reverse=reverse, workspace=workspace, out=workspace.scratch[:block_size], one_shot=one_shot,
        )
        if fades:
            self._apply_loop_fades_inplace(block, length, *fades, workspace)
        return block

    @staticmethod
    def _periodic(source, base, dest):
        """Copy a circular slice, including loops shorter than a block."""
        n = len(dest)
        first = min(n, len(source) - base)
        dest[:first] = source[base:base + first]
        if first < n:
            done = min(n, len(source))
            dest[first:done] = source[:done - first]
            while done < n:
                size = min(done, n - done)
                dest[done:done + size] = dest[:size]
                done += size

    def _cold_block(self, region, playback, n, workspace, one_shot=False):
        speed = playback.speed
        key = antialias_key(speed)
        pad = max(256, math.ceil(32 * key))
        # A forward/backward sixth-order Butterworth has zero phase and
        # magnitude 1 / (1 + (tan(pi*f) / tan(pi*cutoff))**12). Apply
        # that response directly, discarding both circular edge margins.
        scale = math.tan(math.pi * 0.45 / key) ** -12
        out = workspace.scratch[:n]
        channels = region.shape[1]
        rows = max(1, int(_TILE / speed))
        for offset in range(0, n, rows):
            count = min(n - offset, rows)
            phase = playback.phase + offset * speed
            size = math.ceil(count * speed) + 4
            width = 1 << (size + 2 * pad - 1).bit_length()
            workspace.ensure_cold(size, width, channels)
            window = workspace.window[:width]
            spectrum = workspace.spectrum[:width // 2 + 1]
            response = workspace.response[:len(spectrum)]
            if width <= _FFT_MAX:
                warp = _WARP[::_FFT_MAX // width]
            else:
                warp = np.tan(np.linspace(0, math.pi / 2, width // 2 + 1)) ** 12
            np.multiply(warp, scale, out=response)
            response += 1
            np.reciprocal(response, out=response)
            base = math.floor(phase) - pad - 1
            filtered = workspace.cold[:size]
            for channel in range(channels):
                if one_shot:
                    window.fill(0)
                    lo, hi = max(0, base), min(len(region), base + width)
                    if hi > lo:
                        window[lo - base:hi - base] = region[lo:hi, channel]
                else:
                    self._periodic(region[:, channel], base % len(region), window)
                if _FFT_OUT:
                    rfft(window, out=spectrum)
                    spectrum *= response
                    irfft(spectrum, out=window)
                else:  # NumPy 1.x lacks the out argument.
                    window[:] = irfft(rfft(window) * response)
                filtered[:, channel] = window[pad:pad + size]
            if one_shot:
                # The prepared path clamps interpolation neighbours at
                # the first and last filtered sample of the take.
                first = math.floor(phase) - 1
                if first < 0:
                    filtered[0] = filtered[1]
                limit = len(region) - first
                if 0 < limit < size:
                    filtered[limit:] = filtered[limit - 1]
            self._resample_region_into(
                filtered, start=0, end=size, phase=1 + (phase - math.floor(phase)), speed=speed,
                block_size=count, reverse=False, workspace=workspace, out=out[offset:offset + count],
            )
        return out

    def _resample_region_into(
        self,
        buf: np.ndarray,
        *,
        start: int,
        end: int,
        phase: float,
        speed: float,
        block_size: int,
        reverse: bool,
        workspace: MixerWorkspace,
        out: np.ndarray,
        one_shot: bool = False,
    ) -> np.ndarray:
        """Pull a region into *out* with Catmull-Rom interpolation, no heap churn.

        neighbors are computed in region (phase) space and then mapped, so
        reverse playback interpolates in the correct direction.
        """
        region_len = max(1, int(end) - int(start))
        positions = workspace.positions[:block_size]
        if speed == 1.0 and self._fast_unity and int(phase) == phase:
            base = int(phase) % region_len
            region = buf[start:end]
            self._periodic(region[::-1] if reverse else region, base, out)
            np.add(workspace.frame_offsets[:block_size], base, out=positions)
            return out
        fractions = workspace.fractions[:block_size]
        interp = workspace.interp[:block_size]
        indices = workspace.indices[:block_size]
        prev_indices = workspace.prev_indices[:block_size]
        next_indices = workspace.next_indices[:block_size]
        next2_indices = workspace.next2_indices[:block_size]
        offsets = workspace.frame_offsets[:block_size]
        p0 = workspace.scratch_prev[:block_size]
        p2 = workspace.scratch_next[:block_size]
        p3 = workspace.scratch_next2[:block_size]
        poly_a = workspace.poly_a[:block_size]
        poly_b = workspace.poly_b[:block_size]
        poly_c = workspace.poly_c[:block_size]

        # positions = phase + i*speed. The integer part of the phase stays an
        # exact integer and only the block-local remainder is floating point,
        # so precision does not depend on how deep into the layer we are.
        phase = float(phase)
        base = math.floor(phase)
        frac_phase = phase - base
        np.multiply(offsets, speed, out=positions)
        positions += frac_phase
        np.floor(positions, out=fractions)
        np.subtract(positions, fractions, out=interp)  # t = fractional part
        indices[:] = fractions
        indices += base % region_len
        np.remainder(indices, region_len, out=indices)

        np.subtract(indices, 1, out=prev_indices)
        np.add(indices, 1, out=next_indices)
        np.add(indices, 2, out=next2_indices)
        if one_shot:
            np.maximum(prev_indices, 0, out=prev_indices)
            np.minimum(next_indices, region_len - 1, out=next_indices)
            np.minimum(next2_indices, region_len - 1, out=next2_indices)
        else:
            np.remainder(prev_indices, region_len, out=prev_indices)
            np.remainder(next_indices, region_len, out=next_indices)
            np.remainder(next2_indices, region_len, out=next2_indices)

        if reverse:
            np.subtract(end - 1, indices, out=indices)
            np.subtract(end - 1, prev_indices, out=prev_indices)
            np.subtract(end - 1, next_indices, out=next_indices)
            np.subtract(end - 1, next2_indices, out=next2_indices)
        else:
            indices += start
            prev_indices += start
            next_indices += start
            next2_indices += start

        np.take(buf, prev_indices, axis=0, out=p0)
        np.take(buf, indices, axis=0, out=out)      # out = p1
        np.take(buf, next_indices, axis=0, out=p2)
        np.take(buf, next2_indices, axis=0, out=p3)

        # Catmull-Rom: p1 + 0.5·t·(c1 + t·(c2 + t·c3))
        #   c1 = p2 − p0
        #   c2 = 2p0 − 5p1 + 4p2 − p3
        #   c3 = 3(p1 − p2) + p3 − p0
        t = interp[:, np.newaxis]

        np.subtract(out, p2, out=poly_a)      # p1 − p2
        poly_a *= np.float32(3.0)
        poly_a += p3
        poly_a -= p0                          # c3

        np.multiply(p0, np.float32(2.0), out=poly_b)
        np.multiply(out, np.float32(5.0), out=poly_c)
        poly_b -= poly_c                      # 2p0 − 5p1
        np.multiply(p2, np.float32(4.0), out=poly_c)
        poly_b += poly_c                      # + 4p2
        poly_b -= p3                          # c2

        np.subtract(p2, p0, out=p3)           # reuse p3 as c1

        poly_a *= t
        poly_a += poly_b
        poly_a *= t
        poly_a += p3
        poly_a *= t
        poly_a *= np.float32(0.5)
        out += poly_a

        # raw region positions (phase + i·speed) for the loop-fade pass; only
        # their value modulo the region matters, so keep them small
        positions += base % region_len
        return out

    @staticmethod
    def _apply_swap_fade(layer: LoopLayer, block: np.ndarray) -> None:
        """blend the pending post-swap crossfade into *block*, in place."""
        fade = getattr(layer, "_swap_fade", None)
        if fade is not None and Mixer._blend(fade, block):
            layer._swap_fade = None

    @staticmethod
    def _blend(fade, block: np.ndarray) -> bool:
        start = fade.position
        count = min(block.shape[0], fade.faded_tail.shape[0] - start)
        if count > 0 and block.ndim == 2 and block.shape[1] == fade.faded_tail.shape[1]:
            head = block[:count]
            head *= fade.ramp[start:start + count]
            head += fade.faded_tail[start:start + count]
            fade.position = start + count
        return count <= 0 or fade.position >= fade.faded_tail.shape[0]

    @staticmethod
    def _apply_loop_fades_inplace(
        block: np.ndarray,
        loop_len: int,
        fade_in_samples: int,
        fade_out_samples: int,
        workspace: MixerWorkspace,
    ) -> None:
        """Both endpoint samples reach zero, in playback order even in reverse."""
        if loop_len <= 1 or not (fade_in_samples or fade_out_samples):
            return
        fade_in = max(0, min(int(fade_in_samples), loop_len - 1))
        fade_out = max(0, min(int(fade_out_samples), loop_len - 1))
        pos = workspace.positions[:len(block)]
        gain = workspace.gains[:len(block)]
        fade = workspace.fractions[:len(block)]
        # Include near-exact wraps in the next cycle, as Playback.advance
        # does at a block boundary. Keep exact zeroes exact on every lap.
        np.add(pos, PHASE_EPSILON, out=fade)
        np.divide(fade, loop_len, out=fade)
        np.floor(fade, out=fade)
        fade *= loop_len
        pos -= fade
        np.maximum(pos, 0.0, out=pos)
        gain[:] = 1.0
        if fade_in:
            np.divide(pos, float(fade_in), out=fade)
            np.minimum(gain, fade, out=gain)
        if fade_out:
            np.subtract(float(loop_len - 1), pos, out=fade)
            np.maximum(fade, 0.0, out=fade)
            np.divide(fade, float(fade_out), out=fade)
            np.minimum(gain, fade, out=gain)
        block *= gain[:, np.newaxis]

    def advance_playhead(self, layer: LoopLayer, frames: int) -> None:
        playback_transport(layer).advance(layer, frames)

    def advance_playheads(self, layers: list[LoopLayer], frames: int) -> None:
        """Keep muted and non-solo clocks running as in the live mixer."""
        for layer in layers:
            self.advance_playhead(layer, frames)

    # --- in-place operations (no allocations) ---

    @staticmethod
    def _apply_volume_inplace(block: np.ndarray, volume: float) -> None:
        """apply volume scaling in-place."""
        block *= volume

    def _apply_pan_inplace(self, block: np.ndarray, pan: float) -> None:
        """apply constant-power pan in-place.

        pan: -1.0 (full left) to +1.0 (full right).
        uses sin/cos crossfade so L² + R² ≈ const across the pan range.
        """
        if self.channels < 2:
            return

        # constant-power pan: theta sweeps 0 (full left) to π/2 (full right)
        theta = (pan + 1.0) * (np.pi / 4.0)
        left_gain = float(np.cos(theta))
        right_gain = float(np.sin(theta))
        block[:, 0] *= left_gain
        block[:, 1] *= right_gain

    def _apply_limiter_inplace(
        self,
        block: np.ndarray,
        workspace: MixerWorkspace | None = None,
    ) -> None:
        """peak limiter with a per-block gain ramp, in-place.

        attack: the gain ramps from its previous value to the new target and
        arrives *before* the first sample that would exceed the threshold, so
        the limiter turns the level down instead of flat-topping (clipping)
        the start of a loud block. release: the gain recovers toward unity
        with a time constant in seconds, so behaviour does not depend on the
        audio block size.
        """
        n = block.shape[0]
        if n == 0:
            return
        threshold = self._limiter_threshold
        previous = self._limiter_gain
        if workspace is not None:
            magnitude = workspace.interp[:n]
            np.abs(block if block.ndim == 1 else block[:, 0], out=magnitude)
            if block.ndim > 1 and block.shape[1] > 1:
                other = workspace.limiter_scratch[:n]
                for channel in range(1, block.shape[1]):
                    np.abs(block[:, channel], out=other)
                    np.maximum(magnitude, other, out=magnitude)
        elif block.ndim == 1:
            magnitude = np.abs(block)
        else:
            magnitude = np.max(np.abs(block), axis=1)
        peak = float(magnitude.max())
        if not math.isfinite(peak):
            np.nan_to_num(block, copy=False, nan=0.0, posinf=threshold, neginf=-threshold)
            if workspace is not None:
                np.abs(block if block.ndim == 1 else block[:, 0], out=magnitude)
                if block.ndim > 1 and block.shape[1] > 1:
                    other = workspace.limiter_scratch[:n]
                    for channel in range(1, block.shape[1]):
                        np.abs(block[:, channel], out=other)
                        np.maximum(magnitude, other, out=magnitude)
            elif block.ndim == 1:
                magnitude = np.abs(block)
            else:
                magnitude = np.max(np.abs(block), axis=1)
            peak = float(magnitude.max())

        ramp_end = n
        if peak * previous > threshold:
            target = threshold / peak
            # reach the target by the first sample that would clip at the old gain
            if workspace is not None:
                over = workspace.over[:n]
                np.multiply(magnitude, previous, out=magnitude)
                np.greater(magnitude, threshold, out=over)
            else:
                over = magnitude * previous > threshold
            first = int(np.argmax(over))
            ramp_end = first if over[first] else n
        else:
            release = math.exp(-n / (LIMITER_RELEASE_SECONDS * max(1, self.sample_rate)))
            target = 1.0 - (1.0 - previous) * release
            if peak > 0.0:
                target = min(target, threshold / peak)
            target = max(previous, min(1.0, target))
            if target > 0.9999:
                target = 1.0

        if previous == target == 1.0:
            return

        if workspace is not None:
            ramp = workspace.gains[:n]
            offsets = workspace.frame_offsets[:n]
        else:
            ramp = np.empty(n, dtype=np.float32)
            offsets = np.arange(n, dtype=np.float32)
        ramp[:] = np.float32(target)
        if ramp_end > 0:
            head = ramp[:ramp_end]
            np.multiply(offsets[:ramp_end], np.float32((target - previous) / ramp_end), out=head)
            head += np.float32(previous)

        if block.ndim == 1:
            block *= ramp
        else:
            block *= ramp[:, np.newaxis]
        np.clip(block, -threshold, threshold, out=block)
        self._limiter_gain = float(target)
