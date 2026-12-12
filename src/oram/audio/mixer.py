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

from oram.audio.transport import PHASE_EPSILON, Playback, antialias_key, playback_transport
from oram.types import LayerMode, LoopLayer

# limiter release time constant (seconds): the gain recovers ~63% of the way
# back to unity per LIMITER_RELEASE_SECONDS of below-threshold audio
LIMITER_RELEASE_SECONDS = 0.15


# The zero-phase response of the sixth-order Butterworth used by the
# background builder is |H|². Sample its symmetric impulse once at startup.
# The callback needs only a short periodic window and three cubic neighbours.
_MAX_RATE = 8


def _kernels():
    omega = np.tan(np.pi * np.fft.rfftfreq(2048))
    table = {}
    for step in range(21, _MAX_RATE * 20 + 1):
        speed = step / 20
        # Truncate below -190 dB even near Nyquist, where settling is
        # slower than a rule based only on the playback ratio suggests.
        decay = math.atanh(math.sin(math.pi * 0.9 / speed) * math.sin(math.pi / 12))
        radius = math.ceil(23 / decay)
        response = 1 / (1 + (omega / math.tan(math.pi * 0.45 / speed)) ** 12)
        impulse = np.fft.irfft(response)
        taps = np.concatenate((impulse[-radius:], impulse[:radius + 1]))
        table[speed] = taps / taps.sum()
    return table


_COLD_TAPS = _kernels()
_MAX_TAPS = max(map(len, _COLD_TAPS.values()))


@dataclass
class MixerWorkspace:
    """pre-allocated arrays for the audio callback.

    constructed once at engine start.  the mixer fills these in-place
    instead of allocating per-callback.
    """

    master: np.ndarray   # (max_block, channels), float32
    scratch: np.ndarray  # (max_block, channels), float32
    scratch_prev: np.ndarray   # (max_block, channels), float32 — p0
    scratch_next: np.ndarray   # (max_block, channels), float32 — p2
    scratch_next2: np.ndarray  # (max_block, channels), float32 — p3
    poly_a: np.ndarray   # (max_block, channels), float32 — cubic temp
    poly_b: np.ndarray   # (max_block, channels), float32 — cubic temp
    frame_offsets: np.ndarray  # (max_block,), float64
    positions: np.ndarray  # (max_block,), float64 — block-relative read positions
    fractions: np.ndarray  # (max_block,), float64 — floor of positions / fade temp
    interp: np.ndarray  # (max_block,), float32 — Catmull-Rom fraction t
    gains: np.ndarray  # (max_block,), float32
    over: np.ndarray
    window: np.ndarray
    filtered: np.ndarray
    cold: np.ndarray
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
            frame_offsets=np.arange(max_block, dtype=np.float64),
            positions=np.zeros(max_block, dtype=np.float64),
            fractions=np.zeros(max_block, dtype=np.float64),
            interp=np.zeros(max_block, dtype=np.float32),
            gains=np.zeros(max_block, dtype=np.float32),
            over=np.zeros(max_block, dtype=bool),
            cold=np.empty((_MAX_RATE * max_block + 4, channels), np.float32),
            window=np.empty((max(2048, _MAX_RATE * max_block + _MAX_TAPS + 3), channels), np.float64, order="F"),
            filtered=np.empty((_MAX_RATE * max_block + 4, channels), np.float64, order="F"),
            indices=_idx(),
            prev_indices=_idx(),
            next_indices=_idx(),
            next2_indices=_idx(),
        )


class Mixer:
    """mixes active layers into a stereo output block."""

    def __init__(self, sample_rate: int = 44100, channels: int = 2):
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
            layer.output_level = max(float(block.max()), -float(block.min()))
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
            self._apply_volume_inplace(block, volume)
            self._apply_pan_inplace(block, pan)
            layer.output_level = max(float(block.max()), -float(block.min()))
            master += block

        self._apply_limiter_inplace(master, workspace)
        return master

    @staticmethod
    def _has_active_solo(layers: list[LoopLayer]) -> bool:
        for layer in layers:
            lock = getattr(layer, "_buf_lock", None)
            if lock is None:
                if layer.solo and not layer.is_empty:
                    return True
                continue
            with lock:
                if layer.solo and not layer.is_empty:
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
            playback = playback_transport(layer)
            playback.advance(layer, block_size)
            if (any_solo and not layer.solo) or (not any_solo and layer.muted):
                layer._swap_fade = None
                return None
            source, filtered, fades = self._source(layer, playback)
            volume, pan, fade = float(layer.volume), float(layer.pan), layer._swap_fade
        block = self._render(source, filtered, fades, playback, block_size, workspace)
        if fade is not None and self._blend(fade, block):
            with layer._buf_lock:
                if layer._swap_fade is fade:
                    layer._swap_fade = None
        return block, volume, pan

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
        if layer.is_empty:
            return np.zeros((block_size, self.channels), dtype=np.float32)

        playback = playback or playback_transport(layer)
        return self._render(*self._source(layer, playback), playback, block_size, workspace)

    def _render(self, buf, filtered, fades, playback, block_size, workspace):
        phase, start, end, speed, reverse = playback
        length = end - start
        if workspace is None:
            workspace = MixerWorkspace.create(block_size, channels=buf.shape[1])
        if filtered:
            start, end = 0, len(buf)
        elif speed > _MAX_RATE:
            # Extreme sampler transpositions can exceed the 8x looper
            # limit. Integrate over the input footprint in bounded tiles.
            region = buf[start:end]
            block = self._integrate(region[::-1] if reverse else region, playback, block_size, workspace)
            if fades:
                self._apply_loop_fades_inplace(block, length, *fades, workspace)
            return block
        elif speed > 1.001:
            # Filter in playback order, periodically extending only this
            # region. Translate the cubic reader back to a local origin.
            region = buf[start:end]
            buf = self._cold_window(region[::-1] if reverse else region, playback, block_size, workspace)
            if int(speed) == speed and int(phase) == phase:
                block = workspace.scratch[:block_size]
                block[:] = buf
                if fades:
                    np.multiply(workspace.frame_offsets[:block_size], speed, out=workspace.positions[:block_size])
                    workspace.positions[:block_size] += phase
                    self._apply_loop_fades_inplace(block, length, *fades, workspace)
                return block
            start, end, reverse = 0, len(buf), False
            phase = 1.0 + (phase - math.floor(phase))
        block = self._resample_region_into(
            buf, start=start, end=end, phase=phase, speed=speed, block_size=block_size,
            reverse=reverse, workspace=workspace, out=workspace.scratch[:block_size],
        )
        if fades:
            if phase != playback.phase:
                workspace.positions[:block_size] += math.floor(playback.phase) - 1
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

    @staticmethod
    def _integrate(region, playback, n, workspace):
        positions = workspace.positions[:n]
        out = workspace.scratch[:n]
        speed = playback.speed
        np.multiply(workspace.frame_offsets[:n], speed, out=positions)
        positions += playback.phase
        width = math.ceil(speed)
        # The archive schema permits up to 2048x (+120 semitones + 1200 cents).
        rows = max(1, len(workspace.window) // width)
        for i in range(0, n, rows):
            count = min(rows, n - i)
            offsets = workspace.indices[:count]
            offsets[:] = positions[i:i + count]
            base = offsets[0]
            offsets -= base
            size = math.floor(playback.phase + (i + count) * speed) - base
            window = workspace.window[:size]
            Mixer._periodic(region, base % len(region), window)
            dest = out[i:i + count]
            np.add.reduceat(window, offsets, axis=0, out=dest)
            divisor = workspace.gains[:count]
            np.subtract(offsets[1:], offsets[:-1], out=divisor[:-1])
            divisor[-1] = size - offsets[-1]
            dest /= divisor[:, None]
        return out

    @staticmethod
    def _cold_window(region, playback, n, workspace):
        key = antialias_key(playback.speed)
        taps = _COLD_TAPS[key]
        size = math.ceil(n * playback.speed) + 4
        window = workspace.window[:size + len(taps) - 1]
        base = (math.floor(playback.phase) - 1 - len(taps) // 2) % len(region)
        Mixer._periodic(region, base, window)
        # Two bounded dot products per source frame. No filter design,
        # whole-take padding or cache mutation on the callback thread.
        windows = np.lib.stride_tricks.sliding_window_view(window, len(taps), axis=0)
        if int(playback.speed) == playback.speed and int(playback.phase) == playback.phase:
            # Every requested point is a source frame. Skip the unused FIR
            # outputs rather than filtering up to seven intervening frames.
            windows = windows[1:1 + n * int(playback.speed):int(playback.speed)]
            size = n
        filtered = workspace.filtered[:size]
        for channel in range(region.shape[1]):
            np.einsum("ij,j->i", windows[:, channel], taps, out=filtered[:, channel])
        workspace.cold[:size] = filtered
        return workspace.cold[:size]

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
        np.remainder(prev_indices, region_len, out=prev_indices)
        np.add(indices, 1, out=next_indices)
        np.remainder(next_indices, region_len, out=next_indices)
        np.add(indices, 2, out=next2_indices)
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
        poly_b -= out
        poly_b -= out
        poly_b -= out
        poly_b -= out
        poly_b -= out                         # 2p0 − 5p1
        poly_b += p2
        poly_b += p2
        poly_b += p2
        poly_b += p2                          # + 4p2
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
                other = workspace.fractions[:n]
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
