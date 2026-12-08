"""tests for realtime audio state — ring buffer, mixer correctness and performance."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from oram.audio.layer import LayerManager
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.audio.playback import RingBuffer
from oram.types import Layer, LayerState, OramSession


class TestRingBuffer:
    """pre-allocated ring buffer for recording."""

    def test_write_and_read(self):
        rb = RingBuffer(max_samples=1000, channels=2)
        data = np.random.randn(500, 2).astype(np.float32)
        written = rb.write(data)
        assert written == 500
        assert rb.samples_written == 500

        result = rb.read()
        assert result.shape == (500, 2)
        np.testing.assert_array_equal(result, data)

        # after read, buffer is reset
        assert rb.samples_written == 0

    def test_write_overflow_truncates(self):
        rb = RingBuffer(max_samples=100, channels=2)
        data = np.random.randn(200, 2).astype(np.float32)
        written = rb.write(data)
        assert written == 100
        assert rb.is_full

    def test_reset(self):
        rb = RingBuffer(max_samples=100, channels=2)
        rb.write(np.ones((50, 2), dtype=np.float32))
        rb.reset()
        assert rb.samples_written == 0
        assert not rb.is_full

    def test_multiple_writes(self):
        rb = RingBuffer(max_samples=1000, channels=2)
        for _ in range(3):
            rb.write(np.ones((100, 2), dtype=np.float32))
        assert rb.samples_written == 300
        result = rb.read()
        assert result.shape == (300, 2)

    def test_empty_read(self):
        rb = RingBuffer(max_samples=100, channels=2)
        result = rb.read()
        assert result.shape == (0, 2)


class TestMixerPerformance:
    """mixer vectorization performance."""

    def test_vectorized_pull_block(self):
        mixer = Mixer(sample_rate=48000, channels=2)

        # create a test layer
        layer = Layer(
            id="perf-test",
            name="perf_test",
            slot=0,
            sample_rate=48000,
            channels=2,
        )
        layer.buffer = np.random.randn(96000, 2).astype(np.float32)
        layer.duration_seconds = 2.0
        layer.playhead = 0
        layer.state = LayerState.ACTIVE

        # time the pull
        start = time.perf_counter()
        for _ in range(1000):
            mixer._pull_block(layer, 512)
        elapsed = time.perf_counter() - start

        # 1000 pulls of 512 samples should be well under 100ms
        assert elapsed < 0.5, f"mixer pull took {elapsed:.3f}s for 1000 blocks"

    def test_mixer_4_layers_within_budget(self):
        mixer = Mixer(sample_rate=48000, channels=2)

        layers = []
        for i in range(4):
            layer = Layer(
                id=f"bench-{i}",
                name=f"bench_{i}",
                slot=i,
                sample_rate=48000,
                channels=2,
            )
            layer.buffer = np.random.randn(96000, 2).astype(np.float32) * 0.5
            layer.duration_seconds = 2.0
            layer.playhead = 0
            layer.state = LayerState.ACTIVE
            layer.volume = 0.8
            layers.append(layer)

        start = time.perf_counter()
        for _ in range(100):
            mixer.mix_block(layers, 512)
        elapsed = time.perf_counter() - start

        # 100 mixes of 4 layers at 512 should be well under 100ms
        assert elapsed < 0.5, f"mixer 4-layer mix took {elapsed:.3f}s for 100 blocks"

    def test_one_shot_reverse_playback_is_non_destructive(self):
        mixer = Mixer(sample_rate=48000, channels=2)
        layer = Layer(
            id="reverse-test",
            name="reverse_test",
            slot=0,
            sample_rate=48000,
            channels=2,
        )
        layer.buffer = np.column_stack([
            np.arange(8, dtype=np.float32),
            np.arange(8, dtype=np.float32),
        ])
        layer.duration_seconds = 8 / 48000
        layer.state = LayerState.ACTIVE
        layer.reverse = True

        block = mixer._pull_block(layer, 4)

        np.testing.assert_array_equal(block[:, 0], np.array([7, 6, 5, 4], dtype=np.float32))
        np.testing.assert_array_equal(layer.buffer[:, 0], np.arange(8, dtype=np.float32))

    def test_looper_fades_apply_to_loop_edges(self):
        mixer = Mixer(sample_rate=48000, channels=2)
        layer = Layer(
            id="fade-test",
            name="fade_test",
            slot=0,
            sample_rate=48000,
            channels=2,
        )
        layer.buffer = np.ones((8, 2), dtype=np.float32)
        layer.duration_seconds = 8 / 48000
        layer.state = LayerState.ACTIVE
        layer.layer_mode = "looper"
        layer.looper.enabled = True
        layer.looper.start_offset = 0
        layer.looper.end_offset = 8
        layer.looper.fade_in_samples = 4
        layer.looper.fade_out_samples = 4

        block = mixer._pull_block(layer, 8)

        assert block[0, 0] == pytest.approx(0.0)
        assert block[2, 0] == pytest.approx(0.5)
        assert block[4, 0] == pytest.approx(1.0)
        assert block[7, 0] == pytest.approx(0.25)

    def test_workspace_pull_interpolates_speed_without_allocating_output(self):
        """away from the loop seam, Catmull-Rom reproduces linear material
        exactly; the output must live in the pre-allocated workspace."""
        mixer = Mixer(sample_rate=48000, channels=2)
        workspace = MixerWorkspace.create(8, channels=2)
        layer = Layer(
            id="speed-test",
            name="speed_test",
            slot=0,
            sample_rate=48000,
            channels=2,
        )
        layer.buffer = np.column_stack([
            np.arange(8, dtype=np.float32),
            np.arange(8, dtype=np.float32),
        ])
        layer.duration_seconds = 8 / 48000
        layer.state = LayerState.ACTIVE
        layer.speed = 0.5
        layer.playhead = 2

        block = mixer._pull_block(layer, 6, workspace=workspace)

        np.testing.assert_allclose(
            block[:, 0],
            np.array([2.0, 2.5, 3.0, 3.5, 4.0, 4.5], dtype=np.float32),
            atol=1e-6,
        )
        assert np.shares_memory(block, workspace.scratch)

    def test_fractional_speed_accumulates_without_truncation(self):
        """speed 0.75 over many blocks must land exactly where float math
        says, not drift by int truncation per block."""
        mixer = Mixer(sample_rate=48000, channels=2)
        layer = Layer(id="frac", name="frac", slot=0, sample_rate=48000, channels=2)
        layer.buffer = np.zeros((48000, 2), dtype=np.float32)
        layer.buffer[:] = 0.1
        layer.duration_seconds = 1.0
        layer.state = LayerState.ACTIVE
        layer.speed = 0.75

        for _ in range(100):
            mixer.advance_playhead(layer, 128)

        expected = (100 * 128 * 0.75) % 48000
        assert abs(layer._phase - expected) < 1e-3
        assert layer.playhead == int(expected)

    def test_mix_and_advance_survives_concurrent_resized_swaps(self):
        manager = LayerManager(sample_rate=48000, channels=2)
        layer = manager.layers[0]
        manager.assign_buffer(layer, np.ones((4096, 2), dtype=np.float32) * 0.2)
        mixer = Mixer(sample_rate=48000, channels=2)
        errors: list[BaseException] = []

        def swapper():
            try:
                for idx in range(120):
                    size = 2048 if idx % 2 == 0 else 8192
                    manager.swap_buffer(
                        layer,
                        np.ones((size, 2), dtype=np.float32) * 0.1,
                    )
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

        thread = threading.Thread(target=swapper)
        thread.start()
        try:
            for _ in range(240):
                block = mixer.mix_block_and_advance(manager.layers, 512)
                assert block.shape == (512, 2)
                assert np.all(np.isfinite(block))
        except BaseException as exc:
            errors.append(exc)
        thread.join()

        assert errors == []
        assert 0 <= layer.playhead < layer.length_samples

    def test_mix_and_advance_survives_concurrent_generated_assignments(self):
        manager = LayerManager(sample_rate=48000, channels=2)
        layer = manager.layers[0]
        manager.assign_buffer(layer, np.ones((4096, 2), dtype=np.float32) * 0.2)
        target = manager.layers[1]
        mixer = Mixer(sample_rate=48000, channels=2)
        errors: list[BaseException] = []

        def assigner():
            try:
                for idx in range(80):
                    size = 2048 if idx % 2 == 0 else 8192
                    manager.assign_generated_buffer(
                        target,
                        np.ones((size, 2), dtype=np.float32) * 0.1,
                        prompt="test",
                        parent=layer,
                        engine="local-mock",
                    )
            except BaseException as exc:  # pragma: no cover - reported below
                errors.append(exc)

        thread = threading.Thread(target=assigner)
        thread.start()
        try:
            for _ in range(160):
                block = mixer.mix_block_and_advance(manager.layers, 512)
                assert block.shape == (512, 2)
                assert np.all(np.isfinite(block))
        except BaseException as exc:
            errors.append(exc)
        thread.join()

        assert errors == []
        assert 0 <= target.playhead < target.length_samples

    def test_output_callback_keeps_stream_alive_after_mixer_exception(self):
        from oram.audio.realtime import RealAudioEngine

        class BrokenMixer:
            def mix_block_and_advance(self, *_args, **_kwargs):
                raise RuntimeError("boom")

        manager = LayerManager(sample_rate=48000, channels=2)
        session = OramSession(id="cb-test", scene="cb-test", sample_rate=48000)
        engine = RealAudioEngine(session, manager, sample_rate=48000, block_size=128)
        engine.mixer = BrokenMixer()
        out = np.ones((128, 2), dtype=np.float32)

        engine._output_only_callback(out, 128, None, None)

        assert np.all(out == 0.0)
        assert engine._callback_error_count == 1
        assert engine._last_callback_error == "boom"

    def test_output_callback_handles_speed_fx_without_error(self):
        from oram.audio.realtime import RealAudioEngine

        manager = LayerManager(sample_rate=48000, channels=2)
        layer = manager.layers[0]
        ramp = np.linspace(-0.2, 0.2, 4096, dtype=np.float32)
        manager.assign_buffer(layer, np.column_stack([ramp, ramp]))
        layer.speed = 0.5
        layer.effects_applied = ["speed"]
        session = OramSession(id="speed-cb-test", scene="speed-cb-test", sample_rate=48000)
        engine = RealAudioEngine(session, manager, sample_rate=48000, block_size=128)
        out = np.zeros((128, 2), dtype=np.float32)

        for _ in range(16):
            engine._output_only_callback(out, 128, None, None)
            assert np.all(np.isfinite(out))

        assert engine._callback_error_count == 0
        assert engine.get_output_level() > 0.0
        assert 0 < layer.playhead < layer.length_samples


class TestPanLaw:
    """constant-power pan law (§1.1)."""

    def test_constant_power_across_sweep(self):
        """L² + R² should be approximately constant for any pan value."""
        np.random.seed(0)
        mixer = Mixer(sample_rate=48000, channels=2)
        block = np.ones((512, 2), dtype=np.float32) * 0.5

        energies = []
        for pan_val in np.linspace(-1.0, 1.0, 21):
            b = block.copy()
            mixer._apply_pan_inplace(b, pan_val)
            # energy = sum of L² + R² per sample, averaged
            energy = float(np.mean(b[:, 0] ** 2 + b[:, 1] ** 2))
            energies.append(energy)

        # all energies should be within 1% of each other
        e_arr = np.array(energies)
        assert np.max(e_arr) - np.min(e_arr) < 0.01 * np.mean(e_arr), (
            f"pan energy varies too much: min={np.min(e_arr):.4f} max={np.max(e_arr):.4f}"
        )

    def test_full_left(self):
        mixer = Mixer(sample_rate=48000, channels=2)
        block = np.ones((10, 2), dtype=np.float32)
        result = block.copy()
        mixer._apply_pan_inplace(result, -1.0)
        assert result[0, 1] == pytest.approx(0.0, abs=1e-6), "full left should silence right"
        assert result[0, 0] > 0.9, "full left should keep left loud"

    def test_full_right(self):
        mixer = Mixer(sample_rate=48000, channels=2)
        block = np.ones((10, 2), dtype=np.float32)
        result = block.copy()
        mixer._apply_pan_inplace(result, 1.0)
        assert result[0, 0] == pytest.approx(0.0, abs=1e-6), "full right should silence left"
        assert result[0, 1] > 0.9, "full right should keep right loud"

    def test_center_equal_gains(self):
        mixer = Mixer(sample_rate=48000, channels=2)
        block = np.ones((10, 2), dtype=np.float32)
        result = block.copy()
        mixer._apply_pan_inplace(result, 0.0)
        # at center, cos(π/4) = sin(π/4) ≈ 0.707 — both channels equal
        center_gain = float(np.cos(np.pi / 4.0))
        np.testing.assert_allclose(result[:, 0], center_gain, atol=1e-5)
        np.testing.assert_allclose(result[:, 1], center_gain, atol=1e-5)
