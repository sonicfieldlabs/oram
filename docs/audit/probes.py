"""Offline probes for the December 2026 ORAM audit. Prints observations, not pass/fail.

Run with PYTHONPATH=src and ORAM's locked Python dependencies. The temporary
runtime has no audio device, sidecar, user library or remote generation engine.
"""

import argparse
import json
import os
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
from unittest.mock import Mock, patch

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from oram.archive.session import create_session_folder, load_session_folder
from oram.audio.export import export_mix
from oram.audio.layer import LayerManager, _band_limit_for_speed
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.audio.realtime import RealAudioEngine
from oram.command.grammar import match_rules
from oram.command.push_to_talk import PushToTalk
from oram.config import OramConfig
from oram.dsp.chorus import chorus
from oram.dsp.distortion import distortion
from oram.dsp.phaser import phaser
from oram.dsp.pitch import pitch_shift
from oram.ears.musical_features import detect_pitch
from oram.ears.routes import TechnicalRoute
from oram.engines.adapter import GenerationRequest, GenerationResult
from oram.engines.capabilities import EngineProvider
from oram.engines.normalizer import AudioNormalizer
from oram.engines.registry import EngineRegistry
from oram.engines.router import EngineRouter
from oram.engines.stable_audio import StabilityStableAudio3Engine
from oram.service import OramRuntime
from oram.service.runtime import waveform_peaks
from oram.types import LayerMode, OramSession
from oram_library import OramLibrary

RATE = 48000


def emit(name, **data):
    print(json.dumps({"probe": name, **data}, sort_keys=True, allow_nan=False), flush=True)


def tone(hz=440, seconds=1, rate=RATE):
    wave = 0.25 * np.sin(2 * np.pi * hz * np.arange(int(seconds * rate)) / rate)
    return np.column_stack([wave, wave]).astype(np.float32)


@contextmanager
def runtime(root):
    config = OramConfig(sample_rate=RATE, mock_audio=True, generator_backend="mock", session_dir=root / "sessions")
    with patch.object(EngineRegistry, "from_config", return_value=EngineRegistry()):
        rt = OramRuntime(config, mock_audio=True, library=OramLibrary(root / "library"))
        try:
            yield rt
        finally:
            rt.shutdown()


def transport(root):
    manager = LayerManager(sample_rate=RATE)
    layer = manager.layers[0]
    x = np.repeat((np.arange(4096, dtype=np.float32) / 8192)[:, None], 2, axis=1)
    manager.assign_buffer(layer, x)
    manager.set_loop_region(layer, 123, 2123)
    export_mix(manager, root / "loop.wav", RATE)
    y, _ = sf.read(root / "loop.wav")
    indices = np.rint(y[:, 0] * 8192 * np.sqrt(2)).astype(int)
    emit(
        "loop",
        frames=len(indices),
        around_512=indices[510:516].tolist(),
        wrong_frames=int(np.count_nonzero(indices != np.arange(123, 2123))),
    )
    manager.assign_buffer(layer, tone())
    manager.set_loop_region(layer, 12000, 36000)
    manager.set_loop_fades(layer, 480, 960)
    layer.inpaint_regions = [(10000, 11000)]
    session = OramSession(id="a", scene="a", sample_rate=RATE, layers=manager.layers)
    folder = create_session_folder(session, manager, root / "archive")
    other = LayerManager(sample_rate=44100)
    load_session_folder(folder, other, resample=True)
    loaded = other.layers[0]
    loop = loaded.looper
    emit(
        "reopen",
        frames=len(loaded.buffer),
        start=loop.start_offset,
        end=loop.end_offset,
        fades=[loop.fade_in_samples, loop.fade_out_samples],
        inpaint=loaded.inpaint_regions,
    )
    layer.layer_mode = LayerMode.SAMPLER
    layer.sampler.start_point, layer.sampler.end_point, layer.sampler.transpose = 100, 500, 7
    fork = manager.fork_layer(layer)
    emit("fork", start=fork.sampler.start_point, end=fork.sampler.end_point, transpose=fork.sampler.transpose)
    manager.assign_recording(layer, tone(seconds=0.1))
    emit("replace", start=layer.sampler.start_point, end=layer.sampler.end_point, transpose=layer.sampler.transpose)
    manager.assign_generated_buffer(layer, tone(), parent=layer, prompt="test")
    emit("lineage", child=layer.id, parent=layer.parent_layer_id)


def history(root):
    with runtime(root) as rt:
        x = tone()
        layer = rt.layers.layers[0]
        rt.layers.assign_buffer(layer, x)
        rt.set_volume(1, 0.4)
        rt.undo()
        before = rt.history.can_redo
        reply = rt.command("clear layer 1")
        emit(
            "confirmation",
            message=reply["message"],
            redo_before=before,
            redo_after=rt.history.can_redo,
            undo=rt.history.undo_label,
            empty=layer.is_empty,
        )
        rt.clear_layer(1)
        rt.update_settings(sample_rate=44100)
        rt.undo()
        emit(
            "undo_rate",
            engine=rt.engine.sample_rate,
            session=rt.session.sample_rate,
            layer=layer.sample_rate,
            frames=layer.length_samples,
        )
    with runtime(root) as rt:
        layer = rt.layers.layers[0]
        rt.layers.assign_buffer(layer, tone())
        path1 = Path(rt.export_layer(1)["path"])
        rt.layers.assign_buffer(layer, tone(220))
        path2 = Path(rt.export_layer(1)["path"])
        emit("export_again", same_path=path1 == path2, count=len(list(rt.export_dir.glob("*.wav"))))
        rt.router._handle_save()
        saved = rt.session.archive_folder
        rt.session.scene = "other"
        rt.open_session(saved.name)
        rt.undo()
        emit("undo_scene", restored=rt.session.scene == "other")
    with runtime(root) as rt:
        # Inject one real callback block without opening a PortAudio stream.
        engine = RealAudioEngine(rt.session, rt.layers, sample_rate=RATE)
        rt.engine = rt.router.engine = engine
        engine._has_input = True
        rt.record_start(1)
        x = tone()[:512]
        engine._audio_callback(x, np.empty_like(x), len(x), None, None)
        before = engine._record_ring.samples_written
        result = rt.update_settings(block_size=256)
        emit(
            "restart",
            captured=before,
            old_ring=engine._record_ring.samples_written,
            recording=rt.engine.is_recording,
            layer_frames=rt.layers.layers[0].length_samples,
            result=result["status"],
        )
    with runtime(root) as rt:
        rt.layers.assign_buffer(rt.layers.layers[0], tone())
        rt.record_start(2)
        rt.command("mute layer 1")
        rt.undo()
        emit("undo_during_capture", recording=rt.engine.is_recording)
    with runtime(root) as rt:
        layer = rt.layers.layers[0]
        rt.layers.assign_buffer(layer, tone())
        rt.router._apply_playback_speed(layer, 2.0)
        rt.layers.overdub(layer, np.full_like(layer.buffer, 0.1))
        after = float(layer.buffer.mean())
        result = rt.command("undo effect")
        emit(
            "effect_after_overdub",
            before=round(after, 5),
            after=round(float(layer.buffer.mean()), 5),
            message=result["message"],
        )


def generation(root):
    # Only the spec is real. No credentials, clients, sockets or remote adapters.
    registry = EngineRegistry()
    simulated = Mock(spec=StabilityStableAudio3Engine)
    simulated.spec = StabilityStableAudio3Engine.spec
    simulated.is_available.return_value = True
    registry.register(simulated)
    router = EngineRouter(registry, default_provider="local")
    for request in (
        GenerationRequest(prompt="test"),
        GenerationRequest(prompt="test", engine_id=simulated.spec.id, provider=EngineProvider.LOCAL),
    ):
        try:
            selected = router.route(request).provider
        except RuntimeError as exc:
            selected = str(exc)
        emit("routing", explicit_local=request.provider is not None, chosen=selected)
    with runtime(root) as rt:
        rt.router.engine_router = router
        gateway = Mock()
        gateway.generate.return_value = GenerationResult(tone(), RATE, "fake", "fake", "test")
        rt.router.gateway = {"sfx": gateway}
        rt.router._call_engine("sfx", "test", 1.0, provider="local")
        emit("local_fallback", legacy_calls=gateway.generate.call_count)
    with runtime(root) as rt:
        gate = Event()

        def stub(*args, **kwargs):
            if not gate.wait(5):
                raise TimeoutError("test gate")
            return tone()

        with patch.object(rt.router, "_call_engine", side_effect=stub) as fake:
            tracemalloc.start()
            try:
                receipts = [rt.generate(f"job-{i}", assign=False, wait=False) for i in range(5)]
                gate.set()
                jobs = [rt.router.jobs.jobs[r["job_id"]] for r in receipts if r.get("job_id")]
                for job in jobs:
                    if not job.done.wait(5):
                        raise TimeoutError("job completion")
                _, peak = tracemalloc.get_traced_memory()
            finally:
                gate.set()
                tracemalloc.stop()
            snapshots = [rt.router.jobs.lookup(job.id) for job in jobs]
            emit("direct_jobs", successes=sum(r["status"] == "ok" for r in snapshots),
                 busy=sum(r.get("error") == "busy" for r in receipts), calls=fake.call_count,
                 queue_ms=[r["queue_ms"] for r in snapshots], execution_ms=[r["execution_ms"] for r in snapshots],
                 peak_traced_bytes=peak)

    with runtime(root) as rt:
        entered = Event()
        gate = Event()

        def delayed(*args, **kwargs):
            entered.set()
            gate.wait(5)
            return tone()

        with patch.object(rt.router, "_call_engine", side_effect=delayed):
            receipt = rt.generate("cancel", wait=False)
            job_id = receipt["job_id"]
            if not entered.wait(5):
                raise TimeoutError("render not started")
            start = time.perf_counter()
            result = rt.router.jobs.cancel(job_id)
            elapsed = time.perf_counter() - start
            time.sleep(0.05)
            gate.set()
            deadline = time.monotonic() + 5
            while result["worker_active"] and time.monotonic() < deadline:
                time.sleep(0.001)
                result = rt.router.jobs.lookup(job_id)
            emit("cancel_running", state=result["state"], response_ms=round(elapsed * 1000, 2),
                 release_ms=result["cancel_ms"], simulated_hold_ms=50, worker_active=result["worker_active"],
                 saved=result["saved"])
    with runtime(root) as rt:
        barrier = Barrier(2, timeout=10)
        audio = tone()

        def generate(*args, **kwargs):
            barrier.wait()
            return audio

        with patch.object(rt.router, "_call_engine", side_effect=generate), ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(rt.generate, ["alpha", "beta"]))
        emit(
            "concurrent_renders",
            slots=sorted([r["layer"] or 0 for r in replies]),
            available=sum(layer.is_empty for layer in rt.layers.layers),
            undo_steps=len(rt.history),
        )
        rt.undo()
        emit("after_one_undo", occupied=sum(not layer.is_empty for layer in rt.layers.layers))
    with runtime(root) as rt:
        with patch.object(rt.router, "_call_engine", return_value=tone()):
            rt.record_start(1)
            result = rt.generate("alpha")
            emit(
                "render_during_take",
                recording=rt.engine.is_recording,
                rendered_slot=result["layer"],
                recording_slot=rt.engine._record_target,
                layer_state=rt.layers.layers[0].state.value,
            )


def dsp():
    for hz in (60, 1000, 6000):
        audio = AudioNormalizer(target_sr=RATE).normalize(tone(hz), RATE)
        emit("level", hz=hz, lufs=round(float(pyln.Meter(RATE).integrated_loudness(audio)), 2))
    for rate in (44100, 48000):
        for hz in (110, 220, 440, 880, 1000):
            found, note, confidence = detect_pitch(tone(hz, rate=rate)[:, 0], rate)
            emit("pitch", rate=rate, hz=hz, found=round(found, 3), note=note, confidence=round(confidence, 6))
    x = tone(1000)
    x[:, 1] *= -1
    report = TechnicalRoute().listen(x, RATE).technical
    emit("opposite_polarity", centroid=report.spectral_centroid_hz, pitch=report.dominant_pitch_hz)
    for semitones in (-12, 12):
        x = tone()
        y = pitch_shift(x, semitones, RATE)
        rms = [float(np.sqrt(np.mean(chunk**2))) for chunk in np.split(y, 100)]
        emit(
            "transpose", semitones=semitones, frames=len(y), rms_10ms=[round(v, 5) for v in [rms[0], rms[50], rms[-1]]]
        )
    manager = LayerManager(sample_rate=RATE)
    layer = manager.layers[0]
    manager.assign_buffer(layer, tone(17000))
    layer.speed = 2
    mixer, workspace = Mixer(sample_rate=RATE), MixerWorkspace.create(512)

    def level():
        block = mixer.mix_block_and_advance(manager.layers, 512, workspace=workspace)
        return round(float(20 * np.log10(max(float(np.sqrt(np.mean(block**2))), 1e-12))), 2)

    cold = level()
    manager.refresh_antialias_caches()
    emit("varispeed_alias", cold_dbfs=cold, warm_dbfs=level())
    manager.assign_buffer(layer, np.ones((6, 2), dtype=np.float32) * 0.1)
    layer.speed = 2
    try:
        manager.refresh_antialias_caches()
        emit("tiny_cache", result="ok")
    except ValueError as exc:
        emit("tiny_cache", result=str(exc))
    emit("formats", flac32=sf.check_format("FLAC", "PCM_32"))


def benchmark():
    for block in (64, 128, 512):
        manager = LayerManager(sample_rate=RATE)
        for layer in manager.layers:
            manager.assign_buffer(layer, tone())
        engine = RealAudioEngine(
            OramSession(id="a", scene="a", sample_rate=RATE), manager, sample_rate=RATE, block_size=block
        )
        x = np.zeros((block, 2), np.float32)
        out = np.empty_like(x)
        for speed in (1.0, 1.5):
            for layer in manager.layers:
                layer.speed = speed
            manager.refresh_antialias_caches()
            elapsed = []
            for _ in range(2100):
                start = time.perf_counter_ns()
                engine._audio_callback(x, out, block, None, None)
                elapsed.append((time.perf_counter_ns() - start) / 1e6)
            values = np.array(elapsed[100:])
            emit(
                "callback",
                block=block,
                speed=speed,
                budget_ms=round(1000 * block / RATE, 4),
                p50_p95_p99_max_ms=np.percentile(values, [50, 95, 99, 100]).round(4).tolist(),
                over=int((values > 1000 * block / RATE).sum()),
                errors=engine._callback_error_count,
            )


class LockTimer:
    def __init__(self):
        self.lock = Lock()
        self.holds = []

    def __enter__(self):
        self.lock.acquire()
        self.start = time.perf_counter_ns()

    def __exit__(self, *args):
        self.holds.append((time.perf_counter_ns() - self.start) / 1e6)
        self.lock.release()


def profile_offline():
    audio = tone(440, seconds=8)
    for label, fn in [
        ("pitch+7", lambda: pitch_shift(audio, 7, RATE)),
        ("phaser", lambda: phaser(audio, sample_rate=RATE)),
        ("chorus", lambda: chorus(audio, sample_rate=RATE)),
        ("distortion", lambda: distortion(audio, sample_rate=RATE)),
        ("technical", lambda: TechnicalRoute().listen(audio, RATE)),
    ]:
        fn()
        times = []
        for _ in range(5):
            start = time.perf_counter_ns()
            fn()
            times.append((time.perf_counter_ns() - start) / 1e6)
        emit("offline_8s", task=label, median_ms=round(float(np.median(times)), 2))
    manager = LayerManager(sample_rate=RATE)
    layer = manager.layers[0]
    manager.assign_buffer(layer, tone(seconds=120))
    for label, fn in [
        ("peaks_512", lambda: waveform_peaks(layer, 512)),
        ("filter_2x", lambda: _band_limit_for_speed(layer.buffer, 2)),
    ]:
        times = []
        for _ in range(3):
            start = time.perf_counter_ns()
            fn()
            times.append((time.perf_counter_ns() - start) / 1e6)
        emit("offline_120s", task=label, median_ms=round(float(np.median(times)), 2))
    timer = LockTimer()
    layer._buf_lock = timer
    for _ in range(5):
        fork = manager.fork_layer(layer)
        manager.clear(fork)
    emit("fork_120s", source_lock_ms=np.round(timer.holds, 3).tolist())


def commands(root):
    for text in (
        "record for 1.5 seconds",
        "record for 0.25 seconds",
        "generate hit of thunder",
        "confirm clear layer 1",
    ):
        action = match_rules(text)
        emit(
            "command",
            text=text,
            action=action.action,
            duration=getattr(action, "duration", None),
            loop=getattr(action, "loop", None),
        )
    with runtime(root) as rt:
        rt.record_start(1)
        before = len(rt.history)
        result = rt.record_start(2)
        emit(
            "second_start",
            result=result["status"],
            target=rt.engine._record_target,
            steps_before=before,
            steps_after=len(rt.history),
        )


def interruptions(root):
    with runtime(root) as rt:
        engine = RealAudioEngine(rt.session, rt.layers, sample_rate=RATE)
        rt.engine = rt.router.engine = engine
        engine._has_input = True
        ptt = PushToTalk()
        ptt.toggle(engine)
        rt.router.kill_all_audio()
        emit("ptt_after_kill", toggle=ptt.is_active, capture=engine._command_capture)
        ptt.toggle(engine)
        emit("ptt_next_press", toggle=ptt.is_active, capture=engine._command_capture)
    with runtime(root) as rt:
        layer = rt.layers.layers[0]
        rt.layers.assign_recording(layer, tone())
        rt.command("clear layer 1")
        rt.layers.assign_recording(layer, tone(220))
        result = rt.command("clear layer 1")
        emit("stale_confirmation", empty=layer.is_empty, reply=result["message"])


def contention():
    # Tight-loop stress case. No sleep inside a lock and no simulated device scheduling.
    manager = LayerManager(sample_rate=RATE)
    layer = manager.layers[0]
    manager.assign_buffer(layer, tone(seconds=120))
    block = 64
    engine = RealAudioEngine(
        OramSession(id="stress", scene="stress", sample_rate=RATE), manager, sample_rate=RATE, block_size=block
    )
    x = np.zeros((block, 2), np.float32)
    out = np.empty_like(x)

    def sample():
        start = time.perf_counter_ns()
        engine._audio_callback(x, out, block, None, None)
        return (time.perf_counter_ns() - start) / 1e6

    def forking():
        for _ in range(25):
            clone = manager.fork_layer(layer)
            manager.clear(clone)

    for _ in range(100):
        sample()
    values = []
    with ThreadPoolExecutor(1) as worker:
        future = worker.submit(forking)
        while not future.done():
            values.append(sample())
        future.result()
    for label, elapsed in (("25_forks", values), ("no_forks", [sample() for _ in values])):
        if elapsed:
            emit(
                "stress",
                condition=label,
                callbacks=len(elapsed),
                block=block,
                p50_p99_max_ms=np.percentile(elapsed, [50, 99, 100]).round(4).tolist(),
                over=int((np.array(elapsed) > 1000 * block / RATE).sum()),
                errors=engine._callback_error_count,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks-only", action="store_true", help="Measure timings without the functional probes")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="oram-check-") as folder:
        root = Path(folder)
        os.environ.update(ORAM_LIBRARY_DIR=str(root / "library"), ORAM_SESSION_DIR=str(root / "sessions"))
        if not args.benchmarks_only:
            transport(root)
            history(root)
            generation(root)
            dsp()
            commands(root)
            interruptions(root)
        benchmark()
        profile_offline()
        contention()
