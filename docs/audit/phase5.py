"""Offline Phase 5 measurements. Select the checkout with PYTHONPATH."""

import argparse
import hashlib
import json
import resource
import tempfile
import time
import tracemalloc
from pathlib import Path
from threading import Thread

import numpy as np
import soundfile as sf

from oram.audio.layer import LayerManager
from oram.audio.mixer import Mixer, MixerWorkspace
from oram.audio.realtime import RealAudioEngine
from oram.service.runtime import waveform_peaks
from oram.types import LayerMode, OramSession

RATE = 48000


def emit(name, **values):
    print(json.dumps(dict(build=args.build, run=args.run, test=name, **values)), flush=True)


def fixture(block):
    manager = LayerManager(sample_rate=RATE)
    rng = np.random.default_rng(106)
    for i, layer in enumerate(manager.layers[:4]):
        manager.assign_buffer(layer, rng.uniform(-0.12, 0.12, (RATE * 4 + i * 123, 2)).astype("f"))
        manager.set_loop_region(layer, 3, len(layer.buffer) - 7)
        manager.set_playback_reverse(layer, bool(i % 2))
        if i == 1:
            manager.set_loop_fades(layer, 24, 37)
    return RealAudioEngine(
        OramSession(id="bench", scene="bench", sample_rate=RATE, layers=manager.layers),
        manager, sample_rate=RATE, block_size=block,
    )


def run_audio(block, speed, count, folder, writer=False, tail=0):
    engine = fixture(block)
    for layer in engine.layers.layers[:4]:
        layer.speed = speed
    engine.layers.refresh_antialias_caches()
    x = np.full((block, 2), 0.01, np.float32)
    out = np.empty_like(x)
    for _ in range(100):
        engine._audio_callback(x, out, block, None, None)
    timings = np.empty(count)
    digest = hashlib.sha256()
    if writer:
        engine._running = True
        engine.start_master_recording(folder / "master.wav")
    else:
        engine._has_input = True
        engine.start_recording(1, overdub=True)
    # Fixed work in the competing thread. No sleeps or deliberate lock stalls.
    def work():
        for i in range(24):
            waveform_peaks(engine.layers.layers[i % 4], 256)

    thread = Thread(target=work)
    start = time.process_time()
    wall = time.perf_counter()
    if not writer:
        thread.start()
    for i in range(count):
        n = tail if tail and i == count - 1 else block
        t = time.perf_counter_ns()
        engine._audio_callback(x, out, n, None, None)
        timings[i] = (time.perf_counter_ns() - t) / 1000
        digest.update(out[:n])
    if not writer:
        thread.join()
    elapsed = time.perf_counter() - wall
    cpu = time.process_time() - start
    extra = {}
    if writer:
        result = engine.stop_master_recording()
        check = hashlib.sha256()
        for samples in sf.blocks(result["path"], dtype="float32", blocksize=65536):
            check.update(samples)
        extra.update(writer_drops=result["dropped_frames"], written=result["samples"],
                     file_matches=check.digest() == digest.digest())
    else:
        take = engine._record_ring.read()
        extra.update(missing=count * block - len(take), input_ok=bool(np.all(take == x[0])))
    budget = np.full(count, block * 1e6 / RATE)
    if tail:
        budget[-1] = tail * 1e6 / RATE
    emit("writer" if writer else "stress", block=block, speed=speed, blocks=count, rate=RATE, tail=tail,
         p50_p99_p999_max_us=np.percentile(timings, [50, 99, 99.9, 100]).round(2).tolist(),
         over_half=int((timings > budget / 2).sum()), over=int((timings > budget).sum()),
         missed_capture=getattr(engine, "capture_missed_frames", None),
         cpu_s=round(cpu, 4), wall_s=round(elapsed, 4), errors=engine._callback_error_count,
         rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sha256=digest.hexdigest(), **extra)


def clients(folder):
    from probes import runtime

    from oram.service import frames

    optimized = hasattr(frames, "FrameBatch")
    with runtime(folder) as rt:
        for layer in rt.layers.layers:
            rt.layers.assign_buffer(layer, np.full((RATE, 2), 0.125, dtype="f"))
        rt.state()
        for moving in (False, True):
            for count in (0, 1, 4):
                gates = [frames.FrameGate(meters=True) if optimized else frames.FrameGate() for _ in range(count)]
                sizes = []
                elapsed = []
                cpu = time.process_time()
                for tick in range(240):
                    rt.engine.callback_count = tick * 8
                    if moving:
                        for layer in rt.layers.layers:
                            layer.playhead = (tick * 4000) % RATE
                    now = tick / 12
                    start = time.perf_counter_ns()
                    batch = frames.FrameBatch(rt.state()) if optimized and gates else None
                    for gate in gates:
                        if batch:
                            payload = gate.select(batch, now)
                        else:
                            data = json.dumps(rt.state())
                            payload = data if gate.should_send(data, now) else None
                        if payload:
                            sizes.append(len(payload.encode()))
                    elapsed.append((time.perf_counter_ns() - start) / 1000)
                emit("clients", clients=count, moving=moving, frames=len(sizes), bytes=sum(sizes),
                     cpu_ms=round((time.process_time() - cpu) * 1000, 2),
                     max_us=round(max(elapsed), 2), over_16ms=sum(x > 16000 for x in elapsed))


def alias():
    engine = fixture(512)
    manager = engine.layers
    for layer in manager.layers[1:]:
        manager.clear(layer)
    layer = manager.layers[0]
    for hz, speed in [(17000, 2), (2000, 16)]:
        tone = 0.25 * np.sin(2 * np.pi * hz * np.arange(RATE) / RATE)
        manager.assign_buffer(layer, tone)
        if speed == 16:
            layer.layer_mode = LayerMode.SAMPLER
            layer.sampler.transpose = 48
        else:
            layer.speed = speed
        for label in ("cold", "warm"):
            if label == "warm":
                manager.refresh_antialias_caches()
            layer.playhead, layer._phase = 0, 0.0
            out = Mixer(RATE).mix_block_and_advance(manager.layers, 512, workspace=engine._workspace)
            emit("alias", state=label, hz=hz, speed=speed,
                 rms_dbfs=round(float(20 * np.log10(np.sqrt(np.mean(out**2)))), 2))


def cold():
    # Keep caches empty for every pull to time the fallback in isolation.
    for block in (64, 128, 512):
        engine = fixture(block)
        for layer in engine.layers.layers[:4]:
            layer.speed = 7.92
        times = np.empty(1000)
        for i in range(len(times)):
            t = time.perf_counter_ns()
            engine.mixer.mix_block_and_advance(engine.layers.layers, block, workspace=engine._workspace)
            times[i] = (time.perf_counter_ns() - t) / 1000
        budget = block * 1e6 / RATE
        emit("cold", rate=RATE, speed=7.92, block=block, blocks=len(times), first_us=round(times[0], 2),
             p50_p99_p999_max_us=np.percentile(times, [50, 99, 99.9, 100]).round(2).tolist(),
             over_half=int((times > budget / 2).sum()), over=int((times > budget).sum()))


def sampler(ratio):
    # Separate process per case. Compare against an offline render that
    # uses no prepared cache, so muting a late voice cannot pass.
    rate = 44100
    block, voices, transpose, cents = (64, 4, 72, 0) if ratio == 64 else (512, 1, 120, 1200)
    layers = LayerManager(rate)
    t = np.arange(4093) / rate
    for i, layer in enumerate(layers.layers[:voices]):
        low = 0.13 * np.sin(2 * np.pi * 73 * t + i)
        high = 0.05 * np.sin(2 * np.pi * 2011 * t + i)
        layers.assign_buffer(layer, np.column_stack((low + high, low - high)))
        layer.layer_mode = LayerMode.SAMPLER
        layer.sampler.transpose, layer.sampler.fine_tune = transpose, cents
    offline = layers.snapshot()
    session = OramSession(id="sampler", scene="sampler", sample_rate=rate, layers=layers.layers)
    started = time.perf_counter()
    engine = RealAudioEngine(session, layers, sample_rate=rate, block_size=block)
    setup = time.perf_counter() - started
    x = np.zeros((block, 2), np.float32)
    output = np.empty((16, block, 2), np.float32)
    times = np.empty(len(output))
    for i, out in enumerate(output):
        started = time.perf_counter_ns()
        engine._audio_callback(x, out, block, None, None)
        times[i] = (time.perf_counter_ns() - started) / 1000
    reader, workspace = Mixer(rate), MixerWorkspace.create(block)
    delta = 0.0
    for out in output:
        reference = reader.mix_block_and_advance(offline.layers, block, workspace=workspace)
        delta = max(delta, float(np.max(np.abs(reference - out))))
    emit("sampler", rate=rate, block=block, speed=ratio, voices=voices, blocks=len(times),
         setup_ms=round(1000 * setup, 2), first_us=round(times[0], 2),
         p50_p99_p999_max_us=np.percentile(times, [50, 99, 99.9, 100]).round(2).tolist(),
         over_half=int((times > block * 0.5e6 / rate).sum()), over=engine.callback_overruns,
         errors=engine._callback_error_count, max_delta=delta, peak=float(np.max(np.abs(output))))
    if delta > 2e-7 or not np.any(output) or engine._callback_error_count:
        raise RuntimeError("sampler playback did not match its reference")


def memory():
    engine = fixture(512)
    layer = engine.layers.layers[0]
    engine.layers.assign_buffer(layer, np.tile(layer.buffer, (30, 1)))
    layer.speed = 2
    from oram.ears.routes import TechnicalRoute

    tech = TechnicalRoute()
    clip = layer.buffer[:8 * RATE]
    for label in ("first", "repeat"):
        t = time.perf_counter()
        report = tech.listen(clip, RATE)
        emit("analysis", call=label, seconds=round(time.perf_counter() - t, 5),
             sha256=hashlib.sha256(repr(report).encode()).hexdigest())

    for name, operation in [
        ("waveform", lambda: waveform_peaks(layer, 1024)),
        ("filter", lambda: engine.layers.refresh_antialias_cache(layer)),
    ]:
        tracemalloc.start()
        t = time.perf_counter()
        result = operation()
        elapsed = time.perf_counter() - t
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        data = json.dumps(result).encode() if result else layer._aa_cache.audio
        emit(name, seconds=round(elapsed, 5), peak_bytes=peak, sha256=hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build")
    parser.add_argument("run", type=int)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--clients", action="store_true")
    parser.add_argument("--sampler", type=int, choices=(64, 2048))
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--alias", action="store_true")
    parser.add_argument("--writer", action="store_true")
    parser.add_argument("--unity", action="store_true")
    parser.add_argument("--rate", type=int, default=RATE)
    args = parser.parse_args()
    RATE = args.rate
    with tempfile.TemporaryDirectory() as tmp:
        if args.alias:
            alias()
        elif args.sampler:
            sampler(args.sampler)
        elif args.cold:
            cold()
        elif args.clients:
            clients(Path(tmp))
        elif args.unity:
            for size in (64, 128, 512):
                run_audio(size, 1, 4000, Path(tmp))
        elif args.writer:
            run_audio(512, 1, 12000, Path(tmp), writer=True)
        elif args.long:
            whole, tail = divmod(RATE * 1800, 512)
            run_audio(512, 1, whole + bool(tail), Path(tmp), writer=True, tail=tail)
        else:
            for size in (64, 128, 512):
                for factor in (1, 1.5):
                    run_audio(size, factor, 4000, Path(tmp))
            run_audio(512, 1, 4000, Path(tmp), writer=True)
            memory()
