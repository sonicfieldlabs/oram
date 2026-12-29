"""Tests for Phase E: Resident MLX Worker, single-pass multi-range inpainting,
multi-variation batching, cancellation, crash respawn, idle TTL, and config knobs."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from oram.engines import sa3_launcher
from oram.engines.stable_audio import _cleanup_inputs, _payload_input_audio_path
from oram_sa3_server.config import Settings
from oram_sa3_server.job_runner import JobRunner
from oram_sa3_server.providers import mlx_resident_worker as worker_mod
from oram_sa3_server.providers.stable_audio_mlx_provider import StableAudioMLXProvider
from oram_sa3_server.schemas import AudioToAudioRequest, ContinueRequest, GenerateRequest, InpaintRequest
from oram_sa3_server.storage import StorageManager

# Lightweight standalone stub speaking the exact mlx_resident_worker stdio JSON
# protocol (using the real `_LineReader` + `restore_context_samples` + `write_audio_44k`).
_FAKE_WORKER_SCRIPT = """
import json, os, signal, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.environ["ORAM_SRC_DIR"])
from oram_sa3_server.providers.mlx_resident_worker import (
    _LineReader,
    read_audio_44k,
    restore_context_samples,
    write_audio_44k,
)

proto_out = sys.stdout
sys.stdout = sys.stderr

# Emit noisy text on redirected stdout to prove protocol stays uncorrupted.
print("noisy startup banner that must land on stderr")

cancel_flag = False
def _on_sigusr1(_sig, _frm):
    global cancel_flag
    cancel_flag = True

if hasattr(signal, "SIGUSR1"):
    signal.signal(signal.SIGUSR1, _on_sigusr1)

idle_ttl = float(os.environ.get("ORAM_MLX_IDLE_TTL_SECONDS", "600"))
loaded_dit = None
loaded_decoder = None
call_count = 0

def emit(obj):
    proto_out.write(json.dumps(obj) + "\\n")
    proto_out.flush()

reader = _LineReader(sys.stdin.fileno())
while True:
    timeout = idle_ttl if (idle_ttl > 0 and loaded_dit is not None) else None
    raw = reader.readline(timeout=timeout)
    if raw is None:
        loaded_dit = None
        loaded_decoder = None
        continue
    if raw == b"":
        sys.exit(0)
    req = json.loads(raw.decode("utf-8"))
    req_id = req.get("id")
    op = req.get("op")
    if op == "ping":
        emit({
            "id": req_id,
            "ok": True,
            "pid": os.getpid(),
            "loaded_dit": loaded_dit,
            "loaded_decoder": loaded_decoder,
            "call_count": call_count,
        })
    elif op == "load_model":
        loaded_dit = req["dit"]
        loaded_decoder = req.get("decoder")
        emit({
            "id": req_id,
            "ok": True,
            "status": "loaded",
            "pid": os.getpid(),
            "loaded_dit": loaded_dit,
            "loaded_decoder": loaded_decoder,
            "timings_ms": {"total": 12.5},
        })
    elif op == "unload":
        loaded_dit = None
        loaded_decoder = None
        emit({"id": req_id, "ok": True, "pid": os.getpid(), "loaded_dit": None})
    elif op == "shutdown":
        emit({"id": req_id, "ok": True, "status": "shutdown"})
        sys.exit(0)
    elif op == "generate":
        call_count += 1
        cancel_flag = False
        prompt = req.get("prompt", "")
        if prompt == "__CRASH__":
            sys.stderr.write("simulated OOM crash\\n")
            sys.stderr.flush()
            os._exit(137)
        if prompt == "__HANG_IGNORE_CANCEL__":
            signal.signal(signal.SIGUSR1, signal.SIG_IGN)
            time.sleep(30)
        if prompt == "__SLOW_CANCELABLE__":
            cf = req.get("cancel_file")
            # Write a partial file first so provider cleanup is tested too.
            Path(req["outputs"][0]).write_bytes(b"partial")
            for _ in range(200):
                if cancel_flag or (cf and os.path.exists(cf)):
                    Path(req["outputs"][0]).unlink(missing_ok=True)
                    emit({"id": req_id, "ok": False, "cancelled": True, "error": "job cancelled"})
                    break
                time.sleep(0.01)
            else:
                emit({"id": req_id, "ok": False, "cancelled": False, "error": "expected cancel"})
            continue

        loaded_dit = req["dit"]
        loaded_decoder = req.get("decoder")
        frames = max(1, round(float(req["seconds"]) * 44100))
        seeds = req["seeds"]
        outputs = req["outputs"]
        subtype = req.get("output_subtype", "PCM_24")
        ranges = req.get("inpaint_ranges")
        init_audio = req.get("init_audio")
        source_np = read_audio_44k(init_audio) if init_audio else None

        for seed, out_p in zip(seeds, outputs):
            val = min(0.8, 0.05 + (seed % 10) * 0.05)
            audio = np.full((2, frames), val, dtype=np.float32)
            if ranges and source_np is not None and req.get("restore_context", True):
                audio = restore_context_samples(audio, source_np, ranges)
            write_audio_44k(out_p, audio, subtype=subtype)

        emit({
            "id": req_id,
            "ok": True,
            "outputs": outputs,
            "seeds": seeds,
            "timings_ms": {"total_ms": 15.0, "dit_load_ms": 0.0, "decode_ms": 3.0},
            "metrics": {
                "dit": loaded_dit,
                "decoder": loaded_decoder,
                "pid": os.getpid(),
                "call_count": call_count,
                "inpaint_range_count": len(ranges or []),
                "output_subtype": subtype,
            },
        })
    else:
        emit({"id": req_id, "ok": False, "cancelled": False, "error": f"unknown op {op}"})
"""


@pytest.fixture
def fake_mlx_env(tmp_path, monkeypatch):
    """Create a fake MLX checkout dir with a working Python executable and fake worker."""
    mlx_dir = tmp_path / "mlx_checkout"
    venv_bin = mlx_dir / ".venv" / "bin"
    scripts_dir = mlx_dir / "scripts"
    venv_bin.mkdir(parents=True)
    scripts_dir.mkdir(parents=True)

    # Point resident worker at the test venv's Python executable directly so it
    # inherits numpy/soundfile from the active venv's pyvenv.cfg.
    (venv_bin / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (scripts_dir / "sa3_mlx.py").write_text("# stub\n", encoding="utf-8")
    sa3_bin = mlx_dir / "sa3"
    sa3_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sa3_bin.chmod(0o755)

    fake_worker = tmp_path / "fake_mlx_worker.py"
    fake_worker.write_text(_FAKE_WORKER_SCRIPT, encoding="utf-8")

    out_dir = tmp_path / "output"
    monkeypatch.setenv("GERMINATOR_OUTPUT_DIR", str(out_dir.resolve()))
    monkeypatch.setenv("GERMINATOR_MLX_DIR", str(mlx_dir.resolve()))
    monkeypatch.delenv("GERMINATOR_MLX_REPO_DIR", raising=False)
    monkeypatch.setenv("GERMINATOR_MAX_OUTPUT_BYTES", "0")
    monkeypatch.setenv("GERMINATOR_RETENTION_TTL_SECONDS", "0")
    monkeypatch.setenv("ORAM_MLX_RESIDENT_WORKER", "1")
    monkeypatch.setenv("ORAM_SRC_DIR", str(Path(__file__).resolve().parents[1] / "src"))

    settings = Settings()
    store = StorageManager(settings)
    store.ensure_dirs()
    provider = StableAudioMLXProvider(store, settings)
    monkeypatch.setattr(provider, "mlx_venv_python", lambda: Path(sys.executable))
    monkeypatch.setattr(provider, "worker_script", lambda: fake_worker)
    monkeypatch.setattr(provider, "is_available", lambda: True)
    try:
        yield provider, store, mlx_dir
    finally:
        provider.close()


# ---------------------------------------------------------------------------
# Pure-Python worker unit tests (no MLX or GPU needed)
# ---------------------------------------------------------------------------


def test_resolve_weight_path_follows_valid_symlink_and_rejects_dangling(tmp_path):
    real_file = tmp_path / "real_weights.npz"
    real_file.write_bytes(b"weights")
    models_dir = tmp_path / "models" / "mlx"
    models_dir.mkdir(parents=True)

    valid_link = models_dir / "dit_medium_f16.npz"
    valid_link.symlink_to(real_file)
    assert worker_mod.resolve_weight_path(tmp_path, "models/mlx/dit_medium_f16.npz") == valid_link

    dangling = models_dir / "broken.npz"
    dangling.symlink_to(tmp_path / "does_not_exist.npz")
    with pytest.raises(FileNotFoundError, match="broken symlink"):
        worker_mod.resolve_weight_path(tmp_path, "models/mlx/broken.npz")
    # Must NOT unlink or mutate anything inside mlx_dir!
    assert dangling.is_symlink()

    with pytest.raises(FileNotFoundError, match="not found"):
        worker_mod.resolve_weight_path(tmp_path, "models/mlx/missing.npz")


def test_t_lat_and_multi_range_inpaint_spans_and_context_restore():
    # SAME-L keeps odd T_lat (8s = 87); SAME-S bumps to even (8s = 88).
    assert worker_mod.compute_t_lat(8.0, "same-l") == 87
    assert worker_mod.compute_t_lat(8.0, "same-s") == 88
    assert worker_mod.compute_t_lat(4.0, "same-l") == 44

    # Trailing-edge partial latent on 0.95s clip: latent 10 starts at ~0.9288s.
    t_lat_short = worker_mod.compute_t_lat(0.95, "same-l")
    assert t_lat_short == 11
    spans_short = worker_mod.compute_inpaint_latent_spans([(0.93, 0.94)], seconds=0.95, t_lat=t_lat_short)
    assert spans_short == [(10, 11)]

    # Multi-range mask zeros all 3 spans in one pass.
    spans = worker_mod.compute_inpaint_latent_spans(
        [(1.0, 2.0), (3.5, 4.5), (6.0, 7.0)],
        seconds=8.0,
        t_lat=87,
    )
    assert len(spans) == 3
    mask = worker_mod.build_inpaint_mask_np(spans, 87)
    assert mask.shape == (1, 1, 87)
    for lo, hi in spans:
        assert float(mask[:, :, lo:hi].max()) == 0.0
    assert float(mask[0, 0, 0]) == 1.0
    assert float(mask[0, 0, -1]) == 1.0

    # Invalid range raises cleanly.
    with pytest.raises(ValueError, match="invalid inpaint range"):
        worker_mod.compute_inpaint_latent_spans([(5.0, 4.0)], seconds=8.0, t_lat=87)

    # Vectorized single-pass context restoration keeps outside samples bit-exact.
    n = 44100
    source = np.full((2, n), 0.125, dtype=np.float32)
    rendered = np.full((2, n), 0.75, dtype=np.float32)
    restored = worker_mod.restore_context_samples(rendered, source, [(0.1, 0.2), (0.6, 0.8)])
    assert np.all(restored[:, :4410] == 0.125)
    assert np.all(restored[:, 4410:8820] == 0.75)
    assert np.all(restored[:, 8820:26460] == 0.125)
    assert np.all(restored[:, 26460:35280] == 0.75)
    assert np.all(restored[:, 35280:] == 0.125)

    # Sub-frame selection (1 frame @ 96kHz) preserves single covering 44.1kHz frame.
    sub = worker_mod.restore_context_samples(rendered, source, [(0.5, 0.5 + 1 / 96000)])
    changed = np.flatnonzero((sub != 0.125).any(axis=0))
    np.testing.assert_array_equal(changed, [22050])


def test_prompt_lru_cache_eviction_and_hit_tracking():
    cache = worker_mod.PromptLRUCache(maxsize=2)
    assert cache.get("a") is None
    cache.put("a", ("ea", "ma"))
    cache.put("b", ("eb", "mb"))
    assert cache.get("a") == ("ea", "ma")  # promotes "a"
    cache.put("c", ("ec", "mc"))  # evicts "b"
    assert cache.get("b") is None
    assert cache.get("a") == ("ea", "ma")
    assert cache.get("c") == ("ec", "mc")
    assert cache.hits == 3 and cache.misses == 2
    cache.clear()
    assert len(cache) == 0


@pytest.mark.parametrize("subtype", ["PCM_24", "FLOAT", "PCM_16"])
def test_high_fidelity_audio_read_write_roundtrip(tmp_path, subtype):
    path = tmp_path / f"sample_{subtype}.wav"
    audio = np.full((2, 1024), 1e-5, dtype=np.float32)
    audio[1, :] = -0.25
    used = worker_mod.write_audio_44k(str(path), audio, subtype=subtype)
    assert used == subtype
    assert sf.info(path).subtype == subtype
    loaded = worker_mod.read_audio_44k(str(path))
    assert loaded.shape == (2, 1024)
    if subtype in {"PCM_24", "FLOAT"}:
        # Quiet 1e-5 signal survives 24-bit/float32 (below 16-bit 3e-5 floor!).
        np.testing.assert_allclose(loaded[0], 1e-5, atol=2e-6)
    np.testing.assert_allclose(loaded[1], -0.25, atol=1e-4)

    # Rejects NaN/Inf before writing.
    bad = audio.copy()
    bad[0, 5] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        worker_mod.write_audio_44k(str(tmp_path / "bad.wav"), bad, subtype=subtype)


def test_settings_phase_e_env_knobs(tmp_path, monkeypatch):
    monkeypatch.setenv("GERMINATOR_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("GERMINATOR_MLX_DIR", str(tmp_path / "direct_mlx"))
    monkeypatch.delenv("GERMINATOR_MLX_REPO_DIR", raising=False)
    monkeypatch.setenv("ORAM_MLX_RESIDENT_WORKER", "0")
    monkeypatch.setenv("ORAM_MLX_IDLE_TTL_SECONDS", "120")
    monkeypatch.setenv("ORAM_MLX_SAME_L_DTYPE", "bf16")
    monkeypatch.setenv("ORAM_MLX_SAFETENSORS_CACHE", "1")
    monkeypatch.setenv("ORAM_MLX_COMPILE", "0")
    monkeypatch.setenv("ORAM_MLX_PROMPT_CACHE_SIZE", "64")
    monkeypatch.setenv("ORAM_MLX_OUTPUT_SUBTYPE", "FLOAT")

    cfg = Settings()
    assert cfg.mlx_repo_dir == tmp_path / "direct_mlx"
    assert cfg.mlx_resident_worker is False
    assert cfg.mlx_resident_worker_explicit is True
    assert cfg.mlx_idle_ttl_seconds == 120.0
    assert cfg.mlx_same_l_dtype == "bf16"
    assert cfg.mlx_safetensors_cache is True
    assert cfg.mlx_compile is False
    assert cfg.mlx_prompt_cache_size == 64
    assert cfg.mlx_output_subtype == "FLOAT"

    # GERMINATOR_MLX_REPO_DIR takes precedence over GERMINATOR_MLX_DIR when set.
    monkeypatch.setenv("GERMINATOR_MLX_REPO_DIR", str(tmp_path / "repo_mlx"))
    assert Settings().mlx_repo_dir == tmp_path / "repo_mlx"


# ---------------------------------------------------------------------------
# Resident worker subprocess lifecycle, batching, multi-range inpaint, cancel
# ---------------------------------------------------------------------------


def test_resident_worker_persists_across_requests_and_preloads_model(fake_mlx_env):
    provider, store, _ = fake_mlx_env

    # load_model actually preloads weights in the resident worker.
    load_resp = provider.load_model("medium")
    assert load_resp["status"] == "loaded"
    status1 = provider.worker_status()
    assert status1["alive"] is True
    assert status1["loaded_dit"] == "medium"
    assert status1["loaded_decoder"] == "same-l"
    pid1 = status1["pid"]

    # Two sequential generations reuse the exact same worker PID.
    res1 = provider.generate(
        GenerateRequest(provider="stable_audio_mlx", model="medium", prompt="pad", duration=0.5, seed=10)
    )
    res2 = provider.generate(
        GenerateRequest(provider="stable_audio_mlx", model="sm-music", prompt="bell", duration=0.5, seed=11)
    )
    assert res1.status == "done" and res2.status == "done"
    status2 = provider.worker_status()
    assert status2["pid"] == pid1
    assert status2["call_count"] == 2
    assert status2["loaded_dit"] == "sm-music"
    assert status2["loaded_decoder"] == "same-s"

    # Output WAV uses 24-bit PCM by default.
    wav_path = store.resolve_existing_output_path(res1.audio_files[0])
    assert sf.info(wav_path).subtype == "PCM_24"
    assert sf.info(wav_path).frames == round(0.5 * 44100)

    # unload() clears loaded weights while keeping worker process cleanly alive.
    provider.unload()
    assert provider.worker_status()["loaded_dit"] is None
    assert provider.loaded_model_id is None


def test_resident_worker_batching_single_rpc_and_deterministic_seeds(fake_mlx_env):
    provider, store, _ = fake_mlx_env

    res = provider.generate(
        GenerateRequest(
            provider="stable_audio_mlx",
            model="medium",
            prompt="chimes",
            duration=0.25,
            seed=42,
            batch_size=4,
        )
    )
    assert res.status == "done"
    assert len(res.audio_files) == 4
    assert len(res.metadata_files) == 4
    # Exactly ONE worker RPC handled all 4 variations!
    assert provider.worker_status()["call_count"] == 1

    seen_seeds = []
    seen_levels = []
    for audio_ref, meta_ref in zip(res.audio_files, res.metadata_files):
        meta = json.loads(store.resolve_existing_metadata_path(meta_ref).read_text())
        seen_seeds.append(meta["seed"])
        assert meta["worker_mode"] == "resident"
        assert meta["batch_size"] == 4
        samples, sr = sf.read(store.resolve_existing_output_path(audio_ref), dtype="float32")
        assert sr == 44100 and samples.shape == (round(0.25 * 44100), 2)
        seen_levels.append(round(float(samples[0, 0]), 2))

    assert seen_seeds == [42, 43, 44, 45]
    # Distinct deterministic variations for each seed.
    assert len(set(seen_levels)) == 4


def test_resident_worker_single_pass_multi_range_inpaint_and_continuation(fake_mlx_env):
    provider, store, _ = fake_mlx_env
    source = store.audio_dir / "source_multi.wav"
    original = np.full((44100, 2), 0.125, dtype=np.float32)
    sf.write(source, original, 44100, subtype="FLOAT")

    ranges = [(0.1, 0.2), (0.4, 0.5), (0.75, 0.85)]
    res = provider.inpaint(
        InpaintRequest(
            provider="stable_audio_mlx",
            model="medium",
            prompt="ceramic hits",
            duration=1.0,
            seed=5,
            input_audio_path=str(source),
            inpaint_ranges=ranges,
        )
    )
    assert res.status == "done"
    # Executed in ONE single worker RPC (not 3 sequential passes!).
    assert provider.worker_status()["call_count"] == 1
    assert not (store.settings.output_root / "intermediate").exists()

    meta = json.loads(store.resolve_existing_metadata_path(res.metadata_files[0]).read_text())
    assert meta["multi_range_strategy"] == "single_pass_mlx_inpaint"
    assert meta["worker_metrics"]["inpaint_range_count"] == 3

    rendered, _ = sf.read(store.resolve_existing_output_path(res.audio_files[0]), dtype="float32")
    keep = np.ones(44100, dtype=bool)
    for s, e in ranges:
        keep[round(s * 44100) : round(e * 44100)] = False
    np.testing.assert_allclose(rendered[keep], 0.125, atol=2**-23)
    assert not np.allclose(rendered[~keep], 0.125)

    # Also verify audio-to-audio and continuation route cleanly through resident worker.
    a2a = provider.audio_to_audio(
        AudioToAudioRequest(
            provider="stable_audio_mlx",
            model="medium",
            prompt="glass",
            duration=1.0,
            seed=6,
            input_audio_path=str(source),
            init_noise_level=0.5,
        )
    )
    cont = provider.continue_audio(
        ContinueRequest(
            provider="stable_audio_mlx",
            model="medium",
            prompt="continue",
            source_duration=1.0,
            target_duration=1.5,
            seed=7,
            input_audio_path=str(source),
        )
    )
    assert a2a.status == "done" and cont.status == "done"
    assert provider.worker_status()["call_count"] == 3


def test_resident_worker_instant_cancel_preserves_hot_worker(fake_mlx_env):
    provider, store, _ = fake_mlx_env
    provider.load_model("medium")
    pid_before = provider.worker_status()["pid"]

    runner = JobRunner(store.settings, store)
    job_id = store.new_job("text-to-audio", {"provider": "stable_audio_mlx", "model": "medium"}, status="running")
    req = GenerateRequest(
        provider="stable_audio_mlx",
        model="medium",
        prompt="__SLOW_CANCELABLE__",
        duration=1.0,
        seed=1,
        job_id=job_id,
    )
    result_box: list = []
    done = threading.Event()

    def _run():
        try:
            result_box.append(provider.generate(req))
        finally:
            done.set()

    try:
        runner.submit(job_id, _run)
        time.sleep(0.1)
        t0 = time.monotonic()
        cancel_resp = runner.cancel(job_id)
        assert cancel_resp["cancelled"] is True
        assert done.wait(2.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert elapsed_ms < 500.0
        assert result_box[0].status == "cancelled"
        assert store.get_job(job_id).status == "cancelled"
        # Worker survived cancellation with its PID & loaded weights intact!
        status_after = provider.worker_status()
        assert status_after["alive"] is True
        assert status_after["pid"] == pid_before
        assert status_after["loaded_dit"] == "medium"
        # Next request succeeds immediately on the same hot worker.
        nxt = provider.generate(
            GenerateRequest(provider="stable_audio_mlx", model="medium", prompt="ok", duration=0.25, seed=2)
        )
        assert nxt.status == "done"
        assert provider.worker_status()["pid"] == pid_before
    finally:
        runner.executor.shutdown(wait=True)


def test_resident_worker_crash_respawn_and_hung_cancel_escalation(fake_mlx_env):
    provider, store, _ = fake_mlx_env
    provider.load_model("medium")
    pid_initial = provider.worker_status()["pid"]

    # 1. Crash mid-request (OOM / SIGKILL) -> clean error + transparent respawn on next call!
    crashed = provider.generate(
        GenerateRequest(provider="stable_audio_mlx", model="medium", prompt="__CRASH__", duration=0.25, seed=1)
    )
    assert crashed.status == "error"
    assert "exited unexpectedly" in (crashed.error or "")

    recovered = provider.generate(
        GenerateRequest(provider="stable_audio_mlx", model="medium", prompt="recovered", duration=0.25, seed=2)
    )
    assert recovered.status == "done"
    pid_respawned = provider.worker_status()["pid"]
    assert pid_respawned != pid_initial

    # 2. Unresponsive worker ignoring SIGUSR1 -> grace watchdog kills & respawns cleanly.
    provider._get_worker().cancel_grace_seconds = 0.2
    runner = JobRunner(store.settings, store)
    jid = store.new_job("text-to-audio", {"provider": "stable_audio_mlx", "model": "medium"}, status="running")
    req = GenerateRequest(
        provider="stable_audio_mlx",
        model="medium",
        prompt="__HANG_IGNORE_CANCEL__",
        duration=0.25,
        seed=3,
        job_id=jid,
    )
    box: list = []
    done = threading.Event()
    try:
        runner.submit(jid, lambda: (box.append(provider.generate(req)), done.set()))
        time.sleep(0.1)
        runner.cancel(jid)
        assert done.wait(2.0)
        assert box[0].status == "cancelled"
        assert provider.worker_status()["alive"] is False
        # Next request respawns transparently!
        after = provider.generate(
            GenerateRequest(provider="stable_audio_mlx", model="medium", prompt="fresh", duration=0.25, seed=4)
        )
        assert after.status == "done"
        assert provider.worker_status()["pid"] != pid_respawned
    finally:
        runner.executor.shutdown(wait=True)


def test_resident_worker_idle_ttl_unloads_models_automatically(fake_mlx_env):
    provider, _store, _ = fake_mlx_env
    provider.settings.mlx_idle_ttl_seconds = 0.2
    provider.load_model("medium")
    assert provider.worker_status()["loaded_dit"] == "medium"

    time.sleep(0.45)
    status = provider.worker_status()
    assert status["alive"] is True
    assert status["loaded_dit"] is None
    assert status["loaded_decoder"] is None


def test_fallback_toggle_disables_resident_worker(fake_mlx_env, monkeypatch):
    provider, _store, _ = fake_mlx_env
    provider.settings.mlx_resident_worker = False
    assert provider._use_resident_worker() is False
    load_res = provider.load_model("medium")
    assert load_res["status"] == "ready"
    assert "subprocess" in load_res["detail"]


def test_launcher_checks_models_mlx_dangling_symlinks_and_prewarm(tmp_path, monkeypatch):
    monkeypatch.setenv("ORAM_STABLE_AUDIO_LOCAL_PROVIDER", "stable_audio_mlx")
    monkeypatch.setattr(sa3_launcher.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(sa3_launcher.platform, "machine", lambda: "arm64")
    mlx_dir = tmp_path / "optimized" / "mlx"
    (mlx_dir / ".venv" / "bin").mkdir(parents=True)
    sa3_bin = mlx_dir / "sa3"
    sa3_bin.write_text("#!/bin/sh\n")
    sa3_bin.chmod(0o755)
    (mlx_dir / ".venv" / "bin" / "python").write_text("#!/bin/sh\n")

    models_mlx = mlx_dir / "models" / "mlx"
    models_mlx.mkdir(parents=True)
    dangling = models_mlx / "dit_medium_f16.npz"
    dangling.symlink_to(tmp_path / "missing.npz")
    monkeypatch.setenv("GERMINATOR_MLX_REPO_DIR", str(tmp_path))
    assert sa3_launcher.embedded_runtime_available() is False

    dangling.unlink()
    (models_mlx / "dit_medium_f16.npz").write_bytes(b"ok")
    assert sa3_launcher.embedded_runtime_available() is True

    # prewarm_sa3_model posts to /models/load
    posted = []

    class FakeClient:
        def __init__(self, timeout=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, url, json=None):
            posted.append((url, json))
            return httpx.Response(200, json={"status": "loaded"})

    monkeypatch.setattr(httpx, "Client", FakeClient)
    assert sa3_launcher.prewarm_sa3_model("http://127.0.0.1:8766", background=False) is True
    assert posted == [
        ("http://127.0.0.1:8766/models/load", {"provider": "stable_audio_mlx", "model": "medium-mlx", "device": "auto"})
    ]


def test_mlx_optional_high_fidelity_input_subtype_env(monkeypatch):
    monkeypatch.setenv("ORAM_MLX_INPUT_SUBTYPE", "FLOAT")
    temps: list[Path] = []
    try:
        path = _payload_input_audio_path(
            {"_source_audio": np.full((1024, 2), 1e-6, dtype=np.float32), "source_sample_rate": 44100},
            temps,
            "stable_audio_mlx",
        )
        assert sf.info(path).subtype == "FLOAT"
        samples, _ = sf.read(path, dtype="float32")
        assert samples[0, 0] == pytest.approx(1e-6, rel=1e-3)
    finally:
        _cleanup_inputs(temps)


def test_p1_inpaint_latent_coverage_covers_all_requested_samples():
    # [2.0, 8.0) on both an 8.0s take and a 10.0s take must cover ALL requested samples
    # including the final 544 samples [352256, 352800) inside latent 86!
    for duration in (8.0, 10.0):
        t_lat = worker_mod.compute_t_lat(duration, "same-l")
        spans = worker_mod.compute_inpaint_latent_spans([(2.0, 8.0)], seconds=duration, t_lat=t_lat)
        assert spans == [(21, 87)]
        mask = worker_mod.build_inpaint_mask_np(spans, t_lat)

        s_idx = round(2.0 * worker_mod.SAMPLE_RATE)
        e_idx = round(8.0 * worker_mod.SAMPLE_RATE)
        lat_indices = np.arange(s_idx, e_idx) // worker_mod.SAMPLES_PER_LATENT
        unmasked_samples = int(np.count_nonzero(mask[0, 0, lat_indices] != 0.0))
        assert unmasked_samples == 0

        # Sample-level restoration still keeps all samples outside [2.0, 8.0) bit-exact.
        total_samples = round(duration * worker_mod.SAMPLE_RATE)
        source = np.full((2, total_samples), 0.125, dtype=np.float32)
        rendered = np.full((2, total_samples), 0.75, dtype=np.float32)
        restored = worker_mod.restore_context_samples(rendered, source, [(2.0, 8.0)])
        assert np.all(restored[:, :s_idx] == 0.125)
        assert np.all(restored[:, s_idx:e_idx] == 0.75)
        assert np.all(restored[:, e_idx:] == 0.125)


def test_p1_resident_worker_timeout_bounds_blocking_stdin_write_and_validates_id(tmp_path):
    from oram_sa3_server.providers.stable_audio_mlx_provider import _MLXResidentWorkerClient

    mlx_dir = tmp_path / "mlx"
    mlx_dir.mkdir()
    settings = Settings()

    # 1. Delayed reader: sleeps 400ms before reading stdin while a 256 KiB payload fills
    #    the OS pipe buffer. A 100ms timeout must fire promptly (not block 400ms on write!).
    delayed_stdin_worker = tmp_path / "delayed_stdin_worker.py"
    delayed_stdin_worker.write_text(
        "import json, sys, time\n"
        "time.sleep(0.45)\n"
        "line = sys.stdin.readline()\n"
        "if line:\n"
        "    req = json.loads(line)\n"
        "    sys.stdout.write(json.dumps({'id': req.get('id'), 'ok': True}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    client_stdin = _MLXResidentWorkerClient(
        python_executable=Path(sys.executable),
        worker_script=delayed_stdin_worker,
        mlx_dir=mlx_dir,
        settings=settings,
    )
    try:
        # Warm spawn first so Python interpreter startup isn't counted against the 100ms timeout.
        client_stdin._ensure_proc()
        time.sleep(0.05)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="timed out"):
            client_stdin.request({"op": "ping", "blob": "x" * (256 * 1024)}, timeout=0.1)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25, f"stdin write was not bounded by deadline: {elapsed:.3f}s"
        assert not client_stdin.is_alive()
    finally:
        client_stdin.close()

    # 2. Delayed response: reads stdin immediately, sleeps 450ms before replying.
    delayed_resp_worker = tmp_path / "delayed_resp_worker.py"
    delayed_resp_worker.write_text(
        "import json, sys, time\n"
        "line = sys.stdin.readline()\n"
        "time.sleep(0.45)\n"
        "if line:\n"
        "    req = json.loads(line)\n"
        "    sys.stdout.write(json.dumps({'id': req.get('id'), 'ok': True}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    client_resp = _MLXResidentWorkerClient(
        python_executable=Path(sys.executable),
        worker_script=delayed_resp_worker,
        mlx_dir=mlx_dir,
        settings=settings,
    )
    try:
        client_resp._ensure_proc()
        time.sleep(0.05)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="timed out"):
            client_resp.request({"op": "ping"}, timeout=0.1)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25, f"response read was not bounded by deadline: {elapsed:.3f}s"
        assert not client_resp.is_alive()
    finally:
        client_resp.close()

    # 3. Response ID mismatch: worker replies with wrong id -> rejected cleanly & worker killed.
    mismatch_worker = tmp_path / "mismatch_worker.py"
    mismatch_worker.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    if not line.strip():\n"
        "        continue\n"
        "    sys.stdout.write(json.dumps({'id': 'stale-wrong-id', 'ok': True}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    client_mismatch = _MLXResidentWorkerClient(
        python_executable=Path(sys.executable),
        worker_script=mismatch_worker,
        mlx_dir=mlx_dir,
        settings=settings,
    )
    try:
        with pytest.raises(RuntimeError, match="id mismatch"):
            client_mismatch.request({"op": "ping"}, timeout=2.0)
        assert not client_mismatch.is_alive()
    finally:
        client_mismatch.close()


def test_p2_install_local_engine_installs_soundfile_in_mlx_venv():
    import subprocess

    script = Path(__file__).resolve().parents[1] / "scripts" / "install_local_engine.sh"
    text = script.read_text(encoding="utf-8")
    assert "soundfile" in text
    assert ".venv/bin/python" in text
    check = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stderr


def test_p1_nonblocking_pipe_setup_failure_kills_worker_and_raises(tmp_path, monkeypatch):
    import os as _os

    from oram_sa3_server.config import Settings
    from oram_sa3_server.providers.stable_audio_mlx_provider import _MLXResidentWorkerClient

    mlx_dir = tmp_path / "mlx"
    mlx_dir.mkdir()
    dummy_worker = tmp_path / "dummy_worker.py"
    dummy_worker.write_text("import time; time.sleep(10)\n", encoding="utf-8")
    settings = Settings()

    client = _MLXResidentWorkerClient(
        python_executable=Path(sys.executable),
        worker_script=dummy_worker,
        mlx_dir=mlx_dir,
        settings=settings,
    )
    monkeypatch.setattr(_os, "set_blocking", lambda _fd, _flag: (_ for _ in ()).throw(OSError("unsupported")))
    try:
        with pytest.raises(RuntimeError, match="non-blocking"):
            client.request({"op": "ping"}, timeout=0.1)
        assert not client.is_alive()
    finally:
        client.close()
