import json
from typing import get_args

import numpy as np
import pytest
import soundfile as sf

from oram_sa3_server.config import Settings
from oram_sa3_server.routes import audio_tools
from oram_sa3_server.storage import StorageManager


@pytest.mark.parametrize("operation", get_args(audio_tools.AudioToolOperation))
@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24"])
def test_wav_tools_preserve_readable_audio_and_lineage(tmp_path, monkeypatch, operation, subtype):
    monkeypatch.setenv("GERMINATOR_OUTPUT_DIR", str(tmp_path))
    settings = Settings()
    store = StorageManager(settings)
    store.ensure_dirs()
    monkeypatch.setattr(audio_tools, "storage", store)
    monkeypatch.setattr(audio_tools, "settings", settings)
    source = store.audio_dir / "original.wav"
    rate = 16000
    signal = 0.15 * np.sin(np.arange(rate) * 2 * np.pi * 410 / rate)
    sf.write(source, np.column_stack((signal, -signal)), rate, subtype=subtype)
    original = source.read_bytes()

    result = audio_tools.operate_audio(audio_tools.AudioToolRequest(
        input_audio_path=str(source), operation=operation, start_sec=0.1, end_sec=0.6,
        tail_extension_sec=0.1, freeze_duration_sec=0.2,
    ))
    assert result.status == "done"
    assert result.audio_files and len(result.audio_files) == len(result.metadata_files)
    for audio, metadata in zip(result.audio_files, result.metadata_files):
        info = sf.info(store.resolve_existing_output_path(audio))
        assert info.samplerate == rate and info.channels == 2 and info.frames > 0
        data = json.loads(store.resolve_existing_metadata_path(metadata).read_text())
        assert data["status"] == "done" and data["mode"] == f"audio-{operation}"
        if operation != "metadata":
            assert data["lineage"]
        if operation in {"duplicate", "extract_region", "slice", "reverse"}:
            assert info.subtype == subtype
    assert source.read_bytes() == original


def test_master_recorder_keeps_duration_when_writer_falls_behind(tmp_path, monkeypatch):
    import threading

    from oram.audio.master_recorder import MasterBusRecorder

    recorder = MasterBusRecorder(sample_rate=8000, queue_blocks=1)
    release = threading.Event()
    original_writer = recorder._write_file

    def delayed_writer():
        assert release.wait(2)
        original_writer()

    monkeypatch.setattr(recorder, "_write_file", delayed_writer)
    path = tmp_path / "capture.wav"
    recorder.start(path)
    block = np.full((32, 2), 0.25, dtype=np.float32)
    for _ in range(3):
        recorder.write(block)
    assert recorder.status()["dropped_frames"] == 64
    release.set()
    receipt = recorder.stop()
    assert receipt["dropped_frames"] == 64
    assert receipt["samples"] == 96 and receipt["dropped_blocks"] == 2
    output, _ = sf.read(path)
    np.testing.assert_array_equal(output[:32], block)
    np.testing.assert_array_equal(output[32:], 0)
