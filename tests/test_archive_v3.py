"""Sample coordinates, archive consistency, failure recovery and legacy loading."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from oram.archive import session as archive
from oram.audio.export import export_mix
from oram.audio.layer import LayerManager
from oram.types import LayerMode, OramSession


def recording(rate=48000):
    manager = LayerManager(sample_rate=rate)
    session = OramSession(id="working", scene="after rain", sample_rate=rate, layers=manager.layers)
    parent, layer = manager.layers[:2]
    samples = np.arange(rate, dtype=np.float32) / rate
    tone = np.column_stack([np.sin(samples * 440), np.cos(samples * 660)]) * 0.125
    manager.assign_buffer(parent, tone)
    manager.assign_generated_buffer(
        layer,
        -tone,
        parent=parent,
        prompt="mist",
        provider="local",
        engine="local-mock",
        model="a-model",
        route="hybrid",
    )
    manager.select(2)
    layer.layer_mode = LayerMode.SAMPLER
    layer.volume, layer.pan = 0.6, 0.2
    layer.sampler.transpose, layer.sampler.fine_tune = 3, 4.5
    layer.sampler.start_point, layer.sampler.end_point = 717, 19127
    layer.looper.start_offset, layer.looper.end_offset = 12000, 36000
    layer.looper.fade_in_samples, layer.looper.fade_out_samples = 480, 960
    layer.inpaint_regions = [(10000, 11000), (13000, 20000)]
    return session, manager


def markers(layer):
    return [
        layer.looper.start_offset,
        layer.looper.end_offset,
        layer.looper.fade_in_samples,
        layer.looper.fade_out_samples,
        layer.sampler.start_point,
        layer.sampler.end_point,
        *(v for pair in layer.inpaint_regions for v in pair),
    ]


def contents(folder):
    return {f.relative_to(folder): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


@pytest.mark.parametrize("rates", [(48000, 44100, 48000), (44100, 48000, 44100)])
def test_two_rate_conversions_preserve_all_points_and_identity(tmp_path, rates):
    session, manager = recording(rates[0])
    layer = manager.layers[1]
    folder = archive.create_session_folder(session, manager, tmp_path)
    original = contents(folder)
    for rate in rates[1:]:
        staged = LayerManager(sample_rate=rate)
        archive.load_session_folder(folder, staged, resample=True)
        parent, loaded = staged.layers[:2]
        assert loaded.length_samples == rate
        expected = np.array(markers(layer)) * rate / layer.sample_rate
        np.testing.assert_allclose(markers(loaded), expected, rtol=0, atol=0.500001)
        assert loaded.take_id == layer.take_id and loaded.audio_id != layer.audio_id
        assert loaded.parent_take_id == parent.take_id and loaded.parent_layer_id == parent.id
        assert loaded.generation_model == "a-model" and loaded.engine_provider == "local"
        assert loaded.generation_engine.value == "local-mock" and loaded.listening_route.value == "hybrid"
        assert staged.selected == 1 and loaded.sampler.fine_tune == 4.5
        session.sample_rate = rate
        folder = archive.create_session_folder(session, staged, tmp_path)
        layer = loaded
    assert contents(tmp_path / "oram_0001") == original


def test_legacy_v22_uses_wav_clock_and_retains_zero_end_sentinels(tmp_path):
    folder = tmp_path / "v2"
    (folder / "stems").mkdir(parents=True)
    sf.write(folder / "stems" / "bell.wav", np.full(48000, 0.99), 48000, subtype="PCM_24")
    data = {
        "schema_version": "2.2",
        "session": "v2",
        "scene": "bell",
        "sample_rate": 44100,
        "layers": [
            {
                "id": 2,
                "name": "bell",
                "playback": {
                    "looper": {"enabled": True, "start_offset": 12000, "end_offset": 0, "fade_in_samples": 480},
                    "sampler": {"start_point": 24000, "end_point": 0, "transpose": 7, "adsr": {"attack": 0.3}},
                },
            }
        ],
    }
    (folder / "session.json").write_text(json.dumps(data))
    before = contents(folder)
    manager = LayerManager(sample_rate=44100)
    archive.load_session_folder(folder, manager, resample=True)
    layer = manager.layers[1]
    assert (layer.looper.start_offset, layer.looper.end_offset, layer.looper.fade_in_samples) == (11025, 0, 441)
    assert (layer.sampler.start_point, layer.sampler.end_point, layer.sampler.transpose) == (22050, 0, 7)
    assert layer.take_id and layer.audio_id and np.mean(layer.buffer) > 0.98
    archive.create_session_folder(OramSession(id="v2", scene="bell"), manager, tmp_path)
    assert before == contents(folder)


def test_short_stem_and_one_frame_regions_survive_downsample(tmp_path):
    session, manager = recording()
    layer = manager.layers[0]
    manager.assign_buffer(layer, np.full((1, 2), 0.25, dtype=np.float32))
    layer.inpaint_regions = [(0, 1)]
    layer.sampler.end_point = layer.looper.end_offset = 1
    folder = archive.create_session_folder(session, manager, tmp_path)
    staged = LayerManager(sample_rate=44100)
    archive.load_session_folder(folder, staged, resample=True)
    loaded = staged.layers[0]
    assert loaded.length_samples == loaded.sampler.end_point == loaded.looper.end_offset == 1
    assert loaded.inpaint_regions == [(0, 1)]


def test_reconstruct_mix_within_pcm24_tolerance(tmp_path):
    session, manager = recording()
    folder = archive.create_session_folder(session, manager, tmp_path)
    loaded = LayerManager(session.sample_rate)
    archive.load_session_folder(folder, loaded)
    export_mix(loaded, tmp_path / "render.wav", session.sample_rate)
    np.testing.assert_allclose(
        sf.read(tmp_path / "render.wav")[0],
        sf.read(folder / "mix.wav")[0],
        atol=4 / 2**23,
        rtol=0,
    )
    meta = json.loads((folder / "session.json").read_text())
    assert meta["date"] == session.created_at.isoformat() and meta["saved_at"] >= meta["date"]
    for saved, layer in zip(meta["layers"], loaded.layers):
        assert len(saved["sha256"]) == 64 and saved["frames"] == layer.length_samples
        assert saved["audio_id"] == layer.audio_id


@pytest.mark.parametrize(
    "issue",
    [
        "duplicate",
        "duplicate_take",
        "tamper",
        "missing",
        "nonfinite",
        "pan",
        "speed",
        "flag",
        "enum",
        "order",
        "future",
        "outside",
        "bad_date",
        "frame_count",
    ],
)
def test_bad_second_stem_or_manifest_cannot_partially_load(tmp_path, issue):
    session, manager = recording()
    folder = archive.create_session_folder(session, manager, tmp_path)
    manifest = folder / "session.json"
    data = json.loads(manifest.read_text())
    first, second = data["layers"]
    stem = folder / "stems" / second["stem"]
    if issue == "duplicate":
        second["id"] = first["id"]
    elif issue == "duplicate_take":
        second["take_id"] = first["take_id"]
    elif issue == "tamper":
        with stem.open("r+b") as handle:
            handle.seek(-1, 2)
            handle.write(b"x")
    elif issue == "missing":
        stem.unlink()
    elif issue == "nonfinite":
        second["playback"]["volume"] = float("nan")
    elif issue == "pan":
        second["playback"]["pan"] = 2.1
    elif issue == "speed":
        second["playback"]["speed"] = 0
    elif issue == "flag":
        second["playback"]["sampler"]["reverse"] = "false"
    elif issue == "enum":
        second["playback"]["layer_mode"] = "surprise"
    elif issue == "order":
        second["inpaint_regions"] = [[101, 100]]
    elif issue == "future":
        data["schema_version"] = "9.5"
    elif issue == "outside":
        second["stem"] = "../mix.wav"
    elif issue == "bad_date":
        data["date"] = "never"
    elif issue == "frame_count":
        second["frames"] += 1
    manifest.write_text(json.dumps(data))
    manager.select(3)
    live = manager.layers[0]
    manager.assign_buffer(live, np.ones((8, 2), dtype=np.float32) * 0.1)
    before = live.buffer
    with pytest.raises((ValueError, FileNotFoundError)):
        archive.load_session_folder(folder, manager)
    assert manager.selected == 2 and live.buffer is before


@pytest.mark.parametrize("failure", ["stem", "report", "publish", "refresh"])
def test_failed_save_or_refresh_keeps_every_file_and_live_identity(tmp_path, monkeypatch, failure):
    session, manager = recording()
    folder = archive.create_session_folder(session, manager, tmp_path, "working")
    (folder / "notes.md").write_text("user notes")
    before = contents(folder)
    session.id = "another name"
    manager.layers[0].volume = 0.45
    if failure == "publish":
        rename = Path.rename

        def reject_stage(self, dest):
            if dest == folder and not self.name.endswith(".previous"):
                raise OSError(28, "disk full")
            return rename(self, dest)

        monkeypatch.setattr(Path, "rename", reject_stage)
    else:
        method = "export_stem" if failure == "stem" else "save_report"
        monkeypatch.setattr(archive, method, Mock(side_effect=OSError(28, "disk full")))
    with pytest.raises(OSError, match="disk full"):
        if failure == "refresh":
            archive.refresh_session_folder(folder)
        else:
            archive.create_session_folder(session, manager, tmp_path, "working")
    assert contents(folder) == before and session.id == "another name"
    assert not list(tmp_path.glob(".oram_*")) and not list(tmp_path.glob(".*.previous"))


def test_listing_skips_bad_neighbors_and_only_reads_needed_manifests(tmp_path, monkeypatch):
    import os

    for number in range(240):
        path = tmp_path / str(number) / "session.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"layers": []}))
        os.utime(path, (number + 1, number + 1))
    bad = tmp_path / "bad" / "session.json"
    bad.parent.mkdir()
    bad.write_text('{"layers":[{"duration_seconds":"oops"}]}')
    reads = []
    read = Path.read_text

    def counted(self, *args, **kwargs):
        reads.append(self)
        return read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted)
    assert not archive.list_sessions(tmp_path, limit=0) and not reads
    assert [s["name"] for s in archive.list_sessions(tmp_path, limit=2)] == ["239", "238"]
    assert len(reads) == 3


def test_export_after_interrupted_save_never_claims_previous_archive(tmp_path):
    session, manager = recording()
    folder = archive.create_session_folder(session, manager, tmp_path)
    original = contents(folder)
    previous = folder.with_name(f".{folder.name}.previous")
    folder.rename(previous)
    manager.layers[0].volume = 0.25
    exported = archive.create_session_folder(session, manager, tmp_path, export=True)
    assert exported != folder and contents(previous) == original
    archive.refresh_session_folder(folder)
    for artifact in ("session.json", "stems/layer_1.wav", "stems/layer_2.wav"):
        assert (folder / artifact).read_bytes() == original[Path(artifact)]


@pytest.mark.parametrize("legacy_float", [False, True], ids=["resample", "v21-float"])
def test_archive_keeps_peaks_above_pcm_range_and_reconstructs_mix(tmp_path, legacy_float):
    source_rate = 48000
    source = tmp_path / "original"
    (source / "stems").mkdir(parents=True)
    # A full-scale transition can exceed unity after band-limited resampling,
    # even when the original stem fits in integer PCM.
    t = np.arange(4800) / source_rate
    signal = np.sign(np.sin(440 * 2 * np.pi * t)) * (1.125 if legacy_float else 0.98)
    sf.write(source / "stems/pulse.wav", signal, source_rate, subtype="FLOAT" if legacy_float else "PCM_24")
    manifest = {
        "schema_version": "2.1" if legacy_float else "2.2",
        "sample_rate": source_rate,
        "layers": [{"id": 1, "name": "pulse"}],
    }
    (source / "session.json").write_text(json.dumps(manifest))
    before = contents(source)
    rate = source_rate if legacy_float else 44100
    live = LayerManager(rate)
    archive.load_session_folder(source, live, resample=True)
    live.layers[0].volume = 0.5
    audio = live.layers[0].buffer
    assert audio.max() > 1 and audio.min() < -1
    folder = archive.create_session_folder(OramSession(id="fresh", scene="pulse", sample_rate=rate), live, tmp_path)
    restored = LayerManager(rate)
    archive.load_session_folder(folder, restored)
    assert sf.info(folder / "stems/layer_1.wav").subtype == "FLOAT"
    assert sf.info(folder / "mix.wav").subtype == "PCM_24"
    np.testing.assert_array_equal(restored.layers[0].buffer, audio)
    rerender = export_mix(restored, tmp_path / "new.wav", rate)
    np.testing.assert_array_equal(sf.read(rerender)[0], sf.read(folder / "mix.wav")[0])
    assert contents(source) == before


@pytest.mark.parametrize("version", ["2.1", "2.2"])
def test_legacy_parent_survives_migration_but_never_points_to_replacement(tmp_path, version):
    from typer.testing import CliRunner

    from oram.__main__ import cli
    from oram.archive.lineage import get_chain

    folder = tmp_path / "old"
    (folder / "stems").mkdir(parents=True)
    layers = [
        {"id": 1, "name": "source", "layer_id": "old-a", "duration_seconds": 0.01},
        {
            "id": 3,
            "name": "wind",
            "layer_id": "old-c",
            "duration_seconds": 0.01,
            "parent_layer_id": "old-a",
            "source_type": "generated",
            "generation_depth": 1,
        },
    ]
    for entry in layers:
        name = entry["name"] + ".wav"
        if version == "2.2":
            name = entry["stem"] = f"layer_{entry['id']}.wav"
        sf.write(folder / "stems" / name, np.full((480, 2), 0.125), 48000)
    (folder / "session.json").write_text(
        json.dumps({"schema_version": version, "sample_rate": 48000, "layers": layers})
    )
    before = contents(folder)
    manager = LayerManager(48000)
    archive.load_session_folder(folder, manager)
    source, child = manager.layers[0], manager.layers[2]
    original_take = source.take_id
    assert child.parent_take_id == original_take
    assert len(manager.get_lineage_chain(child.id)) == 2
    tree = CliRunner().invoke(cli, ["lineage", str(folder)])
    assert tree.exit_code == 0 and "└─ L3 [generated]" in tree.stdout
    manager.assign_buffer(source, np.full((480, 2), -0.25, dtype=np.float32))
    assert len(manager.get_lineage_chain(child.id)) == 1
    assert get_chain(child.id, manager.layers)[0].parent is None
    session = OramSession(id="new", scene="rain", sample_rate=48000, layers=manager.layers)
    assert session.get_lineage()[2].parent is None
    migrated = archive.create_session_folder(session, manager, tmp_path)
    saved = json.loads((migrated / "session.json").read_text())["layers"][1]
    assert saved["parent_layer_id"] is None and saved["parent_take_id"] == original_take
    assert json.loads((migrated / "lineage.json").read_text())["nodes"][1]["parent"] is None
    assert before == contents(folder)


@pytest.mark.parametrize("lookup", ["list", "named", "latest"])
def test_interrupted_save_is_recovered_on_first_access(tmp_path, lookup):
    session, manager = recording()
    folder = archive.create_session_folder(session, manager, tmp_path)
    original = contents(folder)
    previous = folder.with_name(f".{folder.name}.previous")
    folder.rename(previous)
    if lookup == "list":
        assert [item["name"] for item in archive.list_sessions(tmp_path)] == [folder.name]
    else:
        name = folder.name if lookup == "named" else "latest"
        assert archive.resolve_session_folder(tmp_path, name) == folder
    assert not previous.exists() and contents(folder) == original
    assert archive.load_session_folder(folder, LayerManager(48000))["layers"] == 2


def test_recovery_leaves_invalid_or_superseded_backups_alone(tmp_path):
    session, manager = recording()
    folder = archive.create_session_folder(session, manager, tmp_path)
    original = contents(folder)
    bad = tmp_path / ".oram_0002.previous"
    bad.mkdir()
    (bad / "session.json").write_bytes(original[Path("session.json")])
    existing = folder.with_name(f".{folder.name}.previous")
    existing.mkdir()
    (existing / "notes").write_text("do not replace")
    assert [s["name"] for s in archive.list_sessions(tmp_path)] == [folder.name]
    with pytest.raises(FileNotFoundError):
        archive.resolve_session_folder(tmp_path, "oram_0002")
    assert contents(folder) == original and not (tmp_path / "oram_0002").exists()
    assert bad.is_dir() and (existing / "notes").read_text() == "do not replace"


@pytest.mark.parametrize("old_parent", ["layer-001", "layer-003"], ids=["missing", "self"])
def test_unresolved_legacy_source_stays_historical_after_slot_reuse(tmp_path, old_parent):
    from oram.archive.lineage import format_lineage_text, get_chain

    folder = tmp_path / "legacy"
    (folder / "stems").mkdir(parents=True)
    sf.write(folder / "stems" / "layer_3.wav", np.full((96, 2), 0.125), 48000)
    (folder / "session.json").write_text(json.dumps({
        "schema_version": "2.2", "sample_rate": 48000,
        "layers": [{"id": 3, "name": "wind", "source_type": "generated", "parent_layer_id": old_parent}],
    }))
    manager = LayerManager(48000)
    archive.load_session_folder(folder, manager)
    manager.assign_buffer(manager.layers[0], np.full((96, 2), -0.25, dtype=np.float32))
    session = OramSession(id="new", scene="wind", sample_rate=48000, layers=manager.layers)
    migrated = archive.create_session_folder(session, manager, tmp_path)
    saved = json.loads((migrated / "session.json").read_text())["layers"][1]
    assert saved["parent_layer_id"] is None and saved["parent_take_id"] is None
    assert saved["unresolved_parent_layer_id"] == old_parent
    assert json.loads((migrated / "lineage.json").read_text())["nodes"][1]["unresolved_parent_layer_id"] == old_parent
    reopened = LayerManager(48000)
    archive.load_session_folder(migrated, reopened)
    child = reopened.layers[2]
    assert child.unresolved_parent_layer_id == old_parent
    assert len(get_chain(child.id, reopened.layers)) == 1
    assert "source unavailable" in format_lineage_text(reopened.layers)
    reopened.assign_recording(child, np.full((96, 2), 0.25, dtype=np.float32))
    assert child.unresolved_parent_layer_id is None


def test_recovery_keeps_corrupt_previous_stems_for_manual_repair(tmp_path):
    session, manager = recording()
    folder = archive.create_session_folder(session, manager, tmp_path)
    previous = folder.with_name(f".{folder.name}.previous")
    folder.rename(previous)
    damaged = previous / "stems" / "layer_2.wav"
    with damaged.open("r+b") as stem:
        stem.seek(-1, 2)
        stem.write(b"\x42")
    original = contents(previous)
    assert not archive.list_sessions(tmp_path)
    with pytest.raises(FileNotFoundError):
        archive.resolve_session_folder(tmp_path, folder.name)
    assert not folder.exists() and contents(previous) == original
