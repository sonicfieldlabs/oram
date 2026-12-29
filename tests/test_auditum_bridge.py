"""Unit and conformance tests for ORAM <-> Auditum Record (org.sonicfieldlabs.oram/1)."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import oram
from oram import (
    AUDITUM_COLLECTION_SCHEMA,
    AUDITUM_LAYER_SCHEMA,
    ORAM_AUDITUM_PROFILE_ID,
    analysis_to_observation_layer,
    command_to_collection_move,
    export_encounter_bundle,
    import_auditum_to_layer,
    layer_to_encounter_layer,
    prompt_sha256,
    render_to_derivation_layer,
    session_to_auditum,
)
from oram.archive.log import read_command_log
from oram.archive.session import create_session_folder
from oram.audio.layer import LayerManager
from oram.auditum_bridge import canonicalize_jcs, sha256_jcs
from oram.ears.routes import HybridRoute, ListeningReport, TechnicalRoute
from oram.types import (
    CommandLogEntry,
    Layer,
    LayerMode,
    LayerState,
    LooperParams,
    Mode,
    OramSession,
    SourceType,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 12, 28, 19, 0, 0, tzinfo=timezone.utc)
T1 = T0 + timedelta(seconds=12)
T2 = T0 + timedelta(seconds=25)
T3 = T0 + timedelta(seconds=40)


def _load_auditum():
    """Import optional ``auditum`` reference package if available."""
    try:
        return importlib.import_module("auditum")
    except ImportError:
        pass
    candidates: list[Path] = []
    env_src = os.environ.get("AUDITUM_PY_SRC")
    if env_src:
        candidates.append(Path(env_src))
    candidates.append(REPO_ROOT.parent / "auditum-record" / "packages" / "auditum-py" / "src")
    for candidate in candidates:
        if (candidate / "auditum" / "__init__.py").is_file():
            text = str(candidate)
            if text not in sys.path:
                sys.path.insert(0, text)
            return importlib.import_module("auditum")
    if os.environ.get("ORAM_REQUIRE_AUDITUM") == "1":
        raise AssertionError("auditum-py is required by ORAM_REQUIRE_AUDITUM=1 but not importable")
    return None


def _load_external_schema(name: str) -> dict | None:
    """Load an external Auditum v1 JSON Schema file when available."""
    candidates: list[Path] = []
    env_dir = os.environ.get("AUDITUM_SCHEMAS_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / f"{name}.schema.json")
    candidates.append(REPO_ROOT.parent / "auditum-record" / "schemas" / "v1" / f"{name}.schema.json")
    for candidate in candidates:
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    if os.environ.get("ORAM_REQUIRE_AUDITUM") == "1":
        raise AssertionError(f"Auditum {name}.schema.json required by ORAM_REQUIRE_AUDITUM=1 but not found")
    return None


def _assert_valid_layer(layer: dict) -> None:
    auditum = _load_auditum()
    if auditum is None:
        return
    schema_mod = importlib.import_module("auditum.schema")
    manifest_mod = importlib.import_module("auditum.manifest")

    # Validate against bundled schema AND external layer.schema.json when present.
    schema_mod.validate(layer, "layer", auditum.AUDITUM_E_INVALID_LAYER)
    ext_schema = _load_external_schema("layer")
    if ext_schema is not None:
        assert schema_mod.matches(layer, ext_schema, ext_schema.get("$defs", {})), (
            f"External layer.schema.json rejected layer: {layer!r}"
        )

    # Verify JCS parity and portable-text safety across every emitted string.
    assert canonicalize_jcs(layer) == auditum.canonicalize(layer)
    assert sha256_jcs(layer) == auditum.sha256_jcs(layer)
    for text in manifest_mod.strings(layer):
        assert not manifest_mod.unsafe_text(text), f"Portable layer emitted unsafe text: {text!r}"


def _assert_valid_collection(collection: dict) -> None:
    auditum = _load_auditum()
    if auditum is None:
        return
    schema_mod = importlib.import_module("auditum.schema")
    manifest_mod = importlib.import_module("auditum.manifest")

    auditum.validate_collection(collection)
    ext_schema = _load_external_schema("collection")
    if ext_schema is not None:
        assert schema_mod.matches(collection, ext_schema, ext_schema.get("$defs", {})), (
            f"External collection.schema.json rejected collection: {collection!r}"
        )

    assert canonicalize_jcs(collection) == auditum.canonicalize(collection)
    for text in manifest_mod.strings(collection):
        assert not manifest_mod.unsafe_text(text), f"Portable collection emitted unsafe text: {text!r}"


def _sine_stereo(freq_hz: float = 220.0, duration_s: float = 0.5, sample_rate: int = 44100) -> np.ndarray:
    t = np.arange(int(duration_s * sample_rate), dtype=np.float32) / sample_rate
    mono = (0.35 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return np.column_stack([mono, mono])


def _pulse_stereo(duration_s: float = 1.0, sample_rate: int = 44100) -> np.ndarray:
    n = int(duration_s * sample_rate)
    mono = np.zeros(n, dtype=np.float32)
    step = sample_rate // 4  # 4 hits/s (~240 / 120 BPM)
    for idx in range(0, n, step):
        end = min(n, idx + 400)
        env = np.linspace(1.0, 0.0, end - idx, dtype=np.float32)
        t = np.arange(end - idx, dtype=np.float32) / sample_rate
        mono[idx:end] = 0.6 * env * np.sin(2.0 * np.pi * 440.0 * t)
    return np.column_stack([mono, mono])


def _build_rich_session() -> tuple[OramSession, LayerManager, str]:
    secret_prompt = "PRIVATE-PROMPT-SENTINEL dark metallic rain over /Users/alice/secret-studio/notes.txt"
    session = OramSession(
        id="oram_0042",
        scene="nocturne-study /Users/alice/Desktop/private-session",
        created_at=T0,
        sample_rate=44100,
        bpm=120.0,
        mode=Mode.LOOP,
        selected_layer=0,
        archive_folder=Path("/Users/alice/Documents/private_oram/oram_0042"),
        edit_revision=5,
    )
    manager = LayerManager(sample_rate=44100, channels=2)

    # Slot 1: Recorded looper layer with real overdub, loop region, and DSP effect
    l1 = manager.layers[0]
    manager.assign_recording(l1, _pulse_stereo(duration_s=1.0, sample_rate=44100))
    l1_take_before = l1.take_id
    l1_audio_before = l1.audio_id
    l1_version_before = l1.take_version
    manager.overdub(l1, _sine_stereo(freq_hz=880.0, duration_s=0.25, sample_rate=44100))
    l1_audio_after = l1.audio_id
    l1_version_after = l1.take_version
    l1.name = "perc_loop"
    l1.layer_mode = LayerMode.LOOPER
    l1.looper = LooperParams(
        enabled=True,
        sync_to_master=True,
        free_loop=False,
        start_offset=0,
        end_offset=22050,
        fade_in_samples=64,
        fade_out_samples=64,
    )
    l1.effects_applied = ["lowpass", "reverb"]
    l1.filter_type = "lowpass"
    l1.filter_cutoff_hz = 2400.0
    l1.reverb_amount = 0.35

    # Slot 2: Generative render derived from Slot 1 with private prompt and inpaint region
    l2 = manager.layers[1]
    manager.assign_generated_buffer(
        l2,
        _sine_stereo(freq_hz=330.0, duration_s=0.5, sample_rate=44100),
        prompt=secret_prompt,
        provider="local",
        parent=l1,
        route="hybrid",
        engine="stable-audio-3-local",
        model="stable-audio-3",
    )
    l2.name = "synth_echo"
    l2.inpaint_regions = [(1024, 8192)]

    # Slot 3: Forked take from Slot 1 with reverse playback
    l3 = manager.fork_layer(l1)
    assert l3 is not None
    l3.name = "perc_fork_rev"
    l3.parent_layer_id = l1.id
    l3.parent_take_id = l1.take_id
    l3.effects_applied = ["reverse"]
    l3.reverse = True

    session.layers = manager.layers
    session.commands = [
        CommandLogEntry(
            timestamp=T0,
            raw_text="record layer 1 from /Users/alice/mic.wav",
            action_json={"action": "record", "target": 1},
            status="ok",
        ),
        CommandLogEntry(
            timestamp=T1,
            raw_text="overdub layer 1",
            action_json={
                "action": "overdub",
                "target": 1,
                "before_take_id": l1_take_before,
                "after_take_id": l1.take_id,
                "before_audio_id": l1_audio_before,
                "after_audio_id": l1_audio_after,
                "before_version": l1_version_before,
                "after_version": l1_version_after,
            },
            status="ok",
        ),
        CommandLogEntry(
            timestamp=T2,
            raw_text="listen to layer 1 via hybrid",
            action_json={"action": "listen", "target": 1, "route": "hybrid"},
            status="ok",
        ),
        CommandLogEntry(
            timestamp=T3,
            raw_text=f"generate from layer 1: {secret_prompt}",
            action_json={
                "action": "generate_from",
                "target": 2,
                "route": "hybrid",
                "engine": "stable-audio-3-local",
                "prompt": secret_prompt,
            },
            status="ok",
        ),
    ]
    return session, manager, secret_prompt


def test_exports_and_profile_constant():
    assert ORAM_AUDITUM_PROFILE_ID == "org.sonicfieldlabs.oram/1"
    assert AUDITUM_LAYER_SCHEMA == "auditum.layer/1"
    assert AUDITUM_COLLECTION_SCHEMA == "auditum.collection/1"
    for name in (
        "ORAM_AUDITUM_PROFILE_ID",
        "AUDITUM_LAYER_SCHEMA",
        "AUDITUM_COLLECTION_SCHEMA",
        "layer_to_encounter_layer",
        "analysis_to_observation_layer",
        "render_to_derivation_layer",
        "command_to_collection_move",
        "session_to_auditum",
        "export_encounter_bundle",
        "import_auditum_to_layer",
        "prompt_sha256",
    ):
        assert name in oram.__all__
        assert hasattr(oram, name)


def test_standalone_without_auditum_installed():
    session, _manager, secret_prompt = _build_rich_session()
    with patch.dict(
        sys.modules,
        {
            "auditum": None,
            "auditum.schema": None,
            "auditum.errors": None,
            "auditum.manifest": None,
        },
    ):
        exported = session_to_auditum(
            session,
            created_at=T3,
            midi_metrics_by_slot={
                1: [
                    {"type": "note_on", "channel": 1, "note": 60, "velocity": 100},
                    {"type": "cc", "channel": 1, "cc": 74, "value": 80},
                ]
            },
        )
        with pytest.raises(ImportError, match="auditum"):
            export_encounter_bundle(exported["encounters"][0], Path("/tmp/unused"))

    assert exported["profile_id"] == ORAM_AUDITUM_PROFILE_ID
    assert len(exported["encounters"]) == 3
    assert exported["collection"]["collection_kind"] == "session_weave"
    assert exported["collection"]["missing_member_policy"] == "surface_absence"
    serialized = json.dumps(exported)
    assert "PRIVATE-PROMPT-SENTINEL" not in serialized
    assert secret_prompt not in serialized
    assert "/Users/alice" not in serialized


def test_full_session_weave_layers_lineage_midi_and_schema_conformance():
    session, _manager, secret_prompt = _build_rich_session()
    absent_gid = "sha256:" + "9" * 64
    hybrid_report = HybridRoute().listen(session.layers[0].buffer, session.sample_rate)

    exported = session_to_auditum(
        session,
        created_at=T3,
        midi_metrics_by_slot={
            1: {
                "event_count": 14,
                "note_count": 8,
                "cc_count": 6,
                "channels": [1, 2],
                "cc_numbers": [1, 74],
                "clock_bpm": 120.0,
                "velocity_mean": 92.5,
                "backend": "web_midi",
            }
        },
        listening_reports_by_slot={1: hybrid_report},
        orientation_sha256="a" * 64,
        missing_members=[
            {
                "genesis_id": absent_gid,
                "status": "forgotten",
                "absence_reason": "Earlier take pruned under local retention policy.",
                "role": "recorded_take",
            }
        ],
    )

    # Validate every emitted layer in every encounter
    enc_by_slot = {enc["slot"]: enc for enc in exported["encounters"]}
    assert set(enc_by_slot) == {1, 2, 3}
    for enc in exported["encounters"]:
        assert enc["layer_order"][0] == enc["genesis_id"]
        assert enc["head_ids"] == [enc["layer_order"][-1]]
        for lid in enc["layer_order"]:
            layer_doc = enc["layers"][lid]
            assert sha256_jcs(layer_doc) == lid
            _assert_valid_layer(layer_doc)

    # Check Slot 1: encounter -> overdub derivation -> observation (audio + musical + loop + MIDI + route)
    s1 = enc_by_slot[1]
    s1_kinds = [s1["layers"][lid]["kind"] for lid in s1["layer_order"]]
    assert s1_kinds == ["encounter", "derivation", "observation"]
    s1_deriv = s1["layers"][s1["layer_order"][1]]
    assert s1_deriv["operation"] == "overdub"
    assert s1_deriv["reversibility"] == "irreversible"
    assert s1_deriv["new_subject"] is False

    s1_obs = s1["layers"][s1["layer_order"][2]]
    assert s1_obs["claim_permissions"]["heard_allowed"] is False
    assert s1_obs["orientation_sha256"] == "a" * 64
    tier_names = {t["name"] for t in s1_obs["tiers"]}
    assert {"oram.audio_metrics", "oram.musical_features", "oram.loop_telemetry", "oram.midi_telemetry", "oram.listening_route"} <= tier_names
    for tier in s1_obs["tiers"]:
        for event in tier["events"]:
            assert event.get("basis") != "observed"
            if event.get("value_status") in {"unknown", "withheld", "unavailable", "not_applicable"}:
                assert "value" not in event
                assert event.get("absence_reason")

    # Check Slot 2: generative render derivation carries source_genesis_ids + prompt_sha256, zero prompt prose
    s2 = enc_by_slot[2]
    s2_kinds = [s2["layers"][lid]["kind"] for lid in s2["layer_order"]]
    assert s2_kinds == ["encounter", "derivation", "observation"]
    s2_deriv = s2["layers"][s2["layer_order"][1]]
    assert s2_deriv["new_subject"] is True
    assert s2_deriv["reversibility"] == "irreversible"
    assert s2_deriv["source_genesis_ids"] == [s1["genesis_id"]]
    assert s2_deriv["prompt_sha256"] == prompt_sha256(secret_prompt)
    assert s2_deriv["ext"][ORAM_AUDITUM_PROFILE_ID]["prompt_content_included"] is False

    # Check Slot 3: reversible reverse/fork derivation linked to Slot 1
    s3 = enc_by_slot[3]
    s3_deriv = s3["layers"][s3["layer_order"][1]]
    assert s3_deriv["reversibility"] == "reversible"
    assert s3_deriv["source_genesis_ids"] == [s1["genesis_id"]]

    # Check Tier 2 session_weave collection
    collection = exported["collection"]
    _assert_valid_collection(collection)
    assert collection["collection_kind"] == "session_weave"
    assert collection["missing_member_policy"] == "surface_absence"
    assert collection["profiles"] == [ORAM_AUDITUM_PROFILE_ID]
    assert len(collection["members"]) == 4
    absent_members = [m for m in collection["members"] if m["genesis_id"] == absent_gid]
    assert len(absent_members) == 1
    assert absent_members[0]["status"] == "forgotten"
    assert absent_members[0]["absence_reason"]

    # Ties link Slot 1 -> Slot 2 and Slot 1 -> Slot 3
    tie_pairs = {(t["from_genesis_id"], t["to_genesis_id"]) for t in collection["ties"]}
    assert (s1["genesis_id"], s2["genesis_id"]) in tie_pairs
    assert (s1["genesis_id"], s3["genesis_id"]) in tie_pairs

    # Chronological moves reflect recorded actions without leaking prompts or paths
    moves = collection["moves"]
    assert len(moves) == 4
    assert [m["timestamp"] for m in moves] == sorted(m["timestamp"] for m in moves)
    assert [m["role"] for m in moves] == ["sounding", "sounding", "listening", "sounding"]
    assert moves[3]["genesis_id"] == s2["genesis_id"]
    assert moves[3]["layer_id"] == s2["layer_order"][1]
    assert f"prompt_sha256={prompt_sha256(secret_prompt)[:12]}" in moves[3]["summary"]

    # Zero leakage of private prompt, raw text, or local filesystem paths anywhere
    serialized = json.dumps(exported)
    for forbidden in (
        "PRIVATE-PROMPT-SENTINEL",
        secret_prompt,
        "/Users/alice",
        "secret-studio",
        "private_oram",
        "mic.wav",
    ):
        assert forbidden not in serialized


def test_observation_honest_epistemic_typing_on_silence_and_interpretive_opt_in():
    silent_layer = Layer(
        id="layer-001",
        name="quiet",
        slot=0,
        buffer=np.zeros((4410, 2), dtype=np.float32),
        sample_rate=44100,
        channels=2,
        duration_seconds=0.1,
        state=LayerState.ACTIVE,
    )
    enc = layer_to_encounter_layer(silent_layer, created_at=T0)
    _assert_valid_layer(enc)
    gid = sha256_jcs(enc)

    obs = analysis_to_observation_layer(silent_layer, parent_ids=[gid], created_at=T1)
    _assert_valid_layer(obs)
    assert obs["claim_permissions"] == {
        "heard_allowed": False,
        "measured_allowed": True,
        "inferred_allowed": True,
        "interpreted_allowed": False,
        "speculative_allowed": False,
    }
    mf_tier = next(t for t in obs["tiers"] if t["name"] == "oram.musical_features")
    events_by_label = {e["label"]: e for e in mf_tier["events"]}
    for label in ("dominant_pitch_hz", "estimated_bpm", "key_estimate"):
        assert events_by_label[label]["value_status"] == "unknown"
        assert "value" not in events_by_label[label]
        assert events_by_label[label]["absence_reason"]

    # Opt-in interpretive/speculative listening route fields preserve heard_allowed=False
    tone_layer = Layer(
        id="layer-002",
        name="tone",
        slot=1,
        buffer=_sine_stereo(freq_hz=440.0, duration_s=0.5),
        sample_rate=44100,
        channels=2,
        duration_seconds=0.5,
        state=LayerState.ACTIVE,
    )
    report = HybridRoute().listen(tone_layer.buffer, 44100)
    obs_interp = analysis_to_observation_layer(
        tone_layer,
        parent_ids=[gid],
        created_at=T2,
        listening_report=report,
        include_interpretive_route_fields=True,
    )
    _assert_valid_layer(obs_interp)
    assert obs_interp["listener"]["type"] == "model"
    assert obs_interp["claim_permissions"]["heard_allowed"] is False
    assert obs_interp["claim_permissions"]["interpreted_allowed"] is True
    assert obs_interp["claim_permissions"]["speculative_allowed"] is True
    # Ensure slash-spaced descriptors like "atonal / noise-like" were sanitized cleanly
    tech_report = TechnicalRoute().listen(np.random.default_rng(7).uniform(-0.2, 0.2, (8192, 2)).astype(np.float32), 44100)
    obs_noise = analysis_to_observation_layer(tone_layer, parent_ids=[gid], created_at=T2, listening_report=tech_report)
    _assert_valid_layer(obs_noise)


def test_real_saved_session_folder_and_auditum_pack_verify_roundtrip(tmp_path):
    auditum = _load_auditum()
    if auditum is None:
        pytest.skip("Optional auditum package not available in environment")

    session, manager, secret_prompt = _build_rich_session()
    session_dir = tmp_path / "oram_sessions"
    saved_folder = create_session_folder(session, manager, session_dir, session_id="oram_0042")

    manifest_json = json.loads((saved_folder / "session.json").read_text(encoding="utf-8"))
    cmd_entries = read_command_log(saved_folder / "commands.log")

    # 1. Embedded WAV audio + verified media_bindings pack/verify round-trip for Slot 1
    stem1_path = saved_folder / "stems" / "layer_1.wav"
    stem1_bytes = stem1_path.read_bytes()
    stem1_sha = hashlib.sha256(stem1_bytes).hexdigest()

    # 2. External cas:sha256 sidecar media entry for Slot 2 (zero local path leakage)
    stem2_path = saved_folder / "stems" / "layer_2.wav"
    stem2_bytes = stem2_path.read_bytes()
    stem2_sha = hashlib.sha256(stem2_bytes).hexdigest()

    exported = session_to_auditum(
        manifest_json,
        created_at=T3,
        commands=cmd_entries,
        media_entries_by_slot={
            1: {
                "id": "m0",
                "status": "embedded",
                "sha256": stem1_sha,
                "bytes": len(stem1_bytes),
                "mime": "audio/wav",
                "path": f"media/sha256/{stem1_sha}.wav",
            },
            2: {
                "id": "m0",
                "status": "external",
                "sha256": stem2_sha,
                "bytes": len(stem2_bytes),
                "mime": "audio/wav",
                "resolvers": [f"cas:sha256:{stem2_sha}"],
            },
        },
    )
    _assert_valid_collection(exported["collection"])
    enc_by_slot = {enc["slot"]: enc for enc in exported["encounters"]}

    # Pack Slot 1 with embedded STORED 64B-aligned WAV
    out1_dir = tmp_path / "slot1.auditum.d"
    out1_arc = tmp_path / "slot1.auditum"
    res1 = export_encounter_bundle(
        enc_by_slot[1],
        out1_dir,
        pack_archive=out1_arc,
        media_files=[("m0", stem1_path, "wav", "audio/wav")],
    )
    rep1 = auditum.verify(out1_arc, verify_signatures=False)
    assert rep1.ok, f"auditum.verify failed for embedded Slot 1: {rep1}"
    assert res1["genesis_id"] == enc_by_slot[1]["genesis_id"]
    assert res1["head_ids"] == enc_by_slot[1]["head_ids"]
    media_slice = auditum.locate_media_slice(out1_arc, stem1_sha)
    assert media_slice is not None and media_slice.aligned_64 is True
    assert media_slice.data_start % 64 == 0

    # Pack Slot 2 as thin external CAS sidecar (zero audio duplication, zero local paths)
    out2_dir = tmp_path / "slot2.auditum.d"
    out2_arc = tmp_path / "slot2.auditum"
    res2 = export_encounter_bundle(enc_by_slot[2], out2_dir, pack_archive=out2_arc)
    rep2 = auditum.verify(out2_arc, verify_signatures=False)
    assert rep2.ok, f"auditum.verify failed for thin sidecar Slot 2: {rep2}"
    assert rep2.manifest["projection"] == "thin"
    assert res2["genesis_id"] == enc_by_slot[2]["genesis_id"]
    assert auditum.verify_sidecar_media(out2_arc, stem2_path, verify_signatures=False)["ok"] is True

    # Pack Slot 3 as audio-absent metadata record and verify host export authorization
    out3_dir = tmp_path / "slot3.auditum.d"
    out3_arc = tmp_path / "slot3.auditum"
    res3 = export_encounter_bundle(enc_by_slot[3], out3_dir, pack_archive=out3_arc)
    rep3 = auditum.verify(out3_arc, verify_signatures=False)
    assert rep3.ok, f"auditum.verify failed for absent Slot 3: {rep3}"
    assert rep3.manifest["projection"] == "absent"
    assert res3["genesis_id"] == enc_by_slot[3]["genesis_id"]
    assert auditum.authorize_export(
        out3_arc,
        {
            "destination_audience": "public_archive",
            "evaluation_time": "2026-12-28T20:00:00Z",
            "reviewed_profiles": [ORAM_AUDITUM_PROFILE_ID],
            "public_fields_reviewed": True,
        },
        verify_signatures=False,
    ) is True

    # Verify in-encounter conditioning_layer_ids + source_genesis_ids + prompt_sha256 DAG
    cond_layer = Layer(
        id="layer-004",
        name="conditioned_render",
        slot=3,
        source_type=SourceType.GENERATED,
        is_generated=True,
        generation_prompt="conditioned granular shimmer",
        engine_provider="local",
        generation_model="stable-audio-3",
        state=LayerState.ACTIVE,
        buffer=_sine_stereo(freq_hz=261.63, duration_s=0.25),
        duration_seconds=0.25,
    )
    cond_enc = layer_to_encounter_layer(cond_layer, session=session, created_at=T0)
    cond_gid = sha256_jcs(cond_enc)
    cond_obs = analysis_to_observation_layer(cond_layer, parent_ids=[cond_gid], created_at=T1)
    cond_obs_id = sha256_jcs(cond_obs)
    cond_deriv = render_to_derivation_layer(
        cond_layer,
        parent_ids=[cond_obs_id],
        created_at=T2,
        source_genesis_ids=[enc_by_slot[1]["genesis_id"]],
        conditioning_layer_ids=[cond_obs_id],
    )
    cond_deriv_id = sha256_jcs(cond_deriv)
    _assert_valid_layer(cond_deriv)
    assert cond_deriv["conditioning_layer_ids"] == [cond_obs_id]
    assert cond_deriv["source_genesis_ids"] == [enc_by_slot[1]["genesis_id"]]
    assert cond_deriv["prompt_sha256"] == prompt_sha256("conditioned granular shimmer")
    assert "conditioned granular shimmer" not in json.dumps(cond_deriv)
    cond_pkg = {
        "genesis_id": cond_gid,
        "logical_ids": ["urn:sfl:oram:test:conditioned"],
        "media_entries": [],
        "layers": {cond_gid: cond_enc, cond_obs_id: cond_obs, cond_deriv_id: cond_deriv},
        "layer_order": [cond_gid, cond_obs_id, cond_deriv_id],
    }
    cond_arc = tmp_path / "conditioned.auditum"
    export_encounter_bundle(cond_pkg, tmp_path / "conditioned.auditum.d", pack_archive=cond_arc)
    assert auditum.verify(cond_arc, verify_signatures=False).ok

    # Confirm private prompt and local paths never leak into packed archive bytes
    for archive in (out1_arc, out2_arc, out3_arc, cond_arc):
        raw = archive.read_bytes()
        assert b"PRIVATE-PROMPT-SENTINEL" not in raw
        assert secret_prompt.encode("utf-8") not in raw
        assert b"/Users/alice" not in raw
        assert str(saved_folder).encode("utf-8") not in raw


def test_path_redaction_and_fail_closed_validation():
    dirty_layer = Layer(
        id="layer-001",
        name=r"C:\Users\bob\takes\secret.wav file:///tmp/raw.wav",
        slot=0,
        source_type=SourceType.GENERATED,
        is_generated=True,
        generation_prompt="top secret prompt text",
        state=LayerState.ACTIVE,
    )
    enc = layer_to_encounter_layer(
        dirty_layer,
        created_at="2026-12-28T19:00:00+00:00",
        subject="Take from ~/Music/private.wav and http://127.0.0.1:9000/hook",
    )
    _assert_valid_layer(enc)
    enc_text = json.dumps(enc)
    for leaked in (r"C:\Users", "file://", "~/Music", "127.0.0.1", "top secret prompt text"):
        assert leaked not in enc_text
    assert enc["created_at"] == "2026-12-28T19:00:00Z"

    gid = sha256_jcs(enc)
    move = command_to_collection_move(
        {
            "time": "2026-12-28T19:05:00+00:00",
            "raw": "generate /Users/bob/secret.wav sk-1234567890abcdef1234567890",
            "action": {"action": "generate_layer", "prompt": "very private text", "engine": "local-mock"},
            "status": "ok",
        },
        genesis_id=gid,
        move_id="move-0001",
    )
    assert "very private text" not in json.dumps(move)
    assert "/Users/bob" not in json.dumps(move)
    assert "sk-123456" not in json.dumps(move)

    # Empty session fails closed
    empty_session = OramSession(id="empty", scene="empty", created_at=T0)
    with pytest.raises(ValueError, match="zero active layers"):
        session_to_auditum(empty_session)

    # Conflicting prompt_digest vs prompt fails closed
    with pytest.raises(ValueError, match="prompt_digest conflicts"):
        render_to_derivation_layer(
            dirty_layer,
            parent_ids=[gid],
            created_at=T1,
            prompt="actual prompt",
            prompt_digest="0" * 64,
        )

    # time_basis=media_offset_ms requires media_ref
    with pytest.raises(ValueError, match="media_ref"):
        analysis_to_observation_layer(dirty_layer, parent_ids=[gid], created_at=T1, time_basis="media_offset_ms")

    # context_policy semantic checks
    with pytest.raises(ValueError, match="independent"):
        analysis_to_observation_layer(
            dirty_layer,
            parent_ids=[gid],
            created_at=T1,
            context_policy="independent",
            context_layer_ids=[gid],
        )
    with pytest.raises(ValueError, match="informed"):
        analysis_to_observation_layer(
            dirty_layer,
            parent_ids=[gid],
            created_at=T1,
            context_policy="informed",
            context_layer_ids=[],
        )

    # Invalid reversibility / empty parent_ids / bad timestamp
    with pytest.raises(ValueError, match="reversibility"):
        render_to_derivation_layer(dirty_layer, parent_ids=[gid], created_at=T1, reversibility="magic")
    with pytest.raises(ValueError, match="parent_ids"):
        render_to_derivation_layer(dirty_layer, parent_ids=[], created_at=T1)
    with pytest.raises(ValueError, match="timestamp|created_at"):
        layer_to_encounter_layer(dirty_layer, created_at="not-a-date")


def test_prompt_credential_command_and_onset_grid_safety_gate():
    prompt_text = "whispered copper wire resonance over wet slate"
    gen_layer = Layer(
        id="layer-001",
        name=f"take password=hunter2 {prompt_text}",
        slot=0,
        source_type=SourceType.GENERATED,
        is_generated=True,
        generation_prompt=prompt_text,
        buffer=_sine_stereo(freq_hz=220.0, duration_s=0.25),
        duration_seconds=0.25,
        state=LayerState.ACTIVE,
    )
    session = OramSession(
        id="oram_sec",
        scene="studio password=supersecret bare_password= passwd=abc ghp_1234567890abcdefghijkl https://alice:pass123@example.org/x",
        created_at=T0,
        sample_rate=44100,
    )
    session.layers[0] = gen_layer

    # Repeated prompt prose in derivation note + credential markers must be scrubbed
    enc = layer_to_encounter_layer(
        gen_layer,
        session=session,
        created_at=T0,
        subject=f"Encounter repeating {prompt_text} and authorization: Bearer abcdef123456",
    )
    _assert_valid_layer(enc)
    gid = sha256_jcs(enc)

    deriv = render_to_derivation_layer(
        gen_layer,
        parent_ids=[gid],
        created_at=T1,
        note=(
            "Rendered from   whispered   COPPER wire resonance over wet slate "
            "with password=topsecret and -----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----"
        ),
    )
    _assert_valid_layer(deriv)
    assert deriv["prompt_sha256"] == prompt_sha256(prompt_text)

    combined_text = json.dumps({"enc": enc, "deriv": deriv})
    for forbidden in (
        "whispered",
        "copper wire resonance",
        "password=",
        "hunter2",
        "supersecret",
        "topsecret",
        "passwd=abc",
        "ghp_1234567890",
        "alice:pass123",
        "abcdef123456",
        "BEGIN PRIVATE KEY",
    ):
        assert forbidden.lower() not in combined_text.lower()

    # Private command text stuffed into action fields must not survive into moves[]
    move = command_to_collection_move(
        {
            "time": "2026-12-28T19:05:00Z",
            "raw": "private spoken text",
            "action": {
                "action": "custom private verb password=123",
                "target": "my private target phrase",
                "effect": "secret custom effect",
                "route": "private route text",
                "engine": "private engine prompt",
                "provider": "private provider note",
                "mode": "private mode text",
                "prompt": prompt_text,
            },
            "status": "private custom status string",
        },
        genesis_id=gid,
        move_id="move-0001",
    )
    move_text = json.dumps(move)
    assert move["role"] == "decision"
    assert move["decision_outcome"] == "recorded"
    assert move["summary"].startswith("action=unknown")
    for leaked in (
        "private",
        "secret",
        "password=123",
        "whispered",
        "copper wire",
    ):
        assert leaked not in move_text.lower()

    # onset_grid rejects filesystem paths and arbitrary prose, accepts rhythmic tokens and timestamps
    with pytest.raises(ValueError, match="onset_grid"):
        analysis_to_observation_layer(
            gen_layer,
            parent_ids=[gid],
            created_at=T1,
            musical_features={"onset_grid": "/Users/alice/private/take.wav"},
        )
    with pytest.raises(ValueError, match="onset_grid"):
        analysis_to_observation_layer(
            gen_layer,
            parent_ids=[gid],
            created_at=T1,
            musical_features={"onset_grid": "arbitrary prose"},
        )
    with pytest.raises(ValueError, match="onset_grid"):
        analysis_to_observation_layer(
            gen_layer,
            parent_ids=[gid],
            created_at=T1,
            musical_features={"onset_grid": [-0.5, 1.0]},
        )

    obs_grid = analysis_to_observation_layer(
        gen_layer,
        parent_ids=[gid],
        created_at=T1,
        musical_features={"onset_grid": "x..x..x."},
    )
    _assert_valid_layer(obs_grid)
    mf_events = {
        ev["label"]: ev
        for t in obs_grid["tiers"]
        if t["name"] == "oram.musical_features"
        for ev in t["events"]
    }
    assert mf_events["onset_grid"]["value"] == "x..x..x."
    assert mf_events["onset_grid"]["unit"] == "grid_8"

    obs_stamps = analysis_to_observation_layer(
        gen_layer,
        parent_ids=[gid],
        created_at=T1,
        musical_features={"onset_grid": [0.0, 0.25, 0.5]},
    )
    _assert_valid_layer(obs_stamps)
    mf_stamp_events = {
        ev["label"]: ev
        for t in obs_stamps["tiers"]
        if t["name"] == "oram.musical_features"
        for ev in t["events"]
    }
    assert mf_stamp_events["onset_grid"]["value"] == [0, 0.25, 0.5]
    assert mf_stamp_events["onset_grid"]["unit"] == "s"


def test_failed_and_rejected_overdub_commands_do_not_create_derivations():
    session = OramSession(id="oram_overdub_guard", scene="guard", created_at=T0, sample_rate=44100)
    manager = LayerManager(sample_rate=44100, channels=2)
    manager.assign_recording(manager.layers[0], _sine_stereo(freq_hz=220.0, duration_s=0.25))
    manager.assign_recording(manager.layers[1], _sine_stereo(freq_hz=330.0, duration_s=0.25))
    session.layers = manager.layers

    # Slot 1 receives only error/rejected/cancelled/queued/unchanged/noop overdub attempts (never mutated);
    # Slot 2 receives a real completed overdub retaining take_id while changing audio_id and take_version
    s2_take_before = manager.layers[1].take_id
    s2_audio_before = manager.layers[1].audio_id
    s2_ver_before = manager.layers[1].take_version
    manager.overdub(manager.layers[1], _sine_stereo(freq_hz=660.0, duration_s=0.25))
    commands = [
        CommandLogEntry(timestamp=T0, raw_text="overdub 1", action_json={"action": "overdub", "target": 1}, status="error"),
        CommandLogEntry(timestamp=T1, raw_text="overdub 1", action_json={"action": "overdub", "target": 1}, status="rejected"),
        {"time": "2026-12-28T19:00:15Z", "action": {"action": "record", "target": 1, "overdub": True}, "status": "ok", "ok": False},
        {"time": "2026-12-28T19:00:18Z", "action": {"action": "overdub", "target": 1}, "outcome": "cancelled"},
        {"time": "2026-12-28T19:00:19Z", "action": {"action": "overdub", "target": 1}, "status": "ok", "outcome": "queued"},
        {"time": "2026-12-28T19:00:20Z", "action": {"action": "overdub", "target": 1}, "status": "ok", "outcome": "unchanged", "changed": []},
        {"time": "2026-12-28T19:00:21Z", "action": {"action": "overdub", "target": 1}, "status": "noop"},
        {"time": "2026-12-28T19:00:22Z", "action": {"action": "overdub", "target": 1}, "status": "pending"},
        {"time": "2026-12-28T19:00:23Z", "action": {"action": "overdub", "target": 1}, "status": "skipped"},
        CommandLogEntry(timestamp=T1 + timedelta(seconds=12), raw_text="overdub 1", action_json={"action": "overdub", "target": 1}, status="ok", message="overdubbing layer 1"),
        CommandLogEntry(
            timestamp=T2,
            raw_text="overdub 2",
            action_json={
                "action": "overdub",
                "target": 2,
                "before_take_id": s2_take_before,
                "after_take_id": manager.layers[1].take_id,
                "before_audio_id": s2_audio_before,
                "after_audio_id": manager.layers[1].audio_id,
                "before_version": s2_ver_before,
                "after_version": manager.layers[1].take_version,
            },
            status="ok",
        ),
    ]
    exported = session_to_auditum(session, created_at=T3, commands=commands)
    _assert_valid_collection(exported["collection"])

    enc_by_slot = {e["slot"]: e for e in exported["encounters"]}
    s1_kinds = [enc_by_slot[1]["layers"][lid]["kind"] for lid in enc_by_slot[1]["layer_order"]]
    s2_kinds = [enc_by_slot[2]["layers"][lid]["kind"] for lid in enc_by_slot[2]["layer_order"]]

    assert s1_kinds == ["encounter", "observation"]
    assert s2_kinds == ["encounter", "derivation", "observation"]
    assert enc_by_slot[2]["layers"][enc_by_slot[2]["layer_order"][1]]["operation"] == "overdub"

    # Unapplied attempts remain honestly represented in moves[] without derivation layer_ids
    moves = exported["collection"]["moves"]
    assert [m["decision_outcome"] for m in moves] == [
        "failed",
        "rejected",
        "failed",
        "cancelled",
        "queued",
        "unchanged",
        "noop",
        "pending",
        "skipped",
        "queued",
        "accepted",
    ]
    for non_applied_move in moves[:10]:
        assert non_applied_move["genesis_id"] == enc_by_slot[1]["genesis_id"]
        assert "layer_id" not in non_applied_move
    assert moves[10]["layer_id"] == enc_by_slot[2]["layer_order"][1]

    # Even a plain status="ok" overdub on an unchanged live layer (take_version==1) must not assert a derivation
    unchanged_session = OramSession(id="oram_unchanged_overdub", scene="unchanged", created_at=T0, sample_rate=44100)
    unchanged_mgr = LayerManager(sample_rate=44100, channels=2)
    unchanged_mgr.assign_recording(unchanged_mgr.layers[0], _sine_stereo(freq_hz=220.0, duration_s=0.25))
    unchanged_session.layers = unchanged_mgr.layers
    unchanged_export = session_to_auditum(
        unchanged_session,
        created_at=T1,
        commands=[
            CommandLogEntry(timestamp=T0, raw_text="overdub 1", action_json={"action": "overdub", "target": 1}, status="ok")
        ],
    )
    unchanged_enc = unchanged_export["encounters"][0]
    assert [unchanged_enc["layers"][lid]["kind"] for lid in unchanged_enc["layer_order"]] == ["encounter", "observation"]


def test_conflicting_duplicate_genesis_id_in_missing_members_fails_closed():
    session = OramSession(id="oram_conflict", scene="conflict", created_at=T0, sample_rate=44100)
    manager = LayerManager(sample_rate=44100, channels=2)
    manager.assign_recording(manager.layers[0], _sine_stereo(freq_hz=220.0, duration_s=0.25))
    session.layers = manager.layers

    baseline = session_to_auditum(session, created_at=T1)
    present_gid = baseline["encounters"][0]["genesis_id"]
    other_gid = "sha256:" + "8" * 64

    # Present member also declared withheld/forgotten/unavailable must fail closed
    for status in ("withheld", "forgotten", "unavailable"):
        with pytest.raises(ValueError, match="conflicting declaration"):
            session_to_auditum(
                session,
                created_at=T1,
                missing_members=[
                    {
                        "genesis_id": present_gid,
                        "status": status,
                        "absence_reason": f"Conflicting {status} declaration.",
                    }
                ],
            )

    # Conflicting status between two missing_members entries for the same genesis_id fails closed
    with pytest.raises(ValueError, match="conflicting declaration"):
        session_to_auditum(
            session,
            created_at=T1,
            missing_members=[
                {"genesis_id": other_gid, "status": "withheld", "absence_reason": "Policy hold."},
                {"genesis_id": other_gid, "status": "forgotten", "absence_reason": "Policy hold."},
            ],
        )

    # Conflicting absence_reason for the same genesis_id fails closed
    with pytest.raises(ValueError, match="conflicting declaration"):
        session_to_auditum(
            session,
            created_at=T1,
            missing_members=[
                {"genesis_id": other_gid, "status": "withheld", "absence_reason": "Reason A."},
                {"genesis_id": other_gid, "status": "withheld", "absence_reason": "Reason B."},
            ],
        )

    # Identical absent duplicate deduplicates cleanly
    deduped = session_to_auditum(
        session,
        created_at=T1,
        missing_members=[
            {"genesis_id": other_gid, "status": "withheld", "absence_reason": "Policy hold."},
            {"genesis_id": other_gid, "status": "withheld", "absence_reason": "Policy hold."},
        ],
    )
    _assert_valid_collection(deduped["collection"])
    assert len([m for m in deduped["collection"]["members"] if m["genesis_id"] == other_gid]) == 1


def test_metadata_only_saved_layer_does_not_fabricate_verified_rendition_or_known_playback():
    stem_sha = "b" * 64
    minimal_saved_layer = {
        "id": 1,
        "layer_id": "layer-001",
        "frames": 44100,
        "sha256": stem_sha,
    }
    minimal_session = {
        "schema_version": "3.0",
        "session": "oram_meta_only",
        "scene": "metadata-only",
        "date": "2026-12-28T19:00:00Z",
        "sample_rate": 44100,
        "layers": [minimal_saved_layer],
    }

    exported = session_to_auditum(minimal_session, created_at=T1)
    _assert_valid_collection(exported["collection"])
    enc_pkg = exported["encounters"][0]
    enc = enc_pkg["layers"][enc_pkg["layer_order"][0]]
    obs = enc_pkg["layers"][enc_pkg["layer_order"][1]]
    _assert_valid_layer(enc)
    _assert_valid_layer(obs)

    # Stem digest stays strictly in ext provenance; no fabricated waveform input_rendition or binding_basis="verified"
    assert enc["ext"][ORAM_AUDITUM_PROFILE_ID]["stem_sha256"] == stem_sha
    assert obs["ext"][ORAM_AUDITUM_PROFILE_ID]["stem_sha256"] == stem_sha
    assert obs["ext"][ORAM_AUDITUM_PROFILE_ID]["audio_processed"] is False
    assert "input_rendition" not in obs
    assert obs["target_kind"] == "representation"
    assert obs["apparatus"]["runtime_backend"] == "metadata-telemetry"

    # Missing playback/looper fields MUST NOT be emitted as value_status="known"
    loop_tier = next(t for t in obs["tiers"] if t["name"] == "oram.loop_telemetry")
    by_label = {ev["label"]: ev for ev in loop_tier["events"]}
    for missing_label in (
        "layer_mode",
        "loop_enabled",
        "loop_start_offset",
        "loop_end_offset",
        "loop_span_frames",
        "speed",
        "reverse",
        "pitch_semitones",
        "volume",
        "pan",
        "inpaint_region_count",
    ):
        ev = by_label[missing_label]
        assert ev["value_status"] == "unavailable", f"{missing_label} fabricated as {ev}"
        assert ev["basis"] == "undetermined"
        assert "value" not in ev
        assert "unit" not in ev
        assert ev["absence_reason"]


def test_moves_sorted_chronologically_by_utc_nanoseconds():
    session = OramSession(id="oram_ts_sort", scene="timing", created_at=T0, sample_rate=44100)
    manager = LayerManager(sample_rate=44100, channels=2)
    manager.assign_recording(manager.layers[0], _sine_stereo(freq_hz=220.0, duration_s=0.25))
    session.layers = manager.layers

    # Deliberately out of chronological order; lexical sort would misplace .5Z before Z
    commands = [
        {"time": "2026-12-28T19:00:00.5Z", "action": {"action": "listen", "target": 1}, "status": "ok"},
        {"time": "2026-12-28T19:00:00.500000001Z", "action": {"action": "save_session"}, "status": "ok"},
        {"time": "2026-12-28T19:00:00Z", "action": {"action": "record", "target": 1}, "status": "ok"},
        {"time": "2026-12-28T19:00:00.05Z", "action": {"action": "mute_layer", "target": 1}, "status": "ok"},
        {"time": "2026-12-28T19:00:00Z", "action": {"action": "solo_layer", "target": 1}, "status": "ok"},
    ]
    exported = session_to_auditum(session, created_at=T1, commands=commands)
    _assert_valid_collection(exported["collection"])

    moves = exported["collection"]["moves"]
    assert [m["timestamp"] for m in moves] == [
        "2026-12-28T19:00:00Z",
        "2026-12-28T19:00:00Z",
        "2026-12-28T19:00:00.05Z",
        "2026-12-28T19:00:00.5Z",
        "2026-12-28T19:00:00.500000001Z",
    ]
    # Equal timestamps preserve original input order (record before solo_layer)
    assert "action=record" in moves[0]["summary"]
    assert "action=solo_layer" in moves[1]["summary"]
    assert "action=mute_layer" in moves[2]["summary"]
    assert "action=listen" in moves[3]["summary"]
    assert "action=save_session" in moves[4]["summary"]


def test_standalone_enforces_schema_byte_length_and_string_bounds():
    layer_dict = {
        "id": 1,
        "layer_id": "layer-001",
        "layer_mode": "looper",
        "source_type": "recorded",
        "frames": 1000,
    }
    with patch.dict(
        sys.modules,
        {"auditum": None, "auditum.schema": None, "auditum.errors": None, "auditum.manifest": None},
    ):
        # media_byte_length above IEEE-754 safe integer maximum (9007199254740991) fails closed
        with pytest.raises(ValueError, match="media_byte_length"):
            layer_to_encounter_layer(
                layer_dict,
                created_at=T0,
                media_ref="m0",
                media_sha256="c" * 64,
                media_byte_length=9007199254740992,
                media_mime_type="audio/wav",
            )
        with pytest.raises(ValueError, match="media_byte_length"):
            layer_to_encounter_layer(
                layer_dict,
                created_at=T0,
                media_ref="m0",
                media_sha256="c" * 64,
                media_byte_length=-1,
                media_mime_type="audio/wav",
            )

        # Oversized capture notes are bounded to <= 2048 chars even without auditum installed
        enc = layer_to_encounter_layer(
            layer_dict,
            created_at=T0,
            capture_notes="x" * 3500,
            media_ref="m0",
            media_sha256="c" * 64,
            media_byte_length=9007199254740991,
            media_mime_type="audio/wav",
        )
    assert len(enc["capture_apparatus"]["notes"]) <= 2048
    assert enc["media_bindings"][0]["byte_length"] == 9007199254740991
    _assert_valid_layer(enc)


def test_quoted_credentials_short_prompts_and_media_entries_safety_gate():
    short_prompt = "fog"
    gen_layer = Layer(
        id="layer-001",
        name="study",
        slot=0,
        source_type=SourceType.GENERATED,
        is_generated=True,
        generation_prompt=short_prompt,
        buffer=_sine_stereo(freq_hz=220.0, duration_s=0.25),
        duration_seconds=0.25,
        state=LayerState.ACTIVE,
    )
    session = OramSession(
        id="oram_quoted_sec",
        scene='session with password="TestMarker" and token=\'SingleQuotedSecret\' and fog',
        created_at=T0,
        sample_rate=44100,
    )
    session.layers[0] = gen_layer

    enc = layer_to_encounter_layer(gen_layer, session=session, created_at=T0)
    _assert_valid_layer(enc)
    gid = sha256_jcs(enc)

    deriv = render_to_derivation_layer(
        gen_layer,
        parent_ids=[gid],
        created_at=T1,
        note='Rendered fog texture with password="TestMarker" and authorization: Bearer "QuotedBearer123"',
    )
    _assert_valid_layer(deriv)
    assert deriv["prompt_sha256"] == prompt_sha256(short_prompt)

    # Withheld media_entries are also scrubbed and safety-gated
    exported = session_to_auditum(
        session,
        created_at=T1,
        media_entries_by_slot={
            1: {
                "id": "m0",
                "status": "withheld",
                "absence_kind": "refused",
                "attributed_to": "oram-policy",
                "note": 'Withheld fog recording with password="TestMarker" at /Users/alice/private.wav',
            }
        },
    )
    _assert_valid_collection(exported["collection"])
    serialized = json.dumps({"enc": enc, "deriv": deriv, "exported": exported})
    for leaked in (
        "TestMarker",
        "SingleQuotedSecret",
        "QuotedBearer123",
        "password=",
        "/Users/alice",
    ):
        assert leaked not in serialized
    assert " fog " not in f" {deriv['note'].lower()} "
    assert " fog " not in f" {exported['encounters'][0]['media_entries'][0]['note'].lower()} "


def test_missing_members_compares_raw_absence_reasons_before_sanitization():
    session = OramSession(id="oram_raw_conflict", scene="conflict", created_at=T0, sample_rate=44100)
    manager = LayerManager(sample_rate=44100, channels=2)
    manager.assign_recording(manager.layers[0], _sine_stereo(freq_hz=220.0, duration_s=0.25))
    session.layers = manager.layers

    dup_gid = "sha256:" + "7" * 64
    # Raw reasons "policy X:Y" and "policy X_Y" would sanitize identically, so raw comparison must reject them
    with pytest.raises(ValueError, match="conflicting declaration"):
        session_to_auditum(
            session,
            created_at=T1,
            missing_members=[
                {"genesis_id": dup_gid, "status": "withheld", "absence_reason": "policy X:Y"},
                {"genesis_id": dup_gid, "status": "withheld", "absence_reason": "policy X_Y"},
            ],
        )


def test_empty_listening_report_and_partial_loop_endpoints_stay_honest():
    minimal_saved_layer = {
        "id": 1,
        "layer_id": "layer-001",
        "frames": 44100,
        "sha256": "d" * 64,
        "looper": {"start_offset": 0},  # end_offset intentionally missing
    }
    enc = layer_to_encounter_layer(minimal_saved_layer, created_at=T0)
    gid = sha256_jcs(enc)

    # Empty default ListeningReport() must NOT trigger waveform input_rendition
    obs = analysis_to_observation_layer(
        minimal_saved_layer,
        parent_ids=[gid],
        created_at=T1,
        listening_report=ListeningReport(),
    )
    _assert_valid_layer(obs)
    assert obs["ext"][ORAM_AUDITUM_PROFILE_ID]["audio_processed"] is False
    assert "input_rendition" not in obs
    assert obs["target_kind"] == "representation"
    assert obs["apparatus"]["runtime_backend"] == "metadata-telemetry"

    # Missing end_offset means loop_span_frames MUST be unavailable (never "known")
    loop_tier = next(t for t in obs["tiers"] if t["name"] == "oram.loop_telemetry")
    by_label = {ev["label"]: ev for ev in loop_tier["events"]}
    assert by_label["loop_start_offset"]["value_status"] == "known"
    assert by_label["loop_end_offset"]["value_status"] == "unavailable"
    assert by_label["loop_span_frames"]["value_status"] == "unavailable"
    assert "value" not in by_label["loop_span_frames"]
    assert "loop_span_ms" not in by_label


def test_offset_timestamps_preserve_full_nanosecond_ordering():
    session = OramSession(id="oram_ns_offset", scene="nanoseconds", created_at=T0, sample_rate=44100)
    manager = LayerManager(sample_rate=44100, channels=2)
    manager.assign_recording(manager.layers[0], _sine_stereo(freq_hz=220.0, duration_s=0.25))
    session.layers = manager.layers

    # .000000009+00:00 and .000000005-05:00 must retain exact nanoseconds and sort AFTER .000000001Z
    commands = [
        {"time": "2026-12-28T19:00:00.000000009+00:00", "action": {"action": "save_session"}, "status": "ok"},
        {"time": "2026-12-28T19:00:00.000000001Z", "action": {"action": "record", "target": 1}, "status": "ok"},
        {"time": "2026-12-28T14:00:00.000000005-05:00", "action": {"action": "listen", "target": 1}, "status": "ok"},
    ]
    exported = session_to_auditum(session, created_at=T1, commands=commands)
    _assert_valid_collection(exported["collection"])

    moves = exported["collection"]["moves"]
    assert [m["timestamp"] for m in moves] == [
        "2026-12-28T19:00:00.000000001Z",
        "2026-12-28T19:00:00.000000005Z",
        "2026-12-28T19:00:00.000000009Z",
    ]
    assert "action=record" in moves[0]["summary"]
    assert "action=listen" in moves[1]["summary"]
    assert "action=save_session" in moves[2]["summary"]


def test_standalone_validates_media_entries_schema_bounds():
    session = OramSession(id="oram_media_bounds", scene="bounds", created_at=T0, sample_rate=44100)
    manager = LayerManager(sample_rate=44100, channels=2)
    manager.assign_recording(manager.layers[0], _sine_stereo(freq_hz=220.0, duration_s=0.25))
    session.layers = manager.layers

    with patch.dict(
        sys.modules,
        {"auditum": None, "auditum.schema": None, "auditum.errors": None, "auditum.manifest": None},
    ):
        # Absent media descriptor with bytes > 9007199254740991 fails closed in standalone mode
        with pytest.raises(ValueError, match="media.bytes"):
            session_to_auditum(
                session,
                created_at=T1,
                media_entries_by_slot={
                    1: {
                        "id": "m0",
                        "status": "absent",
                        "absence_kind": "not_retained",
                        "attributed_to": "oram-policy",
                        "bytes": 9007199254740992,
                    }
                },
            )

        # External media descriptor with oversized mime (> 255 chars) fails closed in standalone mode
        with pytest.raises(ValueError, match="media.mime"):
            session_to_auditum(
                session,
                created_at=T1,
                media_entries_by_slot={
                    1: {
                        "id": "m0",
                        "status": "external",
                        "sha256": "e" * 64,
                        "bytes": 1024,
                        "mime": "audio/" + ("x" * 255),
                        "resolvers": [f"cas:sha256:{'e' * 64}"],
                    }
                },
            )

        # Unexpected 'url' key on restricted and non-restricted media descriptors fails closed
        with pytest.raises(ValueError, match="unsupported keys"):
            session_to_auditum(
                session,
                created_at=T1,
                media_entries_by_slot={
                    1: {
                        "id": "m0",
                        "status": "withheld",
                        "absence_kind": "refused",
                        "attributed_to": "oram-policy",
                        "url": "https://example.org/leaked.wav",
                    }
                },
            )
        with pytest.raises(ValueError, match="restricted descriptor"):
            session_to_auditum(
                session,
                created_at=T1,
                media_entries_by_slot={
                    1: {
                        "id": "m0",
                        "status": "absent",
                        "absence_kind": "not_retained",
                        "attributed_to": "oram-policy",
                        "ext": {"org.sonicfieldlabs.oram/1": {"note": "url"}},
                    }
                },
            )

        # Embedded path with invalid extension (uppercase, multi-dot, or > 16 chars) fails closed
        for bad_path in (
            f"media/sha256/{'e' * 64}.WAV",
            f"media/sha256/{'e' * 64}.wav.bak",
            f"media/sha256/{'e' * 64}.{'a' * 17}",
        ):
            with pytest.raises(ValueError, match="media.path"):
                session_to_auditum(
                    session,
                    created_at=T1,
                    media_entries_by_slot={
                        1: {
                            "id": "m0",
                            "status": "embedded",
                            "sha256": "e" * 64,
                            "bytes": 1024,
                            "mime": "audio/wav",
                            "path": bad_path,
                        }
                    },
                )

        # Tiny sample_rate_hz=1e-7 that would round to 0 fails closed
        with pytest.raises(ValueError, match="sample_rate_hz"):
            session_to_auditum(
                session,
                created_at=T1,
                media_entries_by_slot={
                    1: {
                        "id": "m0",
                        "status": "external",
                        "sha256": "e" * 64,
                        "bytes": 1024,
                        "mime": "audio/wav",
                        "sample_rate_hz": 1e-7,
                        "resolvers": [f"cas:sha256:{'e' * 64}"],
                    }
                },
            )


def test_short_cjk_prompt_redacted_across_all_media_descriptor_statuses():
    cjk_prompt = "雨音"
    gen_layer = Layer(
        id="layer-001",
        name="study",
        slot=0,
        source_type=SourceType.GENERATED,
        is_generated=True,
        generation_prompt=cjk_prompt,
        buffer=_sine_stereo(freq_hz=220.0, duration_s=0.25),
        duration_seconds=0.25,
        state=LayerState.ACTIVE,
    )
    session = OramSession(id="oram_cjk", scene="night 雨音 study", created_at=T0, sample_rate=44100)
    session.layers[0] = gen_layer

    media_cases = [
        {
            "id": "m0",
            "status": "withheld",
            "absence_kind": "refused",
            "attributed_to": "oram-policy",
            "note": "保留メモ: 雨音テスト",
        },
        {
            "id": "m0",
            "status": "external",
            "sha256": "f" * 64,
            "bytes": 2048,
            "mime": "audio/wav",
            "resolvers": [f"cas:sha256:{'f' * 64}"],
            "note": "External stem for 雨音 session",
        },
        {
            "id": "m0",
            "status": "absent",
            "absence_kind": "not_retained",
            "attributed_to": "oram-policy",
            "note": "Discarded 雨音 buffer",
        },
    ]
    for media_entry in media_cases:
        exported = session_to_auditum(session, created_at=T1, media_entries_by_slot={1: media_entry})
        _assert_valid_collection(exported["collection"])
        assert cjk_prompt not in json.dumps(exported, ensure_ascii=False)
        assert "[redacted-prompt]" in exported["encounters"][0]["media_entries"][0]["note"]


def test_nested_action_outcomes_two_recordings_without_overdub_and_same_take_overdub():
    # 1. Nested action.outcome (queued/unchanged) and two ordinary recordings (take_version==2)
    #    must NOT produce an overdub derivation without explicit overdub transition evidence.
    session = OramSession(id="oram_nested_overdub", scene="nested", created_at=T0, sample_rate=44100)
    mgr = LayerManager(sample_rate=44100, channels=2)
    mgr.assign_recording(mgr.layers[0], _sine_stereo(freq_hz=220.0, duration_s=0.25))
    mgr.assign_recording(mgr.layers[0], _sine_stereo(freq_hz=330.0, duration_s=0.25))
    assert mgr.layers[0].take_version == 2
    session.layers = mgr.layers

    nested_cmds = [
        {"time": "2026-12-28T19:00:01Z", "action": {"action": "overdub", "target": 1, "outcome": "queued"}, "status": "ok"},
        {"time": "2026-12-28T19:00:02Z", "action": {"action": "overdub", "target": 1, "outcome": "unchanged"}, "status": "ok"},
        {"time": "2026-12-28T19:00:03Z", "action": {"action": "overdub", "target": 1}, "response": {"outcome": "queued"}, "status": "ok"},
        {"time": "2026-12-28T19:00:04Z", "action": {"action": "overdub", "target": 1}, "status": "ok"},
    ]
    exported_none = session_to_auditum(session, created_at=T1, commands=nested_cmds)
    _assert_valid_collection(exported_none["collection"])
    enc0 = exported_none["encounters"][0]
    assert [enc0["layers"][lid]["kind"] for lid in enc0["layer_order"]] == ["encounter", "observation"]
    assert [m["decision_outcome"] for m in exported_none["collection"]["moves"]] == [
        "queued",
        "unchanged",
        "queued",
        "accepted",
    ]

    # 2. Real overdub keeping identical take_id while changing audio_id/audio_sha256/samples/version IS accepted.
    take_id_same = mgr.layers[0].take_id
    audio_before = mgr.layers[0].audio_id
    ver_before = mgr.layers[0].take_version
    mgr.overdub(mgr.layers[0], _sine_stereo(freq_hz=440.0, duration_s=0.25))
    assert mgr.layers[0].take_id == take_id_same
    assert mgr.layers[0].audio_id != audio_before
    assert mgr.layers[0].take_version == ver_before + 1

    real_overdub_cmd = [
        {
            "time": "2026-12-28T19:00:05Z",
            "action": {"action": "overdub", "target": 1},
            "status": "ok",
            "result": {
                "before": {
                    "take_id": take_id_same,
                    "audio_id": audio_before,
                    "audio_sha256": "1" * 64,
                    "samples": 11025,
                    "version": ver_before,
                },
                "after": {
                    "take_id": take_id_same,
                    "audio_id": mgr.layers[0].audio_id,
                    "audio_sha256": "2" * 64,
                    "samples": 11025,
                    "version": mgr.layers[0].take_version,
                },
            },
        }
    ]
    exported_real = session_to_auditum(session, created_at=T1, commands=real_overdub_cmd)
    _assert_valid_collection(exported_real["collection"])
    enc_real = exported_real["encounters"][0]
    assert [enc_real["layers"][lid]["kind"] for lid in enc_real["layer_order"]] == [
        "encounter",
        "derivation",
        "observation",
    ]
    assert enc_real["layers"][enc_real["layer_order"][1]]["operation"] == "overdub"


def test_auditum_provenance_preserved_past_2000_routed_commands():
    """Routing >2,000 selections must never truncate earlier record/overdub provenance."""
    from oram.audio.engine import MockAudioEngine
    from oram.command.router import ActionRouter
    from oram.command.schemas import SelectLayerAction

    session, manager, secret_prompt = _build_rich_session()
    engine = MockAudioEngine(session=session, layer_manager=manager, sample_rate=session.sample_rate)
    router = ActionRouter(session=session, layer_manager=manager, engine=engine)
    try:
        for i in range(2010):
            res = router.route(SelectLayerAction(target=(i % 4) + 1), raw_text=f"select {(i % 4) + 1}")
            assert res.status == "ok"

        assert len(session.commands) == 4 + 2010

        exported = session_to_auditum(session, created_at=T3)
        _assert_valid_collection(exported["collection"])
        enc_by_slot = {enc["slot"]: enc for enc in exported["encounters"]}

        # Overdub provenance on slot 1 must remain 'overdub' (never degraded to 'dsp_transform')
        s1 = enc_by_slot[1]
        s1_deriv = s1["layers"][s1["layer_order"][1]]
        assert s1_deriv["operation"] == "overdub"
        assert s1_deriv["reversibility"] == "irreversible"

        # All original 4 moves + all 2010 routed selections are preserved chronologically
        moves = exported["collection"]["moves"]
        assert len(moves) == 4 + 2010
        assert [m["role"] for m in moves[:4]] == ["sounding", "sounding", "listening", "sounding"]
        s2 = enc_by_slot[2]
        assert moves[3]["genesis_id"] == s2["genesis_id"]
        assert f"prompt_sha256={prompt_sha256(secret_prompt)[:12]}" in moves[3]["summary"]
    finally:
        for worker in router._dsp_workers:
            worker.shutdown(wait=False, cancel_futures=True)


def _build_upstream_germ_decoded_bundle(
    *,
    wav_sha: str,
    wav_bytes_len: int,
    orientation_sha: str,
    with_media_release: bool = True,
    revoked_release: bool = False,
) -> dict:
    """Construct a schema-valid GERM-like decoded Auditum bundle dict with disclosure + optional release."""
    encounter = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "encounter",
        "parent_ids": [],
        "created_at": "2026-12-28T18:00:00Z",
        "subject": "GERM metallic resonance sketch",
        "media_refs": ["m0"],
        "media_bindings": [
            {
                "media_id": "m0",
                "sha256": wav_sha,
                "byte_length": wav_bytes_len,
                "mime_type": "audio/wav",
            }
        ],
        "environment": {"setting": "synthetic_studio"},
        "ext": {"org.sonicfieldlabs.germ/1": {"model": "stable-audio-3-mlx"}},
    }
    gid = sha256_jcs(encounter)

    obs = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "observation",
        "parent_ids": [gid],
        "created_at": "2026-12-28T18:01:00Z",
        "listener": {"type": "model", "id": "khipu-oida-moss", "label": "Oída listening pass"},
        "time_basis": "media_offset_ms",
        "media_ref": "m0",
        "listening_mode": "spectral_texture",
        "orientation_sha256": orientation_sha,
        "claim_permissions": {
            "heard_allowed": False,
            "measured_allowed": True,
            "inferred_allowed": True,
            "interpreted_allowed": False,
            "speculative_allowed": False,
        },
        "summary": "Harmonic metallic drone with slow amplitude shimmer.",
        "tiers": [
            {
                "name": "khipu.spectral",
                "events": [
                    {
                        "label": "spectral_centroid_hz",
                        "value": 920.5,
                        "value_status": "known",
                        "unit": "Hz",
                        "basis": "measured",
                    }
                ],
            }
        ],
        "limits": ["Machine pass only; no embodied human audition."],
        "ext": {"org.sonicfieldlabs.khipu/1": {"session_ref": "khipu-demo-01"}},
    }
    obs_id = sha256_jcs(obs)

    deriv = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "derivation",
        "parent_ids": [obs_id],
        "created_at": "2026-12-28T18:02:00Z",
        "operation": "germ_render",
        "reversibility": "irreversible",
        "new_subject": True,
        "output_media_refs": ["m0"],
        "prompt_sha256": prompt_sha256("upstream secret germ prompt"),
        "software": {"name": "germ", "version": "0.9.0"},
    }
    deriv_id = sha256_jcs(deriv)

    layers = {gid: encounter, obs_id: obs, deriv_id: deriv}
    head_id = deriv_id

    if with_media_release:
        rel_layer = {
            "schema": AUDITUM_LAYER_SCHEMA,
            "kind": "governance",
            "subtype": "media_release",
            "parent_ids": [head_id],
            "created_at": "2026-12-28T18:03:00Z",
            "authority": "studio-owner",
            "content_included": False,
            "media_releases": [
                {
                    "media_sha256": wav_sha,
                    "genesis_id": gid,
                    "audience": "local_studio",
                    "authorized_by": "studio-owner",
                    "basis": "owner_local_import",
                }
            ],
        }
        rel_id = sha256_jcs(rel_layer)
        layers[rel_id] = rel_layer
        head_id = rel_id

    if revoked_release:
        rev_layer = {
            "schema": AUDITUM_LAYER_SCHEMA,
            "kind": "governance",
            "subtype": "media_release",
            "parent_ids": [head_id],
            "created_at": "2026-12-28T18:04:00Z",
            "authority": "studio-owner",
            "content_included": False,
            "media_releases": [
                {
                    "media_sha256": wav_sha,
                    "genesis_id": gid,
                    "audience": "local_studio",
                    "authorized_by": "studio-owner",
                    "basis": "revoked_by_owner",
                    "revoked": True,
                }
            ],
        }
        rev_id = sha256_jcs(rev_layer)
        layers[rev_id] = rev_layer
        head_id = rev_id

    return {
        "manifest": {
            "format": "auditum/1",
            "profiles": ["org.sonicfieldlabs.germ/1", "org.sonicfieldlabs.khipu/1"],
            "required_profiles": [],
            "genesis_id": gid,
            "head_ids": [head_id],
            "logical_ids": ["urn:sfl:germ:render:0001"],
            "projection": "full",
            "media": [
                {
                    "id": "m0",
                    "status": "embedded",
                    "sha256": wav_sha,
                    "bytes": wav_bytes_len,
                    "mime": "audio/wav",
                    "duration_ms": 500,
                    "sample_rate_hz": 44100,
                    "channels": 2,
                    "path": f"media/sha256/{wav_sha}.wav",
                }
            ],
            "entries": {},
        },
        "layers": layers,
        "disclosures": {
            "sha256:" + "d" * 64: {
                "schema": "auditum.disclosure/1",
                "audience": "private_notes",
                "category": "private_note",
                "payload": {"secret": "PRIVATE-DISCLOSURE-SENTINEL /Users/alice/private.wav"},
            }
        },
    }


def test_import_auditum_to_layer_standalone_and_derivation_roundtrip():
    wav_sha = "1" * 64
    orient_sha = "c" * 64
    upstream = _build_upstream_germ_decoded_bundle(
        wav_sha=wav_sha,
        wav_bytes_len=44144,
        orientation_sha=orient_sha,
        with_media_release=True,
    )
    expected_gid = upstream["manifest"]["genesis_id"]

    with patch.dict(
        sys.modules,
        {"auditum": None, "auditum.schema": None, "auditum.errors": None, "auditum.manifest": None},
    ):
        seed = import_auditum_to_layer(
            upstream,
            require_media_release=True,
            destination_audience="local_studio",
            trusted_authorities=["studio-owner"],
        )
        # Path-based import fails cleanly with ImportError when optional auditum isn't installed
        with pytest.raises(ImportError, match="auditum"):
            import_auditum_to_layer(Path("/tmp/nonexistent.auditum"))

    assert seed["genesis_id"] == expected_gid
    assert seed["source_genesis_ids"] == [expected_gid]
    assert seed["subject"] == "GERM metallic resonance sketch"
    assert seed["summary"] == "Harmonic metallic drone with slow amplitude shimmer."
    assert seed["orientation_sha256"] == orient_sha
    assert seed["source_type"] == "imported"
    assert seed["audio_authorized"] is True
    assert len(seed["embedded_audio"]) == 1
    assert seed["embedded_audio"][0]["sha256"] == wav_sha
    assert seed["embedded_audio"][0]["media_release_authorized"] is True
    assert seed["embedded_audio"][0]["verified_in_container"] is False
    assert seed["listening_context"]["has_human_observation"] is False
    assert seed["listening_context"]["observations"][0]["listening_mode"] == "spectral_texture"
    assert seed["listening_context"]["upstream_prompt_sha256"] == [prompt_sha256("upstream secret germ prompt")]
    assert "PRIVATE-DISCLOSURE-SENTINEL" not in json.dumps(seed)
    assert "/Users/alice" not in json.dumps(seed)

    # Seed an ORAM layer and thread seed["source_genesis_ids"] into render_to_derivation_layer()
    seeded_layer = Layer(
        id="layer-001",
        name=seed["suggested_layer_name"],
        slot=0,
        source_type=SourceType.IMPORTED,
        effects_applied=["reverse", "lowpass"],
        filter_type="lowpass",
        filter_cutoff_hz=1800.0,
        buffer=_sine_stereo(freq_hz=220.0, duration_s=0.5),
        duration_seconds=0.5,
        state=LayerState.ACTIVE,
    )
    oram_enc = layer_to_encounter_layer(seeded_layer, subject=seed["subject"], created_at=T0)
    _assert_valid_layer(oram_enc)
    oram_gid = sha256_jcs(oram_enc)

    oram_deriv = render_to_derivation_layer(
        seeded_layer,
        parent_ids=[oram_gid],
        created_at=T1,
        source_genesis_ids=seed["source_genesis_ids"],
    )
    _assert_valid_layer(oram_deriv)
    assert oram_deriv["source_genesis_ids"] == [expected_gid]

    oram_obs = analysis_to_observation_layer(
        seeded_layer,
        parent_ids=[sha256_jcs(oram_deriv)],
        created_at=T2,
        orientation_sha256=seed["orientation_sha256"],
    )
    _assert_valid_layer(oram_obs)
    assert oram_obs["orientation_sha256"] == orient_sha


def test_import_auditum_to_layer_fail_closed_and_media_release_guards():
    wav_sha = "2" * 64
    orient_sha = "e" * 64

    # 1. Unreleased embedded audio is excluded when require_media_release=True
    unreleased = _build_upstream_germ_decoded_bundle(
        wav_sha=wav_sha,
        wav_bytes_len=1024,
        orientation_sha=orient_sha,
        with_media_release=False,
    )
    seed_strict = import_auditum_to_layer(unreleased, require_media_release=True)
    assert seed_strict["embedded_audio"] == []
    assert seed_strict["audio_authorized"] is False

    # 2. Revoked media_release excludes embedded audio even when require_media_release=False
    revoked = _build_upstream_germ_decoded_bundle(
        wav_sha=wav_sha,
        wav_bytes_len=1024,
        orientation_sha=orient_sha,
        with_media_release=True,
        revoked_release=True,
    )
    seed_revoked = import_auditum_to_layer(revoked, require_media_release=False)
    assert seed_revoked["embedded_audio"] == []
    assert seed_revoked["audio_authorized"] is False
    assert any(a["absence_kind"] == "refused" for a in seed_revoked["media_absences"])

    # 3. Tampered layer digest fails closed
    tampered = _build_upstream_germ_decoded_bundle(
        wav_sha=wav_sha,
        wav_bytes_len=1024,
        orientation_sha=orient_sha,
        with_media_release=False,
    )
    gid = tampered["manifest"]["genesis_id"]
    tampered["layers"][gid]["subject"] = "Tampered subject"
    with pytest.raises(ValueError, match="digest mismatch"):
        import_auditum_to_layer(tampered)


def test_import_auditum_to_layer_from_packed_archive_roundtrip(tmp_path):
    auditum = _load_auditum()
    if auditum is None:
        pytest.skip("Optional auditum package not available in environment")

    session, manager, _secret_prompt = _build_rich_session()
    saved_folder = create_session_folder(session, manager, tmp_path / "sessions", session_id="oram_0099")
    manifest_json = json.loads((saved_folder / "session.json").read_text(encoding="utf-8"))
    stem1_path = saved_folder / "stems" / "layer_1.wav"
    stem1_bytes = stem1_path.read_bytes()
    stem1_sha = hashlib.sha256(stem1_bytes).hexdigest()
    orient_sha = "f" * 64

    exported = session_to_auditum(
        manifest_json,
        created_at=T2,
        orientation_sha256=orient_sha,
        media_entries_by_slot={
            1: {
                "id": "m0",
                "status": "embedded",
                "sha256": stem1_sha,
                "bytes": len(stem1_bytes),
                "mime": "audio/wav",
                "path": f"media/sha256/{stem1_sha}.wav",
            }
        },
    )
    enc1 = next(e for e in exported["encounters"] if e["slot"] == 1)
    arc_path = tmp_path / "upstream.auditum"
    bundle_dir = tmp_path / "upstream.auditum.d"
    export_encounter_bundle(
        enc1,
        bundle_dir,
        pack_archive=arc_path,
        media_files=[("m0", stem1_path, "wav", "audio/wav")],
    )

    # Import directly from packed .auditum archive AND from unpacked .auditum.d directory
    for source_path in (arc_path, bundle_dir):
        seed = import_auditum_to_layer(source_path)
        assert seed["genesis_id"] == enc1["genesis_id"]
        assert seed["source_genesis_ids"] == [enc1["genesis_id"]]
        assert seed["orientation_sha256"] == orient_sha
        assert seed["audio_authorized"] is False
        assert len(seed["embedded_audio"]) == 1
        assert seed["embedded_audio"][0]["sha256"] == stem1_sha
        assert seed["embedded_audio"][0]["media_release_authorized"] is False
        assert seed["embedded_audio"][0]["verified_in_container"] is True

    # Round-trip into a downstream ORAM derivation bundle and verify with auditum.verify()
    downstream_layer = Layer(
        id="layer-001",
        name=seed["suggested_layer_name"],
        slot=0,
        source_type=SourceType.GENERATED,
        is_generated=True,
        generation_prompt="downstream textured shimmer",
        engine_provider="local",
        generation_model="stable-audio-3",
        buffer=_sine_stereo(freq_hz=330.0, duration_s=0.25),
        duration_seconds=0.25,
        state=LayerState.ACTIVE,
    )
    down_enc = layer_to_encounter_layer(downstream_layer, created_at=T2)
    down_gid = sha256_jcs(down_enc)
    down_deriv = render_to_derivation_layer(
        downstream_layer,
        parent_ids=[down_gid],
        created_at=T3,
        source_genesis_ids=seed["source_genesis_ids"],
    )
    down_deriv_id = sha256_jcs(down_deriv)
    assert down_deriv["source_genesis_ids"] == [enc1["genesis_id"]]

    down_pkg = {
        "genesis_id": down_gid,
        "logical_ids": ["urn:sfl:oram:test:downstream"],
        "media_entries": [],
        "layers": {down_gid: down_enc, down_deriv_id: down_deriv},
        "layer_order": [down_gid, down_deriv_id],
    }
    down_arc = tmp_path / "downstream.auditum"
    export_encounter_bundle(down_pkg, tmp_path / "downstream.auditum.d", pack_archive=down_arc)
    assert auditum.verify(down_arc, verify_signatures=False).ok


def test_cli_export_auditum_standalone_and_missing_dep_guard(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from oram.__main__ import cli

    session, manager, secret_prompt = _build_rich_session()
    sessions_root = tmp_path / "sessions"
    saved_folder = create_session_folder(session, manager, sessions_root, session_id="oram_0042")

    monkeypatch.setenv("ORAM_DISABLE_DOTENV", "1")
    monkeypatch.setenv("ORAM_SESSION_DIR", str(sessions_root))
    monkeypatch.chdir(tmp_path)

    out_json = tmp_path / "out" / "session.auditum.json"
    with patch.dict(
        sys.modules,
        {"auditum": None, "auditum.schema": None, "auditum.errors": None, "auditum.manifest": None},
    ):
        # 1. Standalone JSON collection export succeeds without auditum installed
        res = CliRunner().invoke(cli, ["export-auditum", str(saved_folder), "--output", str(out_json)])
        assert res.exit_code == 0, res.output
        assert out_json.is_file()
        exported = json.loads(out_json.read_text(encoding="utf-8"))
        assert exported["profile_id"] == ORAM_AUDITUM_PROFILE_ID
        assert exported["collection"]["collection_kind"] == "session_weave"
        assert len(exported["encounters"]) == 3
        raw_text = out_json.read_text(encoding="utf-8")
        assert "PRIVATE-PROMPT-SENTINEL" not in raw_text
        assert secret_prompt not in raw_text
        assert str(saved_folder) not in raw_text

        # 2. Existing target fails closed without --overwrite, succeeds with --overwrite
        res_dup = CliRunner().invoke(cli, ["export-auditum", str(saved_folder), "--output", str(out_json)])
        assert res_dup.exit_code == 1
        assert "already exists" in res_dup.output
        res_ov = CliRunner().invoke(
            cli, ["export-auditum", str(saved_folder), "--output", str(out_json), "--overwrite"]
        )
        assert res_ov.exit_code == 0, res_ov.output

        # 3. Stdout JSON mode (-o -)
        res_stdout = CliRunner().invoke(cli, ["export-auditum", str(saved_folder), "-o", "-"])
        assert res_stdout.exit_code == 0, res_stdout.output
        assert json.loads(res_stdout.output)["collection"]["collection_kind"] == "session_weave"

        # 4. --bundle and .auditum target give clear error when optional auditum isn't installed
        res_bundle = CliRunner().invoke(cli, ["export-auditum", str(saved_folder), "--bundle"])
        assert res_bundle.exit_code == 1
        assert "optional package 'auditum'" in res_bundle.output

        res_arc = CliRunner().invoke(
            cli, ["export-auditum", str(saved_folder), "--slot", "1", "-o", str(tmp_path / "slot1.auditum")]
        )
        assert res_arc.exit_code == 1
        assert "optional package 'auditum'" in res_arc.output

        # 5. Path safety blocks session paths outside allowed directories
        outside = Path("/private/var/empty") if sys.platform == "darwin" else Path("/proc")
        res_blocked = CliRunner().invoke(cli, ["export-auditum", str(outside)])
        assert res_blocked.exit_code == 1
        assert "export-auditum blocked" in res_blocked.output


def test_cli_export_auditum_bundle_and_single_archive_with_auditum(monkeypatch, tmp_path):
    auditum = _load_auditum()
    if auditum is None:
        pytest.skip("Optional auditum package not available in environment")

    from typer.testing import CliRunner

    from oram.__main__ import cli

    session, manager, secret_prompt = _build_rich_session()
    sessions_root = tmp_path / "sessions"
    saved_folder = create_session_folder(session, manager, sessions_root, session_id="oram_0042")

    monkeypatch.setenv("ORAM_DISABLE_DOTENV", "1")
    monkeypatch.setenv("ORAM_SESSION_DIR", str(sessions_root))
    monkeypatch.chdir(tmp_path)

    # 1. Directory --bundle export produces verified archives for all slots + collection.auditum.json
    bundle_out = tmp_path / "auditum_bundles"
    res = CliRunner().invoke(cli, ["export-auditum", str(saved_folder), "--bundle", "-o", str(bundle_out)])
    assert res.exit_code == 0, res.output
    collection_doc = json.loads((bundle_out / "collection.auditum.json").read_text(encoding="utf-8"))
    _assert_valid_collection(collection_doc)
    for slot_num in (1, 2, 3):
        arc = bundle_out / f"slot_{slot_num}.auditum"
        assert arc.is_file()
        assert auditum.verify(arc, verify_signatures=False).ok
        raw = arc.read_bytes()
        assert b"PRIVATE-PROMPT-SENTINEL" not in raw
        assert secret_prompt.encode("utf-8") not in raw

    # 2. Single .auditum archive without --slot fails cleanly when session has multiple layers
    res_multi = CliRunner().invoke(cli, ["export-auditum", str(saved_folder), "-o", str(tmp_path / "one.auditum")])
    assert res_multi.exit_code == 1
    assert "--slot" in res_multi.output

    # 3. Single .auditum archive with --slot 1 --embed-audio verifies + imports cleanly
    slot1_arc = tmp_path / "slot1_embedded.auditum"
    res_one = CliRunner().invoke(
        cli,
        ["export-auditum", str(saved_folder), "--slot", "1", "--embed-audio", "-o", str(slot1_arc)],
    )
    assert res_one.exit_code == 0, res_one.output
    rep = auditum.verify(slot1_arc, verify_signatures=False)
    assert rep.ok, rep
    stem1_sha = hashlib.sha256((saved_folder / "stems" / "layer_1.wav").read_bytes()).hexdigest()
    media_slice = auditum.locate_media_slice(slot1_arc, stem1_sha)
    assert media_slice is not None and media_slice.aligned_64 is True

    # Round-trip imported seed from the CLI-exported archive (no media_release -> audio_authorized=False)
    seed = import_auditum_to_layer(slot1_arc)
    assert seed["audio_authorized"] is False
    assert seed["embedded_audio"][0]["sha256"] == stem1_sha
    assert seed["embedded_audio"][0]["media_release_authorized"] is False
    assert seed["embedded_audio"][0]["verified_in_container"] is True

    # 4. Directory --bundle --slot 2 export emits a filtered collection consistent with slot_2.auditum only
    slot2_dir = tmp_path / "slot2_bundle_dir"
    res_slot2_dir = CliRunner().invoke(
        cli,
        ["export-auditum", str(saved_folder), "--bundle", "--slot", "2", "-o", str(slot2_dir)],
    )
    assert res_slot2_dir.exit_code == 0, res_slot2_dir.output
    assert (slot2_dir / "slot_2.auditum").is_file()
    assert not (slot2_dir / "slot_1.auditum").exists()
    assert not (slot2_dir / "slot_3.auditum").exists()
    slot2_col = json.loads((slot2_dir / "collection.auditum.json").read_text(encoding="utf-8"))
    _assert_valid_collection(slot2_col)
    slot2_manifest = auditum.load_container(slot2_dir / "slot_2.auditum").manifest
    assert [m["genesis_id"] for m in slot2_col["members"]] == [slot2_manifest["genesis_id"]]
    assert all(m["status"] == "present" for m in slot2_col["members"])
    assert "ties" not in slot2_col
    assert all(
        mv.get("genesis_id") in (None, slot2_manifest["genesis_id"])
        for mv in slot2_col.get("moves", [])
    )
    for member in slot2_col["members"]:
        if "relative_path" in member:
            assert (slot2_dir / member["relative_path"]).exists()


def test_import_auditum_to_layer_audit_regressions():
    wav_sha = "3" * 64
    orient_sha = "d" * 64
    future_ts = (datetime.now(timezone.utc) + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    past_ts = "2026-12-28T18:03:00Z"

    # 1. Default import without an active media_release MUST return audio_authorized=False
    unreleased = _build_upstream_germ_decoded_bundle(
        wav_sha=wav_sha,
        wav_bytes_len=1024,
        orientation_sha=orient_sha,
        with_media_release=False,
    )
    seed_default = import_auditum_to_layer(unreleased)
    assert seed_default["audio_authorized"] is False
    assert len(seed_default["embedded_audio"]) == 1
    assert seed_default["embedded_audio"][0]["media_release_authorized"] is False

    # 2a. Future-dated media_release layer created_at is rejected when evaluation_time is omitted
    future_created = _build_upstream_germ_decoded_bundle(
        wav_sha=wav_sha,
        wav_bytes_len=1024,
        orientation_sha=orient_sha,
        with_media_release=False,
    )
    gid = future_created["manifest"]["genesis_id"]
    head = future_created["manifest"]["head_ids"][0]
    future_layer = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "governance",
        "subtype": "media_release",
        "parent_ids": [head],
        "created_at": future_ts,
        "authority": "studio-owner",
        "content_included": False,
        "media_releases": [
            {
                "media_sha256": wav_sha,
                "genesis_id": gid,
                "audience": "local_studio",
                "authorized_by": "studio-owner",
                "basis": "future_grant",
            }
        ],
    }
    future_lid = sha256_jcs(future_layer)
    future_created["layers"][future_lid] = future_layer
    future_created["manifest"]["head_ids"] = [future_lid]
    seed_future_created = import_auditum_to_layer(future_created, destination_audience="local_studio")
    assert seed_future_created["audio_authorized"] is False
    assert seed_future_created["embedded_audio"][0]["media_release_authorized"] is False

    # 2b. Future-dated media_release.not_before is rejected when evaluation_time is omitted,
    #     and accepted once evaluation_time reaches not_before.
    future_nb = _build_upstream_germ_decoded_bundle(
        wav_sha=wav_sha,
        wav_bytes_len=1024,
        orientation_sha=orient_sha,
        with_media_release=False,
    )
    nb_gid = future_nb["manifest"]["genesis_id"]
    nb_head = future_nb["manifest"]["head_ids"][0]
    nb_layer = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "governance",
        "subtype": "media_release",
        "parent_ids": [nb_head],
        "created_at": past_ts,
        "authority": "studio-owner",
        "content_included": False,
        "media_releases": [
            {
                "media_sha256": wav_sha,
                "genesis_id": nb_gid,
                "audience": "local_studio",
                "authorized_by": "studio-owner",
                "basis": "embargoed_grant",
                "not_before": future_ts,
            }
        ],
    }
    nb_lid = sha256_jcs(nb_layer)
    future_nb["layers"][nb_lid] = nb_layer
    future_nb["manifest"]["head_ids"] = [nb_lid]
    seed_nb_now = import_auditum_to_layer(future_nb, destination_audience="local_studio")
    assert seed_nb_now["audio_authorized"] is False
    assert seed_nb_now["embedded_audio"][0]["media_release_authorized"] is False
    seed_nb_later = import_auditum_to_layer(
        future_nb,
        destination_audience="local_studio",
        evaluation_time=future_ts,
    )
    assert seed_nb_later["audio_authorized"] is True
    assert seed_nb_later["embedded_audio"][0]["media_release_authorized"] is True

    # 3. Inconsistent or missing author/authority/authorized_by attribution is rejected
    for label, layer_overrides, rel_overrides in (
        ("mismatched_authorized_by", {}, {"authorized_by": "impostor"}),
        ("missing_authorized_by", {}, {"authorized_by": None}),
        ("missing_authority", {"authority": ""}, {}),
        ("mismatched_layer_author", {"author": "impostor"}, {}),
        ("mismatched_rel_author", {}, {"author": "impostor"}),
    ):
        bad_attr = _build_upstream_germ_decoded_bundle(
            wav_sha=wav_sha,
            wav_bytes_len=1024,
            orientation_sha=orient_sha,
            with_media_release=False,
        )
        b_gid = bad_attr["manifest"]["genesis_id"]
        b_head = bad_attr["manifest"]["head_ids"][0]
        rel_obj: dict = {
            "media_sha256": wav_sha,
            "genesis_id": b_gid,
            "audience": "local_studio",
            "authorized_by": "studio-owner",
            "basis": label,
        }
        for k, v in rel_overrides.items():
            if v is None:
                rel_obj.pop(k, None)
            else:
                rel_obj[k] = v
        b_layer: dict = {
            "schema": AUDITUM_LAYER_SCHEMA,
            "kind": "governance",
            "subtype": "media_release",
            "parent_ids": [b_head],
            "created_at": past_ts,
            "authority": "studio-owner",
            "content_included": False,
            "media_releases": [rel_obj],
        }
        for k, v in layer_overrides.items():
            b_layer[k] = v
        b_lid = sha256_jcs(b_layer)
        bad_attr["layers"][b_lid] = b_layer
        bad_attr["manifest"]["head_ids"] = [b_lid]
        seed_bad = import_auditum_to_layer(bad_attr, destination_audience="local_studio")
        assert seed_bad["audio_authorized"] is False, f"{label} should be rejected"
        assert seed_bad["embedded_audio"][0]["media_release_authorized"] is False, f"{label} should be rejected"

    # Inconsistent revocation fails closed (audio refused)
    bad_rev = _build_upstream_germ_decoded_bundle(
        wav_sha=wav_sha,
        wav_bytes_len=1024,
        orientation_sha=orient_sha,
        with_media_release=True,
    )
    r_gid = bad_rev["manifest"]["genesis_id"]
    r_head = bad_rev["manifest"]["head_ids"][0]
    r_layer = {
        "schema": AUDITUM_LAYER_SCHEMA,
        "kind": "governance",
        "subtype": "media_release",
        "parent_ids": [r_head],
        "created_at": "2026-12-28T18:04:00Z",
        "authority": "studio-owner",
        "content_included": False,
        "media_releases": [
            {
                "media_sha256": wav_sha,
                "genesis_id": r_gid,
                "audience": "local_studio",
                "authorized_by": "other-party",
                "basis": "revoked",
                "revoked": True,
            }
        ],
    }
    r_lid = sha256_jcs(r_layer)
    bad_rev["layers"][r_lid] = r_layer
    bad_rev["manifest"]["head_ids"] = [r_lid]
    seed_bad_rev = import_auditum_to_layer(bad_rev, destination_audience="local_studio")
    assert seed_bad_rev["audio_authorized"] is False
    assert seed_bad_rev["embedded_audio"] == []
    assert any(a["absence_kind"] == "refused" for a in seed_bad_rev["media_absences"])

    # 4. Mismatched manifest head_ids vs computed DAG tips MUST be rejected
    bad_heads = _build_upstream_germ_decoded_bundle(
        wav_sha=wav_sha,
        wav_bytes_len=1024,
        orientation_sha=orient_sha,
        with_media_release=True,
    )
    bad_heads["manifest"]["head_ids"] = [bad_heads["manifest"]["genesis_id"]]
    with pytest.raises(ValueError, match="head_ids mismatch"):
        import_auditum_to_layer(bad_heads)

    # 5. verify_signatures=True on a decoded dict MUST fail closed with ValueError
    with pytest.raises(ValueError, match="verify_signatures=True is not supported"):
        import_auditum_to_layer(unreleased, verify_signatures=True)
