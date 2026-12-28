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
    layer_to_encounter_layer,
    prompt_sha256,
    render_to_derivation_layer,
    session_to_auditum,
)
from oram.archive.log import read_command_log
from oram.archive.session import create_session_folder
from oram.audio.layer import LayerManager
from oram.auditum_bridge import canonicalize_jcs, sha256_jcs
from oram.ears.routes import HybridRoute, TechnicalRoute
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

    # Slot 1: Recorded looper layer with loop region and DSP effect
    l1 = manager.layers[0]
    manager.assign_recording(l1, _pulse_stereo(duration_s=1.0, sample_rate=44100))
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
            action_json={"action": "overdub", "target": 1},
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

    # Slot 1 receives only error/rejected/cancelled/ok=False overdub attempts; Slot 2 gets one succeeded overdub
    commands = [
        CommandLogEntry(timestamp=T0, raw_text="overdub 1", action_json={"action": "overdub", "target": 1}, status="error"),
        CommandLogEntry(timestamp=T1, raw_text="overdub 1", action_json={"action": "overdub", "target": 1}, status="rejected"),
        {"time": "2026-12-28T19:00:15Z", "action": {"action": "record", "target": 1, "overdub": True}, "status": "ok", "ok": False},
        {"time": "2026-12-28T19:00:18Z", "action": {"action": "overdub", "target": 1}, "outcome": "cancelled"},
        CommandLogEntry(timestamp=T2, raw_text="overdub 2", action_json={"action": "overdub", "target": 2}, status="ok"),
    ]
    exported = session_to_auditum(session, created_at=T3, commands=commands)
    _assert_valid_collection(exported["collection"])

    enc_by_slot = {e["slot"]: e for e in exported["encounters"]}
    s1_kinds = [enc_by_slot[1]["layers"][lid]["kind"] for lid in enc_by_slot[1]["layer_order"]]
    s2_kinds = [enc_by_slot[2]["layers"][lid]["kind"] for lid in enc_by_slot[2]["layer_order"]]

    assert s1_kinds == ["encounter", "observation"]
    assert s2_kinds == ["encounter", "derivation", "observation"]
    assert enc_by_slot[2]["layers"][enc_by_slot[2]["layer_order"][1]]["operation"] == "overdub"

    # Failed attempts remain honestly represented in moves[] with failure outcomes and no derivation layer_id
    moves = exported["collection"]["moves"]
    assert [m["decision_outcome"] for m in moves] == ["failed", "rejected", "failed", "cancelled", "accepted"]
    for failed_move in moves[:4]:
        assert failed_move["genesis_id"] == enc_by_slot[1]["genesis_id"]
        assert "layer_id" not in failed_move
    assert moves[4]["layer_id"] == enc_by_slot[2]["layer_order"][1]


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
