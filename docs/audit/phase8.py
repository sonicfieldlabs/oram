"""Exercise release and candidate wheels in a disposable installation."""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qualify(previous, candidate):
    with tempfile.TemporaryDirectory(prefix="oram-upgrade-") as tmp:
        root = Path(tmp)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ORAM_", "PYTHON", "VIRTUAL_ENV"))}
        env.update(ORAM_LIBRARY_DIR=str(root / "library"), ORAM_SESSION_DIR=str(root / "sessions"),
                   GERMINATOR_OUTPUT_DIR=str(root / "side-output"))
        python = root / "venv/bin/python"

        def run(*args):
            subprocess.run(args, cwd=tmp, env=env, check=True)

        run("uv", "venv", "--python", sys.executable, python.parent.parent)
        for stage, wheel in (("previous", previous), ("upgrade", candidate), ("rollback", previous)):
            print(stage, wheel.name, digest(wheel), flush=True)
            run("uv", "pip", "install", "--python", python, "--reinstall-package", "oram", wheel)
            run("uv", "pip", "check", "--python", python)
            run(python, "-I", "-c", SMOKE, stage)
            if stage == "upgrade":
                run(python, "-I", "-m", "oram_library.rollback", "library")
            hashes = {p.relative_to(root): digest(p) for p in (root / "sessions/oram_0001").rglob("*") if p.is_file()}
            if stage == "previous":
                assert hashes
                baseline = hashes
            else:
                assert hashes == baseline, "upgrade or rollback altered the original archive"
        print("Clean install, upgrade, archive migration and rollback passed")


SMOKE = """
import sys
from pathlib import Path
import numpy as np
import oram
from oram.archive.session import create_session_folder
from oram.audio.layer import LayerManager
from oram.types import OramSession
from oram_library import OramLibrary
from oram.command.grammar import match_rules

assert Path(oram.__file__).is_relative_to(Path(sys.prefix))
assert (Path(oram.__file__).parent / "web/static/app.js").is_file()
assert match_rules("stop recording").action == "stop_recording"
manager = LayerManager()
session = OramSession(id="test", scene="upgrade", layers=manager.layers)
audio = np.full((4410, 2), 0.25, "f")
library = OramLibrary(Path("library"))
stage = sys.argv[1]
for base in ("Sounds", "Sounds/Library"):
    nested = OramLibrary(Path(base))
    if stage == "previous":
        nested.store_sound(audio, 44100, prompt="ok", provider="mock", model="test", sound_id="intact")
        nested.store_sound(audio, 44100, prompt="missing", provider="mock", model="test", sound_id="lost")
    elif stage == "upgrade":
        from oram_library.rollback import prepare_legacy_index
        assert not nested.reconcile()["issues"]
        Path(nested.get_sound("lost")["path"]).unlink()
        assert prepare_legacy_index(Path(base)).is_file()
    assert Path(nested.get_sound("intact")["path"]).is_file()
if stage == "previous":
    manager.assign_buffer(manager.layers[0], audio)
    create_session_folder(session, manager, Path("sessions"))
    library.store_sound(audio, 44100, prompt="keep", provider="mock", model="test")
elif stage == "upgrade":
    from oram.archive.session import load_session_folder
    assert match_rules("stop overdub").action == "stop_recording"
    load_session_folder(Path("sessions/oram_0001"), manager)
    np.testing.assert_allclose(manager.layers[0].buffer, audio, atol=4e-5)
    new = create_session_folder(session, manager, Path("sessions"))
    assert new.name == "oram_0002"
    load_session_folder(new, manager)
    check = library.reconcile()
    assert not check["issues"], check
else:
    assert not hasattr(manager.layers[0], "one_shot")
    assert Path("sessions/oram_0002/session.json").is_file()
sound = library.list_sounds()[0]
assert sound["prompt"] == "keep" and Path(sound["path"]).is_file()
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    qualify(args.previous.resolve(), args.candidate.resolve())
