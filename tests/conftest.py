"""Keep test runs out of the user's real ORAM library and session folders."""

from __future__ import annotations

import os
import shutil
import tempfile

_SANDBOX = tempfile.mkdtemp(prefix="oram-tests-")
os.environ.setdefault("ORAM_LIBRARY_DIR", os.path.join(_SANDBOX, "library"))
os.environ.setdefault("ORAM_SESSION_DIR", os.path.join(_SANDBOX, "sessions"))


def pytest_unconfigure(config):
    shutil.rmtree(_SANDBOX, ignore_errors=True)
