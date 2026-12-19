import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
NOISY_SESSION_MODEL = r'''import atexit
import logging
import os
import sys
import warnings

MARK = "KEYMARK-not-a-real-provider-key"
SUPPORTED_VERSION = "2.24.5"
VALIDATED_VERSIONS = (SUPPORTED_VERSION,)
REQUIRED_SYMBOLS = ("fake.one:A", "fake.two:B.c", "fake.three:D")


def shout(where):
    print(f"{MARK} print stdout {where}")
    print(f"{MARK} print stderr {where}", file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os.write(1, f"{MARK} fd 1 {where}\n".encode())
    os.write(2, f"{MARK} fd 2 {where}\n".encode())
    warnings.warn(f"{MARK} warning {where}")
    logging.getLogger("fake.vibe").error("%s logging %s", MARK, where)


shout("load")
atexit.register(shout, "exit")


def probe_symbols():
    shout("probe")
    if os.environ.get("FAKE_MODE") == "raise":
        raise RuntimeError(MARK)
    return []
'''


class DoctorQuietTest(unittest.TestCase):
    """The doctor must not let the loaded module's prints, logs or warnings reach its own stdout/stderr."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.plugin = self.tmp / "plugin"
        self.plugin.mkdir()
        shutil.copyfile(ROOT / "doctor.py", self.plugin / "doctor.py")
        (self.plugin / "vibe_session_model.py").write_text(NOISY_SESSION_MODEL, encoding="utf-8")
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.vibe_home = self.tmp / "vibe-home"
        self.vibe_home.mkdir()
        self.cwd = self.tmp / "cwd"
        self.cwd.mkdir()

    def run_doctor(self, mode):
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.home),
            "VIBE_HOME": str(self.vibe_home),
            "VIBE_TEST_DISABLE_KEYRING": "1",
            "FAKE_MODE": mode,
        }
        return subprocess.run(
            [sys.executable, "-I", str(self.plugin / "doctor.py")],
            cwd=self.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_probe_output_is_discarded(self):
        result = self.run_doctor("plain")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.splitlines(), [
            f"OK   vibe-python: {sys.executable}",
            "OK   vibe-version: 2.24.5 (validated)",
            "OK   internals: 3 of 3 present",
            "FAIL sign-in: no answer",
        ])
        self.assertEqual(result.stderr, "")
        self.assertNotIn(KEY, result.stdout + result.stderr)

    def test_probe_raising_after_output_is_discarded(self):
        result = self.run_doctor("raise")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.splitlines(), [
            f"OK   vibe-python: {sys.executable}",
            "OK   vibe-version: 2.24.5 (validated)",
            "FAIL internals: internal error (RuntimeError)",
            "SKIP sign-in: Vibe is not usable",
        ])
        self.assertEqual(result.stderr, "")
        self.assertNotIn(KEY, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
