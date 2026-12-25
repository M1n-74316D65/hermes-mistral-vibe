from importlib.metadata import version
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import vibe_session_model
import warm_session

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
CONFIG = """enable_update_checks = false
vibe_base_url = "http://127.0.0.1:1"
vibe_code_sessions_base_url = "http://127.0.0.1:1"

[[providers]]
name = "mistral"
api_base = "http://127.0.0.1:1/v1"
api_key_env_var = "MISTRAL_API_KEY"
backend = "mistral"
browser_auth_base_url = "http://127.0.0.1:1"
browser_auth_api_base_url = "http://127.0.0.1:1"
"""
PYTHON_PREFIX = "OK   vibe-python: "
FAKE_SESSION_MODEL = r'''import json
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPPORTED_VERSION = "3.2.8"
VALIDATED_VERSIONS = ("9.9.9",) if os.environ.get("FAKE_MODE") == "unvalidated" else ("3.2.8", "3.2.9")
REQUIRED_SYMBOLS = ("fake.one:A", "fake.two:B.c", "fake.three:D")


def probe_symbols():
    if os.environ.get("FAKE_MODE") == "missing":
        return ["fake.two:B.c"]
    return []


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def record_sigterm(signum, frame):
    (HERE / "terminated").write_text("SIGTERM\n", encoding="utf-8")
    os._exit(0)


def serve():
    mode = os.environ.get("FAKE_MODE")
    record = {"argv": sys.argv[1:], "isolated": sys.flags.isolated, "executable": sys.executable,
              "marker": os.environ.get("FAKE_MARKER"), "pid": os.getpid(), "requests": []}
    (HERE / "started.json").write_text(json.dumps(record), encoding="utf-8")
    sys.stderr.write("KEYMARK-not-a-real-provider-key in the child's stderr\n")
    sys.stderr.flush()
    if mode == "silent-exit":
        return
    if mode == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if mode == "polite":
        signal.signal(signal.SIGTERM, record_sigterm)
    sys.stdout.write("Vibe banner, not JSON\n")
    sys.stdout.write("[1, 2]\n")
    send({"jsonrpc": "2.0", "method": "session/update", "params": {}})
    for line in sys.stdin:
        message = json.loads(line)
        record["requests"].append(message)
        (HERE / "started.json").write_text(json.dumps(record), encoding="utf-8")
        if message.get("method") == "_auth/status":
            send({"jsonrpc": "2.0", "id": 99, "result": {"authenticated": False}})
        if message.get("method") == "initialize":
            send({"jsonrpc": "2.0", "id": message["id"], "result": {"protocolVersion": 1}})
        elif message.get("method") == "_auth/status" and mode == "error":
            send({"jsonrpc": "2.0", "id": message["id"],
                  "error": {"code": -32601, "message": "Method not found"}})
        elif message.get("method") == "_auth/status":
            send({"jsonrpc": "2.0", "id": message["id"], "result": {
                "authenticated": True, "authState": "vibe_home_env_file",
                "signOutAvailable": True, "customDomain": None}})
    if mode in ("stubborn", "polite"):
        while True:
            time.sleep(0.1)


if __name__ == "__main__":
    serve()
'''


class DoctorLiveWheelTest(unittest.TestCase):
    """The real Vibe 2.24.5 wheel, reached through the launcher."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.tool = self.tmp / "tools"
        self.tool.mkdir()
        (self.tool / "mistral-vibe").symlink_to(sys.prefix)
        self.vibe_home = self.tmp / "vibe-home"
        self.vibe_home.mkdir()
        (self.vibe_home / "config.toml").write_text(CONFIG, encoding="utf-8")
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.cwd = self.tmp / "cwd"
        self.cwd.mkdir()

    def run_doctor(self, extra_env=None):
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.home),
            "MISTRAL_ACP_VIBE_TOOL_DIR": str(self.tool),
            "VIBE_HOME": str(self.vibe_home),
            "VIBE_TEST_DISABLE_KEYRING": "1",
        }
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [str(ROOT / "vibe-acp-local"), "--doctor"],
            cwd=self.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def assert_python_line(self, line):
        self.assertTrue(line.startswith(PYTHON_PREFIX))
        self.assertEqual(os.path.realpath(line[len(PYTHON_PREFIX):]),
                         os.path.realpath(sys.executable))

    def test_doctor_all_ok_with_env_key(self):
        vibe_ver = version("mistral-vibe")
        self.assertIn(vibe_ver, vibe_session_model.VALIDATED_VERSIONS)
        (self.vibe_home / ".env").write_text(f"MISTRAL_API_KEY={KEY}\n", encoding="utf-8")
        result = self.run_doctor()
        self.assertEqual(result.returncode, 0)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[0], f"check uv-tool-dir: {self.tool} (MISTRAL_ACP_VIBE_TOOL_DIR)")
        self.assertEqual(lines[1], f"check vibe-home: {self.vibe_home} (VIBE_HOME)")
        self.assert_python_line(lines[2])
        self.assertEqual(lines[3:], [
            f"OK   vibe-version: {vibe_ver} (validated)",
            "OK   internals: 42 of 42 present",
            "OK   sign-in: authenticated (vibe_home_env_file)",
        ])
        self.assertEqual(result.stderr, "")
        self.assertNotIn(KEY, result.stdout + result.stderr)

    def test_doctor_not_signed_in(self):
        vibe_ver = version("mistral-vibe")
        self.assertIn(vibe_ver, vibe_session_model.VALIDATED_VERSIONS)
        result = self.run_doctor()
        self.assertEqual(result.returncode, 1)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[0], f"check uv-tool-dir: {self.tool} (MISTRAL_ACP_VIBE_TOOL_DIR)")
        self.assertEqual(lines[1], f"check vibe-home: {self.vibe_home} (VIBE_HOME)")
        self.assert_python_line(lines[2])
        self.assertEqual(lines[3:], [
            f"OK   vibe-version: {vibe_ver} (validated)",
            "OK   internals: 42 of 42 present",
            "FAIL sign-in: not authenticated",
        ])
        self.assertEqual(result.stderr, "")

    def test_doctor_ignores_a_key_in_its_environment(self):
        vibe_ver = version("mistral-vibe")
        self.assertIn(vibe_ver, vibe_session_model.VALIDATED_VERSIONS)
        result = self.run_doctor({"MISTRAL_API_KEY": KEY})
        self.assertEqual(result.returncode, 1)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[0], f"check uv-tool-dir: {self.tool} (MISTRAL_ACP_VIBE_TOOL_DIR)")
        self.assertEqual(lines[1], f"check vibe-home: {self.vibe_home} (VIBE_HOME)")
        self.assert_python_line(lines[2])
        self.assertEqual(lines[3:], [
            f"OK   vibe-version: {vibe_ver} (validated)",
            "OK   internals: 42 of 42 present",
            "FAIL sign-in: not authenticated",
        ])
        self.assertEqual(result.stderr, "")
        self.assertNotIn(KEY, result.stdout + result.stderr)


class DoctorFakeAgentTest(unittest.TestCase):
    """The real doctor.py beside a fake vibe_session_model.py."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.plugin = self.tmp / "plugin"
        self.plugin.mkdir()
        shutil.copyfile(ROOT / "doctor.py", self.plugin / "doctor.py")
        (self.plugin / "vibe_session_model.py").write_text(FAKE_SESSION_MODEL, encoding="utf-8")
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.vibe_home = self.tmp / "vibe-home"
        self.vibe_home.mkdir()
        self.cwd = self.tmp / "cwd"
        self.cwd.mkdir()
        self.started = self.plugin / "started.json"
        self.addCleanup(self.kill_child)

    def kill_child(self):
        if self.started.exists():
            pid = self.record()["pid"]
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def run_doctor(self, mode):
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.home),
            "VIBE_HOME": str(self.vibe_home),
            "VIBE_TEST_DISABLE_KEYRING": "1",
            "FAKE_MODE": mode,
            "FAKE_MARKER": "doctor-env-marker",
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

    def record(self):
        return json.loads(self.started.read_text(encoding="utf-8"))

    def assert_gone(self, pid):
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_doctor_reads_the_list_beside_it_and_skips_sign_in(self):
        vibe_ver = version("mistral-vibe")
        self.assertIn(vibe_ver, vibe_session_model.VALIDATED_VERSIONS)
        result = self.run_doctor("missing")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.splitlines(), [
            f"OK   vibe-python: {sys.executable}",
            f"OK   vibe-version: {vibe_ver} (validated)",
            "FAIL internals: missing fake.two:B.c",
            "SKIP sign-in: Vibe is not usable",
        ])
        self.assertEqual(result.stderr, "")
        self.assertFalse(self.started.exists())

    def test_doctor_reads_the_versions_beside_it(self):
        vibe_ver = version("mistral-vibe")
        result = self.run_doctor("unvalidated")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.splitlines(), [
            f"OK   vibe-python: {sys.executable}",
            f"FAIL vibe-version: {vibe_ver} (validated: 9.9.9)",
            "OK   internals: 3 of 3 present",
            "SKIP sign-in: Vibe is not usable",
        ])
        self.assertEqual(result.stderr, "")
        self.assertFalse(self.started.exists())

    def test_sign_in_exchange_with_fake_agent(self):
        vibe_ver = version("mistral-vibe")
        self.assertIn(vibe_ver, vibe_session_model.VALIDATED_VERSIONS)
        result = self.run_doctor("answer")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.splitlines(), [
            f"OK   vibe-python: {sys.executable}",
            f"OK   vibe-version: {vibe_ver} (validated)",
            "OK   internals: 3 of 3 present",
            "OK   sign-in: authenticated (vibe_home_env_file)",
        ])
        self.assertEqual(result.stderr, "")
        self.assertNotIn(KEY, result.stdout + result.stderr)
        record = self.record()
        self.assertEqual(record["argv"], [])
        self.assertEqual(record["isolated"], 1)
        self.assertEqual(record["executable"], sys.executable)
        self.assertEqual(record["marker"], "doctor-env-marker")
        self.assertEqual([r.get("method") for r in record["requests"]],
                         ["initialize", "_auth/status"])
        self.assertEqual(record["requests"][0]["params"], warm_session._INIT)
        self.assertEqual(record["requests"][1]["params"], {})
        for request in record["requests"]:
            self.assertEqual(request["jsonrpc"], "2.0")
            self.assertIn("id", request)
        self.assertNotEqual(record["requests"][0]["id"], record["requests"][1]["id"])
        self.assert_gone(record["pid"])

    def test_stubborn_child_is_killed(self):
        result = self.run_doctor("stubborn")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.splitlines()[-1],
                         "OK   sign-in: authenticated (vibe_home_env_file)")
        self.assertEqual(result.stderr, "")
        self.assert_gone(self.record()["pid"])

    def test_child_gets_sigterm_first(self):
        result = self.run_doctor("polite")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.splitlines()[-1],
                         "OK   sign-in: authenticated (vibe_home_env_file)")
        self.assertEqual(result.stderr, "")
        self.assertEqual((self.plugin / "terminated").read_text(encoding="utf-8"), "SIGTERM\n")
        self.assert_gone(self.record()["pid"])

    def test_child_exits_without_answer(self):
        result = self.run_doctor("silent-exit")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.splitlines()[-1], "FAIL sign-in: no answer")
        self.assertEqual(result.stderr, "")
        self.assertTrue(self.started.exists())
        self.assert_gone(self.record()["pid"])

    def test_error_answer_is_unreadable(self):
        result = self.run_doctor("error")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout.splitlines()[-1], "FAIL sign-in: unreadable answer")
        self.assertEqual(result.stderr, "")
        self.assert_gone(self.record()["pid"])


if __name__ == "__main__":
    unittest.main()
