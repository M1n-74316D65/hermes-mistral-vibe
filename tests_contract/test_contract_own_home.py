"""r14 contract tests: the plugin's Vibe home on the real launcher and the real Vibe 3.2.7 wheel against the local fake
(brief J1, J2 and A1; tests C1 to C4).

They run under the Python that has mistral-vibe 3.2.7 installed (the contract gate). Each run passes its whole
environment: HOME is a throwaway folder, every Vibe home Vibe may use holds the fake's config, and a signed-in home
holds an API key marker in its `.env` (Vibe then answers `authenticated (vibe_home_env_file)`). No real folder is read.
"""
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import fake_mistral
from test_contract_wire import CONFIG, OK_RESULT, VibeContractCase

ROOT = Path(__file__).resolve().parent.parent
KEY_A = "KEYMARK-home-a-not-a-real-provider-key"
KEY_B = "KEYMARK-home-b-not-a-real-provider-key"
KEY = "KEYMARK-not-a-real-provider-key"
PYTHON_PREFIX = "OK   vibe-python: "
CHECKS_OK = ["OK   vibe-version: 3.2.8 (validated)", "OK   internals: 23 of 23 present"]
SIGNED_IN = "OK   sign-in: authenticated (vibe_home_env_file)"
SIGNED_OUT = "FAIL sign-in: not authenticated"


class OwnHomeContractCase(VibeContractCase):
    """Helpers: throwaway folders, Vibe homes, the launcher started with a whole environment. No tests."""

    def setUp(self):
        self.fake = fake_mistral.FakeMistral("text")
        self.addCleanup(self.fake.stop)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.cwd = self.tmp / "cwd"
        self.home.mkdir()
        self.cwd.mkdir()
        self.data = self.home / ".local" / "share" / "hermes-mistral-acp"

    def vibe_home(self, folder, key=None):
        """A Vibe home with the fake's config, and `key` in its `.env` when given."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.toml").write_text(CONFIG.format(base=self.fake.base_url), encoding="utf-8")
        if key is not None:
            (folder / ".env").write_text(f"MISTRAL_API_KEY={key}\n", encoding="utf-8")
        return folder

    def tools(self, folder):
        """A tool folder whose `mistral-vibe` is the gate's Vibe 3.2.7 environment."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "mistral-vibe").symlink_to(sys.prefix)
        return folder

    def env(self, **extra):
        env = {"HOME": str(self.home), "PATH": "/usr/bin:/bin", "VIBE_TEST_DISABLE_KEYRING": "1"}
        env.update(extra)
        return env

    def doctor(self, env):
        return subprocess.run([str(ROOT / "vibe-acp-local"), "--doctor"], cwd=self.cwd, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)

    def assert_report(self, result, tools, shown, last):
        """The six lines of --doctor: the two checks, the Vibe Python, version, internals and `last`."""
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 6, result.stdout)
        self.assertEqual(lines[:2], [f"check uv-tool-dir: {tools}", f"check vibe-home: {shown}"])
        self.assertTrue(lines[2].startswith(PYTHON_PREFIX))
        self.assertEqual(os.path.realpath(lines[2][len(PYTHON_PREFIX):]), os.path.realpath(sys.executable))
        self.assertEqual(lines[3:5], CHECKS_OK)
        self.assertEqual(lines[5], last)
        self.assertEqual(result.returncode, 0 if last.startswith("OK") else 1)
        self.assertTrue(result.stdout.endswith("\n"))
        self.assertEqual(result.stderr, "")
        for key in (KEY, KEY_A, KEY_B):
            self.assertNotIn(key, result.stdout + result.stderr)

    def launch(self, env):
        """Start the launcher in turn mode (--hermes-native) with the whole environment `env`."""
        self.stderr_file = open(self.tmp / "vibe-stderr.log", "wb")
        self.addCleanup(self.stderr_file.close)
        self.proc = subprocess.Popen([str(ROOT / "vibe-acp-local"), "--hermes-native"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.stderr_file, cwd=self.cwd, env=env)
        self.deadline = time.monotonic() + 60.0
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.read_stdout, daemon=True)
        self.reader.start()
        self.addCleanup(self.stop_vibe)
        self.next_id = 0
        self.notifications = []

    def turn_key(self, env):
        """One turn (initialize, session/new, one completion); return the set of Authorization headers seen."""
        self.launch(env)
        answer, _ = self.call("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                             "clientInfo": {"name": "contract-test", "version": "0"}})
        self.assertIn("result", answer)
        answer, _ = self.call("session/new", {"cwd": str(self.cwd), "mcpServers": []})
        self.session_id = (answer.get("result") or {}).get("sessionId")
        self.assertIsInstance(self.session_id, str)
        answer, _, _ = self.complete(False)
        self.assertEqual(answer.get("result"), OK_RESULT)
        posts = self.fake.completion_posts()
        self.assertEqual(len(posts), 1)
        requests = self.fake.snapshot()
        self.assertGreater(len(requests), 0)
        return {entry["headers"].get("authorization") for entry in requests}


class OwnHomeContractTest(OwnHomeContractCase):
    def test_variable_home_on_the_wire(self):
        """C1: with MISTRAL_ACP_VIBE_HOME=A and VIBE_HOME=B, Vibe signs its requests with A's key."""
        home_a = self.vibe_home(self.tmp / "home-a", KEY_A)
        home_b = self.vibe_home(self.tmp / "home-b", KEY_B)
        tools = self.tools(self.tmp / "tools")
        env = self.env(MISTRAL_ACP_VIBE_TOOL_DIR=str(tools), MISTRAL_ACP_VIBE_HOME=str(home_a), VIBE_HOME=str(home_b))
        self.assertEqual(self.turn_key(env), {f"Bearer {KEY_A}"})

    def test_inherited_home_on_the_wire(self):
        """C1 (control): with VIBE_HOME=B alone, Vibe signs its requests with B's key."""
        self.vibe_home(self.tmp / "home-a", KEY_A)
        home_b = self.vibe_home(self.tmp / "home-b", KEY_B)
        tools = self.tools(self.tmp / "tools")
        env = self.env(MISTRAL_ACP_VIBE_TOOL_DIR=str(tools), VIBE_HOME=str(home_b))
        self.assertEqual(self.turn_key(env), {f"Bearer {KEY_B}"})

    def test_doctor_with_the_variable(self):
        """C2: --doctor reads the sign-in of MISTRAL_ACP_VIBE_HOME and shows that folder."""
        home_a = self.vibe_home(self.tmp / "home-a", KEY_A)
        home_b = self.vibe_home(self.tmp / "home-b", KEY_B)
        empty = self.vibe_home(self.tmp / "home-empty")
        tools = self.tools(self.tmp / "tools")
        result = self.doctor(self.env(MISTRAL_ACP_VIBE_TOOL_DIR=str(tools), MISTRAL_ACP_VIBE_HOME=str(home_a),
                                      VIBE_HOME=str(empty)))
        self.assert_report(result, f"{tools} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{home_a} (MISTRAL_ACP_VIBE_HOME)",
                           SIGNED_IN)
        result = self.doctor(self.env(MISTRAL_ACP_VIBE_TOOL_DIR=str(tools), MISTRAL_ACP_VIBE_HOME=str(empty),
                                      VIBE_HOME=str(home_b)))
        self.assert_report(result, f"{tools} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{empty} (MISTRAL_ACP_VIBE_HOME)",
                           SIGNED_OUT)

    def test_plugin_default_home(self):
        """C3 (A1): no variable at all: the plugin's own folders, their sign-in, and that key on the wire."""
        tools = self.tools(self.data / "tools")
        home = self.vibe_home(self.data / "vibe-home", KEY)
        self.vibe_home(self.home / ".vibe", KEY_B)
        env = self.env()
        result = self.doctor(env)
        self.assert_report(result, f"{tools} (plugin default)", f"{home} (plugin default)", SIGNED_IN)
        self.assertEqual(self.turn_key(env), {f"Bearer {KEY}"})


class MigrationContractTest(OwnHomeContractCase):
    """C4 (A1, B2): the installs measured by the preparation (MR:migration S1 to S7, plus S8), on the real wheel; S6,
    a uv tool Vibe, uses the two variables the README gives it, and without them it is refused."""

    def test_installs(self):
        data = self.data
        versioned_tools, readme_tools = data / "vibe-3.2.7-tools", data / "tools"
        plugin_home, readme_home = data / "vibe-home", data / "tools" / "vibe-home"
        uv_tools, dot_vibe = self.home / ".local" / "share" / "uv" / "tools", self.home / ".vibe"
        cases = [
            ("S1", versioned_tools, plugin_home,
             {"MISTRAL_ACP_VIBE_TOOL_DIR": str(versioned_tools), "VIBE_HOME": str(plugin_home),
              "VIBE_CLI_OIDC_FLOW": "device"},
             f"{versioned_tools} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{plugin_home} (VIBE_HOME)", SIGNED_IN),
            ("S2", versioned_tools, plugin_home, {"MISTRAL_ACP_VIBE_TOOL_DIR": str(versioned_tools)},
             f"{versioned_tools} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{plugin_home} (plugin default)", SIGNED_IN),
            ("S3", versioned_tools, plugin_home,
             {"MISTRAL_ACP_VIBE_TOOL_DIR": str(versioned_tools), "MISTRAL_ACP_VIBE_HOME": str(plugin_home)},
             f"{versioned_tools} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{plugin_home} (MISTRAL_ACP_VIBE_HOME)", SIGNED_IN),
            ("S4", readme_tools, readme_home,
             {"MISTRAL_ACP_VIBE_TOOL_DIR": str(readme_tools), "VIBE_HOME": str(readme_home)},
             f"{readme_tools} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{readme_home} (VIBE_HOME)", SIGNED_IN),
            ("S5", readme_tools, readme_home, {"VIBE_HOME": str(readme_home)},
             f"{readme_tools} (plugin default)", f"{readme_home} (VIBE_HOME)", SIGNED_IN),
            ("S6", uv_tools, dot_vibe,
             {"MISTRAL_ACP_VIBE_TOOL_DIR": str(uv_tools), "MISTRAL_ACP_VIBE_HOME": str(dot_vibe)},
             f"{uv_tools} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{dot_vibe} (MISTRAL_ACP_VIBE_HOME)", SIGNED_IN),
            ("S8", readme_tools, dot_vibe, {"MISTRAL_ACP_VIBE_TOOL_DIR": str(readme_tools)},
             f"{readme_tools} (MISTRAL_ACP_VIBE_TOOL_DIR)", f"{plugin_home} (plugin default)", SIGNED_OUT),
        ]
        self.assertEqual([case[0] for case in cases], ["S1", "S2", "S3", "S4", "S5", "S6", "S8"])
        for name, tools, signed_home, extra, shown_tools, shown_home, last in cases:
            with self.subTest(case=name):
                self.tools(tools)
                self.vibe_home(signed_home, KEY)
                if name == "S8":
                    self.vibe_home(plugin_home)
                self.assert_report(self.doctor(self.env(**extra)), shown_tools, shown_home, last)
                self.assertFalse(dot_vibe.exists() and name not in ("S6", "S8"))
            shutil.rmtree(self.home / ".local", ignore_errors=True)
            shutil.rmtree(dot_vibe, ignore_errors=True)
        missing = readme_tools / "mistral-vibe" / "bin" / "python"
        refused = (f"check uv-tool-dir: {readme_tools} (plugin default)\n"
                   f"check vibe-home: {plugin_home} (plugin default)\n"
                   f"FAIL vibe-python: not found at {missing}\n")
        with self.subTest(case="S7"):
            result = self.doctor(self.env())
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, refused)
            self.assertEqual(result.stderr, "")
            self.assertEqual(sorted(os.listdir(self.home)), [])
        with self.subTest(case="S6 without the variables"):
            self.tools(uv_tools)
            self.vibe_home(dot_vibe, KEY)
            result = self.doctor(self.env(UV_TOOL_DIR=str(uv_tools)))
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, refused)
            self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
