"""r10 contract tests: the models Vibe 3.2.7 offers and the MISTRAL_ACP_VIBE_TOOL_DIR variable, on the real
launcher and the real wheel against the local fake (brief criteria 1, 2 and 6, tests C1 and C2).

They run under the Python that has mistral-vibe 3.2.7 installed (the contract gate). C1 uses the stock contract
start (UV_TOOL_DIR); C2 points MISTRAL_ACP_VIBE_TOOL_DIR at the tools folder and UV_TOOL_DIR at an empty one.
"""
import ast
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
from test_contract_wire import VibeContractCase

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
VAR = "MISTRAL_ACP_VIBE_TOOL_DIR"
PYTHON_PREFIX = "OK   vibe-python: "
SIGNED_IN = "OK   sign-in: authenticated (vibe_home_env_file)"
# Vibe 3.2.7 without a reachable model catalog (the fake answers 404) offers only its built-in model (F10).
OFFERED = ["mistral-large-4-0"]
OK_RESULT = {
    "message": {"content": "OK"},
    "model": "mistral-large-4-0",
    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 0},
    "finishReason": "stop",
}
CONFIG = """enable_update_checks = false
api_timeout = 5.0
api_retry_max_elapsed_time = 2.0
vibe_base_url = "{base}"
vibe_code_sessions_base_url = "{base}"

[[providers]]
name = "mistral"
api_base = "{base}/v1"
api_key_env_var = "MISTRAL_API_KEY"
backend = "mistral"
browser_auth_base_url = "{base}"
browser_auth_api_base_url = "{base}"
"""


def profile_keywords():
    """The `fallback_models` and `model_aliases` keywords of the one `MistralACPProfile(...)` call in `__init__.py`.

    Read with `ast` only: the plugin is never imported (no Hermes import, no `vibe` import).
    """
    tree = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "DEFAULT_MODEL_ALIASES":
                constants["DEFAULT_MODEL_ALIASES"] = ast.literal_eval(node.value)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "MistralACPProfile"]
    assert len(calls) == 1, f"expected exactly one MistralACPProfile call, found {len(calls)}"
    resolved = {}
    for keyword in calls[0].keywords:
        if keyword.arg == "fallback_models":
            resolved[keyword.arg] = ast.literal_eval(keyword.value)
        elif keyword.arg == "model_aliases":
            node = keyword.value
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict"
                    and len(node.args) == 1 and isinstance(node.args[0], ast.Name)
                    and node.args[0].id in constants and not node.keywords):
                resolved[keyword.arg] = dict(constants[node.args[0].id])
            else:
                resolved[keyword.arg] = ast.literal_eval(node)
    return resolved


class ModelsContractCase(VibeContractCase):
    """Helpers: a home where MISTRAL_ACP_VIBE_TOOL_DIR selects the real Vibe and UV_TOOL_DIR an empty folder.

    No tests in this class.
    """

    def make_home(self, fake):
        """Temp folders and the launcher's environment; the fake's base URL goes into the Vibe config."""
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.vibe_home = self.tmp / "vibe-home"
        self.tools = self.tmp / "tools"
        self.empty_tools = self.tmp / "empty-tools"
        home = self.tmp / "home"
        self.cwd = self.tmp / "cwd"
        for folder in (self.vibe_home, self.tools, self.empty_tools, home, self.cwd):
            folder.mkdir()
        (self.vibe_home / ".env").write_text(f"MISTRAL_API_KEY={KEY}\n", encoding="utf-8")
        (self.vibe_home / "config.toml").write_text(CONFIG.format(base=fake.base_url), encoding="utf-8")
        (self.tools / "mistral-vibe").symlink_to(sys.prefix)
        return {"HOME": str(home), "PATH": "/usr/bin:/bin", "VIBE_HOME": str(self.vibe_home),
                "VIBE_TEST_DISABLE_KEYRING": "1", VAR: str(self.tools), "UV_TOOL_DIR": str(self.empty_tools)}

    def start_launcher(self, args, env):
        """Start the launcher with `args` and the whole environment `env`; the fake is already running."""
        self.stderr_file = open(self.tmp / "vibe-stderr.log", "wb")
        self.addCleanup(self.stderr_file.close)
        self.proc = subprocess.Popen([str(ROOT / "vibe-acp-local"), *args], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.stderr_file, cwd=self.cwd, env=env)
        self.deadline = time.monotonic() + 60.0
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.read_stdout, daemon=True)
        self.reader.start()
        self.addCleanup(self.stop_vibe)
        self.next_id = 0
        self.notifications = []

    def session_new(self):
        """initialize then session/new, exactly as open_session does; return the whole session/new answer."""
        answer, _ = self.call("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                             "clientInfo": {"name": "contract-test", "version": "0"}})
        self.assertIn("result", answer)
        answer, _ = self.call("session/new", {"cwd": str(self.cwd), "mcpServers": []})
        self.session_id = (answer.get("result") or {}).get("sessionId")
        self.assertIsInstance(self.session_id, str)
        return answer


class ContractModelsTest(ModelsContractCase):
    """C1 and C2: the announced models and the tool-dir variable, on the real launcher and the real wheel."""

    def test_vibe_offers_the_announced_models(self):
        self.start("text")
        answer = self.session_new()
        options = [option for option in answer["result"]["configOptions"] if option.get("id") == "model"]
        self.assertEqual(len(options), 1)
        option = options[0]
        self.assertEqual(option["currentValue"], "mistral-large-4-0")
        self.assertEqual([item.get("value") for item in option["options"]], OFFERED)
        keywords = profile_keywords()
        # The fallback is Vibe 3.2.7's built-in default model, the one model this fake (no catalog) offers.
        self.assertEqual(keywords["fallback_models"], ("mistral-large-4-0",))
        for value in keywords["fallback_models"]:
            self.assertIn(value, OFFERED)
        self.assertEqual(keywords["model_aliases"], {
            "mistral-5-flash": "mistral-5-0-flash",
            "mistral-5-nano": "mistral-5-0-nano",
            "mistral-large": "mistral-large-4-0",
        })

    def test_tool_dir_variable_on_the_real_wheel(self):
        self.fake = fake_mistral.FakeMistral("text")
        self.addCleanup(self.fake.stop)
        env = self.make_home(self.fake)
        result = subprocess.run([str(ROOT / "vibe-acp-local"), "--doctor"], cwd=self.cwd, env=env,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")
        self.assertTrue(result.stdout.endswith("\n"))
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[0], f"check uv-tool-dir: {self.tools} ({VAR})")
        self.assertEqual(lines[1], f"check vibe-home: {self.vibe_home} (VIBE_HOME)")
        self.assertTrue(lines[2].startswith(PYTHON_PREFIX))
        self.assertEqual(os.path.realpath(lines[2][len(PYTHON_PREFIX):]), os.path.realpath(sys.executable))
        self.assertEqual(lines[3], "OK   vibe-version: 3.2.8 (validated)")
        self.assertEqual(lines[4], "OK   internals: 42 of 42 present")
        self.assertEqual(lines[5], SIGNED_IN)
        self.assertNotIn(KEY, result.stdout)
        self.start_launcher(["--hermes-native"], env)
        self.session_new()
        answer, _, _ = self.complete(False)
        self.assertNotIn("error", answer)
        self.assertEqual(answer["result"], OK_RESULT)
        posts = [entry for entry in self.fake.snapshot() if entry["method"] == "POST"]
        self.assertGreater(len(posts), 0)
        for entry in posts:
            self.assertEqual(entry["headers"].get("authorization"), f"Bearer {KEY}")
        self.assertEqual(os.listdir(self.empty_tools), [])


if __name__ == "__main__":
    unittest.main()
