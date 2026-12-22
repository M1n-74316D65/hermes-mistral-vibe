"""Hermes-side tests H1 to H5 (brief C2, C3 and B3): what one turn of Hermes v1.0.7 shows when Vibe cannot
start, under Hermes' runtime Python, through Hermes' real turn loop (`AIAgent.run_conversation`), the plugin's real
client and warm pool and the real launcher.

Each turn runs in a child process of its own with its whole environment (throwaway HOME and HERMES_HOME), so that the
launcher sees exactly the variables of the case. In the child, Hermes' `hermes_bootstrap` module is replaced by a stub
before Hermes' turn loop is imported (the real one acts on the live install), Hermes' own waits are recorded, not
slept, and every start of the launcher is counted. Vibe is a fake `mistral-vibe/bin/python`: for the P cases it runs
the plugin's real vibe_session_model.py under this Python with `-I -S` (no site-packages, so no Vibe), through a
runner that may add a fake `mistral-vibe` distribution.
"""
import importlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_start_failure_hermes"
MESSAGE = (
    "Mistral Vibe could not start. The plugin did not start it, for one of these reasons: no Vibe where the plugin "
    "looks for it, a Vibe version not validated with the plugin, Vibe internals the plugin needs are missing, "
    "MISTRAL_ACP_VIBE_TOOL_DIR or MISTRAL_ACP_VIBE_HOME is not an absolute path, or there is no default folder "
    "because neither XDG_DATA_HOME nor HOME is an absolute path. Run vibe-acp-local --doctor from the plugin's "
    "folder, with the environment Hermes runs in, to see which, and see the Install section of the plugin's README.")
HINT = "The plugin's launcher vibe-acp-local is missing: reinstall the plugin."
CONFIG = ('{"model": {"provider": "openrouter", "default": "anthropic/claude-sonnet-4"}, '
          '"auxiliary": {"title_generation": {"model_upgrade_enabled": false}}}\n')
RUNNER = '''import os
import runpy
import sys

case, rest = sys.argv[1], sys.argv[2:]
while rest and rest[0].startswith("-"):
    rest = rest[1:]
script, args = rest[0], rest[1:]
if case in ("p2", "p3"):
    version = "3.2.6" if case == "p2" else "3.2.7"
    site = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site-" + case)
    info = os.path.join(site, "mistral_vibe-" + version + ".dist-info")
    os.makedirs(info, exist_ok=True)
    with open(os.path.join(info, "METADATA"), "w", encoding="utf-8") as handle:
        handle.write("Metadata-Version: 2.1\\nName: mistral-vibe\\nVersion: " + version + "\\n")
    sys.path.insert(0, site)
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
'''
DRIVER = '''import importlib
import importlib.util
import json
import socket
import subprocess
import sys
import types
from unittest.mock import patch

root, out = sys.argv[1], sys.argv[2]
stub = types.ModuleType("hermes_bootstrap")
stub._happy_eyeballs_create_connection = socket.create_connection
sys.modules["hermes_bootstrap"] = stub
spec = importlib.util.spec_from_file_location("mistral_acp_start_failure_child", root + "/__init__.py",
                                              submodule_search_locations=[root])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
launches = []
real_popen = subprocess.Popen


class CountingPopen(real_popen):
    def __init__(self, args, *rest, **kwargs):
        if isinstance(args, (list, tuple)) and args and str(args[0]).endswith("/vibe-acp-local"):
            launches.append([str(arg) for arg in args[1:]])
        super().__init__(args, *rest, **kwargs)


subprocess.Popen = CountingPopen
CCH = importlib.import_module("agent.chat_completion_helpers")
TAE = importlib.import_module("agent.turn_api_error")
TRA = importlib.import_module("agent.turn_recovery_autorecover")
AIAgent = importlib.import_module("run_agent").AIAgent
waits = []
with patch.object(TAE, "compute_error_backoff", lambda *a, **k: waits.append("backoff") or 0.0), \\
        patch.object(TRA, "ladder_wait_seconds", lambda *a, **k: waits.append("ladder") or 0.0), \\
        patch.object(CCH, "_wait_stream_retry_backoff", lambda *a, **k: waits.append("reconnect")):
    agent = AIAgent(model="mistral-5-0-flash", provider="mistral-acp", base_url=plugin._client.marker_base_url,
                    api_key="", api_mode="chat_completions", quiet_mode=True, skip_memory=True,
                    skip_background_review=True, skip_context_files=True, save_trajectories=False,
                    session_id="start-failure-turn", platform="cli", max_iterations=4, enabled_toolsets=[])
    result = agent.run_conversation("Reply with OK.")
with open(out, "w", encoding="utf-8") as handle:
    json.dump({"launches": launches, "waits": waits, "failed": result.get("failed"),
               "failure_reason": str(result.get("failure_reason")), "final": result.get("final_response")}, handle)
'''

plugin = None
warm = None


def setUpModule():
    global plugin, warm
    if "hermes_bootstrap" not in sys.modules:
        stub = types.ModuleType("hermes_bootstrap")
        stub._happy_eyeballs_create_connection = socket.create_connection
        sys.modules["hermes_bootstrap"] = stub
    spec = importlib.util.spec_from_file_location(PLUGIN_NAME, ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    spec.loader.exec_module(module)
    plugin = module
    warm = sys.modules[PLUGIN_NAME + ".warm_session"]


def tearDownModule():
    for name in [n for n in sys.modules if n == PLUGIN_NAME or n.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


class StartFailureTurnTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for folder in ("home", "hermes-home", "cwd", "empty", "runner"):
            os.makedirs(os.path.join(self.tmp, folder))
        with open(os.path.join(self.tmp, "hermes-home", "config.yaml"), "w", encoding="utf-8") as handle:
            handle.write(CONFIG)
        with open(os.path.join(self.tmp, "runner", "run.py"), "w", encoding="utf-8") as handle:
            handle.write(RUNNER)
        self.hermes_root = str(Path(importlib.util.find_spec("run_agent").origin).parent)

    def fake_python(self, body):
        """A fake Vibe in <tmp>/tools: a shell script with `body`."""
        path = os.path.join(self.tmp, "tools", "mistral-vibe", "bin", "python")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\n" + body + "\n")
        os.chmod(path, 0o755)

    def turn(self, **variables):
        """One turn in a child process; returns what the child recorded."""
        env = {"HOME": os.path.join(self.tmp, "home"), "HERMES_HOME": os.path.join(self.tmp, "hermes-home"),
               "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8", "PYTHONPATH": self.hermes_root,
               "MISTRAL_ACP_VIBE_TOOL_DIR": os.path.join(self.tmp, "tools"),
               "VIBE_HOME": os.path.join(self.tmp, "vibe-home")}
        env.update(variables)
        env = {name: value for name, value in env.items() if value is not None}
        out = os.path.join(self.tmp, "turn.json")
        child = subprocess.run([sys.executable, "-B", "-c", DRIVER, str(ROOT), out], cwd=os.path.join(self.tmp, "cwd"),
                               env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240)
        self.assertEqual(child.returncode, 0, child.stderr[-2000:])
        with open(out, encoding="utf-8") as handle:
            return json.load(handle)

    def runner_python(self, case):
        run = os.path.join(self.tmp, "runner", "run.py")
        self.fake_python(f'exec "{sys.executable}" -I -S "{run}" {case} "$@"')

    def test_each_cause_one_call_no_wait_fixed_message(self):
        """H1 (C3): for each refusal that exits 78, one start of the launcher, no wait, `format_error`, and Hermes
        shows the plugin's fixed message alone."""
        cases = [
            ("tool dir relative", None, {"MISTRAL_ACP_VIBE_TOOL_DIR": "rel-tools"}),
            ("no default folder", None, {"MISTRAL_ACP_VIBE_TOOL_DIR": None, "HOME": "rel-home"}),
            ("vibe home relative", None, {"MISTRAL_ACP_VIBE_HOME": "rel-vibe-home"}),
            ("no Vibe", None, {"MISTRAL_ACP_VIBE_TOOL_DIR": os.path.join(self.tmp, "empty")}),
            ("not installed", "p1", {}),
            ("not validated", "p2", {}),
            ("internals missing", "p3", {}),
        ]
        self.assertEqual(len(cases), 7)
        for name, runner, variables in cases:
            with self.subTest(case=name):
                if runner:
                    self.runner_python(runner)
                record = self.turn(**variables)
                self.assertEqual(len(record["launches"]), 1)
                self.assertEqual(record["launches"][0], ["--hermes-native"])
                self.assertEqual(record["waits"], [])
                self.assertIs(record["failed"], True)
                self.assertEqual(record["failure_reason"], "format_error")
                self.assertEqual(record["final"], MESSAGE)
                self.assertNotIn(self.tmp, record["final"])

    def test_other_start_failures_keep_hermes_policy(self):
        """H2 (C3, controls): a Vibe that exits 1 before any answer, or exits 78 after writing a line, is not the
        plugin's refusal: Hermes retries it as before (three starts, `unknown`) and the fixed message is absent."""
        cases = [
            ("exit 1 before any answer", 'echo "Fatal: something else broke" >&2\nexit 1'),
            ("exit 78 after a line", 'echo "not a JSON line"\nread -r request\nexit 78'),
        ]
        self.assertEqual(len(cases), 2)
        for name, body in cases:
            with self.subTest(case=name):
                self.fake_python(body)
                record = self.turn()
                self.assertEqual(len(record["launches"]), 3)
                self.assertNotEqual(record["waits"], [])
                self.assertEqual(record["failure_reason"], "unknown")
                self.assertNotIn("could not start", record["final"])
                self.assertNotIn(MESSAGE, record["final"])


class StartFailureHookTest(unittest.TestCase):
    def test_classification_hook(self):
        """H3 (C3): the profile hook gives VibeNotStarted the fixed message, no retry, no fallback; other errors
        keep their verdict; the message holds no path and no value read from the environment."""
        self.assertEqual(plugin.NOT_STARTED_MESSAGE, MESSAGE)
        self.assertEqual(warm.LAUNCH_REFUSED, 78)
        self.assertTrue(issubclass(warm.VibeNotStarted, RuntimeError))
        error = warm.VibeNotStarted("Mistral Vibe ACP could not start Vibe: /some/path (plugin default)")
        self.assertEqual(plugin.classify_vibe_error(error), {
            "reason": "format_error", "retryable": False, "should_fallback": False,
            "error_context": {"display_message": MESSAGE}})
        self.assertIsNone(plugin.classify_vibe_error(RuntimeError("Mistral Vibe ACP worker exited: boom")))
        for forbidden in ("/", "~", "$", "\n"):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, MESSAGE)

    def test_exit_status_read_after_end_of_output(self):
        """H5 (C2): when the exit status is not known yet at the end of the output, the worker waits for it (0.5 s at
        most) before it tells the plugin's refusal (78) from any other end."""
        class Proc:
            def __init__(self, code):
                self.code, self.waited = code, []

            def poll(self):
                return None

            def wait(self, timeout=None):
                self.waited.append(timeout)
                return self.code

        cases = [(78, True), (1, False), (0, False)]
        self.assertEqual(len(cases), 3)
        for code, refused in cases:
            with self.subTest(code=code):
                worker = warm.Worker.__new__(warm.Worker)
                worker.owner = plugin._client.__new__(plugin._client)
                worker.errors = threading.Thread(target=lambda: None)
                worker.errors.start()
                worker.stderr = ["refused for a test"]
                worker.proc = Proc(code)
                error = worker._failed()
                self.assertEqual(worker.proc.waited, [0.5])
                self.assertIs(isinstance(error, warm.VibeNotStarted), refused)
                self.assertIsInstance(error, RuntimeError)

    def test_missing_launcher_hint(self):
        """H4 (B2): when the launcher itself is missing, Hermes' refusal ends with the plugin's hint, which names
        no uv tool."""
        self.assertEqual(plugin.VibeTransport.missing_command_hint, HINT)
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base, True)
        missing = os.path.join(base, "gone", "vibe-acp-local")
        client = plugin._client(acp_command=missing, acp_args=["--hermes-native"])
        with self.assertRaises(RuntimeError) as caught:
            client._spawn()
        self.assertEqual(str(caught.exception), f"Could not start {client.label} command '{missing}'. {HINT}")
        self.assertNotIn("uv tool", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
