"""r13a contract tests S1 to S3 (brief E1, E3; facts F2 to F4): Vibe's own stream guard stalls
against fake_stall.StallFake, on the real launcher and the real Vibe 3.2.7 wheel.

The config sets Vibe's `api_timeout` to 2 s and `api_stream_idle_timeout` to 1 s, shorter than Hermes'
windows, so Vibe's guard ends the reply first in S1 and S2 (the stall reaches the generic internal-error
boundary, not the watchdog's timeout answer) and the extension's watchdog first in S3 (control: the
watchdog's own window answer keeps its text and data). S1 and S2 fail on today's
`vibe_native_completion.py`, which answers a Vibe stall as the extension's timeout; S3 passes today too.
"""
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import fake_stall
from test_contract_wire import VibeContractCase

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
PROCESS_LIMIT = 60.0
CONFIG = """enable_update_checks = false
api_timeout = 2.0
api_stream_idle_timeout = 1.0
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
GENERIC = {"code": -32603, "message": "Internal error",
           "data": {"details": "Hermes native completion failed (StreamStalledError)"}}
WINDOWS = {"firstToken": 60, "idle": 30, "total": 120}
SHORT = {"firstToken": 1, "idle": 1, "total": 120}


class ContractStallTest(VibeContractCase):
    """S1 to S3 on the real launcher and wheel; `start(stall)` uses StallFake and this module's CONFIG."""

    def start(self, stall):
        """VibeContractCase.start's steps, with fake_stall.StallFake and this module's CONFIG."""
        self.fake = fake_stall.StallFake(stall)
        self.addCleanup(self.fake.stop)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        vibe_home = self.tmp / "vibe-home"
        tools = self.tmp / "tools"
        home = self.tmp / "home"
        self.cwd = self.tmp / "cwd"
        for folder in (vibe_home, tools, home, self.cwd):
            folder.mkdir()
        (vibe_home / ".env").write_text(f"MISTRAL_API_KEY={KEY}\n", encoding="utf-8")
        (vibe_home / "config.toml").write_text(CONFIG.format(base=self.fake.base_url), encoding="utf-8")
        (tools / "mistral-vibe").symlink_to(sys.prefix)
        env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "VIBE_HOME": str(vibe_home),
               "VIBE_TEST_DISABLE_KEYRING": "1", "MISTRAL_ACP_VIBE_TOOL_DIR": str(tools)}
        self.stderr_file = open(self.tmp / "vibe-stderr.log", "wb")
        self.addCleanup(self.stderr_file.close)
        self.proc = subprocess.Popen([str(ROOT / "vibe-acp-local"), "--hermes-native"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.stderr_file, cwd=self.cwd, env=env)
        self.deadline = time.monotonic() + PROCESS_LIMIT
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.read_stdout, daemon=True)
        self.reader.start()
        self.addCleanup(self.stop_vibe)
        self.next_id = 0
        self.notifications = []

    def texts(self, notes):
        """The text of each agent_message_chunk update of `notes`."""
        return [params["update"]["content"]["text"]
                for params in self.updates(notes, "agent_message_chunk")]

    def test_guard_stall_before_output_is_internal_error(self):
        """S1 (E1, F3): a silent stream stalls Vibe's guard twice (two POSTs), answered as the generic error."""
        self.open_session("silent")
        answer, seconds, notes = self.complete(True, timeouts=WINDOWS)
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"], GENERIC)
        self.assertEqual(len(self.fake.completion_posts()), 2)
        self.assertLess(seconds, 15)
        self.assertEqual(self.texts(notes), [])

    def test_guard_stall_after_output_is_internal_error(self):
        """S2 (E1, F3, Décision 5): one chunk then silence; the stall's retry ends the call, one POST."""
        self.open_session("one_then_silent")
        answer, seconds, notes = self.complete(True, timeouts=WINDOWS)
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"], GENERIC)
        self.assertEqual(len(self.fake.completion_posts()), 1)
        self.assertLess(seconds, 15)
        self.assertEqual(self.texts(notes), ["O"])

    def test_watchdog_before_guard_keeps_its_window(self):
        """S3 (E3, control): the extension's 1 s first-token window expires before Vibe's 2 s guard."""
        self.open_session("silent")
        answer, seconds, _ = self.complete(True, timeouts=SHORT)
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"], {
            "code": -32602,
            "message": "Mistral Vibe sent no completion progress for 1 seconds",
            "data": {"timeout": "firstToken", "seconds": 1.0}})
        self.assertLess(seconds, 10)


if __name__ == "__main__":
    unittest.main()
