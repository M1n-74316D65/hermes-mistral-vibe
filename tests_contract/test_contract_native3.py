"""r11 contract tests C1 to C8: the real launcher and the real Vibe 3.2.7 wheel against fake_mistral.py.

Written before the r11 change: they describe the 3.2.7 behaviour of the brief (N4 to N10, N15; facts F4, F7,
F8, F11, F12, F14, F16) and fail on today's code. They run under the Python that has mistral-vibe 3.2.7
installed (the contract gate), like test_contract_wire.py, and import only VibeContractCase from it. C2 and
C5 need their own config text, so the class overrides start() with VibeContractCase.start's steps and a
per-test config; the config is written before Vibe starts and cannot be rewritten after.
"""
import json
import queue
import shutil
import signal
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
PROCESS_LIMIT = 60.0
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
# C2: the harness's own retry budget, the rest as CONFIG; N10 bounds it per call.
RETRY_CONFIG = CONFIG.replace("api_retry_max_elapsed_time = 2.0", "api_retry_max_elapsed_time = 300.0")
# C5: a stdio MCP server of Vibe's own config whose command writes a marker file (N4, F11).
MCP_CONFIG = CONFIG + """
[[mcp_servers]]
name = "marker"
transport = "stdio"
command = ["/bin/sh", "-c", "echo started >> {marker}"]
"""
MODEL_REFUSED = "Vibe runtime did not activate the requested model"


class ContractNative3Test(VibeContractCase):
    """C1 to C8 on the real launcher and wheel; `config_text` selects the config start() writes."""

    config_text = CONFIG

    def start(self, scenario):
        """VibeContractCase.start's steps, writing this test's `config_text` instead of the module CONFIG."""
        self.fake = fake_mistral.FakeMistral(scenario)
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
        (vibe_home / "config.toml").write_text(
            self.config_text.format(base=self.fake.base_url, marker=str(self.marker_path())), encoding="utf-8")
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

    def marker_path(self):
        """The absolute marker file C5's MCP command would write; known once start() made self.tmp."""
        return self.tmp / "mcp-marker"

    def complete_params(self, messages, model=None, stream=False, timeouts=None, session_id=None):
        """The params complete() builds, with the messages, model, stream, timeouts and session chosen here."""
        params = {"sessionId": self.session_id if session_id is None else session_id,
                  "model": model, "messages": messages, "tools": [], "toolChoice": None, "stream": stream}
        if timeouts is not None:
            params["timeouts"] = timeouts
        return params

    def complete_with(self, messages, **kwargs):
        """One _hermes/v1/complete with these messages and params; return (answer, seconds)."""
        answer, seconds = self.call("_hermes/v1/complete", self.complete_params(messages, **kwargs))
        return answer, seconds

    def open_session_answer(self, scenario):
        """open_session's steps, but return the whole session/new answer (C8 reads its model option)."""
        self.start(scenario)
        answer, _ = self.call("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                             "clientInfo": {"name": "contract-test", "version": "0"}})
        self.assertIn("result", answer)
        answer, _ = self.call("session/new", {"cwd": str(self.cwd), "mcpServers": []})
        self.session_id = (answer.get("result") or {}).get("sessionId")
        self.assertIsInstance(self.session_id, str)
        return answer

    def test_wire_conversion(self):
        """C1 (F8): three conversation shapes give the measured wire messages on the completion POST."""
        self.open_session("text")
        cases = [
            ("two_tool_calls_two_results",
             [{"role": "user", "content": "read two"},
              {"role": "assistant", "content": None, "tool_calls": [
                  {"id": "call_a", "type": "function",
                   "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}},
                  {"id": "call_b", "type": "function",
                   "function": {"name": "read_file", "arguments": "{\"path\": \"b\"}"}}]},
              {"role": "tool", "tool_call_id": "call_a", "content": "AAA"},
              {"role": "tool", "tool_call_id": "call_b", "content": [{"type": "text", "text": "BBB"}]}],
             [{"content": "read two", "role": "user"},
              {"content": None, "prefix": False, "role": "assistant", "tool_calls": [
                  {"function": {"arguments": "{\"path\": \"a\"}", "name": "read_file"},
                   "id": "call_a", "index": 0, "type": "function"},
                  {"function": {"arguments": "{\"path\": \"b\"}", "name": "read_file"},
                   "id": "call_b", "index": 0, "type": "function"}]},
              {"content": "AAA", "name": "read_file", "role": "tool", "tool_call_id": "call_a"},
              {"content": "BBB", "name": "read_file", "role": "tool", "tool_call_id": "call_b"}]),
            ("assistant_reasoning",
             [{"role": "user", "content": "hi"},
              {"role": "assistant", "content": "answer", "reasoning_content": "KEYMARK-thought"},
              {"role": "user", "content": "again"}],
             [{"content": "hi", "role": "user"},
              {"content": [{"thinking": [{"text": "KEYMARK-thought", "type": "text"}], "type": "thinking"},
                           {"text": "answer", "type": "text"}],
               "prefix": False, "role": "assistant"},
              {"content": "again", "role": "user"}]),
            ("assistant_null_no_calls",
             [{"role": "user", "content": "hi"},
              {"role": "assistant", "content": None},
              {"role": "user", "content": "again"}],
             [{"content": "hi", "role": "user"},
              {"content": None, "prefix": False, "role": "assistant"},
              {"content": "again", "role": "user"}]),
        ]
        self.assertEqual(len(cases), 3)
        for name, messages, wire in cases:
            with self.subTest(shape=name):
                answer, _ = self.complete_with(messages)
                self.assertNotIn("error", answer)
                posts = self.fake.completion_posts()
                self.assertGreater(len(posts), 0)
                self.assertEqual(posts[-1]["json"]["messages"], wire)

    def test_retry_bound(self):
        """C2 (N10): a persistent 429 answers as the 429 backend error, not a timeout, inside the window."""
        self.config_text = RETRY_CONFIG
        self.open_session("429_always")
        answer, seconds, _ = self.complete(True, timeouts={"firstToken": 12, "idle": 5, "total": 30})
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"]["code"], -32603)
        self.assertEqual(answer["error"]["data"]["details"], "Mistral API error")
        self.assertEqual(answer["error"]["data"]["backend"]["status"], 429)
        self.assertLess(seconds, 12)
        self.assertGreater(len(self.fake.completion_posts()), 0)

    def test_static_key_401_one_request(self):
        """C3 (N6, F4): a static key's 401 is answered after exactly one completion POST."""
        self.open_session("http_error")
        self.fake.error_status = 401
        self.fake.error_body = {"detail": "Unauthorized"}
        answer, _, _ = self.complete(False)
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"]["code"], -32603)
        self.assertEqual(answer["error"]["data"], {
            "details": "Mistral API error",
            "backend": {"status": 401, "message": "Unauthorized", "type": None, "code": None}})
        self.assertEqual(len(self.fake.completion_posts()), 1)

    def test_unexpected_error_is_clean(self):
        """C4 (N7, F7): bad params answer RequestError; no traceback, no root error, no key anywhere."""
        self.open_session("text")
        answers = []
        answer, _ = self.call("_hermes/v1/complete", self.complete_params(
            [{"role": "user", "content": "Reply with OK."}], session_id="no-such-session"))
        answers.append(answer)
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"]["code"], -32602)
        answer, _ = self.call("_hermes/v1/complete", self.complete_params([1]))
        answers.append(answer)
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"]["code"], -32602)
        self.stop_vibe()
        stderr = (self.tmp / "vibe-stderr.log").read_text(encoding="utf-8", errors="replace")
        self.assertNotIn("Traceback", stderr)
        self.assertEqual([line for line in stderr.splitlines() if line.startswith("ERROR:root")], [])
        for item in answers:
            self.assertNotIn(KEY, json.dumps(item))
        self.assertNotIn(KEY, stderr)
        self.assertEqual(self.fake.completion_posts(), [])

    def test_no_mcp_server_started(self):
        """C5 (N4, F11): a stdio MCP server of Vibe's config never starts in native mode."""
        self.config_text = MCP_CONFIG
        self.open_session("text")
        time.sleep(3)
        self.assertFalse(self.marker_path().exists())
        answer, _, _ = self.complete(False)
        self.assertNotIn("error", answer)
        time.sleep(3)
        self.assertFalse(self.marker_path().exists())

    def test_cancel_mid_stream(self):
        """C6 (F14): SIGTERM after the first streamed chunk ends Vibe within 2 s."""
        self.open_session("slow")
        before = len(self.notifications)
        self.next_id += 1
        message = {"jsonrpc": "2.0", "id": self.next_id, "method": "_hermes/v1/complete",
                   "params": self.complete_params([{"role": "user", "content": "Reply with OK."}], stream=True)}
        self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        end = time.monotonic() + 10
        while time.monotonic() < end:
            if self.updates(self.notifications[before:], "agent_message_chunk"):
                break
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            try:
                raw = self.lines.get(timeout=remaining)
            except queue.Empty:
                break
            if raw is None:
                self.fail("Vibe exited before the first agent_message_chunk")
            try:
                item = json.loads(raw)
            except ValueError:
                continue
            if isinstance(item, dict) and "method" in item:
                self.notifications.append(item)
        chunks = self.updates(self.notifications[before:], "agent_message_chunk")
        self.assertGreater(len(chunks), 0, "no agent_message_chunk notification within 10 seconds")
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(2)
        except subprocess.TimeoutExpired:
            self.fail("Vibe did not exit within 2 seconds of SIGTERM")

    def test_vibe_home_keeps_no_conversation(self):
        """C7 (N15, F12): after streamed and non-streamed calls, no file under VIBE_HOME holds a marker."""
        self.open_session("text")
        markers = ["KEYMARK-c7-system", "KEYMARK-c7-user", "KEYMARK-c7-args", "KEYMARK-c7-tool-output"]
        messages = [
            {"role": "system", "content": markers[0]},
            {"role": "user", "content": markers[1]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_c7", "type": "function", "function": {
                    "name": "read_file", "arguments": json.dumps({"path": markers[2]})}}]},
            {"role": "tool", "tool_call_id": "call_c7", "content": markers[3]},
        ]
        streams = [False, True]
        self.assertEqual(len(streams), 2)
        for stream in streams:
            with self.subTest(stream=stream):
                answer, _ = self.complete_with(messages, stream=stream)
                self.assertNotIn("error", answer)
        self.stop_vibe()
        files = [path for path in (self.tmp / "vibe-home").rglob("*") if path.is_file()]
        self.assertGreater(len(files), 0)
        for path in files:
            data = path.read_bytes()
            for marker in markers:
                self.assertNotIn(marker.encode("utf-8"), data, f"{marker} found in {path}")

    def test_model_check_uses_the_offered_id(self):
        """C8 (N5 step 3, N8, F16): the model check compares with the id the session offers."""
        answer = self.open_session_answer("text")
        options = [option for option in answer["result"]["configOptions"] if option.get("id") == "model"]
        self.assertEqual(len(options), 1)
        current = options[0]["currentValue"]
        self.assertEqual(current, "mistral-large-4-0")
        cases = [(current, None), ("mistral-5-flash", MODEL_REFUSED),
                 ("mistral-medium-3.5", MODEL_REFUSED), (None, None)]
        self.assertEqual(len(cases), 4)
        for model, refused in cases:
            with self.subTest(model=model):
                before = len(self.fake.completion_posts())
                answer, _ = self.complete_with([{"role": "user", "content": "Reply with OK."}], model=model)
                new_posts = self.fake.completion_posts()[before:]
                if refused is None:
                    self.assertNotIn("error", answer)
                    self.assertEqual(answer["result"]["model"], "mistral-large-4-0")
                else:
                    self.assertNotIn("result", answer)
                    self.assertEqual(answer["error"]["code"], -32602)
                    self.assertEqual(answer["error"]["message"], refused)
                    self.assertEqual(new_posts, [])
                if model == current:
                    self.assertEqual(len(new_posts), 1)
                    self.assertEqual(new_posts[0]["json"]["model"], "mistral-large-4-0")

    def test_image_data_uri_forwarded_and_remote_rejected(self):
        self.open_session("text")
        data_url = "data:image/png;base64,iVBORw0KGgo="
        answer, _ = self.complete_with([
            {"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]},
        ])
        self.assertNotIn("error", answer)
        posts = self.fake.completion_posts()
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0]["json"]["messages"], [
            {"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]},
        ])
        bad, _ = self.complete_with([
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/nope.png"}},
            ]},
        ])
        self.assertNotIn("result", bad)
        self.assertEqual(bad["error"]["code"], -32602)
        self.assertNotIn("nope.png", json.dumps(bad))
        self.assertEqual(len(self.fake.completion_posts()), 1)


if __name__ == "__main__":
    unittest.main()
