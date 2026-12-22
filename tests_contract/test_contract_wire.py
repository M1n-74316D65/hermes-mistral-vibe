"""Contract tests: the real launcher and the real Vibe 3.2.7 wheel against a local fake Mistral server.

They run under the Python that has mistral-vibe 3.2.7 installed (the contract gate); the launcher finds that
Python through MISTRAL_ACP_VIBE_TOOL_DIR. Every Vibe URL points at the fake on 127.0.0.1, the key is a test marker, and HOME and
VIBE_HOME are temporary folders. One fake server and one Vibe process per test.
"""
import http.client
import json
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import fake_mistral

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
USER_AGENT = "mistral-client-python/Mistral-Vibe/3.2.8"
OK_RESULT = {
    "message": {"content": "OK"},
    "model": "mistral-large-4-0",
    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 0},
    "finishReason": "stop",
}
# The body keys of a completion without tools (F9); with tools, `parallel_tool_calls` and `tools` too. No
# `temperature`: the fake's model, `mistral-large-4-0` (F10), picks its own sampling.
BODY_KEYS = ["messages", "metadata", "model", "reasoning_effort", "stream"]
PROMPT_REJECTED = "The Vibe agent loop is disabled: Hermes owns the tool loop"
IDLE_MESSAGE = "Mistral Vibe sent no completion progress for 1 seconds"
PROCESS_LIMIT = 60.0
CALL_LIMIT = 20.0
MANAGED_CONFIG_WAIT = 4.0
IDLE = 1
MARGIN = 2 * IDLE
READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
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


class VibeContractCase(unittest.TestCase):
    """Helpers: start the fake and the real launcher, speak ACP over stdio, end both in cleanup."""

    def start(self, scenario):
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

    def read_stdout(self):
        for raw in self.proc.stdout:
            self.lines.put(raw)
        self.lines.put(None)

    def stop_vibe(self):
        """Close stdin, terminate, wait 2 s, kill."""
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.wait(2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.reader.join(5)
        self.proc.stdout.close()

    def call(self, method, params, limit=CALL_LIMIT):
        """Send one ACP request; return (answer, seconds). Notifications seen meanwhile go to self.notifications."""
        self.next_id += 1
        request_id = self.next_id
        message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        started = time.monotonic()
        self.proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        end = min(started + limit, self.deadline)
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0:
                self.fail(f"no answer to {method} within {limit:g} seconds")
            try:
                raw = self.lines.get(timeout=remaining)
            except queue.Empty:
                continue
            if raw is None:
                self.fail(f"Vibe exited before answering {method}")
            try:
                item = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(item, dict):
                continue
            if "method" in item:
                self.notifications.append(item)
            elif item.get("id") == request_id:
                return item, time.monotonic() - started

    def open_session(self, scenario):
        self.start(scenario)
        answer, _ = self.call("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                             "clientInfo": {"name": "contract-test", "version": "0"}})
        self.assertIn("result", answer)
        answer, _ = self.call("session/new", {"cwd": str(self.cwd), "mcpServers": []})
        self.session_id = (answer.get("result") or {}).get("sessionId")
        self.assertIsInstance(self.session_id, str)
        return self.session_id

    def complete(self, stream, timeouts=None, tools=()):
        """One _hermes/v1/complete call; return (answer, seconds, notifications received during the call)."""
        params = {"sessionId": self.session_id, "model": None,
                  "messages": [{"role": "user", "content": "Reply with OK."}],
                  "tools": list(tools), "toolChoice": None, "stream": stream}
        if timeouts is not None:
            params["timeouts"] = timeouts
        before = len(self.notifications)
        answer, seconds = self.call("_hermes/v1/complete", params)
        return answer, seconds, self.notifications[before:]

    def updates(self, notes, kind):
        """The params of the session/update notifications whose sessionUpdate is `kind`."""
        found = []
        for note in notes:
            params = note.get("params") or {}
            if note.get("method") == "session/update" and (params.get("update") or {}).get("sessionUpdate") == kind:
                found.append(params)
        return found

    def wait_for_managed_config(self):
        """Vibe sends the managed-config GET from a background task: wait for it, at most MANAGED_CONFIG_WAIT."""
        end = time.monotonic() + MANAGED_CONFIG_WAIT
        while time.monotonic() < end:
            if any(entry["method"] == "GET" and entry["path"] == fake_mistral.MANAGED_CONFIG_PATH
                   for entry in self.fake.snapshot()):
                return
            time.sleep(0.05)
        self.fail("the fake never saw the managed-config GET")


class ContractWireTest(VibeContractCase):
    def test_text_non_stream(self):
        self.open_session("text")
        answer, _, _ = self.complete(False)
        self.assertNotIn("error", answer)
        self.assertEqual(answer["result"], OK_RESULT)

    def test_stream_sends_message_chunks(self):
        self.open_session("stream")
        answer, _, notes = self.complete(True)
        self.assertNotIn("error", answer)
        result = answer["result"]
        chunks = self.updates(notes, "agent_message_chunk")
        self.assertGreater(len(chunks), 0)
        texts = [params["update"]["content"]["text"] for params in chunks]
        self.assertEqual(texts, list(fake_mistral.STREAM_PARTS))
        self.assertEqual("".join(texts), result["message"]["content"])
        self.assertEqual(result["message"]["content"], "Hello world")
        self.assertEqual({params["sessionId"] for params in chunks}, {self.session_id})
        self.assertEqual(len({params["update"]["messageId"] for params in chunks}), 1)
        self.assertEqual(self.updates(notes, "agent_thought_chunk"), [])
        self.assertEqual(result["finishReason"], "stop")
        self.assertEqual(result["usage"], OK_RESULT["usage"])

    def test_tool_call(self):
        self.open_session("tool_call")
        for stream in (False, True):
            with self.subTest(stream=stream):
                answer, _, notes = self.complete(stream, tools=[READ_FILE_TOOL])
                self.assertNotIn("error", answer)
                result = answer["result"]
                calls = result["message"]["tool_calls"]
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["function"]["name"], "read_file")
                self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "a.txt"})
                self.assertEqual(result["finishReason"], "tool_calls")
                body = self.fake.completion_posts()[-1]["json"]
                self.assertEqual(sorted(body), sorted(BODY_KEYS + ["parallel_tool_calls", "tools"]))
                self.assertEqual(self.updates(notes, "agent_message_chunk"), [])
                thought_updates = [params["update"] for params in self.updates(notes, "agent_thought_chunk")]
                self.assertEqual([u["content"]["text"] for u in thought_updates],
                                 ["inference in progress"] if stream else [])
                if stream:
                    self.assertEqual(thought_updates[0].get("_meta"), {"hermes_keepalive": True})

    def test_reasoning_and_tool_call_keepalive_meta(self):
        self.open_session("reasoning_tool_call")
        answer, _, notes = self.complete(True, tools=[READ_FILE_TOOL])
        self.assertNotIn("error", answer)
        result = answer["result"]
        self.assertEqual(result["message"]["reasoning_content"], fake_mistral.REASONING_TEXT)
        self.assertEqual(len(result["message"]["tool_calls"]), 1)
        thought_updates = [params["update"] for params in self.updates(notes, "agent_thought_chunk")]
        self.assertEqual([u["content"]["text"] for u in thought_updates],
                         [fake_mistral.REASONING_TEXT, "inference in progress"])
        self.assertFalse((thought_updates[0].get("_meta") or {}).get("hermes_keepalive"))
        self.assertEqual(thought_updates[1].get("_meta"), {"hermes_keepalive": True})

    def test_requests_stay_local_and_carry_the_test_key(self):
        self.open_session("text")
        answer, _, _ = self.complete(False)
        self.assertEqual(answer.get("result"), OK_RESULT)
        self.wait_for_managed_config()
        requests = self.fake.snapshot()
        self.assertGreater(len(requests), 0)
        routes = {(entry["method"], entry["path"]) for entry in requests}
        self.assertEqual(routes, {("GET", fake_mistral.MANAGED_CONFIG_PATH),
                                  ("GET", "/v1/model-catalog?surface=vibe-code"),
                                  ("GET", "/v1/models"),
                                  ("GET", "/v1/models/mistral-large-4-0"),
                                  ("POST", fake_mistral.COMPLETIONS_PATH)})
        for entry in requests:
            self.assertEqual(entry["headers"].get("authorization"), f"Bearer {KEY}")
        posts = self.fake.completion_posts()
        self.assertEqual(len(posts), 1)
        headers, body = posts[0]["headers"], posts[0]["json"]
        self.assertEqual(headers.get("user-agent"), USER_AGENT)
        self.assertTrue(headers.get("x-affinity"))
        self.assertEqual(sorted(body), BODY_KEYS)
        self.assertEqual(body["model"], "mistral-large-4-0")
        self.assertIs(body["stream"], False)
        self.assertEqual(body["metadata"]["call_source"], "vibe_code")

    def test_429_once_then_ok(self):
        self.open_session("429_once")
        answer, _, _ = self.complete(False)
        self.assertEqual(answer.get("result"), OK_RESULT)
        posts = self.fake.completion_posts()
        self.assertGreater(len(posts), 0)
        self.assertEqual(len(posts), 2)

    def test_429_always_is_an_error(self):
        self.open_session("429_always")
        answer, seconds, _ = self.complete(False)
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"]["code"], -32603)
        self.assertEqual(answer["error"]["message"], "Internal error")
        self.assertEqual(answer["error"]["data"]["details"], "Mistral API error")
        self.assertLess(seconds, 20)
        posts = self.fake.completion_posts()
        self.assertGreater(len(posts), 0)
        self.assertGreaterEqual(len(posts), 2)

    def test_non_stream_not_cut_by_idle_window(self):
        self.open_session("slow")
        answer, seconds, _ = self.complete(False, timeouts={"firstToken": IDLE, "idle": IDLE, "total": 10})
        self.assertEqual(answer.get("result"), OK_RESULT)
        self.assertGreaterEqual(seconds, MARGIN)

    def test_stream_idle_window_enforced(self):
        self.open_session("slow")
        answer, seconds, notes = self.complete(True, timeouts={"firstToken": MARGIN, "idle": IDLE, "total": 10})
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"]["code"], -32602)
        self.assertTrue(answer["error"]["message"].endswith("for 1 seconds"))
        self.assertEqual(answer["error"]["message"], IDLE_MESSAGE)
        texts = [params["update"]["content"]["text"] for params in self.updates(notes, "agent_message_chunk")]
        self.assertEqual(texts, ["O"])
        self.assertLess(seconds, fake_mistral.SLOW_CHUNK_GAP)

    def test_server_drop_is_an_error(self):
        self.open_session("drop")
        for stream in (True, False):
            with self.subTest(stream=stream):
                answer, seconds, _ = self.complete(stream)
                self.assertNotIn("result", answer)
                self.assertEqual(answer["error"]["code"], -32603)
                self.assertEqual(answer["error"]["message"], "Internal error")
                self.assertEqual(answer["error"]["data"]["details"], "Network error")
                self.assertLess(seconds, 20)
        self.assertGreater(len(self.fake.completion_posts()), 0)

    def test_prompt_rejected_in_native_mode(self):
        session_id = self.open_session("text")
        answer, _ = self.call("session/prompt", {"sessionId": session_id,
                                                 "prompt": [{"type": "text", "text": "hi"}]})
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"]["code"], -32602)
        self.assertEqual(answer["error"]["message"], PROMPT_REJECTED)
        self.wait_for_managed_config()
        self.assertGreater(len(self.fake.snapshot()), 0)
        self.assertEqual(self.fake.completion_posts(), [])


class FakeMistralTest(unittest.TestCase):
    """The fake itself: loopback only, the recorded fields, the wire formats the contract tests rely on."""

    def serve(self, scenario):
        fake = fake_mistral.FakeMistral(scenario)
        self.addCleanup(fake.stop)
        return fake

    def post(self, fake, body):
        connection = http.client.HTTPConnection("127.0.0.1", fake.port, timeout=10)
        self.addCleanup(connection.close)
        connection.request("POST", fake_mistral.COMPLETIONS_PATH, body=json.dumps(body),
                           headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}",
                                    "X-Affinity": "abc"})
        return connection.getresponse()

    def test_listens_on_loopback_only(self):
        self.assertEqual(fake_mistral.BIND, ("127.0.0.1", 0))
        fake = self.serve("text")
        self.assertEqual(fake.server.socket.family, socket.AF_INET)
        host, port = fake.server.socket.getsockname()[:2]
        self.assertEqual(host, "127.0.0.1")
        self.assertGreater(port, 0)
        self.assertEqual(fake.port, port)
        self.assertEqual(fake.base_url, f"http://127.0.0.1:{port}")

    def test_unknown_scenario_is_refused(self):
        with self.assertRaises(ValueError):
            fake_mistral.FakeMistral("nope")

    def test_stop_closes_the_port(self):
        fake = fake_mistral.FakeMistral("text")
        port = fake.port
        fake.stop()
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=2).close()

    def test_records_method_path_lower_cased_headers_and_json(self):
        fake = self.serve("text")
        response = self.post(fake, {"model": "m", "stream": False, "messages": []})
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())["choices"][0]["message"]["content"], "OK")
        requests = fake.snapshot()
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["method"], "POST")
        self.assertEqual(requests[0]["path"], fake_mistral.COMPLETIONS_PATH)
        self.assertEqual(requests[0]["headers"]["authorization"], f"Bearer {KEY}")
        self.assertEqual(requests[0]["headers"]["x-affinity"], "abc")
        self.assertEqual(requests[0]["json"], {"model": "m", "stream": False, "messages": []})

    def test_get_is_not_found_and_recorded(self):
        fake = self.serve("text")
        connection = http.client.HTTPConnection("127.0.0.1", fake.port, timeout=10)
        self.addCleanup(connection.close)
        connection.request("GET", fake_mistral.MANAGED_CONFIG_PATH, headers={"Authorization": f"Bearer {KEY}"})
        response = connection.getresponse()
        response.read()
        self.assertEqual(response.status, 404)
        self.assertEqual([(entry["method"], entry["path"], entry["json"]) for entry in fake.snapshot()],
                         [("GET", fake_mistral.MANAGED_CONFIG_PATH, None)])

    def test_stream_format(self):
        fake = self.serve("stream")
        response = self.post(fake, {"model": "m", "stream": True, "messages": []})
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("content-type"), "text/event-stream")
        events = response.read().decode("utf-8").split("\n\n")
        self.assertEqual(events[-2:], ["data: [DONE]", ""])
        self.assertGreater(len(events), 2)
        for event in events[:-1]:
            self.assertTrue(event.startswith("data: "))
        chunks = [json.loads(event[len("data: "):]) for event in events[:-2]]
        self.assertEqual([item["object"] for item in chunks], ["chat.completion.chunk"] * 3)
        self.assertEqual([item["choices"][0]["delta"]["content"] for item in chunks], list(fake_mistral.STREAM_PARTS))
        self.assertEqual([item["choices"][0]["finish_reason"] for item in chunks], [None, None, "stop"])
        self.assertEqual(["usage" in item for item in chunks], [False, False, True])
        self.assertEqual(chunks[-1]["usage"], fake_mistral.USAGE)

    def test_rate_limit_scenarios(self):
        for scenario, statuses in (("429_once", [429, 200, 200]), ("429_always", [429, 429, 429])):
            with self.subTest(scenario=scenario):
                fake = self.serve(scenario)
                seen = []
                for _ in statuses:
                    response = self.post(fake, {"model": "m", "stream": False, "messages": []})
                    response.read()
                    seen.append(response.status)
                self.assertEqual(seen, statuses)
                self.assertEqual(len(fake.completion_posts()), 3)

    def test_slow_stream_gap_is_twice_the_idle_window(self):
        fake = self.serve("slow")
        response = self.post(fake, {"model": "m", "stream": True, "messages": []})
        self.assertEqual(response.status, 200)
        self.assertTrue(response.readline().startswith(b"data: "))
        first = time.monotonic()
        self.assertEqual(response.readline(), b"\n")
        self.assertTrue(response.readline().startswith(b"data: "))
        self.assertGreaterEqual(time.monotonic() - first, MARGIN)
        self.assertEqual(response.read(), b"\ndata: [DONE]\n\n")

    def test_drop_sends_one_chunk_then_closes(self):
        fake = self.serve("drop")
        response = self.post(fake, {"model": "m", "stream": True, "messages": []})
        self.assertEqual(response.status, 200)
        with self.assertRaises(http.client.IncompleteRead) as caught:
            response.read()
        self.assertEqual(caught.exception.partial, fake_mistral.sse(fake_mistral.chunk("m", {"content": "O"})))


if __name__ == "__main__":
    unittest.main()
