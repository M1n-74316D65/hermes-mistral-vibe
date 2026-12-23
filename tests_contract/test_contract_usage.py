"""r9: the usage Vibe 3.2.7 returns and the usage line built from it, on the real launcher against the fake
(criteria 1, 2 and 5, test U6), and the fake's `usage=` option.
"""
import http.client
import inspect
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fake_mistral
import live_stream
import native_provider
import warm_session
from agent import portal_tags
from test_contract_wire import VibeContractCase

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
LOGGER = "agent.vibe_acp"
PREFIX = "Vibe ACP usage:"
DETAILS = {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57,
           "prompt_tokens_details": {"cached_tokens": 30}}
NUM_CACHED = {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57, "num_cached_tokens": 30}
NO_DETAILS = {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57}
DETAILS_NULL = {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57, "prompt_tokens_details": None}
USER_LAST = [{"role": "system", "content": "KEYMARK-system-text"}, {"role": "user", "content": "KEYMARK-user-text"}]
TOOL_CALL = {"id": "call_1", "type": "function",
             "function": {"name": "read_file", "arguments": '{"path": "KEYMARK-tool-argument"}'}}
TOOL_LAST = USER_LAST + [{"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]},
                         {"role": "tool", "tool_call_id": "call_1", "content": "KEYMARK-tool-result"}]
LEASE_LIMIT = 30.0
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


def end_process(proc):
    """Close stdin, terminate, wait 2 s, kill: no launcher outlives its test."""
    try:
        proc.stdin.close()
    except OSError:
        pass
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class ContractUsageTest(VibeContractCase):
    """U6: `cached_tokens` comes from `prompt_tokens_details.cached_tokens` only, in both stream modes."""

    def ask(self, stream):
        """One call; the notifications are read by their `sessionUpdate` (r4: others may be interleaved)."""
        answer, _, notes = self.complete(stream)
        self.assertNotIn("error", answer)
        self.assertEqual(answer["result"]["message"]["content"], "OK")
        texts = [params["update"]["content"]["text"] for params in self.updates(notes, "agent_message_chunk")]
        self.assertEqual(texts, ["O", "K"] if stream else [])
        return answer["result"]

    def test_cached_tokens_come_from_prompt_details(self):
        self.open_session("text")
        cases = ((DETAILS, 30), (NUM_CACHED, 0), (NO_DETAILS, 0), (DETAILS_NULL, 0))
        for usage, cached in cases:
            self.fake.usage = usage
            for stream in (False, True):
                with self.subTest(usage=usage, stream=stream):
                    result = self.ask(stream)
                    self.assertEqual(result["usage"], {"prompt_tokens": 50, "completion_tokens": 7,
                                                       "cached_tokens": cached})
                    self.assertEqual(result["model"], "mistral-large-4-0")
        posts = self.fake.completion_posts()
        self.assertGreater(len(posts), 0)
        self.assertEqual([post["json"]["stream"] for post in posts], [False, True] * len(cases))


class ContractUsageLineTest(VibeContractCase):
    """Criteria 1 and 2 end to end: native_provider's warm path, warm_session.Pool and the real launcher.

    One usage line per call, with the counts the real wheel returned; nothing of the conversation or the session in
    any record.
    """

    def make_client(self):
        self.fake = fake_mistral.FakeMistral("text", usage=DETAILS)
        self.addCleanup(self.fake.stop)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        vibe_home = self.tmp / "vibe-home"
        tools = self.tmp / "tools"
        home = self.tmp / "home"
        cwd = self.tmp / "cwd"
        for folder in (vibe_home, tools, home, cwd):
            folder.mkdir()
        (vibe_home / ".env").write_text(f"MISTRAL_API_KEY={KEY}\n", encoding="utf-8")
        (vibe_home / "config.toml").write_text(CONFIG.format(base=self.fake.base_url), encoding="utf-8")
        (tools / "mistral-vibe").symlink_to(sys.prefix)
        env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "VIBE_HOME": str(vibe_home),
               "VIBE_TEST_DISABLE_KEYRING": "1", "MISTRAL_ACP_VIBE_TOOL_DIR": str(tools)}
        case = self
        self.spawned = []

        class LauncherBase:
            """What the warm path needs from Hermes' ACPClient: the real launcher with VibeContractCase's
            environment; `_release_process` only records, the launcher ends once Worker.close() closes stdin."""

            label = "Mistral Vibe ACP"

            def __init__(self, acp_command=str(ROOT / "vibe-acp-local"), acp_args=("--hermes-native",),
                         acp_cwd=str(cwd)):
                self._acp_command = acp_command
                self._acp_args = list(acp_args)
                self._acp_cwd = acp_cwd

            def _spawn(self):
                proc = subprocess.Popen([self._acp_command, *self._acp_args], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                        errors="replace", bufsize=1, cwd=self._acp_cwd, env=env)
                case.spawned.append(proc)
                case.addCleanup(end_process, proc)
                return proc

            def _release_process(self, proc):
                pass

            def early_exit_error(self, text):
                return None

            def _request_error(self, method, err):
                message = err.get("message") if isinstance(err, dict) else None
                return f"{self.label} {method} failed: {message or err}"

            def _select_requested_model(self, session, request, requested):
                pass

        pool = warm_session.Pool(limit=1)
        self.addCleanup(pool.close)
        warm = SimpleNamespace(POOL=pool, Worker=warm_session.Worker, log_ready=warm_session.log_ready)
        home_patch = patch("native_provider._pool_home", return_value="home")
        home_patch.start()
        self.addCleanup(home_patch.stop)
        return native_provider.client_class(LauncherBase, ContextVar("t", default=None), live_stream, warm)

    def run_native(self, cls, stream, messages, scope=None):
        token = portal_tags.set_affinity_scope(scope) if scope is not None else None
        try:
            answer = cls()._create_chat_completion(messages=messages, timeout=LEASE_LIMIT, stream=stream)
            return list(answer) if stream else answer
        finally:
            if token is not None:
                portal_tags.reset_affinity_scope(token)

    def test_usage_line_from_the_real_wheel(self):
        cls = self.make_client()
        calls = (
            (False, USER_LAST, None, DETAILS, "Vibe ACP usage: model=mistral-large-4-0 mode=nonstream "
             "call_type=main_call prompt_tokens=50 completion_tokens=7 cached_tokens=30 affinity=none"),
            (True, TOOL_LAST, "conv-1", DETAILS, "Vibe ACP usage: model=mistral-large-4-0 mode=stream "
             "call_type=secondary_call prompt_tokens=50 completion_tokens=7 cached_tokens=30 affinity=f3f3c3b210c1"),
            (False, TOOL_LAST, "conv-1", NUM_CACHED, "Vibe ACP usage: model=mistral-large-4-0 mode=nonstream "
             "call_type=secondary_call prompt_tokens=50 completion_tokens=7 cached_tokens=0 affinity=f3f3c3b210c1"),
            (True, USER_LAST, None, NUM_CACHED, "Vibe ACP usage: model=mistral-large-4-0 mode=stream "
             "call_type=main_call prompt_tokens=50 completion_tokens=7 cached_tokens=0 affinity=none"),
        )
        with self.assertLogs(level="DEBUG") as logs:
            for stream, messages, scope, usage, _ in calls:
                self.fake.usage = usage
                self.run_native(cls, stream, messages, scope)
        lines = [record for record in logs.records if record.getMessage().startswith(PREFIX)]
        self.assertEqual([record.getMessage() for record in lines], [expected for *_, expected in calls])
        for record in lines:
            self.assertEqual((record.name, record.levelname, record.module, record.funcName),
                             (LOGGER, "INFO", "native_provider", "invoke"))
        others = [record for record in logs.records if record not in lines]
        self.assertEqual([(record.name, record.module, record.funcName) for record in others],
                         [(LOGGER, "warm_session", "log_ready")] * 4)
        self.assertEqual([record.getMessage().split(";")[0] for record in others],
                         ["Vibe ACP worker started"] + ["Vibe ACP worker reused"] * 3)
        posts = self.fake.completion_posts()
        self.assertEqual(len(posts), 4)
        self.assertEqual(len(self.spawned), 1)
        secrets = ["KEYMARK", "conv-1"]
        for post in posts:
            secrets.append(post["json"]["metadata"]["session_id"])
            secrets.append(post["headers"]["x-affinity"][12:])
        self.assertEqual(len(secrets), 10)
        for record in logs.records:
            text = record.getMessage() + repr(record.args)
            for secret in secrets:
                self.assertNotIn(secret, text)


class FakeUsageTest(unittest.TestCase):
    """Criterion 5: the fake sends the `usage` dict it was given instead of USAGE, else USAGE."""

    def serve(self, scenario, **options):
        fake = fake_mistral.FakeMistral(scenario, **options)
        self.addCleanup(fake.stop)
        return fake

    def post(self, fake, stream):
        connection = http.client.HTTPConnection("127.0.0.1", fake.port, timeout=10)
        self.addCleanup(connection.close)
        connection.request("POST", fake_mistral.COMPLETIONS_PATH,
                           body=json.dumps({"model": "m", "stream": stream, "messages": []}),
                           headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        body = response.read().decode("utf-8")
        if not stream:
            return [json.loads(body)]
        events = body.split("\n\n")
        self.assertEqual(events[-2:], ["data: [DONE]", ""])
        return [json.loads(event[len("data: "):]) for event in events[:-2]]

    def usages(self, fake, stream):
        return [item.get("usage", "absent") for item in self.post(fake, stream)]

    def test_given_usage_replaces_usage(self):
        given = {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57,
                 "prompt_tokens_details": {"cached_tokens": 30}, "extra": [1, None]}
        for scenario, parts in (("text", 2), ("stream", 3), ("tool_call", 2)):
            with self.subTest(scenario=scenario):
                fake = self.serve(scenario, usage=given)
                self.assertEqual(self.usages(fake, False), [given])
                self.assertEqual(self.usages(fake, True), ["absent"] * (parts - 1) + [given])

    def test_default_and_non_dict_usage_send_usage(self):
        self.assertEqual(fake_mistral.USAGE, {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
        for options in ({}, {"usage": None}, {"usage": []}, {"usage": "x"}, {"usage": 5},
                        {"usage": [("prompt_tokens", 50)]}):
            with self.subTest(options=options):
                fake = self.serve("text", **options)
                self.assertEqual(self.usages(fake, False), [fake_mistral.USAGE])
                self.assertEqual(self.usages(fake, True), ["absent", fake_mistral.USAGE])

    def test_usage_can_change_between_answers(self):
        fake = self.serve("text")
        self.assertEqual(self.usages(fake, False), [fake_mistral.USAGE])
        fake.usage = NUM_CACHED
        self.assertEqual(self.usages(fake, False), [NUM_CACHED])
        self.assertEqual(self.usages(fake, True), ["absent", NUM_CACHED])
        fake.usage = None
        self.assertEqual(self.usages(fake, True), ["absent", fake_mistral.USAGE])

    def test_signature(self):
        params = inspect.signature(fake_mistral.FakeMistral.__init__).parameters
        self.assertEqual(list(params), ["self", "scenario", "error_status", "error_body", "error_times", "sign_in",
                                        "sign_in_key", "usage", "audio_bytes", "transcript_text",
                                        "web_search_response", "ocr_response", "subscription_response",
                                        "budget_response", "budget_status"])
        self.assertIsNone(params["usage"].default)
        self.assertIsNone(params["audio_bytes"].default)
        self.assertIsNone(params["transcript_text"].default)
        self.assertIsNone(params["web_search_response"].default)
        self.assertIsNone(params["ocr_response"].default)
        self.assertIsNone(params["subscription_response"].default)
        self.assertIsNone(params["budget_response"].default)
        self.assertIsNone(params["budget_status"].default)


if __name__ == "__main__":
    unittest.main()
