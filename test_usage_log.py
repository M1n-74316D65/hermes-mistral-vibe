"""r9: one usage line per successful native call in Hermes' log, and the README billing protocol (criteria 1 to 4).

The fakes are the `TimeoutsTest.warm_fakes` setup of test_stream_timeouts.py (warm pool) and the T8 `ACPBase` (one-shot
`_session`), copied; they answer through `UsageBase.respond`. Every text a call carries holds a marker that must never
reach a log record.
"""
import copy
import hashlib
import importlib.util
import inspect
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import live_stream
import native_provider
from agent import portal_tags
from warm_session import VibeBackendError, VibeConnectionError

ROOT = Path(__file__).resolve().parent
LOGGER = "agent.vibe_acp"
PREFIX = "Vibe ACP usage:"
KEY = "KEYMARK-not-a-real-provider-key"
SESSION = "SESSIONMARK-vibe-session-id"
RAW_SCOPE = "SCOPEMARK-raw-hermes-conversation-id"
MARKERS = ("KEYMARK", "SESSIONMARK", "SCOPEMARK")
CONV_1 = "f3f3c3b210c1a3e18787d9afa5b9ec7d11030debfd046f95b1c2a9ef10a29cac"
EXAMPLE = ("Vibe ACP usage: model=mistral-medium-3.5 mode=nonstream call_type=main_call prompt_tokens=5 "
           "completion_tokens=2 cached_tokens=0 affinity=f3f3c3b210c1")
SHAPE = re.compile(r"Vibe ACP usage: model=[A-Za-z0-9._:/-]{1,80} mode=(?:stream|nonstream) "
                   r"call_type=(?:main_call|secondary_call) prompt_tokens=(?:[0-9]+|\?) "
                   r"completion_tokens=(?:[0-9]+|\?) cached_tokens=(?:[0-9]+|\?) affinity=(?:[0-9a-f]{12}|none)")
TOOL_CALL = {"id": "call_1", "type": "function",
             "function": {"name": "read_file", "arguments": '{"path": "KEYMARK-tool-argument"}'}}
MESSAGES = [
    {"role": "system", "content": "KEYMARK-system-text"},
    {"role": "user", "content": "KEYMARK-user-text"},
    {"role": "assistant", "content": "KEYMARK-assistant-text", "reasoning_content": "KEYMARK-assistant-reasoning",
     "tool_calls": [TOOL_CALL]},
    {"role": "tool", "tool_call_id": "call_1", "content": "KEYMARK-tool-result"},
    {"role": "user", "content": "KEYMARK-user-follow-up"},
]
TOOL_LAST = MESSAGES[:4]
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "KEYMARK-tool-description",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "KEYMARK-parameter"}}}}}]
SESSION_INFO = {"sessionId": SESSION, "configOptions": [{
    "id": "model", "category": "model", "currentValue": "session-model",
    "options": [{"value": "session-model"}, {"value": "mistral-large-4"}]}]}
ANSWER = {
    "model": "mistral-medium-3.5",
    "message": {"content": "KEYMARK-answer-text", "reasoning_content": "KEYMARK-answer-reasoning",
                "tool_calls": [{"id": "call_2", "function": {
                    "name": "read_file", "arguments": '{"path": "KEYMARK-answer-argument"}'}}]},
    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 0, "note": "KEYMARK-usage-extra"},
    "finishReason": "tool_calls",
    "sessionId": SESSION,
}
BILLING = "## Billing and the `--hermes-native` fallback"
OLD_PARAGRAPH = (
    "Verify empirically after a billing-period reset: note the Vibe Code budget percentage and the API usage figure, "
    "run several turns, and re-check. If Vibe moved and API did not, the carve-out applies.")
PROTOCOL = """To see which figure native mode moves on your own account, follow this protocol:

1. After a billing-period reset, note the Vibe Code budget percentage and the API usage figure.
2. Run N turns in native mode (with `--hermes-native`, the default), and nothing else on that Mistral account during the window.
3. Sum the `Vibe ACP usage:` lines of `~/.hermes/logs/agent.log` for that window: one INFO line per successful model call (a failed call writes none), with its model, mode, call type and token counts; `cached_tokens` are the provider's cache hits. Hermes rotates that file, so include `agent.log.1` and older files that cover the window.
4. Re-check both figures and write down which one moved: the Vibe Code budget, the API usage, or both.
5. Repeat in stock mode (without `--hermes-native`, where no usage line is written: count turns instead).

With Vibe 3.2.8 the core `mistral-acp` provider does not read the budget itself; the optional `mistral-acp-extras` companion plugin provides `/vibe-status` and `hermes vibe-status` to query Vibe's billing endpoints directly (see Extras (Web Search, OCR and Vibe Status) below)."""
# r14 (J5): the section of the README with OLD_PARAGRAPH in place of PROTOCOL (updated for MISTRAL_ACP_MODE=stock).
OLD_SECTION_SHA256 = "471e12cce4cfa94c09305f9e3b41d9bc507355936fd2fe804e2c10afbe7743e4"


def line(model="mistral-medium-3.5", mode="nonstream", call_type="main_call", prompt="5", completion="2", cached="0",
         affinity="none"):
    """An expected usage line; `test_usage_line_examples` checks it against the literal of criterion 1."""
    return (f"Vibe ACP usage: model={model} mode={mode} call_type={call_type} prompt_tokens={prompt} "
            f"completion_tokens={completion} cached_tokens={cached} affinity={affinity}")


def usage(result, stream=False, messages=None, affinity=None):
    return native_provider.usage_line(result, stream=stream, messages=messages, affinity=affinity)


class UsageBase(unittest.TestCase):
    """Fakes of both paths; the fake request answers `self.answer` (an exception is raised instead)."""

    def setUp(self):
        env = patch.dict(os.environ, {"MISTRAL_API_KEY": KEY})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MISTRAL_ACP_FIRST_TOKEN_TIMEOUT", None)
        os.environ.pop("MISTRAL_ACP_IDLE_TIMEOUT", None)
        home = patch("native_provider._pool_home", return_value="home")
        home.start()
        self.addCleanup(home.stop)
        self.answer = copy.deepcopy(ANSWER)
        self.calls = []
        self.refuse = None
        self.hold = None
        self.aborted = threading.Event()
        self.workers = []

    def respond(self, method, params, kwargs):
        self.calls.append((method, params, kwargs))
        if self.hold is not None:
            self.hold.set()
            if not self.aborted.wait(10):
                raise AssertionError("the call was never cancelled")
            raise RuntimeError("Mistral Vibe ACP worker exited: -15")
        if isinstance(self.answer, BaseException):
            raise self.answer
        return copy.deepcopy(self.answer)

    def select(self, session, request, requested):
        if self.refuse is not None:
            raise self.refuse

    def warm_class(self, live=live_stream):
        """TimeoutsTest.warm_fakes, copied: the lease attaches and detaches the stream like the real pool, and the
        worker's session is gone once the lease ends."""
        test = self

        class FakeWorker:
            def __init__(self, owner):
                self.owner = owner
                self.session = copy.deepcopy(SESSION_INFO)
                test.workers.append(self)

            def request(self, method, params, **kwargs):
                return test.respond(method, params, kwargs)

            def abort(self):
                test.aborted.set()

        @contextmanager
        def lease(key, create, deadline, sink):
            worker = create()
            if sink is not None:
                sink.attach(worker.abort)
            try:
                yield worker
            finally:
                if sink is not None:
                    sink.detach()
                worker.session = None

        class WarmBase:
            _acp_command = "/x/vibe-acp-local"
            _acp_args = ()
            _acp_cwd = "/test"

            def __init__(self, **kwargs):
                pass

            def _select_requested_model(self, session, request, requested):
                test.select(session, request, requested)

            @staticmethod
            def _model_option(result):
                return next((item for item in (result or {}).get("configOptions", [])
                             if isinstance(item, dict) and "model" in (item.get("id"), item.get("category"))), {})

        warm = SimpleNamespace(POOL=SimpleNamespace(lease=lease), Worker=FakeWorker, log_ready=lambda *a: None)
        return native_provider.client_class(WarmBase, ContextVar("t", default=None), live, warm)

    def one_shot_class(self, live=live_stream):
        """The T8 `ACPBase`, copied: `_session` yields the session and the request; a stream attaches its cancel."""
        test = self
        stream_context = ContextVar("t", default=None)

        class ACPBase:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                if allow_file_requests:
                    raise AssertionError("Native mode must deny ACP filesystem requests")
                sink = stream_context.get()
                if sink is not None:
                    sink.attach(test.aborted.set)

                def send(method, params, **options):
                    return test.respond(method, params, options)

                yield copy.deepcopy(SESSION_INFO), send

            def _select_requested_model(self, session, request, requested):
                test.select(session, request, requested)

        return native_provider.client_class(ACPBase, stream_context, live)

    def run_call(self, cls, *, stream, messages=MESSAGES, model=None):
        result = cls()._create_chat_completion(model=model, messages=messages, tools=TOOLS, timeout=60,
                                               stream=stream)
        return list(result) if stream else result

    def paths(self):
        return (("warm", self.warm_class), ("one-shot", self.one_shot_class))

    def usage_records(self, records):
        return [record for record in records if record.getMessage().startswith(PREFIX)]

    def assert_no_marker(self, records):
        self.assertGreater(len(records), 0)
        for record in records:
            text = record.getMessage() + repr(record.args) + repr(record.msg)
            for marker in MARKERS:
                self.assertNotIn(marker, text)

    @contextmanager
    def all_records(self):
        """Every record of every logger at DEBUG while the block runs; a first marker record keeps assertLogs happy."""
        with self.assertLogs(level="DEBUG") as logs:
            logging.getLogger("test_usage_log").debug("start")
            yield logs.records
        self.assertEqual(logs.records[0].getMessage(), "start")
        del logs.records[0]


class UsageLineTest(unittest.TestCase):
    """Criterion 1: the pure function."""

    def test_usage_line_examples(self):
        result = {"model": "mistral-medium-3.5", "message": {"content": "OK"},
                  "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 0}}
        self.assertEqual(usage(result, messages=[{"role": "user", "content": "KEYMARK-user-text"}], affinity=CONV_1),
                         EXAMPLE)
        self.assertEqual(line(affinity="f3f3c3b210c1"), EXAMPLE)
        self.assertEqual(usage(result, stream=True, messages=TOOL_LAST),
                         "Vibe ACP usage: model=mistral-medium-3.5 mode=stream call_type=secondary_call "
                         "prompt_tokens=5 completion_tokens=2 cached_tokens=0 affinity=none")
        for value in (True, -1, "5"):
            for name in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                with self.subTest(name=name, value=value):
                    bad = copy.deepcopy(result)
                    bad["usage"][name] = value
                    expected = {"prompt": "5", "completion": "2", "cached": "0"}
                    expected[name.split("_")[0]] = "?"
                    self.assertEqual(usage(bad), line(**expected))
        missing = copy.deepcopy(result)
        del missing["usage"]["cached_tokens"]
        self.assertEqual(usage(missing),
                         "Vibe ACP usage: model=mistral-medium-3.5 mode=nonstream call_type=main_call "
                         "prompt_tokens=5 completion_tokens=2 cached_tokens=? affinity=none")
        for model in ("a b", "x\ny", "m" * 81, None):
            with self.subTest(model=model):
                self.assertEqual(usage(dict(result, model=model)),
                                 "Vibe ACP usage: model=other mode=nonstream call_type=main_call prompt_tokens=5 "
                                 "completion_tokens=2 cached_tokens=0 affinity=none")

    def test_model_names(self):
        result = {"usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 0}}
        kept = ["mistral-medium-3.5", "m" * 80, "AZaz09._:/-", "mistral-large-4", "x/y:z_1.0-a", "a"]
        for model in kept:
            with self.subTest(model=model):
                self.assertEqual(usage(dict(result, model=model)), line(model=model))
        other = ["", "a b", "x\ny", "mistral\n", "\nmistral", "mistral\r", "a\tb", "\x1b[31mred", "a=b",
                 "model= affinity=" + "0" * 12, "m" * 81, "m" * 80 + "\n", "\u00e9", "mistral-\u00e9", "\u0660",
                 "\uff41", "a\u200bb", "a\x00b", "%s", "{model}", None, 42, 4.5, True, b"mistral", ["mistral"],
                 {"name": "mistral"}, KEY + " x"]
        for model in other:
            with self.subTest(model=model):
                self.assertEqual(usage(dict(result, model=model)), line(model="other"))
        self.assertEqual(usage(result), line(model="other"))

    def test_token_counts(self):
        names = ("prompt_tokens", "completion_tokens", "cached_tokens")
        good = {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 0}
        for value, shown in ((0, "0"), (7, "7"), (10 ** 30, "1000000000000000000000000000000")):
            for name in names:
                with self.subTest(name=name, value=value):
                    counts = dict(good, **{name: value})
                    expected = {"prompt": "5", "completion": "2", "cached": "0"}
                    expected[name.split("_")[0]] = shown
                    self.assertEqual(usage({"model": "m", "usage": counts}), line(model="m", **expected))
        bad = [True, False, -1, -(10 ** 30), 5.0, 0.0, float("nan"), float("inf"), "5", "", None, [5], {"n": 5}, b"5",
               "5\nprompt_tokens=9", KEY]
        for value in bad:
            for name in names:
                with self.subTest(name=name, value=value):
                    counts = dict(good, **{name: value})
                    expected = {"prompt": "5", "completion": "2", "cached": "0"}
                    expected[name.split("_")[0]] = "?"
                    self.assertEqual(usage({"model": "m", "usage": counts}), line(model="m", **expected))
        unknown = line(model="m", prompt="?", completion="?", cached="?")
        for value in (None, [], [5, 2, 0], "5", 5, (("prompt_tokens", 5),), KEY):
            with self.subTest(usage=value):
                self.assertEqual(usage({"model": "m", "usage": value}), unknown)
        self.assertEqual(usage({"model": "m"}), unknown)
        self.assertEqual(usage({"model": "m", "usage": {}}), unknown)

    def test_result_not_a_dict(self):
        for result in (None, [], [ANSWER], "mistral-medium-3.5", 5, True, KEY):
            with self.subTest(result=result):
                self.assertEqual(usage(result), line(model="other", prompt="?", completion="?", cached="?"))
                self.assertEqual(usage(result, stream=True, messages=TOOL_LAST, affinity=CONV_1),
                                 line(model="other", mode="stream", call_type="secondary_call", prompt="?",
                                      completion="?", cached="?", affinity="f3f3c3b210c1"))

    def test_call_type(self):
        result = {"model": "m", "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 0}}
        for messages in ([], [{"role": "user", "content": "hi"}], TOOL_LAST[:3], [{"role": "user"}, "tool"], None,
                         tuple(TOOL_LAST), [{"role": "TOOL"}], [{"role": "tool"}, {"role": "user"}], "tool",
                         [{"role": "tool "}], [{"content": "tool"}], [["role", "tool"]], MESSAGES):
            with self.subTest(messages=messages):
                self.assertEqual(usage(result, messages=messages), line(model="m"))
        for messages in (TOOL_LAST, [{"role": "tool"}], [{"role": "user"}, {"role": "tool", "content": KEY}]):
            with self.subTest(messages=messages):
                self.assertEqual(usage(result, messages=messages), line(model="m", call_type="secondary_call"))

    def test_affinity_prefix_rule(self):
        result = {"model": "m", "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 0}}
        self.assertEqual(usage(result, affinity=CONV_1), line(model="m", affinity="f3f3c3b210c1"))
        self.assertEqual(usage(result, affinity="0" * 64), line(model="m", affinity="000000000000"))
        for value in (None, "", CONV_1.upper(), "a" * 63, "a" * 65, CONV_1 + "\n", "\n" + CONV_1, " " + CONV_1,
                      CONV_1 + " ", "g" * 64, "\u0660" * 64, "\uff41" * 64, CONV_1[:63] + "_", CONV_1.encode(),
                      [CONV_1], {"affinity": CONV_1}, 42, True, RAW_SCOPE, "conv-1", CONV_1[:12]):
            with self.subTest(affinity=value):
                self.assertEqual(usage(result, affinity=value), line(model="m"))

    def test_mode(self):
        result = {"model": "m", "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 0}}
        self.assertEqual(usage(result, stream=True), line(model="m", mode="stream"))
        self.assertEqual(usage(result, stream=False), line(model="m", mode="nonstream"))

    def test_one_line_of_one_shape_never_an_exception(self):
        results = [None, [], "x", {}, {"model": "x\ny", "usage": "x"}, {"model": "a" * 500, "usage": {
            "prompt_tokens": True, "completion_tokens": -1, "cached_tokens": 10 ** 30}}, ANSWER]
        for result in results:
            for stream in (False, True):
                for messages in (None, TOOL_LAST, MESSAGES, "x"):
                    for affinity in (None, CONV_1, CONV_1 + "\n", 42):
                        with self.subTest(result=result, stream=stream, messages=messages, affinity=affinity):
                            text = usage(result, stream=stream, messages=messages, affinity=affinity)
                            self.assertIsInstance(text, str)
                            self.assertIsNotNone(SHAPE.fullmatch(text), text)
                            self.assertTrue(text.isascii() and text.isprintable(), text)
                            self.assertNotIn("  ", text)
                            self.assertEqual(text, text.strip())
                            for marker in MARKERS:
                                self.assertNotIn(marker, text)

    def test_pure(self):
        result = copy.deepcopy(ANSWER)
        messages = copy.deepcopy(MESSAGES)
        with self.assertNoLogs(level="DEBUG"):
            text = usage(result, stream=True, messages=messages, affinity=CONV_1)
        self.assertEqual(text, line(mode="stream", affinity="f3f3c3b210c1"))
        self.assertEqual(result, ANSWER)
        self.assertEqual(messages, MESSAGES)

    def test_signature(self):
        params = inspect.signature(native_provider.usage_line).parameters
        self.assertEqual(list(params), ["result", "stream", "messages", "affinity"])
        self.assertEqual([p.kind for p in params.values()], [inspect.Parameter.POSITIONAL_OR_KEYWORD]
                         + [inspect.Parameter.KEYWORD_ONLY] * 3)
        for param in params.values():
            self.assertIs(param.default, inspect.Parameter.empty)


class UsageLogTest(UsageBase):
    """Criteria 2 and 3: one INFO line per successful call, from `invoke`, and nothing else."""

    def test_one_line_per_successful_call(self):
        warm = self.warm_class()
        with self.assertLogs(LOGGER, "INFO") as logs:
            response = self.run_call(warm, stream=False)
        self.assertEqual(logs.output, [
            "INFO:agent.vibe_acp:Vibe ACP usage: model=mistral-medium-3.5 mode=nonstream call_type=main_call "
            "prompt_tokens=5 completion_tokens=2 cached_tokens=0 affinity=none"])
        self.assertEqual(response.choices[0].message.content, "KEYMARK-answer-text")
        with self.assertLogs(LOGGER, "INFO") as logs:
            chunks = self.run_call(warm, stream=True)
        self.assertEqual(logs.output, [
            "INFO:agent.vibe_acp:Vibe ACP usage: model=mistral-medium-3.5 mode=stream call_type=main_call "
            "prompt_tokens=5 completion_tokens=2 cached_tokens=0 affinity=none"])
        self.assertEqual(chunks[-1].usage.prompt_tokens, 5)
        self.assertEqual(len(self.calls), 2)
        for name, make in self.paths():
            for stream in (False, True):
                with self.subTest(path=name, stream=stream):
                    with self.all_records() as records:
                        self.run_call(make(), stream=stream)
                    self.assert_no_marker(records)
                    self.assertEqual([record.getMessage() for record in records],
                                     [line(mode="stream" if stream else "nonstream")])

    def test_record_level_and_origin(self):
        for name, make in self.paths():
            for stream in (False, True):
                with self.subTest(path=name, stream=stream):
                    with self.assertNoLogs(LOGGER, "WARNING"):
                        with self.assertLogs(LOGGER, "INFO") as logs:
                            self.run_call(make(), stream=stream)
                    self.assertEqual(len(logs.records), 1)
                    record = logs.records[0]
                    expected = line(mode="stream" if stream else "nonstream")
                    self.assertEqual(record.name, LOGGER)
                    self.assertEqual(record.levelno, logging.INFO)
                    self.assertEqual(record.module, "native_provider")
                    self.assertEqual(record.funcName, "invoke")
                    self.assertEqual(Path(record.pathname).resolve(), ROOT / "native_provider.py")
                    self.assertEqual(record.msg, "%s")
                    self.assertEqual(record.args, (expected,))
                    self.assertEqual(record.getMessage(), expected)
                    self.assertIsNone(record.exc_info)
                    self.assertIsNone(record.stack_info)

    def test_one_shot_path_logs(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                with self.assertLogs(LOGGER, "INFO") as logs:
                    self.run_call(self.one_shot_class(), stream=stream)
                self.assertEqual(logs.output, ["INFO:agent.vibe_acp:" + line(mode="stream" if stream else "nonstream")])
        self.assertEqual([method for method, _, _ in self.calls], [native_provider.METHOD] * 2)

    def test_each_call_logs_once(self):
        for name, make in self.paths():
            with self.subTest(path=name):
                cls = make()
                with self.assertLogs(LOGGER, "INFO") as logs:
                    for stream in (False, True, False):
                        self.run_call(cls, stream=stream)
                self.assertEqual(logs.output, ["INFO:agent.vibe_acp:" + line(),
                                               "INFO:agent.vibe_acp:" + line(mode="stream"),
                                               "INFO:agent.vibe_acp:" + line()])

    def test_secondary_call_and_counts_from_the_result(self):
        self.answer["usage"] = {"prompt_tokens": 50, "completion_tokens": 7, "cached_tokens": 30, "total_tokens": 57}
        self.answer["model"] = "devstral-2"
        for name, make in self.paths():
            for stream in (False, True):
                with self.subTest(path=name, stream=stream):
                    with self.assertLogs(LOGGER, "INFO") as logs:
                        self.run_call(make(), stream=stream, messages=TOOL_LAST)
                    self.assertEqual(logs.output, [
                        "INFO:agent.vibe_acp:Vibe ACP usage: model=devstral-2 mode="
                        + ("stream" if stream else "nonstream")
                        + " call_type=secondary_call prompt_tokens=50 completion_tokens=7 cached_tokens=30 "
                        "affinity=none"])

    def test_line_comes_from_the_result_not_the_session(self):
        """The model is the result's, not the requested one nor the session's; the worker's session is gone after the
        lease (as the real pool leaves it) and the line was already written."""
        self.answer["model"] = "mistral-large-4"
        for name, make in self.paths():
            for stream in (False, True):
                with self.subTest(path=name, stream=stream, requested=True):
                    with self.assertLogs(LOGGER, "INFO") as logs:
                        self.run_call(make(), stream=stream, model="mistral-large-4")
                    self.assertEqual(logs.output, ["INFO:agent.vibe_acp:" + line(
                        model="mistral-large-4", mode="stream" if stream else "nonstream")])
        self.answer["model"] = "answered-model"
        for name, make in self.paths():
            with self.subTest(path=name, requested=False):
                with self.assertLogs(LOGGER, "INFO") as logs:
                    self.run_call(make(), stream=False)
                self.assertEqual(logs.output, ["INFO:agent.vibe_acp:" + line(model="answered-model")])
        self.assertGreater(len(self.workers), 0)
        for worker in self.workers:
            self.assertIsNone(worker.session)

    def test_affinity_prefix(self):
        token = portal_tags.set_affinity_scope("conv-1")
        self.addCleanup(portal_tags.reset_affinity_scope, token)
        for name, make in self.paths():
            for stream in (False, True):
                with self.subTest(path=name, stream=stream):
                    with self.assertLogs(LOGGER, "INFO") as logs:
                        self.run_call(make(), stream=stream)
                    self.assertEqual(logs.output, [
                        "INFO:agent.vibe_acp:Vibe ACP usage: model=mistral-medium-3.5 mode="
                        + ("stream" if stream else "nonstream")
                        + " call_type=main_call prompt_tokens=5 completion_tokens=2 cached_tokens=0 "
                        "affinity=f3f3c3b210c1"])
                    self.assertEqual(self.calls[-1][1]["affinity"], CONV_1)

    def test_raw_scope_and_session_never_logged(self):
        for setter, reset in ((portal_tags.set_affinity_scope, portal_tags.reset_affinity_scope),
                              (portal_tags.set_conversation_context, portal_tags.reset_conversation_context)):
            token = setter(RAW_SCOPE)
            try:
                for name, make in self.paths():
                    for stream in (False, True):
                        with self.subTest(setter=setter.__name__, path=name, stream=stream):
                            with self.all_records() as records:
                                self.run_call(make(), stream=stream, messages=TOOL_LAST)
                            self.assert_no_marker(records)
                            self.assertEqual([record.getMessage() for record in records], [line(
                                mode="stream" if stream else "nonstream", call_type="secondary_call",
                                affinity="27d896493918")])
            finally:
                reset(token)

    def test_failed_call_logs_no_usage(self):
        tool_without_name = copy.deepcopy(ANSWER)
        tool_without_name["message"]["tool_calls"][0]["function"]["name"] = ""
        no_usage = copy.deepcopy(ANSWER)
        del no_usage["usage"]
        failures = [
            ("invalid answer", {"message": None}, None, RuntimeError),
            ("answer not a dict", ["KEYMARK-answer"], None, RuntimeError),
            ("answer None", None, None, RuntimeError),
            ("no usage", no_usage, None, KeyError),
            ("incomplete tool call", tool_without_name, None, RuntimeError),
            ("model mismatch", ANSWER, "mistral-large-4", RuntimeError),
            ("backend 402", VibeBackendError("Mistral Vibe ACP _hermes/v1/complete failed: HTTP 402", 402,
                                             {"error": {"message": "budget"}}), None, VibeBackendError),
            ("backend 429", VibeBackendError("HTTP 429", 429, {"error": {}}), None, VibeBackendError),
            ("network", VibeConnectionError("network failure"), None, VibeConnectionError),
            ("timeout", TimeoutError("Vibe ACP sent no completion progress for 35s"), None, TimeoutError),
            ("worker exited", RuntimeError("Mistral Vibe ACP worker exited: 1"), None, RuntimeError),
            ("broken pipe", BrokenPipeError(32, "Broken pipe"), None, BrokenPipeError),
        ]
        for label, answer, model, error in failures:
            for name, make in self.paths():
                for stream in (False, True):
                    with self.subTest(case=label, path=name, stream=stream):
                        self.answer = answer
                        before = len(self.calls)
                        with self.all_records() as records:
                            with self.assertRaises(error):
                                self.run_call(make(), stream=stream, model=model)
                        self.assertEqual(len(self.calls), before + 1)
                        self.assertEqual(self.usage_records(records), [])
                        self.assertEqual([record.getMessage() for record in records], [])

    def test_refused_model_logs_no_usage(self):
        self.refuse = RuntimeError("Vibe does not offer 'mistral-large-4' in this session.")
        for name, make in self.paths():
            for stream in (False, True):
                with self.subTest(path=name, stream=stream):
                    with self.all_records() as records:
                        with self.assertRaises(RuntimeError):
                            self.run_call(make(), stream=stream, model="mistral-large-4")
                    self.assertEqual([record.getMessage() for record in records], [])
        self.assertEqual(self.calls, [])

    def test_cancelled_stream_logs_no_usage(self):
        for name, make in self.paths():
            with self.subTest(path=name):
                self.hold = threading.Event()
                self.aborted = threading.Event()
                with self.all_records() as records:
                    stream = make()()._create_chat_completion(messages=MESSAGES, tools=TOOLS, timeout=60,
                                                              stream=True)
                    self.assertTrue(self.hold.wait(10))
                    stream.close()
                    self.assertTrue(self.aborted.wait(10))
                    for thread in threading.enumerate():
                        if thread.name == "vibe-acp-stream":
                            thread.join(10)
                            self.assertFalse(thread.is_alive())
                    self.assertEqual(list(stream), [])
                self.assertEqual([record.getMessage() for record in records], [])
        self.hold = None

    def test_concurrent_calls_log_their_own_line(self):
        errors = []
        cls = self.warm_class()
        barrier = threading.Barrier(2, timeout=10)
        answer = self.answer

        def respond(method, params, kwargs):
            self.calls.append((method, params, kwargs))
            barrier.wait()
            result = copy.deepcopy(answer)
            if params["messages"][-1]["role"] == "tool":
                result["usage"] = {"prompt_tokens": 9, "completion_tokens": 1, "cached_tokens": 8}
            return result

        self.respond = respond

        def make_call(scope, messages, stream):
            def call():
                token = portal_tags.set_affinity_scope(scope)
                try:
                    result = cls()._create_chat_completion(messages=messages, timeout=60, stream=stream)
                    if stream:
                        list(result)
                except Exception as exc:
                    errors.append(exc)
                finally:
                    portal_tags.reset_affinity_scope(token)
            return call

        for stream in (False, True):
            with self.subTest(stream=stream):
                del errors[:]
                mode = "stream" if stream else "nonstream"
                with self.assertLogs(LOGGER, "INFO") as logs:
                    threads = [threading.Thread(target=make_call("conv-1", MESSAGES, stream)),
                               threading.Thread(target=make_call(RAW_SCOPE, TOOL_LAST, stream))]
                    for thread in threads:
                        thread.start()
                    for thread in threads:
                        thread.join(30)
                for thread in threads:
                    self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(sorted(logs.output), sorted([
                    "INFO:agent.vibe_acp:" + line(mode=mode, affinity="f3f3c3b210c1"),
                    "INFO:agent.vibe_acp:" + line(mode=mode, call_type="secondary_call", prompt="9", completion="1",
                                                  cached="8", affinity="27d896493918")]))


@unittest.skipIf(importlib.util.find_spec("openai") is None, "stock mode needs Hermes' own runtime (openai)")
class StockModeTest(unittest.TestCase):
    """Without --hermes-native Hermes' generic ACP client answers: no usage line (brief, Out of scope)."""

    AGENT = r'''import json
import sys


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


for raw in sys.stdin:
    message = json.loads(raw)
    method = message.get("method")
    if not isinstance(method, str) or "id" not in message:
        continue
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"protocolVersion": 1}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"sessionId": "SESSIONMARK-stock"}})
    elif method == "session/prompt":
        send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "SESSIONMARK-stock", "update": {
            "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "OK"}}}})
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"stopReason": "end_turn"}})
    else:
        send({"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": "Method not found"}})
'''

    @staticmethod
    def unload(name):
        for loaded in [n for n in sys.modules if n == name or n.startswith(name + ".")]:
            sys.modules.pop(loaded)

    def test_stock_mode_writes_no_usage_line(self):
        name = "mistral_acp_usage_stock"
        spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py",
                                                      submodule_search_locations=[str(ROOT)])
        plugin = importlib.util.module_from_spec(spec)
        sys.modules[name] = plugin
        self.addCleanup(self.unload, name)
        spec.loader.exec_module(plugin)
        self.addCleanup(sys.modules[name + ".warm_session"].POOL.close)
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        agent = tmp / "fake-agent"
        agent.write_text("#!" + sys.executable + "\n" + self.AGENT, encoding="utf-8")
        os.chmod(agent, 0o755)
        (tmp / "ws").mkdir()
        with patch.object(plugin.VibeTransport, "default_args", ()), \
                patch.object(plugin.VibeTransport, "default_command", str(agent)), \
                patch("agent.acp_client._build_subprocess_env",
                      return_value={"PATH": "/usr/bin:/bin", "HOME": str(tmp)}):
            client = plugin.MistralACPProfile(name="mistral-acp-usage-stock").create_client(acp_cwd=str(tmp / "ws"))
            self.addCleanup(client.close)
            self.assertIs(type(client), plugin.VibeTransport)
            with self.assertLogs(level="DEBUG") as logs:
                logging.getLogger("test_usage_log").debug("start")
                response = client.chat.completions.create(
                    model=None, messages=[{"role": "user", "content": "KEYMARK-user-text"}], timeout=20)
        self.assertEqual(response.choices[0].message.content, "OK")
        self.assertEqual([r for r in logs.records if r.getMessage().startswith(PREFIX)], [])
        self.assertEqual([r for r in logs.records if r.module == "native_provider"], [])


class StandaloneLoadTest(unittest.TestCase):
    def test_native_provider_loads_without_the_plugin_folder_on_sys_path(self):
        """Hermes loads native_provider.py by path as a submodule of the plugin package: usage_line must work there,
        with no sibling module importable."""
        program = (
            "import importlib.util, sys\n"
            "spec = importlib.util.spec_from_file_location('plugin_pkg.native_provider', sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "result = {'model': 'mistral-medium-3.5', 'usage': {'prompt_tokens': 5, 'completion_tokens': 2,"
            " 'cached_tokens': 0}}\n"
            "print(module.usage_line(result, stream=False, messages=[{'role': 'user'}], affinity=sys.argv[2]))\n"
            "print(sorted(n for n in ('vibe_native_completion', 'warm_session', 'live_stream') if n in sys.modules))\n")
        with tempfile.TemporaryDirectory() as cwd:
            done = subprocess.run([sys.executable, "-I", "-B", "-c", program, str(ROOT / "native_provider.py"), CONV_1],
                                  cwd=cwd, capture_output=True, text=True, timeout=60, env={"PATH": "/usr/bin:/bin"})
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertEqual(done.stdout, EXAMPLE + "\n[]\n")


class ReadmeTest(unittest.TestCase):
    def test_readme_billing_protocol(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        lines = text.split("\n")
        start = lines.index(BILLING)
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
        section = "\n".join(lines[start:end])
        self.assertEqual(section.count(PROTOCOL), 1)
        self.assertTrue(section.endswith(PROTOCOL + "\n"), section[-300:])
        self.assertNotIn("Verify empirically", section)
        self.assertNotIn("carve-out applies", section)
        restored = section.replace(PROTOCOL, OLD_PARAGRAPH)
        self.assertEqual(hashlib.sha256(restored.encode("utf-8")).hexdigest(), OLD_SECTION_SHA256)


if __name__ == "__main__":
    unittest.main()
