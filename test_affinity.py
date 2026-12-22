"""r6: the conversation affinity and the call type, Hermes side and pure helpers (brief criteria 1 to 4 and 6)."""
import contextvars
import json
import logging
import os
import sys
import threading
import unittest
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import live_stream
import native_provider
import vibe_native_completion
from agent import portal_tags

ROOT = Path(__file__).resolve().parent
CONV_1 = "f3f3c3b210c1a3e18787d9afa5b9ec7d11030debfd046f95b1c2a9ef10a29cac"
ROOT_1 = "1bc9d0a394f64f7d9251e7987e8221fd5350b51a44bf4ddca81f7c2c4971c362"
RAW = "SCOPEMARK-raw-hermes-conversation-id"
RAW_HASH = "27d8964939181f006612d7d9198898b7c6d4766a156a4fe15d168c40943daa99"
T8_KEYS = ["messages", "model", "sessionId", "stream", "timeouts", "toolChoice", "tools"]
MESSAGES = [dict(role="system", content="Hermes system"), dict(role="user", content="Please read it.")]
RESULT = dict(model="fixture", message=dict(content="done"),
              usage=dict(prompt_tokens=12, completion_tokens=4, cached_tokens=3))
TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}
TOOL_LAST = [{"role": "user", "content": "Read a.txt."},
             {"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]},
             {"role": "tool", "tool_call_id": "call_1", "content": "hello"}]
RESETS = {portal_tags.set_affinity_scope: portal_tags.reset_affinity_scope,
          portal_tags.set_conversation_context: portal_tags.reset_conversation_context}


class AffinityBase(unittest.TestCase):
    """Fakes of T8 (one-shot `_session`) and T10 (warm pool); scopes restored in cleanup."""

    def setUp(self):
        env = patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MISTRAL_ACP_FIRST_TOKEN_TIMEOUT", None)
        os.environ.pop("MISTRAL_ACP_IDLE_TIMEOUT", None)
        self.events = []
        self.sent = []
        self.barrier = None

    def set_affinity(self, value):
        token = portal_tags.set_affinity_scope(value)
        self.addCleanup(portal_tags.reset_affinity_scope, token)

    def set_conversation(self, value):
        token = portal_tags.set_conversation_context(value)
        self.addCleanup(portal_tags.reset_conversation_context, token)

    def in_context(self, *setters):
        """A fresh Context with the given (setter, value) pairs applied; each undone by its reset in cleanup."""
        ctx = contextvars.Context()
        for setter, value in setters:
            token = ctx.run(setter, value)
            self.addCleanup(ctx.run, RESETS[setter], token)
        return ctx

    def one_shot_class(self, live=live_stream):
        test = self

        class ACPBase:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                test.events.append("session")

                def send(method, params, **options):
                    test.sent.append((method, params, options, threading.get_ident()))
                    return RESULT

                yield {"sessionId": "session"}, send

            def _select_requested_model(self, session, request, requested):
                pass

        return native_provider.client_class(ACPBase, ContextVar("t", default=None), live)

    def warm_class(self, live=live_stream):
        test = self

        class FakeWorker:
            def __init__(self, owner):
                self.owner = owner
                self.session = {"sessionId": "s"}

            def request(self, method, params, **kwargs):
                test.sent.append((method, params, kwargs, threading.get_ident()))
                return RESULT

        @contextmanager
        def lease(key, create, deadline, sink):
            test.events.append("lease")
            if test.barrier is not None:
                test.barrier.wait()
            yield create()

        class WarmBase:
            _acp_command = "/x/vibe-acp-local"
            _acp_args = ()
            _acp_cwd = "/test"

            def __init__(self, **kwargs):
                pass

            def _select_requested_model(self, session, request, requested):
                pass

        def log_ready(*args):
            pass

        warm = SimpleNamespace(POOL=SimpleNamespace(lease=lease), Worker=FakeWorker, log_ready=log_ready)
        return native_provider.client_class(WarmBase, ContextVar("t", default=None), live, warm)

    def run_call(self, cls, *, stream, messages=MESSAGES, model=None):
        """One call; a stream is read to the end. Returns the params of the last `_hermes/v1/complete`.

        Keep `model=None` for the warm class: its fakes have no `_model_option`.
        """
        with patch("native_provider._pool_home", return_value="home"):
            result = cls()._create_chat_completion(model=model, messages=messages, timeout=60, stream=stream)
            if stream:
                list(result)
        method, params, _, _ = self.sent[-1]
        self.assertEqual(method, native_provider.METHOD)
        return params

    def live_recorder(self):
        """A `live` module whose LiveStream records when it is built (to check the call order)."""
        test = self

        class RecordingStream(live_stream.LiveStream):
            def __init__(self, *args, **kwargs):
                test.events.append("stream")
                super().__init__(*args, **kwargs)

        return SimpleNamespace(LiveStream=RecordingStream, StreamText=live_stream.StreamText,
                               StreamThought=live_stream.StreamThought)


class AffinityTest(AffinityBase):
    def test_no_scope_no_affinity(self):
        self.assertIsNone(portal_tags.get_affinity_scope())
        self.assertIsNone(portal_tags.get_conversation_context())
        with patch.dict(os.environ, {"MISTRAL_ACP_IDLE_TIMEOUT": "90"}):
            with patch("native_provider.monotonic", return_value=100.0):
                params = self.run_call(self.one_shot_class(), stream=False, model="fixture")
                self.assertNotIn("affinity", params)
                self.assertEqual(sorted(params), T8_KEYS)
                self.assertEqual(params, {
                    "sessionId": "session", "model": "fixture", "messages": MESSAGES,
                    "tools": [], "toolChoice": None, "stream": False,
                    "timeouts": {"firstToken": 120.0, "idle": 90.0, "total": 58.0},
                })
        for name, make, stream in (
                ("one-shot stream", self.one_shot_class, True),
                ("warm non-stream", self.warm_class, False),
                ("warm stream", self.warm_class, True)):
            with self.subTest(case=name):
                params = self.run_call(make(), stream=stream)
                self.assertNotIn("affinity", params)
                self.assertEqual(sorted(params), T8_KEYS)

    def test_affinity_scope_is_hashed(self):
        self.set_affinity("conv-1")
        for name, make, stream in (
                ("one-shot non-stream", self.one_shot_class, False),
                ("one-shot stream", self.one_shot_class, True),
                ("warm non-stream", self.warm_class, False),
                ("warm stream", self.warm_class, True)):
            with self.subTest(case=name):
                params = self.run_call(make(), stream=stream)
                self.assertEqual(params["affinity"], CONV_1)
                self.assertEqual(sorted(params), sorted(T8_KEYS + ["affinity"]))

    def test_conversation_fallback_and_precedence(self):
        self.set_conversation("root-1")
        params = self.run_call(self.one_shot_class(), stream=False)
        self.assertEqual(params["affinity"], ROOT_1)
        self.set_affinity("conv-1")
        params = self.run_call(self.one_shot_class(), stream=False)
        self.assertEqual(params["affinity"], CONV_1)

    def test_stream_path_carries_affinity(self):
        self.set_affinity("conv-1")
        params = self.run_call(self.warm_class(), stream=True)
        self.assertEqual(params["affinity"], CONV_1)
        self.assertNotEqual(self.sent[-1][3], threading.get_ident())

    def test_empty_scope(self):
        with patch("agent.portal_tags.get_affinity_scope", return_value=""):
            with patch("agent.portal_tags.get_conversation_context", return_value=""):
                params = self.run_call(self.one_shot_class(), stream=False)
                self.assertNotIn("affinity", params)
                self.assertIsNone(native_provider.affinity_key())
        with patch("agent.portal_tags.get_affinity_scope", return_value=""):
            with patch("agent.portal_tags.get_conversation_context", return_value="root-1"):
                self.assertEqual(native_provider.affinity_key(), ROOT_1)

    def test_resolve_affinity(self):
        f = vibe_native_completion.resolve_affinity
        self.assertEqual(f({"affinity": CONV_1}), CONV_1)
        for value in (
                CONV_1.upper(), "a" * 63, "a" * 65, "x\ny", 42, None,
                CONV_1 + "\n", "\n" + CONV_1, " " + CONV_1, CONV_1 + " ",
                "g" * 64, "\u0660" * 64, "\uff41" * 64, CONV_1.encode(),
                [CONV_1], {"value": CONV_1}, True, CONV_1 + "\r\nx-injected: 1"):
            with self.subTest(value=value):
                self.assertIsNone(f({"affinity": value}))
        self.assertIsNone(f({}))

    def test_call_type_for(self):
        f = vibe_native_completion.call_type_for
        for rows in (
                [],
                [{"role": "user", "content": "hi"}],
                TOOL_LAST[:2],
                [{"role": "user", "content": "hi"}, "tool"],
                None,
                tuple(TOOL_LAST),
                [{"role": "TOOL"}],
                [{"role": "tool"}, {"role": "user", "content": "hi"}]):
            with self.subTest(rows=rows):
                self.assertEqual(f(rows), "main_call")
        for rows in (TOOL_LAST, [{"role": "tool"}]):
            with self.subTest(rows=rows):
                self.assertEqual(f(rows), "secondary_call")

    def test_affinity_key_cases(self):
        k = native_provider.affinity_key
        cases = [
            ("no scope", (), None),
            ("affinity scope", ((portal_tags.set_affinity_scope, "conv-1"),), CONV_1),
            ("conversation context", ((portal_tags.set_conversation_context, "root-1"),), ROOT_1),
            ("affinity scope wins", ((portal_tags.set_affinity_scope, "conv-1"),
                                     (portal_tags.set_conversation_context, "root-1")), CONV_1),
            ("affinity not a string", ((portal_tags.set_affinity_scope, 42),), None),
            ("truthy non-string affinity wins", ((portal_tags.set_affinity_scope, 42),
                                                 (portal_tags.set_conversation_context, "root-1")), None),
            ("affinity bytes", ((portal_tags.set_affinity_scope, b"conv-1"),), None),
            ("affinity lone surrogate", ((portal_tags.set_affinity_scope, "conv-\ud800"),), None),
        ]
        for name, setters, expected in cases:
            with self.subTest(case=name):
                ctx = self.in_context(*setters)
                self.assertEqual(ctx.run(k), expected)
        with patch.dict(sys.modules, {"agent.portal_tags": None}):
            ctx = self.in_context((portal_tags.set_affinity_scope, "conv-1"))
            self.assertIsNone(ctx.run(k))
            params = ctx.run(self.run_call, self.one_shot_class(), stream=False)
            self.assertNotIn("affinity", params)

    def test_affinity_read_once_in_the_callers_thread(self):
        reads = []

        def reader():
            reads.append((threading.get_ident(), list(self.events)))
            return CONV_1

        for name, make, stream in (
                ("one-shot non-stream", self.one_shot_class, False),
                ("one-shot stream", self.one_shot_class, True),
                ("warm non-stream", self.warm_class, False),
                ("warm stream", self.warm_class, True)):
            with self.subTest(case=name):
                with patch.object(native_provider, "affinity_key", side_effect=reader):
                    del self.events[:]
                    del reads[:]
                    params = self.run_call(make(live=self.live_recorder()), stream=stream)
                self.assertEqual(len(reads), 1)
                self.assertEqual(reads[0][0], threading.get_ident())
                self.assertEqual(reads[0][1], [])
                self.assertEqual(params["affinity"], CONV_1)

    def test_concurrent_conversations_keep_their_affinity(self):
        errors = []
        cls = self.warm_class()

        def make_call(content, stream):
            def call():
                try:
                    result = cls()._create_chat_completion(
                        messages=[{"role": "user", "content": content}], timeout=60, stream=stream)
                    if stream:
                        list(result)
                except Exception as exc:
                    errors.append(exc)
            return call

        for stream in (False, True):
            with self.subTest(stream=stream):
                self.sent = []
                del errors[:]
                self.barrier = threading.Barrier(2, timeout=10)
                ctx_a = self.in_context((portal_tags.set_affinity_scope, "conv-1"))
                ctx_b = self.in_context((portal_tags.set_conversation_context, "root-1"))
                with patch("native_provider._pool_home", return_value="home"):
                    threads = [
                        threading.Thread(target=ctx.run, args=(make_call(content, stream),))
                        for ctx, content in ((ctx_a, "conversation A"), (ctx_b, "conversation B"))
                    ]
                    for thread in threads:
                        thread.start()
                    for thread in threads:
                        thread.join(30)
                for thread in threads:
                    self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(len(self.sent), 2)
                by_content = {}
                for method, params, _, _ in self.sent:
                    self.assertEqual(method, native_provider.METHOD)
                    by_content[params["messages"][0]["content"]] = params
                self.assertEqual(sorted(by_content), ["conversation A", "conversation B"])
                self.assertEqual(by_content["conversation A"]["affinity"], CONV_1)
                self.assertEqual(by_content["conversation B"]["affinity"], ROOT_1)
        self.barrier = None

    def test_raw_scope_never_leaves(self):
        calls = [
            ("one-shot non-stream", self.one_shot_class, False),
            ("warm non-stream", self.warm_class, False),
            ("warm stream", self.warm_class, True),
        ]
        for setter in (portal_tags.set_affinity_scope, portal_tags.set_conversation_context):
            for name, make, stream in calls:
                with self.subTest(setter=setter.__name__, call=name):
                    ctx = self.in_context((setter, RAW))
                    cls = make()
                    with self.assertLogs(level="DEBUG") as logs:
                        logging.getLogger("test_affinity").debug("marker")
                        params = ctx.run(self.run_call, cls, stream=stream)
                    self.assertEqual(params["affinity"], RAW_HASH)
                    self.assertNotIn(RAW, json.dumps(params))
                    self.assertNotIn(RAW, repr(self.sent[-1][2]))
                    for line in logs.output:
                        self.assertNotIn(RAW, line)

    def test_readme_affinity_sentence(self):
        lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        start = lines.index("## Security, privacy and compatibility")
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
        bullets = [line for line in lines[start + 1:end] if line.startswith("- ")]
        self.assertEqual(len(bullets), 4)
        third = bullets[2]
        self.assertTrue(third.startswith("- Warm workers are reused only"), third)
        self.assertIn("fresh ACP session", third)
        self.assertIn("SHA-256", third)
        self.assertGreater(third.index("SHA-256"), third.index("fresh ACP session"))
        for needle in ("SHA-256", "conversation scope", "`x-affinity`", "session id",
                       "`secondary_call`", "tool result"):
            self.assertIn(needle, third)
        for bullet in bullets[:2] + bullets[3:]:
            for needle in ("SHA-256", "x-affinity", "secondary_call"):
                self.assertNotIn(needle, bullet)
        for sentence in third.split(". "):
            if any(needle in sentence for needle in ("SHA-256", "x-affinity", "secondary_call")):
                self.assertNotIn("cach", sentence.lower())


if __name__ == "__main__":
    unittest.main()
