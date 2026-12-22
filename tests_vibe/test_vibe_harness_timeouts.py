"""r13a: which timeout expired, on every path inside the watchdog (brief E1, E3, E4, E7).

The watchdog is the real asyncio.timeout: this file never patches vibe_native_completion._timeout,
and every call asserts the seam still is asyncio.timeout. The harness is a scripted stand-in (one
step per call) that raises the wheel's own exceptions, so a Vibe stall races the extension's window
exactly as it does on the real call path.
"""
import asyncio
import contextlib
import dataclasses
import importlib
import io
import json
import logging
import os
import shutil
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

KEY = "KEYMARK-not-a-real-provider-key"
TOKEN = "KEYMARK-snapshot-token"
HEADER_MARK = "KEYMARK-header-workspace"


def setUpModule():
    global VNC, VibeAcpAgent, InvalidRequestError, RequestError, Adapter
    global HARNESS_MODULE, ProviderStreamDelta, LocalRuntimeAdapterConfig, LocalModelRoute
    global ProviderCredentialSnapshot, RustCompletionResult, RustTokenUsage, RustTextContentBlock
    global SDKError, httpx2, StreamStalledError, ProviderStreamError, AgentMessageChunk
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    InvalidRequestError = importlib.import_module("vibe.acp.exceptions").InvalidRequestError
    RequestError = importlib.import_module("acp").RequestError
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter").UnifiedHarnessBackendAdapter
    HARNESS_MODULE = importlib.import_module("mistralai_vibe_local_harness.vibe.adapters.mistral")
    ProviderStreamDelta = importlib.import_module(
        "mistralai_vibe_local_harness.vibe").ProviderStreamDelta
    runtime_config = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    LocalRuntimeAdapterConfig = runtime_config.LocalRuntimeAdapterConfig
    LocalModelRoute = runtime_config.LocalModelRoute
    ProviderCredentialSnapshot = importlib.import_module(
        "mistralai_vibe_local_harness.vibe._credentials").ProviderCredentialSnapshot
    protocol = importlib.import_module("mistralai_vibe_local_harness.protocol")
    RustCompletionResult = protocol.RustCompletionResult
    RustTokenUsage = protocol.RustTokenUsage
    RustTextContentBlock = protocol.RustTextContentBlock
    SDKError = importlib.import_module("mistralai.client.errors").SDKError
    httpx2 = importlib.import_module("httpx2")
    StreamStalledError = importlib.import_module(
        "mistralai_vibe_local_harness.vibe.completion_profile.stream_guard").StreamStalledError
    ProviderStreamError = importlib.import_module(
        "mistralai_vibe_local_harness.vibe.adapters._provider_failure").ProviderStreamError
    AgentMessageChunk = importlib.import_module("acp.schema").AgentMessageChunk


def text_result(text):
    """A harness answer: one text part, finish stop, usage 5/2/7 with 1 cached input token."""
    return RustCompletionResult(
        parts=[RustTextContentBlock(text=text)],
        finish_reason="stop",
        usage=RustTokenUsage(input_tokens=5, output_tokens=2, total_tokens=7,
                             cached_input_tokens=1))


def sdk_401():
    """The Mistral SDK error of a 401, built as test_vibe_errors.py builds its sdk_error."""
    request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
    return SDKError("API error occurred",
                    httpx2.Response(401, json={"message": "Unauthorized"}, request=request))


class Credentials:
    """config.credentials: resolve() hands out the next snapshot (the last one repeated); reject() records.

    resolve_hooks maps a resolve() call number (from 1) to an async callable awaited at the start of
    that call; reject_hook is an async callable awaited at the start of reject(), after the record.
    A hook may raise or sleep; by default there is none.
    """

    def __init__(self, items):
        self.items = list(items)
        self.calls = 0
        self.rejections = []
        self.resolve_hooks = {}
        self.reject_hook = None

    async def resolve(self):
        self.calls += 1
        hook = self.resolve_hooks.get(self.calls)
        if hook is not None:
            await hook()
        return self.items[min(self.calls - 1, len(self.items) - 1)]

    async def reject(self, *, observed_revision, reason):
        self.rejections.append((observed_revision, reason))
        if self.reject_hook is not None:
            await self.reject_hook()


class FakeClient:
    """Stands for the ACP client: records every session_update notification."""

    def __init__(self):
        self.updates = []

    async def session_update(self, **kwargs):
        self.updates.append(kwargs)


class RecordingHandler(logging.Handler):
    """Records getMessage() and str(args) of every record the root logger hands to it."""

    def __init__(self):
        super().__init__()
        self.texts = []

    def emit(self, record):
        self.texts.append(record.getMessage())
        self.texts.append(str(record.args))


class VibeHarnessTimeoutsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, Adapter, "_start_mcp_discovery", Adapter._start_mcp_discovery)

        def stub_init(self, session_id, config):
            self._session = SimpleNamespace(session_id=session_id)
            self._adapter_config = config

        init_patcher = patch.object(Adapter, "__init__", stub_init)
        init_patcher.start()
        self.addCleanup(init_patcher.stop)

        self.calls = []
        self.raised = []
        self.steps = []

        # Started before install so the import inside install() sees the stand-in.
        harness_patcher = patch.object(HARNESS_MODULE, "execute_mistral_completion", self.harness)
        harness_patcher.start()
        self.addCleanup(harness_patcher.stop)

        class Agent(VibeAcpAgent):
            pass

        VNC.install(Agent)

        self.agent = Agent.__new__(Agent)
        self.agent.sessions = {"s1": SimpleNamespace(id="s1")}
        self.client = FakeClient()
        self.agent.client = self.client

        self.metadata_calls = []

        def completion_metadata(purpose, count):
            self.metadata_calls.append((purpose, count))
            return {"purpose": purpose, "count": str(count)}

        rev1 = ProviderCredentialSnapshot(
            token=TOKEN,
            headers={"Authorization": "Bearer " + TOKEN, "x-external-workspace-id": HEADER_MARK},
            revision="rev1")
        rev2 = ProviderCredentialSnapshot(
            token=TOKEN,
            headers={"Authorization": "Bearer " + TOKEN, "x-external-workspace-id": HEADER_MARK},
            revision="rev2")
        self.credentials = Credentials([rev1, rev2])
        self.config = LocalRuntimeAdapterConfig(
            credentials=self.credentials,
            active_model=LocalModelRoute(model="wire-model-1"),
            active_model_alias="offered-1",
            affinity_id=lambda: "s1",
            completion_metadata=completion_metadata,
            retry_max_elapsed_time_s=300.0)
        # The extension's registry holds adapters weakly: kept here so every call finds it.
        self.adapter = Adapter("s1", self.config)

    async def harness(self, messages, tools, config, credential, route, *, stream=True, metadata=None,
                      on_retry=None, on_delta=None, malformed=None):
        """The scripted stand-in: records the call, pops the next step and returns its result.

        A step that raises records the exception instance in self.raised before raising it (the
        steps below do that themselves); this stand-in only runs the step.
        """
        self.calls.append({"config": config, "credential": credential, "stream": stream})
        step = self.steps.pop(0)
        return await step(on_delta, on_retry)

    def step_raising(self, exc, deltas=()):
        """A step that sends the deltas (streamed calls) then raises exc, recorded first."""
        async def step(on_delta, on_retry):
            for delta in deltas:
                await on_delta(delta)
            self.raised.append(exc)
            raise exc

        return step

    def step_returning(self, result):
        """A step that answers result."""
        async def step(on_delta, on_retry):
            return result

        return step

    def step_sleeping(self, seconds):
        """A step that sleeps until the watchdog (or the test's end) stops it."""
        async def step(on_delta, on_retry):
            await asyncio.sleep(seconds)

        return step

    def step_delta_then_sleeping(self, delta, seconds):
        """A step that sends one delta, then sleeps until the watchdog stops it."""
        async def step(on_delta, on_retry):
            await on_delta(delta)
            await asyncio.sleep(seconds)

        return step

    def params(self, stream, timeouts, **extra):
        return {"sessionId": "s1", "messages": [{"role": "user", "content": "hi"}],
                "stream": stream, "timeouts": timeouts, **extra}

    def call(self, params):
        """One hermes/v1/complete call under the REAL watchdog; (outcome, seconds elapsed)."""
        self.assertIs(VNC._timeout, asyncio.timeout)
        started = time.monotonic()
        try:
            outcome = asyncio.run(self.agent.ext_method("hermes/v1/complete", params))
        except RequestError as exc:
            outcome = exc
        return outcome, time.monotonic() - started

    def reset(self, steps):
        self.calls = []
        self.raised = []
        self.client.updates = []
        self.credentials.calls = 0
        self.credentials.rejections = []
        self.credentials.resolve_hooks = {}
        self.credentials.reject_hook = None
        self.steps = list(steps)

    def message_chunks(self):
        """The AgentMessageChunk updates the fake client received."""
        return [kwargs["update"] for kwargs in self.client.updates
                if type(kwargs["update"]) is AgentMessageChunk]

    def assert_generic(self, outcome, class_name, cause):
        """The generic boundary: exact RequestError, -32603, the class name only, chained from cause."""
        self.assertIs(type(outcome), RequestError)
        self.assertEqual(outcome.code, -32603)
        self.assertEqual(outcome.data, {"details": f"Hermes native completion failed ({class_name})"})
        self.assertIs(outcome.__cause__, cause)

    def assert_window(self, outcome, name, seconds):
        """E3's answer: InvalidRequestError naming the window that expired, chained from a TimeoutError."""
        self.assertIs(type(outcome), InvalidRequestError)
        self.assertEqual(outcome.code, -32602)
        self.assertEqual(str(outcome),
                         f"Mistral Vibe sent no completion progress for {seconds:g} seconds")
        self.assertEqual(outcome.data, {"timeout": name, "seconds": seconds})
        self.assertIs(type(outcome.data["seconds"]), float)
        self.assertIsInstance(outcome.__cause__, TimeoutError)

    def test_stall_before_any_delta_stream(self):
        stall = StreamStalledError("first_output", 5.0)
        self.reset([self.step_raising(stall)])
        outcome, seconds = self.call(self.params(True, {"firstToken": 120, "idle": 35, "total": 600}))
        self.assert_generic(outcome, "StreamStalledError", stall)
        self.assertLess(seconds, 5)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.message_chunks(), [])

    def test_stall_after_a_text_delta_stream(self):
        stall = StreamStalledError("idle", 1.0)
        self.reset([self.step_raising(stall, [ProviderStreamDelta(text="a")])])
        outcome, _ = self.call(self.params(True, {"firstToken": 120, "idle": 35, "total": 600}))
        self.assert_generic(outcome, "StreamStalledError", stall)
        self.assertEqual(len(self.client.updates), 1)
        update = self.client.updates[0]["update"]
        self.assertIs(type(update), AgentMessageChunk)
        self.assertEqual(update.content.text, "a")

    def test_stall_non_stream(self):
        stall = StreamStalledError("read_timeout", 780.0)
        self.reset([self.step_raising(stall)])
        outcome, _ = self.call(self.params(False, {"firstToken": 120, "idle": 35, "total": 600}))
        self.assert_generic(outcome, "StreamStalledError", stall)

    def test_stall_announced_as_retry_after_a_delta(self):
        stall = StreamStalledError("idle", 1.0)

        async def step(on_delta, on_retry):
            await on_delta(ProviderStreamDelta(reasoning="r"))
            self.raised.append(stall)
            try:
                raise stall
            except StreamStalledError:
                await on_retry(object())
            error = AssertionError("ran past the announced retry")
            self.raised.append(error)
            raise error

        self.reset([step])
        outcome, _ = self.call(self.params(True, {"firstToken": 120, "idle": 35, "total": 600}))
        self.assert_generic(outcome, "StreamStalledError", stall)
        self.assertEqual(len(self.calls), 1)

    def test_stall_on_the_401_replay(self):
        timeouts = {"firstToken": 120, "idle": 35, "total": 600}
        cases = []
        for stream in (True, False):
            stall = StreamStalledError("first_output", 5.0)
            cases.append((stream, stall))
        self.assertEqual(len(cases), 2)
        for stream, stall in cases:
            with self.subTest(stream=stream):
                self.reset([self.step_raising(sdk_401()), self.step_raising(stall)])
                outcome, _ = self.call(self.params(stream, timeouts))
                self.assert_generic(outcome, "StreamStalledError", stall)
                self.assertEqual(len(self.calls), 2)
                self.assertEqual(self.calls[0]["credential"].revision, "rev1")
                self.assertEqual(self.calls[1]["credential"].revision, "rev2")
                self.assertEqual(self.credentials.rejections, [("rev1", "http_unauthorized")])

    def test_plain_timeout_error_of_a_dependency(self):
        cases = []
        for stream in (True, False):
            error = TimeoutError("dependency")
            cases.append((stream, error))
        self.assertEqual(len(cases), 2)
        for stream, error in cases:
            with self.subTest(stream=stream):
                self.reset([self.step_raising(error)])
                outcome, _ = self.call(
                    self.params(stream, {"firstToken": 120, "idle": 35, "total": 600}))
                self.assert_generic(outcome, "TimeoutError", error)

    def test_watchdog_expiry_still_answers_its_window(self):
        cases = [
            ("streamed firstToken", True, {"firstToken": 1, "idle": 35, "total": 600}, "firstToken"),
            ("non-streamed total", False, {"firstToken": 120, "idle": 35, "total": 1}, "total"),
        ]
        self.assertEqual(len(cases), 2)
        for label, stream, timeouts, name in cases:
            with self.subTest(case=label):
                self.reset([self.step_sleeping(10)])
                outcome, seconds = self.call(self.params(stream, timeouts))
                self.assert_window(outcome, name, 1.0)
                self.assertLess(seconds, 8)

    def test_replay_retry_bound_is_what_is_left_of_the_window(self):
        cases = [
            ("streamed", True, {"firstToken": 13, "idle": 35, "total": 600}),
            ("non-streamed", False, {"firstToken": 120, "idle": 35, "total": 13}),
        ]
        self.assertEqual(len(cases), 2)

        async def first(on_delta, on_retry):
            await asyncio.sleep(0.3)
            error = sdk_401()
            self.raised.append(error)
            raise error

        for label, stream, timeouts in cases:
            with self.subTest(case=label):
                self.reset([first, self.step_returning(text_result("done"))])
                outcome, _ = self.call(self.params(stream, timeouts))
                self.assertIs(type(outcome), dict)
                self.assertEqual(outcome["message"], {"content": "done"})
                self.assertEqual(len(self.calls), 2)
                self.assertEqual(self.calls[0]["config"].retry_max_elapsed_time_s, 3.0)
                value = self.calls[1]["config"].retry_max_elapsed_time_s
                self.assertGreaterEqual(value, 1.8)
                self.assertLessEqual(value, 2.71)
                self.assertEqual(self.config.retry_max_elapsed_time_s, 300.0)

    def test_replay_retry_bound_never_negative(self):
        async def first(on_delta, on_retry):
            await asyncio.sleep(0.3)
            error = sdk_401()
            self.raised.append(error)
            raise error

        self.reset([first, self.step_returning(text_result("done"))])
        outcome, _ = self.call(self.params(True, {"firstToken": 10, "idle": 35, "total": 600}))
        self.assertIs(type(outcome), dict)
        self.assertEqual(outcome["message"], {"content": "done"})
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0]["config"].retry_max_elapsed_time_s, 0.0)
        self.assertEqual(self.calls[1]["config"].retry_max_elapsed_time_s, 0.0)
        self.assertEqual(self.config.retry_max_elapsed_time_s, 300.0)

    def test_timeout_error_in_credentials_is_generic(self):
        timeouts = {"firstToken": 60, "idle": 35, "total": 60}

        def hook_raising(error):
            async def hook():
                self.raised.append(error)
                raise error

            return hook

        cases = []
        for stream in (True, False):
            first_resolve = TimeoutError("first resolve")
            cases.append(("first resolve raises", stream, [], {1: hook_raising(first_resolve)},
                          None, first_resolve, 0, []))
            reject_error = TimeoutError("reject")
            cases.append(("reject raises", stream, [self.step_raising(sdk_401())], {},
                          hook_raising(reject_error), reject_error, 1,
                          [("rev1", "http_unauthorized")]))
            second_resolve = TimeoutError("second resolve")
            cases.append(("second resolve raises", stream, [self.step_raising(sdk_401())],
                          {2: hook_raising(second_resolve)}, None, second_resolve, 1,
                          [("rev1", "http_unauthorized")]))
        self.assertEqual(len(cases), 6)
        for label, stream, steps, resolve_hooks, reject_hook, cause, calls, rejections in cases:
            with self.subTest(case=label, stream=stream):
                self.reset(steps)
                self.credentials.resolve_hooks = resolve_hooks
                self.credentials.reject_hook = reject_hook
                outcome, _ = self.call(self.params(stream, timeouts))
                self.assert_generic(outcome, "TimeoutError", cause)
                self.assertEqual(len(self.calls), calls)
                self.assertEqual(self.credentials.rejections, rejections)

    def test_stall_on_the_replay_after_a_delta(self):
        timeouts = {"firstToken": 120, "idle": 35, "total": 600}
        stall_a = StreamStalledError("idle", 1.0)

        async def second_a(on_delta, on_retry):
            await on_delta(ProviderStreamDelta(text="b"))
            self.raised.append(stall_a)
            raise stall_a

        stall_b = StreamStalledError("idle", 1.0)

        async def second_b(on_delta, on_retry):
            await on_delta(ProviderStreamDelta(reasoning="r"))
            self.raised.append(stall_b)
            try:
                raise stall_b
            except StreamStalledError:
                await on_retry(object())
            error = AssertionError("ran past the announced retry")
            self.raised.append(error)
            raise error

        cases = [
            ("text delta then stall", second_a, stall_a),
            ("reasoning delta, stall announced as retry", second_b, stall_b),
        ]
        self.assertEqual(len(cases), 2)
        for label, second, stall in cases:
            with self.subTest(case=label):
                self.reset([self.step_raising(sdk_401()), second])
                outcome, _ = self.call(self.params(True, timeouts))
                self.assert_generic(outcome, "StreamStalledError", stall)
                self.assertEqual(len(self.calls), 2)

    def test_watchdog_expiry_on_every_path_answers_its_window(self):
        timeouts = {"firstToken": 1, "idle": 1, "total": 1}

        def sleeping_hook():
            async def hook():
                await asyncio.sleep(10)

            return hook

        cases = [
            ("first resolve sleeps, streamed", True, [], {1: sleeping_hook()}, None,
             "firstToken", 0),
            ("first resolve sleeps, non-streamed", False, [], {1: sleeping_hook()}, None,
             "total", 0),
            ("reject sleeps, streamed", True, [self.step_raising(sdk_401())], {}, sleeping_hook(),
             "firstToken", 1),
            ("reject sleeps, non-streamed", False, [self.step_raising(sdk_401())], {},
             sleeping_hook(), "total", 1),
            ("second resolve sleeps, streamed", True, [self.step_raising(sdk_401())],
             {2: sleeping_hook()}, None, "firstToken", 1),
            ("second resolve sleeps, non-streamed", False, [self.step_raising(sdk_401())],
             {2: sleeping_hook()}, None, "total", 1),
            ("second step sleeps, streamed", True,
             [self.step_raising(sdk_401()), self.step_sleeping(10)], {}, None, "firstToken", 2),
            ("second step sleeps, non-streamed", False,
             [self.step_raising(sdk_401()), self.step_sleeping(10)], {}, None, "total", 2),
            ("delta then sleep, streamed", True,
             [self.step_delta_then_sleeping(ProviderStreamDelta(text="a"), 10)], {}, None,
             "idle", 1),
            ("replay delta then sleep, streamed", True,
             [self.step_raising(sdk_401()),
              self.step_delta_then_sleeping(ProviderStreamDelta(text="a"), 10)], {}, None,
             "idle", 2),
        ]
        self.assertEqual(len(cases), 10)
        for label, stream, steps, resolve_hooks, reject_hook, name, calls in cases:
            with self.subTest(case=label):
                self.reset(steps)
                self.credentials.resolve_hooks = resolve_hooks
                self.credentials.reject_hook = reject_hook
                outcome, seconds = self.call(self.params(stream, timeouts))
                self.assert_window(outcome, name, 1.0)
                self.assertLess(seconds, 8)
                self.assertEqual(len(self.calls), calls)

    def test_watchdog_expired_with_a_stall_in_hand(self):
        timeouts = {"firstToken": 1, "idle": 1, "total": 1}

        def make_step(stall):
            async def step(on_delta, on_retry):
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    self.raised.append(stall)
                    raise stall

            return step

        cases = []
        for stream, name in ((True, "firstToken"), (False, "total")):
            stall = StreamStalledError("idle", 1.0)
            cases.append((stream, name, make_step(stall), stall))
        self.assertEqual(len(cases), 2)
        for stream, name, step, stall in cases:
            with self.subTest(stream=stream):
                self.reset([step])
                outcome, seconds = self.call(self.params(stream, timeouts))
                self.assert_window(outcome, name, 1.0)
                self.assertIs(outcome.__cause__, stall)
                self.assertLess(seconds, 8)

    def test_replay_copy_is_a_copy_of_the_first_copy(self):
        config = dataclasses.replace(self.config, retry_max_elapsed_time_s=1.0)
        self.adapter = Adapter("s1", config)
        cases = [
            ("streamed", True, {"firstToken": 13, "idle": 35, "total": 600}),
            ("non-streamed", False, {"firstToken": 120, "idle": 35, "total": 13}),
        ]
        self.assertEqual(len(cases), 2)
        for label, stream, timeouts in cases:
            with self.subTest(case=label):
                max_tokens_before = config.max_tokens
                self.reset([self.step_raising(sdk_401()), self.step_returning(text_result("done"))])
                self.call(self.params(stream, timeouts, affinity="a" * 64, maxTokens=77))
                self.assertEqual(len(self.calls), 2)
                first_config = self.calls[0]["config"]
                second_config = self.calls[1]["config"]
                for call_config in (first_config, second_config):
                    self.assertEqual(call_config.retry_max_elapsed_time_s, 1.0)
                    self.assertEqual(call_config.max_tokens, 77)
                    self.assertEqual(call_config.affinity_id(), "a" * 64)
                    self.assertEqual(call_config.active_model,
                                     LocalModelRoute(model="wire-model-1"))
                self.assertIsNot(first_config, second_config)
                self.assertIsNot(first_config, config)
                self.assertIsNot(second_config, config)
                self.assertEqual(config.retry_max_elapsed_time_s, 1.0)
                self.assertEqual(config.affinity_id(), "s1")
                self.assertEqual(config.max_tokens, max_tokens_before)

    def test_generic_answers_carry_no_text(self):
        timeouts = {"firstToken": 60, "idle": 35, "total": 60}
        cases = []
        error = ProviderStreamError("KEYMARK-stream-message", None,
                                    body='{"message": "KEYMARK-stream-body"}')
        cases.append(("streamed ProviderStreamError after a text delta", True,
                      [self.step_raising(error, [ProviderStreamDelta(text="a")])], error))
        error = ProviderStreamError("KEYMARK-stream-message", None,
                                    body='{"message": "KEYMARK-stream-body"}')
        cases.append(("non-streamed ProviderStreamError", False,
                      [self.step_raising(error)], error))
        error = StreamStalledError("idle", 1.0)
        cases.append(("streamed stall after a text delta", True,
                      [self.step_raising(error, [ProviderStreamDelta(text="a")])], error))
        error = TimeoutError("KEYMARK-timeout-text")
        cases.append(("non-streamed TimeoutError", False, [self.step_raising(error)], error))
        error = ProviderStreamError("KEYMARK-stream-message", None, body=None)
        cases.append(("non-streamed ProviderStreamError without a body", False,
                      [self.step_raising(error)], error))
        self.assertEqual(len(cases), 5)
        markers = ["KEYMARK-stream-message", "KEYMARK-stream-body", "KEYMARK-timeout-text",
                   TOKEN, HEADER_MARK, KEY, "429", "503", "status", "backend"]
        for label, stream, steps, error in cases:
            with self.subTest(case=label):
                self.reset(steps)
                handler = RecordingHandler()
                root = logging.getLogger()
                level = root.level
                root.setLevel(logging.DEBUG)
                root.addHandler(handler)
                stderr = io.StringIO()
                try:
                    with contextlib.redirect_stderr(stderr):
                        outcome, _ = self.call(self.params(stream, timeouts))
                finally:
                    root.removeHandler(handler)
                    root.setLevel(level)
                self.assertEqual(stderr.getvalue(), "")
                self.assert_generic(outcome, type(error).__name__, error)
                self.assertEqual(set(outcome.data), {"details"})
                dumped = json.dumps(outcome.to_error_obj())
                for marker in markers:
                    self.assertNotIn(marker, dumped)
                for text in handler.texts:
                    self.assertNotIn("KEYMARK-", text)
                    self.assertNotIn(TOKEN, text)
                    self.assertNotIn(type(error).__name__, text)


if __name__ == "__main__":
    unittest.main()
