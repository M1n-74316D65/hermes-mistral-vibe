"""The Vibe side of the completion timeout windows on the real Vibe 3.2.7 wheel (brief criterion N9)."""
import asyncio
import importlib
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

KEY = "KEYMARK-not-a-real-provider-key"
TOKEN = "KEYMARK-snapshot-token"
HEADER_MARK = "KEYMARK-header-workspace"
CONV_1 = "f3f3c3b210c1a3e18787d9afa5b9ec7d11030debfd046f95b1c2a9ef10a29cac"
TIMEOUTS = {"firstToken": 50, "idle": 10, "total": 300}


def setUpModule():
    global VNC, VibeAcpAgent, InvalidRequestError, ACP, AgentMessageChunk, AgentThoughtChunk
    global Adapter, HARNESS_MODULE, HARNESS_VIBE, ProviderStreamDelta
    global RUNTIME_CONFIG, CREDENTIALS, PROTOCOL, LocalRuntimeAdapterConfig, LocalModelRoute
    global ProviderCredentialSnapshot
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    InvalidRequestError = importlib.import_module("vibe.acp.exceptions").InvalidRequestError
    ACP = importlib.import_module("acp")
    schema = importlib.import_module("acp.schema")
    AgentMessageChunk = schema.AgentMessageChunk
    AgentThoughtChunk = schema.AgentThoughtChunk
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter").UnifiedHarnessBackendAdapter
    HARNESS_MODULE = importlib.import_module("mistralai_vibe_local_harness.vibe.adapters.mistral")
    HARNESS_VIBE = importlib.import_module("mistralai_vibe_local_harness.vibe")
    ProviderStreamDelta = HARNESS_VIBE.ProviderStreamDelta
    RUNTIME_CONFIG = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    CREDENTIALS = importlib.import_module("mistralai_vibe_local_harness.vibe._credentials")
    PROTOCOL = importlib.import_module("mistralai_vibe_local_harness.protocol")
    LocalRuntimeAdapterConfig = RUNTIME_CONFIG.LocalRuntimeAdapterConfig
    LocalModelRoute = getattr(RUNTIME_CONFIG, "LocalModelRoute", None)
    if LocalModelRoute is None:
        # The route class may be re-exported by the harness package instead of the config module.
        LocalModelRoute = HARNESS_VIBE.LocalModelRoute
    ProviderCredentialSnapshot = CREDENTIALS.ProviderCredentialSnapshot


def no_timeout(delay):
    """Stands for vibe_native_completion._timeout: never expires."""

    class Ctx:
        async def __aenter__(self):
            return self

        def reschedule(self, when):
            pass

        async def __aexit__(self, *exc):
            return False

    return Ctx()


def stub_init(self, session_id, config):
    """Stands for UnifiedHarnessBackendAdapter.__init__: sets only what the extension reads."""
    self._session = SimpleNamespace(session_id=session_id)
    self._adapter_config = config


def text_result(text):
    """A harness answer: one text part, finish stop, usage 5/2/7 with 1 cached input token."""
    return PROTOCOL.RustCompletionResult(
        parts=[PROTOCOL.RustTextContentBlock(text=text)],
        finish_reason="stop",
        usage=PROTOCOL.RustTokenUsage(input_tokens=5, output_tokens=2, total_tokens=7,
                                      cached_input_tokens=1))


class CredentialsStub:
    """config.credentials: resolve() hands out the next item (the last one repeated); reject() records."""

    def __init__(self, items):
        self.items = list(items)
        self.position = 0
        self.calls = 0
        self.rejections = []

    async def resolve(self):
        self.calls += 1
        item = self.items[min(self.position, len(self.items) - 1)]
        self.position += 1
        return item

    async def reject(self, *, observed_revision, reason):
        self.rejections.append({"observed_revision": observed_revision, "reason": reason})


class FakeClient:
    """Stands for the ACP client: records every session_update notification."""

    def __init__(self):
        self.updates = []

    async def session_update(self, **kwargs):
        self.updates.append(kwargs)


class VibeTimeoutsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, Adapter, "_start_mcp_discovery", Adapter._start_mcp_discovery)
        self.calls = []
        self.deltas = []
        self.answers = []
        init_patcher = patch.object(Adapter, "__init__", stub_init)
        init_patcher.start()
        self.addCleanup(init_patcher.stop)
        # Started before install so the import inside install() sees the recorder.
        completion_patcher = patch.object(HARNESS_MODULE, "execute_mistral_completion", self.recorder)
        completion_patcher.start()
        self.addCleanup(completion_patcher.stop)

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

        snapshot = ProviderCredentialSnapshot(
            token=TOKEN,
            headers={"Authorization": "Bearer " + TOKEN, "x-external-workspace-id": HEADER_MARK},
            revision="rev1")
        self.credentials = CredentialsStub([snapshot])
        self.config = LocalRuntimeAdapterConfig(
            credentials=self.credentials,
            active_model=LocalModelRoute(model="wire-model-1"),
            active_model_alias="offered-1",
            affinity_id=lambda: "s1",
            completion_metadata=completion_metadata,
            retry_max_elapsed_time_s=300.0)
        self.adapter = Adapter("s1", self.config)

        self.delays = []
        self.reschedules = []
        self.expire = False
        test = self

        def recording_timeout(delay):
            test.delays.append(delay)

            class Ctx:
                async def __aenter__(self):
                    return self

                def reschedule(self, when):
                    test.reschedules.append(when - asyncio.get_running_loop().time())

                def expired(self):
                    return test.expire

                async def __aexit__(self, *exc):
                    if test.expire and exc[0] is None:
                        raise TimeoutError()
                    return False

            return Ctx()

        self.recording_timeout = recording_timeout

    async def recorder(self, messages, tools, config, credential, route, *, stream=True, metadata=None,
                       on_retry=None, on_delta=None, malformed=None):
        """Stands for execute_mistral_completion: records the call, replays self.deltas, returns the next answer."""
        self.calls.append({"messages": messages, "tools": tools, "config": config, "credential": credential,
                           "route": route, "stream": stream, "metadata": metadata, "on_retry": on_retry,
                           "on_delta": on_delta, "malformed": malformed})
        if on_delta is not None:
            for delta in self.deltas:
                await on_delta(delta)
        if self.answers:
            answer = self.answers.pop(0)
        else:
            answer = text_result("done")
        if isinstance(answer, Exception):
            raise answer
        return answer

    def invoke(self, timeout, params):
        """One ext_method call with the given _timeout stand-in and the full params."""
        with patch.object(VNC, "_timeout", timeout):
            return asyncio.run(self.agent.ext_method("hermes/v1/complete", params))

    def call(self, **params):
        """One hermes/v1/complete call on session s1; the watchdog never expires."""
        return self.invoke(no_timeout, {"sessionId": "s1",
                                        "messages": [{"role": "user", "content": "hi"}], **params})

    def test_non_stream_uses_total(self):
        base = {"sessionId": "s1", "messages": [{"role": "user", "content": "hi"}]}
        result = self.invoke(self.recording_timeout,
                             {**base, "stream": False, "timeouts": TIMEOUTS})
        self.assertEqual(result["message"], {"content": "done"})
        self.assertEqual(self.delays, [300.0])
        self.assertEqual(self.reschedules, [])
        self.assertEqual(len(self.calls), 1)
        self.assertIsNone(self.calls[0]["on_delta"])
        self.assertIs(self.calls[0]["stream"], False)

        self.invoke(self.recording_timeout, {**base, "stream": False})
        self.assertEqual(self.delays, [300.0, 120.0])

    def test_stream_first_window_then_idle(self):
        base = {"sessionId": "s1", "messages": [{"role": "user", "content": "hi"}]}
        self.deltas = [ProviderStreamDelta(text="a"), ProviderStreamDelta(text="b")]
        self.answers = [text_result("ab")]
        result = self.invoke(self.recording_timeout,
                             {**base, "stream": True, "timeouts": TIMEOUTS})
        self.assertEqual(result["message"], {"content": "ab"})
        self.assertEqual(self.delays, [50.0])
        self.assertEqual(len(self.reschedules), 2)
        for value in self.reschedules:
            self.assertAlmostEqual(value, 10.0, delta=1.0)
        updates = self.client.updates
        self.assertEqual(len(updates), 2)
        for kwargs, text in zip(updates, ("a", "b")):
            self.assertEqual(kwargs["session_id"], "s1")
            update = kwargs["update"]
            self.assertIs(type(update), AgentMessageChunk)
            self.assertEqual(update.content.text, text)
        message_ids = {kwargs["update"].message_id for kwargs in updates}
        self.assertEqual(len(message_ids), 1)
        self.assertIsInstance(next(iter(message_ids)), str)

        self.delays.clear()
        self.reschedules.clear()
        self.calls.clear()
        self.client.updates.clear()
        self.deltas = [ProviderStreamDelta(reasoning="r"), ProviderStreamDelta(tool_call=True),
                       ProviderStreamDelta(text="a")]
        self.invoke(self.recording_timeout, {**base, "stream": True, "timeouts": TIMEOUTS})
        self.assertEqual(len(self.reschedules), 3)
        updates = self.client.updates
        self.assertEqual(len(updates), 3)
        expected = [(AgentThoughtChunk, "r"), (AgentThoughtChunk, "inference in progress"),
                    (AgentMessageChunk, "a")]
        self.assertEqual(len(expected), 3)
        for kwargs, (kind, text) in zip(updates, expected):
            self.assertEqual(kwargs["session_id"], "s1")
            update = kwargs["update"]
            self.assertIs(type(update), kind)
            self.assertEqual(update.content.text, text)
        message_ids = {kwargs["update"].message_id for kwargs in updates}
        self.assertEqual(len(message_ids), 1)

    def test_timeout_message_names_the_bound(self):
        self.expire = True
        base = {"sessionId": "s1", "messages": [{"role": "user", "content": "hi"}]}
        cases = [
            ("non-stream total", {**base, "stream": False, "timeouts": TIMEOUTS}, [],
             "Mistral Vibe sent no completion progress for 300 seconds"),
            ("stream no delta", {**base, "stream": True, "timeouts": TIMEOUTS}, [],
             "Mistral Vibe sent no completion progress for 50 seconds"),
            ("stream one text delta", {**base, "stream": True, "timeouts": TIMEOUTS},
             [ProviderStreamDelta(text="a")],
             "Mistral Vibe sent no completion progress for 10 seconds"),
        ]
        self.assertEqual(len(cases), 3)
        for label, params, deltas, expected in cases:
            with self.subTest(case=label):
                self.deltas = deltas
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.invoke(self.recording_timeout, params)
                self.assertIs(type(ctx.exception), InvalidRequestError)
                self.assertIsInstance(ctx.exception, ACP.RequestError)
                self.assertEqual(ctx.exception.code, -32602)
                self.assertEqual(str(ctx.exception), expected)


if __name__ == "__main__":
    unittest.main()
