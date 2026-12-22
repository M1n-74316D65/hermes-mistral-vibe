"""r11 fix round 2 (Codex pass 2): every fragment of a mixed stream delta is forwarded (brief N9)."""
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
TIMEOUTS = {"firstToken": 50, "idle": 10, "total": 300}


def setUpModule():
    global VNC, VibeAcpAgent, AgentMessageChunk, AgentThoughtChunk
    global Adapter, HARNESS_MODULE, HARNESS_VIBE, ProviderStreamDelta
    global RUNTIME_CONFIG, CREDENTIALS, PROTOCOL, LocalRuntimeAdapterConfig, LocalModelRoute
    global ProviderCredentialSnapshot
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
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


class VibeMixedDeltaTest(unittest.TestCase):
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

    def test_each_fragment_of_one_delta_is_forwarded(self):
        base = {"sessionId": "s1", "messages": [{"role": "user", "content": "hi"}], "stream": True,
                "timeouts": TIMEOUTS}
        thinking = "inference in progress"
        cases = [
            ("text, reasoning and tool call", ProviderStreamDelta(text="a", reasoning="r", tool_call=True),
             [(AgentThoughtChunk, "r", None),
              (AgentMessageChunk, "a", None),
              (AgentThoughtChunk, thinking, {"hermes_keepalive": True})]),
            ("text and reasoning", ProviderStreamDelta(text="a", reasoning="r"),
             [(AgentThoughtChunk, "r", None),
              (AgentMessageChunk, "a", None)]),
            ("text and tool call", ProviderStreamDelta(text="a", tool_call=True),
             [(AgentMessageChunk, "a", None),
              (AgentThoughtChunk, thinking, {"hermes_keepalive": True})]),
            ("reasoning and tool call", ProviderStreamDelta(reasoning="r", tool_call=True),
             [(AgentThoughtChunk, "r", None),
              (AgentThoughtChunk, thinking, {"hermes_keepalive": True})]),
        ]
        self.assertEqual(len(cases), 4)
        for label, delta, expected in cases:
            with self.subTest(case=label):
                self.calls.clear()
                self.delays.clear()
                self.reschedules.clear()
                self.client.updates.clear()
                self.deltas = [delta]
                self.answers = [text_result("a")]
                result = self.invoke(self.recording_timeout, base)
                self.assertEqual(result["message"], {"content": "a"})
                self.assertEqual(len(self.reschedules), 1)
                updates = self.client.updates
                self.assertEqual(len(updates), len(expected))
                for kwargs, (kind, text, meta) in zip(updates, expected):
                    self.assertEqual(kwargs["session_id"], "s1")
                    self.assertIs(type(kwargs["update"]), kind)
                    self.assertEqual(kwargs["update"].content.text, text)
                    self.assertEqual(kwargs["update"].field_meta, meta)
                message_ids = {kwargs["update"].message_id for kwargs in updates}
                self.assertEqual(len(message_ids), 1)
                self.assertIsInstance(next(iter(message_ids)), str)


if __name__ == "__main__":
    unittest.main()
