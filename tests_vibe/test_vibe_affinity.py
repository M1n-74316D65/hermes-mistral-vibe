"""r6: the Vibe side of the affinity and the call type on the real Vibe 3.2.7 wheel (brief criteria N5 to N7)."""
import asyncio
import importlib
import json
import os
import shutil
import tempfile
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

KEY = "KEYMARK-not-a-real-provider-key"
TOKEN = "KEYMARK-snapshot-token"
HEADER_MARK = "KEYMARK-header-workspace"
CONV_1 = "f3f3c3b210c1a3e18787d9afa5b9ec7d11030debfd046f95b1c2a9ef10a29cac"
INVALID = [CONV_1.upper(), "a" * 63, "a" * 65, "x\ny", CONV_1 + "\n", CONV_1 + "\r\nx-injected: 1", "\u00e9" * 64,
           "conv-1", 42, None, True, [CONV_1], {"value": CONV_1}]
USER_LAST = [{"role": "user", "content": "hi"}]
TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}
TOOL_LAST = [{"role": "user", "content": "Read a.txt."},
             {"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]},
             {"role": "tool", "tool_call_id": "call_1", "content": "hello"}]


def setUpModule():
    global VNC, VibeAcpAgent, InvalidRequestError, ACP, Adapter, HARNESS_MODULE, HARNESS_VIBE
    global RUNTIME_CONFIG, CREDENTIALS, PROTOCOL, LocalRuntimeAdapterConfig, LocalModelRoute
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    InvalidRequestError = importlib.import_module("vibe.acp.exceptions").InvalidRequestError
    ACP = importlib.import_module("acp")
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter").UnifiedHarnessBackendAdapter
    HARNESS_MODULE = importlib.import_module("mistralai_vibe_local_harness.vibe.adapters.mistral")
    HARNESS_VIBE = importlib.import_module("mistralai_vibe_local_harness.vibe")
    RUNTIME_CONFIG = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    CREDENTIALS = importlib.import_module("mistralai_vibe_local_harness.vibe._credentials")
    PROTOCOL = importlib.import_module("mistralai_vibe_local_harness.protocol")
    LocalRuntimeAdapterConfig = RUNTIME_CONFIG.LocalRuntimeAdapterConfig
    LocalModelRoute = getattr(RUNTIME_CONFIG, "LocalModelRoute", None)
    if LocalModelRoute is None:
        # The route class may be re-exported by the harness package instead of living beside the config.
        LocalModelRoute = HARNESS_VIBE.LocalModelRoute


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


class VibeAffinityTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.deltas = []
        self.answers = []
        self.message_ids = []
        self.metadata_calls = []
        self.addCleanup(setattr, Adapter, "_start_mcp_discovery", Adapter._start_mcp_discovery)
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
        updates = []

        class FakeClient:
            async def session_update(self, **kwargs):
                updates.append(kwargs)

        self.agent.client = FakeClient()
        self.credentials = CredentialsStub([CREDENTIALS.ProviderCredentialSnapshot(
            token=TOKEN,
            headers={"Authorization": "Bearer " + TOKEN, "x-external-workspace-id": HEADER_MARK},
            revision="rev1",
        )])

        def completion_metadata(purpose, count):
            self.metadata_calls.append((purpose, count))
            return {"purpose": purpose, "count": str(count)}

        self.config = LocalRuntimeAdapterConfig(
            credentials=self.credentials,
            active_model=LocalModelRoute(model="wire-model-1"),
            active_model_alias="offered-1",
            affinity_id=lambda: "s1",
            completion_metadata=completion_metadata,
            retry_max_elapsed_time_s=300.0,
        )
        self.adapter = Adapter("s1", self.config)  # install()'s __init__ wrapper registers it under "s1"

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
            answer = PROTOCOL.RustCompletionResult(
                parts=[PROTOCOL.RustTextContentBlock(text="done")],
                finish_reason="stop",
                usage=PROTOCOL.RustTokenUsage(input_tokens=5, output_tokens=2, total_tokens=7,
                                              cached_input_tokens=1),
            )
        if isinstance(answer, Exception):
            raise answer
        return answer

    def call(self, **params):
        with patch.object(VNC, "_timeout", no_timeout):
            return asyncio.run(self.agent.ext_method("hermes/v1/complete", {
                "sessionId": "s1",
                "messages": USER_LAST,
                **params,
            }))

    def check_message_id(self):
        """The newest call's message_id is a fresh uuid4 string, different from the previous call's."""
        message_id = self.calls[-1]["metadata"]["message_id"]
        self.assertIsInstance(message_id, str)
        self.assertEqual(uuid.UUID(message_id).version, 4)
        if self.message_ids:
            self.assertNotEqual(message_id, self.message_ids[-1])
        self.message_ids.append(message_id)

    def test_header_and_call_type_reach_the_backend(self):
        self.assertEqual(len(INVALID), 13)
        cases = [(f"invalid affinity {index}", {"affinity": value}) for index, value in enumerate(INVALID)]
        cases.append(("no affinity key", {}))
        self.assertEqual(len(cases), 14)
        for stream in (False, True):
            with self.subTest(stream=stream, case="valid affinity"):
                before = len(self.calls)
                result = self.call(stream=stream, affinity=CONV_1)
                self.assertEqual(len(self.calls), before + 1)
                self.assertEqual(result["message"], {"content": "done"})
                recorded = self.calls[-1]
                self.assertIs(recorded["stream"], stream)
                config = recorded["config"]
                self.assertIsNot(config, self.config)
                self.assertEqual(config.affinity_id(), CONV_1)
                self.assertEqual(config.request_headers()["x-affinity"], CONV_1)
                self.assertIs(self.adapter._adapter_config, self.config)
                self.assertEqual(self.config.affinity_id(), "s1")
                metadata = recorded["metadata"]
                self.assertNotIn(CONV_1, json.dumps(metadata))
                self.assertEqual(sorted(metadata), ["count", "message_id", "purpose"])
                self.assertEqual(metadata["purpose"], "agent")
                self.assertEqual(metadata["count"], "0")
                answer_text = json.dumps(result)
                self.assertNotIn(KEY, answer_text)
                self.assertNotIn(TOKEN, answer_text)
                self.check_message_id()

            for label, extra in cases:
                with self.subTest(stream=stream, case=label):
                    before = len(self.calls)
                    self.call(stream=stream, **extra)
                    self.assertEqual(len(self.calls), before + 1)
                    config = self.calls[-1]["config"]
                    self.assertEqual(config.request_headers()["x-affinity"], "s1")
                    self.assertIs(self.adapter._adapter_config, self.config)
                    self.assertEqual(self.config.affinity_id(), "s1")
                    self.check_message_id()

            with self.subTest(stream=stream, case="tool result last"):
                before = len(self.calls)
                self.call(stream=stream, messages=TOOL_LAST)
                self.assertEqual(len(self.calls), before + 1)
                self.assertEqual(self.calls[-1]["metadata"]["count"], "1")
                self.check_message_id()

            with self.subTest(stream=stream, case="user message last"):
                before = len(self.calls)
                self.call(stream=stream)
                self.assertEqual(len(self.calls), before + 1)
                self.assertEqual(self.calls[-1]["metadata"]["count"], "0")
                self.check_message_id()

            with self.subTest(stream=stream, case="tool result last with affinity"):
                before = len(self.calls)
                self.call(stream=stream, messages=TOOL_LAST, affinity=CONV_1)
                self.assertEqual(len(self.calls), before + 1)
                recorded = self.calls[-1]
                self.assertEqual(recorded["metadata"]["count"], "1")
                self.assertEqual(recorded["config"].request_headers()["x-affinity"], CONV_1)
                self.check_message_id()

    def test_validation_errors_build_no_metadata(self):
        cases = [
            ("content not a string", {"messages": [{"role": "user", "content": 5}]}, False),
            ("message without role", {"messages": [{"content": "x"}]}, False),
            ("unsupported tool choice", {"messages": TOOL_LAST, "toolChoice": "sometimes"}, False),
            ("no messages key", {"sessionId": "s1", "affinity": CONV_1}, True),
        ]
        self.assertEqual(len(cases), 4)
        for label, params, direct in cases:
            with self.subTest(case=label):
                calls_before = len(self.calls)
                metadata_before = len(self.metadata_calls)
                resolve_before = self.credentials.calls
                with self.assertRaises(InvalidRequestError) as ctx:
                    if direct:
                        with patch.object(VNC, "_timeout", no_timeout):
                            asyncio.run(self.agent.ext_method("hermes/v1/complete", params))
                    else:
                        self.call(**params)
                self.assertIs(type(ctx.exception), InvalidRequestError)
                self.assertIsInstance(ctx.exception, ACP.RequestError)
                self.assertEqual(ctx.exception.code, -32602)
                self.assertEqual(len(self.calls), calls_before)
                self.assertEqual(len(self.metadata_calls), metadata_before)
                self.assertEqual(self.credentials.calls, resolve_before)


if __name__ == "__main__":
    unittest.main()
