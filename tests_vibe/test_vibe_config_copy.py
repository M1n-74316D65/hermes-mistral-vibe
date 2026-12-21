"""r11 fix round 3 (Codex pass 3): missing config fields and credential attributes answer InvalidRequestError (brief N2)."""
import asyncio
import dataclasses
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


def setUpModule():
    global VNC, VibeAcpAgent, InvalidRequestError, ACP, AgentMessageChunk, AgentThoughtChunk
    global Adapter, HARNESS_MODULE, HARNESS_VIBE, ProviderStreamDelta
    global RUNTIME_CONFIG, CREDENTIALS, PROTOCOL, LocalRuntimeAdapterConfig, LocalModelRoute
    global ProviderCredentialSnapshot, httpx2, SDKError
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
    httpx2 = importlib.import_module("httpx2")
    SDKError = importlib.import_module("mistralai.client.errors").SDKError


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


STEP1_TEXT = "Hermes native completion requires Vibe's unified session runtime"
AFFINITY = "a" * 64


@dataclasses.dataclass(frozen=True)
class FullConfig:
    credentials: object
    active_model: object
    completion_metadata: object
    active_model_alias: str = "offered-1"
    backend: str = "mistral"
    retry_max_elapsed_time_s: float = 300.0
    affinity_id: object = None
    max_tokens: object = None


@dataclasses.dataclass(frozen=True)
class NoAffinityConfig:
    credentials: object
    active_model: object
    completion_metadata: object
    active_model_alias: str = "offered-1"
    backend: str = "mistral"
    retry_max_elapsed_time_s: float = 300.0
    max_tokens: object = None


@dataclasses.dataclass(frozen=True)
class NoMaxTokensConfig:
    credentials: object
    active_model: object
    completion_metadata: object
    active_model_alias: str = "offered-1"
    backend: str = "mistral"
    retry_max_elapsed_time_s: float = 300.0
    affinity_id: object = None


@dataclasses.dataclass(frozen=True)
class FixedRetryConfig:
    credentials: object
    active_model: object
    completion_metadata: object
    active_model_alias: str = "offered-1"
    backend: str = "mistral"
    retry_max_elapsed_time_s: float = dataclasses.field(default=300.0, init=False)
    affinity_id: object = None
    max_tokens: object = None


@dataclasses.dataclass(slots=True)
class SlotsConfig:
    credentials: object
    active_model: object
    completion_metadata: object
    active_model_alias: str = "offered-1"
    backend: str = "mistral"
    retry_max_elapsed_time_s: float = 300.0
    affinity_id: object = None
    max_tokens: object = None


class ResolveOnly:
    """Credentials with resolve() and no reject()."""

    def __init__(self, item):
        self.item = item

    async def resolve(self):
        return self.item


class VibeConfigCopyTest(unittest.TestCase):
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

        snapshot = ProviderCredentialSnapshot(
            token=TOKEN,
            headers={"Authorization": "Bearer " + TOKEN, "x-external-workspace-id": HEADER_MARK},
            revision="rev1")
        self.snapshot = snapshot
        self.credentials = CredentialsStub([snapshot])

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

    def metadata(self, purpose, count):
        return {"purpose": purpose, "count": str(count)}

    def build(self, cls, credentials=None):
        """A stub config of class `cls`, with the setUp's credentials unless others are given."""
        return cls(credentials=self.credentials if credentials is None else credentials,
                   active_model=LocalModelRoute(model="wire-model-1"), completion_metadata=self.metadata)

    def call_on(self, config, **params):
        """One non-streamed hermes/v1/complete call on a fresh session whose adapter holds `config`."""
        session_id = "c%d" % len(self.agent.sessions)
        self.agent.sessions[session_id] = SimpleNamespace(id=session_id)
        adapter = Adapter(session_id, config)
        # Kept alive until the test ends: the extension's registry holds adapters weakly.
        self.addCleanup(lambda: adapter)
        return self.invoke(no_timeout, {"sessionId": session_id, "messages": [{"role": "user", "content": "hi"}],
                                        "stream": False, **params})

    def unauthorized(self):
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return SDKError("API error occurred", httpx2.Response(
            401, json={"object": "error", "message": "Unauthorized", "type": "invalid_api_key", "code": "1001"},
            request=request))

    def assert_runtime_error(self, ctx):
        self.assertIs(type(ctx.exception), InvalidRequestError)
        self.assertIsInstance(ctx.exception, ACP.RequestError)
        self.assertEqual(ctx.exception.code, -32602)
        self.assertEqual(str(ctx.exception), STEP1_TEXT)

    def test_full_stub_config_works(self):
        config = self.build(FullConfig)
        result = self.call_on(config, affinity=AFFINITY, maxTokens=100)
        self.assertEqual(result["message"], {"content": "done"})
        self.assertEqual(len(self.calls), 1)
        self.assertIsNot(self.calls[0]["config"], config)
        self.assertEqual(self.calls[0]["config"].affinity_id(), AFFINITY)
        self.assertEqual(self.calls[0]["config"].max_tokens, 100)
        self.assertIsNone(config.affinity_id)
        self.assertIsNone(config.max_tokens)

    def test_missing_or_fixed_fields_are_invalid_request(self):
        slots = self.build(SlotsConfig)
        del slots.max_tokens
        cases = [
            ("no affinity_id field", self.build(NoAffinityConfig), {"affinity": AFFINITY}),
            ("no max_tokens field", self.build(NoMaxTokensConfig), {"maxTokens": 100}),
            ("retry budget not an init field", self.build(FixedRetryConfig), {}),
            ("an unset slot", slots, {}),
        ]
        self.assertEqual(len(cases), 4)
        for label, config, params in cases:
            with self.subTest(case=label):
                self.calls.clear()
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.call_on(config, **params)
                self.assert_runtime_error(ctx)
                self.assertEqual(self.calls, [])

    def test_missing_credential_attributes_are_invalid_request(self):
        cases = [
            ("credentials without resolve",
             self.build(FullConfig, credentials=SimpleNamespace()), [], 0),
            ("credentials without reject, on a 401",
             self.build(FullConfig, credentials=ResolveOnly(self.snapshot)),
             [self.unauthorized()], 1),
            ("a snapshot without revision, on a 401",
             self.build(FullConfig, credentials=CredentialsStub(
                 [SimpleNamespace(token=TOKEN, headers={})])),
             [self.unauthorized()], 1),
        ]
        self.assertEqual(len(cases), 3)
        for label, config, answers, expected in cases:
            with self.subTest(case=label):
                self.calls.clear()
                self.answers = list(answers)
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.call_on(config)
                self.assert_runtime_error(ctx)
                self.assertEqual(len(self.calls), expected)
                self.assertNotIn(TOKEN, str(ctx.exception))
                self.assertNotIn(TOKEN, repr(ctx.exception.data))


if __name__ == "__main__":
    unittest.main()
