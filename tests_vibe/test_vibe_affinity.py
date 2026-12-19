"""r6: the Vibe side of the affinity and the call type on the real Vibe 2.24.5 wheel (brief criteria 3 to 5)."""
import asyncio
import importlib
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

CONV_1 = "f3f3c3b210c1a3e18787d9afa5b9ec7d11030debfd046f95b1c2a9ef10a29cac"
UA = "mistral-client-python/Mistral-Vibe/2.24.5"
TODAY = {"user-agent": UA, "x-affinity": "s1", "x-extra": "kept"}
INVALID = [CONV_1.upper(), "a" * 63, "a" * 65, "x\ny", CONV_1 + "\n", CONV_1 + "\r\nx-injected: 1", "\u00e9" * 64,
           "conv-1", 42, None, True, [CONV_1], {"value": CONV_1}]
USER_LAST = [{"role": "user", "content": "hi"}]
TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}
TOOL_LAST = [{"role": "user", "content": "Read a.txt."},
             {"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]},
             {"role": "tool", "tool_call_id": "call_1", "content": "hello"}]


def setUpModule():
    global VNC, Controller, Registry, InvalidRequestError, LLMChunk, LLMMessage, LLMUsage
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    Controller = importlib.import_module(
        "vibe.app_server._legacy_session_runtime").LegacySessionRuntimeController
    Registry = importlib.import_module("vibe.core.tools.mcp.registry").MCPRegistry
    InvalidRequestError = importlib.import_module("vibe.acp.exceptions").InvalidRequestError
    types = importlib.import_module("vibe.core.types")
    LLMChunk = types.LLMChunk
    LLMMessage = types.LLMMessage
    LLMUsage = types.LLMUsage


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


class FakeBackend:
    """Records every request; answers "done" (one chunk, or two streamed chunks)."""

    def __init__(self):
        self.requests = []

    async def complete(self, **request):
        self.requests.append(request)
        return LLMChunk(message=LLMMessage(role="assistant", content="done"),
                        usage=LLMUsage(prompt_tokens=1, completion_tokens=1))

    def complete_streaming(self, **request):
        self.requests.append(request)

        async def generate():
            yield LLMChunk(message=LLMMessage(role="assistant", content="do"))
            yield LLMChunk(message=LLMMessage(role="assistant", content="ne"),
                           usage=LLMUsage(prompt_tokens=1, completion_tokens=1))

        return generate()


class FakeLoop:
    """The r1 FakeLoop, recording the call type; its header dict is the one object Vibe would hand out."""

    def __init__(self):
        self.session_id = "s1"
        self.backend = FakeBackend()
        self.config = SimpleNamespace(
            get_active_model=lambda: SimpleNamespace(alias="m", temperature=0.2),
            get_provider_for_model=lambda model: SimpleNamespace(
                name="mistral", api_key_env_var="MISTRAL_API_KEY"),
        )
        self.kinds = []
        self.headers = dict(TODAY)

    def _build_backend_metadata(self, kind):
        self.kinds.append(kind)
        return SimpleNamespace(model_dump=lambda **kw: {"session_id": "s1", "call_type": kind})

    def _get_extra_headers(self, provider):
        return self.headers

    def _update_stats(self, **kw):
        pass


class VibeAffinityTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, Controller, "_open_runtime", Controller._open_runtime)
        self.addCleanup(setattr, Registry, "get_tools_async", Registry.get_tools_async)
        self.loop = FakeLoop()
        self.agent = self.install_agent()

    def install_agent(self):
        """Install the extension on a fresh fake agent class whose session runtime is self.loop."""
        loop = self.loop

        async def fake_open(controller, *args, **kwargs):
            return SimpleNamespace(agent_loop=loop)

        Controller._open_runtime = fake_open

        class FakeClient:
            async def session_update(self, **kw):
                pass

        class FakeAgent:
            def __init__(self):
                self.client = FakeClient()

            def _get_session(self, session_id):
                return SimpleNamespace(id="s1")

        VNC.install(FakeAgent)
        asyncio.run(Controller._open_runtime(None))
        return FakeAgent()

    def call(self, messages=USER_LAST, **params):
        with patch.object(VNC, "_timeout", no_timeout):
            return asyncio.run(self.agent.ext_method("hermes/v1/complete", {
                "sessionId": "s1",
                "messages": messages,
                **params,
            }))

    def last(self):
        return self.loop.backend.requests[-1]

    def assert_message_id(self):
        message_id = self.last()["metadata"]["message_id"]
        self.assertIsInstance(message_id, str)
        self.assertEqual(len(message_id), 36)

    def test_header_and_call_type_reach_the_backend(self):
        for stream in (False, True):
            with self.subTest(stream=stream, case="valid affinity"):
                before = len(self.loop.kinds)
                result = self.call(stream=stream, affinity=CONV_1)
                self.assertEqual(len(self.loop.kinds), before + 1)
                self.assertEqual(result["message"], {"content": "done"})
                self.assertEqual(self.last()["extra_headers"],
                                 {"user-agent": UA, "x-affinity": CONV_1, "x-extra": "kept"})
                self.assertIsNot(self.last()["extra_headers"], self.loop.headers)
                self.assertEqual(self.loop.headers, TODAY)
                self.assertNotIn(CONV_1, json.dumps(self.last()["metadata"]))
                self.assert_message_id()

            cases = [(f"invalid affinity {index}", {"affinity": value})
                     for index, value in enumerate(INVALID)]
            cases.append(("no affinity key", {}))
            for label, extra in cases:
                with self.subTest(stream=stream, case=label):
                    before = len(self.loop.kinds)
                    result = self.call(stream=stream, **extra)
                    self.assertEqual(len(self.loop.kinds), before + 1)
                    self.assertEqual(result["message"], {"content": "done"})
                    self.assertEqual(self.last()["extra_headers"], TODAY)
                    self.assertEqual(self.loop.headers, TODAY)
                    self.assert_message_id()

            with self.subTest(stream=stream, case="tool result last"):
                before = len(self.loop.kinds)
                self.call(stream=stream, messages=TOOL_LAST)
                self.assertEqual(len(self.loop.kinds), before + 1)
                self.assertEqual(self.loop.kinds[-1], "secondary_call")
                self.assertEqual(self.last()["metadata"]["call_type"], "secondary_call")
                self.assert_message_id()

            with self.subTest(stream=stream, case="user message last"):
                before = len(self.loop.kinds)
                self.call(stream=stream)
                self.assertEqual(len(self.loop.kinds), before + 1)
                self.assertEqual(self.loop.kinds[-1], "main_call")
                self.assertEqual(self.last()["metadata"]["call_type"], "main_call")
                self.assert_message_id()

            with self.subTest(stream=stream, case="tool result last with affinity"):
                before = len(self.loop.kinds)
                self.call(stream=stream, messages=TOOL_LAST, affinity=CONV_1)
                self.assertEqual(len(self.loop.kinds), before + 1)
                self.assertEqual(self.loop.kinds[-1], "secondary_call")
                self.assertEqual(self.last()["metadata"]["call_type"], "secondary_call")
                self.assertEqual(self.last()["extra_headers"],
                                 {"user-agent": UA, "x-affinity": CONV_1, "x-extra": "kept"})
                self.assert_message_id()

    def test_validation_errors_build_no_metadata(self):
        cases = [
            ("content not a string", {"messages": [{"role": "user", "content": 5}]}),
            ("message without role", {"messages": [{"content": "x"}]}),
            ("unsupported tool choice", {"messages": TOOL_LAST, "toolChoice": "sometimes"}),
        ]
        for label, params in cases:
            with self.subTest(case=label):
                self.loop.kinds.clear()
                self.loop.backend.requests.clear()
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.call(**params)
                self.assertIs(type(ctx.exception), InvalidRequestError)
                self.assertEqual(ctx.exception.code, -32602)
                self.assertEqual(self.loop.kinds, [])
                self.assertEqual(self.loop.backend.requests, [])

        with self.subTest(case="no messages key"):
            self.loop.kinds.clear()
            self.loop.backend.requests.clear()
            with patch.object(VNC, "_timeout", no_timeout):
                with self.assertRaises(InvalidRequestError) as ctx:
                    asyncio.run(self.agent.ext_method(
                        "hermes/v1/complete", {"sessionId": "s1", "affinity": CONV_1}))
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(self.loop.kinds, [])
            self.assertEqual(self.loop.backend.requests, [])


if __name__ == "__main__":
    unittest.main()
