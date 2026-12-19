import asyncio
import importlib
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch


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


class FakeBackend:
    def __init__(self):
        self.answer = None
        self.chunks = []

    async def complete(self, **request):
        return self.answer

    def complete_streaming(self, **request):
        async def generate():
            for chunk in self.chunks:
                yield chunk

        return generate()


class FakeLoop:
    def __init__(self):
        self.session_id = "s1"
        self.backend = FakeBackend()
        self.config = SimpleNamespace(
            get_active_model=lambda: SimpleNamespace(alias="m", temperature=0.2),
            get_provider_for_model=lambda model: SimpleNamespace(
                name="mistral", api_key_env_var="MISTRAL_API_KEY"),
        )

    def _build_backend_metadata(self, kind):
        return SimpleNamespace(model_dump=lambda **kw: {})

    def _get_extra_headers(self, provider):
        return {}

    def _update_stats(self, **kw):
        pass


class VibeTimeoutsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, Controller, "_open_runtime", Controller._open_runtime)
        self.addCleanup(setattr, Registry, "get_tools_async", Registry.get_tools_async)

        self.loop = FakeLoop()

        async def fake_open(controller, *args, **kwargs):
            return SimpleNamespace(agent_loop=self.loop)

        Controller._open_runtime = fake_open

        updates = []

        class FakeClient:
            async def session_update(self, **kw):
                updates.append(kw)

        class FakeAgent:
            def __init__(self):
                self.client = FakeClient()

            def _get_session(self, session_id):
                return SimpleNamespace(id="s1")

        VNC.install(FakeAgent)
        asyncio.run(Controller._open_runtime(None))
        self.agent = FakeAgent()

        self.delays = []
        self.reschedules = []
        self.expire = False
        test = self

        def recorder(delay):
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

        self.recorder = recorder

    def call(self, **params):
        return asyncio.run(self.agent.ext_method("hermes/v1/complete", {
            "sessionId": "s1",
            "messages": [{"role": "user", "content": "hi"}],
            **params,
        }))

    def test_non_stream_uses_total(self):
        self.loop.backend.answer = LLMChunk(
            message=LLMMessage(role="assistant", content="done"),
            usage=LLMUsage(prompt_tokens=1, completion_tokens=1),
        )
        with patch.object(VNC, "_timeout", self.recorder, create=True):
            result = self.call(stream=False,
                               timeouts={"firstToken": 50, "idle": 10, "total": 300})
        self.assertEqual(result["message"], {"content": "done"})
        self.assertEqual(self.delays, [300.0])
        self.assertEqual(self.reschedules, [])

        with patch.object(VNC, "_timeout", self.recorder, create=True):
            self.call(stream=False)
        self.assertEqual(self.delays, [300.0, 120.0])

    def test_stream_first_window_then_idle(self):
        self.loop.backend.chunks = [
            LLMChunk(message=LLMMessage(role="assistant", content="a")),
            LLMChunk(message=LLMMessage(role="assistant", content="b"),
                     usage=LLMUsage(prompt_tokens=1, completion_tokens=1)),
        ]
        with patch.object(VNC, "_timeout", self.recorder, create=True):
            result = self.call(stream=True,
                               timeouts={"firstToken": 50, "idle": 10, "total": 300})
        self.assertEqual(result["message"], {"content": "ab"})
        self.assertEqual(self.delays, [50.0])
        self.assertEqual(len(self.reschedules), 2)
        for value in self.reschedules:
            self.assertAlmostEqual(value, 10.0, delta=1.0)

        self.delays.clear()
        self.reschedules.clear()
        self.loop.backend.chunks = [
            LLMChunk(message=LLMMessage(role="assistant")),
            LLMChunk(message=LLMMessage(role="assistant", content="a")),
            LLMChunk(message=LLMMessage(role="assistant", content="b"),
                     usage=LLMUsage(prompt_tokens=1, completion_tokens=1)),
        ]
        with patch.object(VNC, "_timeout", self.recorder, create=True):
            self.call(stream=True, timeouts={"firstToken": 50, "idle": 10, "total": 300})
        self.assertEqual(len(self.reschedules), 2)

    def test_timeout_message_names_the_bound(self):
        self.expire = True

        with self.subTest(case="non-stream total"):
            self.loop.backend.answer = LLMChunk(
                message=LLMMessage(role="assistant", content="done"),
                usage=LLMUsage(prompt_tokens=1, completion_tokens=1),
            )
            with patch.object(VNC, "_timeout", self.recorder, create=True):
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.call(stream=False,
                              timeouts={"firstToken": 50, "idle": 10, "total": 300})
            self.assertEqual(str(ctx.exception),
                             "Mistral Vibe sent no completion progress for 300 seconds")

        with self.subTest(case="stream no chunk"):
            self.loop.backend.chunks = []
            with patch.object(VNC, "_timeout", self.recorder, create=True):
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.call(stream=True,
                              timeouts={"firstToken": 50, "idle": 10, "total": 300})
            self.assertEqual(str(ctx.exception),
                             "Mistral Vibe sent no completion progress for 50 seconds")

        with self.subTest(case="stream empty chunk only"):
            self.loop.backend.chunks = [
                LLMChunk(message=LLMMessage(role="assistant")),
            ]
            with patch.object(VNC, "_timeout", self.recorder, create=True):
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.call(stream=True,
                              timeouts={"firstToken": 50, "idle": 10, "total": 300})
            self.assertEqual(str(ctx.exception),
                             "Mistral Vibe sent no completion progress for 50 seconds")

        with self.subTest(case="stream one useful chunk then idle"):
            self.loop.backend.chunks = [
                LLMChunk(message=LLMMessage(role="assistant", content="a")),
            ]
            with patch.object(VNC, "_timeout", self.recorder, create=True):
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.call(stream=True,
                              timeouts={"firstToken": 50, "idle": 10, "total": 300})
            self.assertEqual(str(ctx.exception),
                             "Mistral Vibe sent no completion progress for 10 seconds")


if __name__ == "__main__":
    unittest.main()
