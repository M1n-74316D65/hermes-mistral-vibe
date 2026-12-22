"""r13b Hermes-side tests N1 and N2 (brief B12; facts NB2, NB3): a network failure in every call of a turn, through Hermes
v1.0.7's own turn loop, under Hermes' runtime Python.

AIAgent.run_conversation runs in-process with provider `mistral-acp` registered by this repository's plugin (loaded
under its own module name). The profile's create_client is replaced by a fake client whose every create() fails
with the exception warm_session.Worker.request raises for the plugin's network answer (as
test_error_classification.py builds it): at once when not streamed, at the first chunk when streamed. Hermes' own
waits (error backoff, recovery ladder, stream reconnect) are recorded and not slept; Hermes is not modified.

Hermes' `hermes_bootstrap` module is replaced by a stub before Hermes' turn loop is imported: the real one acts on
the live install (it finishes an interrupted update), which no test may touch.
"""
import importlib
import importlib.util
import json
import socket
import sys
import types
import unittest
from itertools import count
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_network_turn_hermes"
METHOD = "_hermes/v1/complete"
NETWORK = {"code": -32603, "message": "Internal error",
           "data": {"details": "Network error",
                    "backend": {"status": None, "message": "Network error", "type": None, "code": None}}}
TEXT = "Mistral Vibe ACP _hermes/v1/complete failed: Network error"

plugin = None
warm = None


def setUpModule():
    global plugin, warm
    if "hermes_bootstrap" not in sys.modules:
        stub = types.ModuleType("hermes_bootstrap")
        stub._happy_eyeballs_create_connection = socket.create_connection
        sys.modules["hermes_bootstrap"] = stub
    spec = importlib.util.spec_from_file_location(PLUGIN_NAME, ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    spec.loader.exec_module(module)
    plugin = module
    warm = sys.modules[PLUGIN_NAME + ".warm_session"]


def tearDownModule():
    for name in [n for n in sys.modules if n == PLUGIN_NAME or n.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


def raised(error):
    """The exception warm_session.Worker.request raises for the ACP error answer `error`."""
    owner = plugin._client.__new__(plugin._client)
    worker = warm.Worker.__new__(warm.Worker)
    worker.ids = count(1)
    worker._write = lambda data, deadline: None
    worker.inbox = Queue()
    worker.owner = owner
    worker.inbox.put(json.dumps({"jsonrpc": "2.0", "id": 1, "error": error}))
    with patch.object(warm, "monotonic", return_value=0):
        try:
            worker.request(METHOD, {"sessionId": "test"}, deadline=10)
        except Exception as exc:  # the plugin's own exception for this answer
            return exc
    raise AssertionError("no exception for the answer")


class NetworkTurnHermesTest(unittest.TestCase):
    def test_network_failure_class(self):
        exc = raised(NETWORK)
        self.assertIs(type(exc), warm.VibeConnectionError)
        self.assertEqual(str(exc), TEXT)
        self.assertNotIsInstance(exc, ConnectionError)
        self.assertNotIsInstance(exc, OSError)
        self.assertIsInstance(exc, RuntimeError)
        classify_api_error = importlib.import_module("agent.error_classifier").classify_api_error
        verdict = classify_api_error(exc, provider="mistral-acp", model="mistral-5-0-flash")
        self.assertEqual(verdict.reason.value, "timeout")
        self.assertIs(verdict.retryable, True)
        self.assertIs(verdict.should_fallback, False)

    def test_turn_makes_eighteen_calls(self):
        providers = importlib.import_module("providers")
        CCH = importlib.import_module("agent.chat_completion_helpers")
        TAE = importlib.import_module("agent.turn_api_error")
        TRA = importlib.import_module("agent.turn_recovery_autorecover")
        AIAgent = importlib.import_module("run_agent").AIAgent
        self.assertIs(type(providers.get_provider_profile("mistral-acp")), plugin.MistralACPProfile)
        calls = []
        waits = []

        def failing_stream(error):
            raise error
            yield  # a generator: the error comes at the first chunk, as from the plugin's LiveStream

        class Completions:
            def create(self, **kwargs):
                calls.append(bool(kwargs.get("stream")))
                error = raised(NETWORK)
                if not kwargs.get("stream"):
                    raise error
                return failing_stream(error)

        class FakeClient:
            def __init__(self, **kwargs):
                self.chat = NS(completions=Completions())
                self.api_key = kwargs.get("api_key") or ""
                self.base_url = kwargs.get("base_url") or plugin._client.marker_base_url
                self._client_kwargs = kwargs

            def close(self):
                pass

        def backoff(*args, **kwargs):
            waits.append("backoff")
            return 0.0

        def ladder(cycle, api_error):
            waits.append("ladder")
            return 0.0

        def stream_reconnect(agent, delay):
            waits.append("reconnect")

        with patch.object(plugin.MistralACPProfile, "create_client", lambda self, **kw: FakeClient(**kw)), \
                patch.object(TAE, "compute_error_backoff", backoff), \
                patch.object(TRA, "ladder_wait_seconds", ladder), \
                patch.object(CCH, "_wait_stream_retry_backoff", stream_reconnect):
            agent = AIAgent(model="mistral-5-0-flash", provider="mistral-acp", base_url=plugin._client.marker_base_url,
                            api_key="", api_mode="chat_completions", quiet_mode=True, skip_memory=True,
                            skip_background_review=True, skip_context_files=True, save_trajectories=False,
                            session_id="r13b-network-turn", platform="cli", max_iterations=1000, enabled_toolsets=[])
            result = agent.run_conversation("Reply with OK.")
        self.assertEqual(len(calls), 18)
        self.assertEqual(calls, [True] * 18)
        self.assertEqual(waits.count("reconnect"), 0)
        self.assertEqual(waits.count("ladder"), 5)
        self.assertIs(result.get("failed"), True)
        self.assertIn(TEXT, str(result.get("error")))


if __name__ == "__main__":
    unittest.main()
