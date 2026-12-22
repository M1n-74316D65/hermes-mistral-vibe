"""r13b Hermes-side tests H1 and H2 (brief B1, B3; facts H1, H2), under Hermes' runtime Python. Both are controls:
the Hermes side of the plugin does not change for them, and they pass on 083626a too.

H1: the answers the extension gives after B3 for an error Mistral reports inside a started stream, through
warm_session.Worker.request, give VibeBackendError with that status, and Hermes v1.0.7 classifies them like the same
HTTP failure. H2: a temperature given to the plugin's client reaches the ACP payload as it is.
"""
import importlib.util
import json
import sys
import unittest
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
from pathlib import Path
from queue import Queue
from unittest.mock import patch

from agent.error_classifier import classify_api_error

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_stream_status_hermes"
METHOD = "_hermes/v1/complete"
PREFIX = "Mistral Vibe ACP _hermes/v1/complete failed: "
OVERFLOW = "Prompt contains 410000 tokens, too large for model with 400000 maximum context length"
# (backend fields of the answer, Hermes' verdict)
CASES = [
    ({"status": 429, "message": "Rate limit", "type": "rate_limited", "code": "1300"}, "rate_limit"),
    ({"status": 502, "message": "Upstream failed", "type": "server_error", "code": "x"}, "server_error"),
    ({"status": 503, "message": "Overloaded", "type": "service_unavailable", "code": None}, "overloaded"),
    ({"status": 400, "message": "Bad", "type": "invalid_request_error", "code": None}, "format_error"),
    ({"status": 500, "message": "Internal failure", "type": "server_error", "code": "5000"}, "server_error"),
    ({"status": 400, "message": OVERFLOW, "type": "invalid_request_error", "code": None}, "context_overflow"),
]
RESULT = {"model": "mistral-5-0-flash", "message": {"content": "OK"},
          "usage": {"prompt_tokens": 5, "completion_tokens": 1, "cached_tokens": 0}}

plugin = None
warm = None


def setUpModule():
    global plugin, warm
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


class StreamStatusHermesTest(unittest.TestCase):
    def raised(self, error):
        owner = plugin._client.__new__(plugin._client)
        worker = warm.Worker.__new__(warm.Worker)
        worker.ids = count(1)
        worker._write = lambda data, deadline: None
        worker.inbox = Queue()
        worker.owner = owner
        worker.inbox.put(json.dumps({"jsonrpc": "2.0", "id": 1, "error": error}))
        with patch.object(warm, "monotonic", return_value=0):
            with self.assertRaises(Exception) as ctx:
                worker.request(METHOD, {"sessionId": "test"}, deadline=10)
        return ctx.exception

    def test_stream_error_answers_classify_like_http(self):
        self.assertEqual(len(CASES), 6)
        for backend, verdict in CASES:
            with self.subTest(status=backend["status"], message=backend["message"][:20]):
                answer = {"code": -32603, "message": "Internal error",
                          "data": {"details": "Mistral API error", "backend": backend}}
                exc = self.raised(answer)
                self.assertIs(type(exc), warm.VibeBackendError)
                self.assertEqual(exc.status_code, backend["status"])
                self.assertEqual(str(exc), PREFIX + f"HTTP {backend['status']}: " + backend["message"])
                self.assertEqual(exc.body, {"error": {key: backend[key] for key in ("message", "type", "code")
                                                      if isinstance(backend[key], str)}})
                result = classify_api_error(exc, provider="mistral-acp", model="mistral-5-0-flash")
                self.assertEqual(result.reason.value, verdict)

    def test_temperature_reaches_the_payload(self):
        payloads = []

        class RecordingACP:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                def send(method, params, **options):
                    payloads.append((method, params))
                    return dict(RESULT)
                yield {"sessionId": "s-1"}, send

            def _select_requested_model(self, session, request, requested):
                pass

        cls = plugin._native.client_class(RecordingACP, ContextVar("r13b-temperature", default=None),
                                          sys.modules[PLUGIN_NAME + ".live_stream"])
        messages = [{"role": "user", "content": "hi"}]
        cls()._create_chat_completion(model="mistral-5-0-flash", messages=messages, temperature=0.3)
        cls()._create_chat_completion(model="mistral-5-0-flash", messages=messages)
        self.assertEqual(len(payloads), 2)
        self.assertEqual([method for method, _ in payloads], [METHOD, METHOD])
        self.assertEqual(payloads[0][1]["temperature"], 0.3)
        self.assertNotIn("temperature", payloads[1][1])


if __name__ == "__main__":
    unittest.main()
