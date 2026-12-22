"""r5: Hermes v1.0.7 classifies the plugin's new exceptions (brief criterion 8), under Hermes' runtime Python."""
import importlib.util
from itertools import count
import json
from pathlib import Path
from queue import Queue
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_errors_under_test"
METHOD = "_hermes/v1/complete"
PREFIX = "Mistral Vibe ACP _hermes/v1/complete failed: "
TIMEOUT_TEXT = "Mistral Vibe sent no completion progress for 1 seconds"
BACKENDS = {
    401: {"status": 401, "message": "Unauthorized", "type": None, "code": None},
    402: {"status": 402, "message": "API budget exhausted", "type": "billing_api_budget_exhausted", "code": "2303"},
    403: {"status": 403, "message": "Forbidden", "type": None, "code": None},
    422: {"status": 422, "message": "Unprocessable", "type": "invalid_request_error", "code": None},
    429: {"status": 429, "message": "Requests rate limit exceeded", "type": "rate_limited", "code": "1300"},
    500: {"status": 500, "message": "Internal server error", "type": "internal_error", "code": None},
    503: {"status": 503, "message": "Service unavailable", "type": None, "code": None},
}
# Verdicts of Hermes v1.0.7 (brief criterion 8 and its measured facts).
VERDICTS = {401: "auth", 402: "billing", 403: "auth", 422: "format_error", 429: "rate_limit", 500: "server_error",
            503: "overloaded"}
plugin = None
warm = None
classify_api_error = None


def setUpModule():
    global plugin, warm, classify_api_error
    spec = importlib.util.spec_from_file_location(PLUGIN_NAME, ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    spec.loader.exec_module(module)
    plugin = module
    warm = sys.modules[PLUGIN_NAME + ".warm_session"]
    classify_api_error = importlib.import_module("agent.error_classifier").classify_api_error


def tearDownModule():
    for name in [n for n in sys.modules if n == PLUGIN_NAME or n.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


def backend_answer(backend):
    return {"code": -32603, "message": "Internal error",
            "data": {"details": "LLM backend error [mistral]", "backend": backend}}


class ErrorClassificationTest(unittest.TestCase):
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

    def verdict(self, exc):
        return classify_api_error(exc, provider="mistral-acp", model="mistral-medium-3.5")

    def test_verdicts(self):
        for status, expected in VERDICTS.items():
            with self.subTest(status=status):
                exc = self.raised(backend_answer(BACKENDS[status]))
                self.assertIs(type(exc), warm.VibeBackendError)
                self.assertEqual(str(exc), PREFIX + f"HTTP {status}: " + BACKENDS[status]["message"])
                self.assertEqual(exc.status_code, status)
                result = self.verdict(exc)
                self.assertEqual(result.reason.value, expected)
                self.assertEqual(result.status_code, status)
        with self.subTest(case="network failure"):
            exc = self.raised(backend_answer(
                {"status": None, "message": "Network error", "type": None, "code": None}))
            self.assertIs(type(exc), warm.VibeConnectionError)
            self.assertEqual(str(exc), PREFIX + "Network error")
            result = self.verdict(exc)
            self.assertEqual(result.reason.value, "timeout")
            self.assertIsNone(result.status_code)
        with self.subTest(case="vibe-side timeout"):
            exc = self.raised({"code": -32602, "message": TIMEOUT_TEXT,
                               "data": {"timeout": "total", "seconds": 1.0}})
            self.assertIs(type(exc), TimeoutError)
            self.assertEqual(str(exc), PREFIX + TIMEOUT_TEXT)
            result = self.verdict(exc)
            self.assertEqual(result.reason.value, "timeout")
            self.assertIsNone(result.status_code)
        with self.subTest(case="plain internal error"):
            exc = self.raised({"code": -32603, "message": "Internal error"})
            self.assertIs(type(exc), RuntimeError)
            self.assertEqual(str(exc), PREFIX + "Internal error")
            result = self.verdict(exc)
            self.assertEqual(result.reason.value, "unknown")
            self.assertIsNone(result.status_code)
        with self.subTest(case="auth required hint"):
            exc = self.raised({"code": -32000, "message": "Authentication required"})
            self.assertIs(type(exc), RuntimeError)
            self.assertEqual(str(exc), PREFIX + "Authentication required "
                             "Sign in with the plugin's launcher: vibe-acp-local --sign-in, from the plugin's "
                             "folder (see its README).")


if __name__ == "__main__":
    unittest.main()
