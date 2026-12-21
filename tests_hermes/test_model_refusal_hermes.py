"""r13a: the model refusal keeps Hermes' model_not_found verdict (brief E5, H4), under Hermes' runtime Python.

Written before the code change (E5): M1, M2 and M4 fail against today's __init__.py (no VibeModelNotOffered,
no classify_vibe_error); M3 is a control that passes on today's code too. Runs under Hermes' own runtime
Python (gate tests-hermes-plugin, PYTHONPATH=.:<Hermes checkout>), like test_field_fixes_hermes.py and
test_error_classification.py.
"""
import dataclasses
import importlib.util
from itertools import count
import json
import logging
from pathlib import Path
from queue import Queue
import sys
import unittest
from unittest.mock import patch

import providers
from agent.error_classifier import FailoverReason, classify_api_error

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_NAME = "mistral_acp_model_refusal_hermes"
TEST_NAME = "mistral-acp-refusal-under-test"
PREFIX = "Mistral Vibe ACP _hermes/v1/complete failed: "
METHOD = "_hermes/v1/complete"

# Every attribute name the trap objects of M4 see read; the hook may read only the class.
READS = []

plugin = None
warm = None
profile = None


def setUpModule():
    global plugin, warm, profile
    spec = importlib.util.spec_from_file_location(PLUGIN_NAME, ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PLUGIN_NAME] = module
    spec.loader.exec_module(module)
    plugin = module
    warm = sys.modules[PLUGIN_NAME + ".warm_session"]
    profile = dataclasses.replace(providers.get_provider_profile("mistral-acp"),
                                  name=TEST_NAME, aliases=())
    providers.register_provider(profile)


def tearDownModule():
    providers._REGISTRY.pop(TEST_NAME, None)
    providers._SOURCES.pop(TEST_NAME, None)
    for name in [n for n in sys.modules if n == PLUGIN_NAME or n.startswith(PLUGIN_NAME + ".")]:
        sys.modules.pop(name)


class ModelRefusalHermesTest(unittest.TestCase):
    def refuse(self, requested, offered):
        """The exception _select_requested_model raised for `requested`; no request may be recorded."""
        session = {"sessionId": "s-1", "configOptions": [
            {"id": "model", "currentValue": offered[0],
             "options": [{"value": value} for value in offered]}]}
        transport = object.__new__(plugin.VibeTransport)
        requests = []

        def request(method, params):
            requests.append((method, params))

        try:
            transport._select_requested_model(session, request, requested)
        except Exception as exc:
            self.assertEqual(requests, [])
            return exc
        self.fail(f"_select_requested_model raised nothing for {requested!r}")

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

    def test_trap_ids_stay_model_not_found(self):
        words = ["overloaded", "rate_limit", "quota", "insufficient_quota",
                 "unauthorized", "forbidden", "invalid_api_key"]
        self.assertEqual(len(words), 7)
        base = ["mistral-5-0-flash", "mistral-large-4-0", "zai-glm-5-3"]
        cases = []
        for word in words:
            cases.append((word, word, list(base)))
            cases.append((word, "mistral-large-4", base + [word]))
        self.assertEqual(len(cases), 14)
        for word, requested, offered in cases:
            with self.subTest(word=word, requested=requested):
                exc = self.refuse(requested, offered)
                self.assertIs(type(exc), plugin.VibeModelNotOffered)
                self.assertIsInstance(exc, RuntimeError)
                self.assertEqual(str(exc),
                                 f"Unknown model {requested!r} for Mistral Vibe: "
                                 f"this Vibe session offers {', '.join(offered)}.")
                self.assertIn(word, str(exc))
                verdict = classify_api_error(exc, provider=TEST_NAME, model=requested)
                self.assertIs(verdict.reason, FailoverReason.model_not_found)
                self.assertIs(verdict.retryable, False)
                self.assertIs(verdict.should_fallback, True)

    def test_registered_hook(self):
        self.assertIs(providers.get_provider_profile("mistral-acp").classify_api_error,
                      plugin.classify_vibe_error)
        self.assertIs(providers.get_provider_profile(TEST_NAME).classify_api_error,
                      plugin.classify_vibe_error)
        self.assertIsNone(plugin.classify_vibe_error(
            RuntimeError("Unknown model 'x' for Mistral Vibe: "
                         "this Vibe session offers overloaded.")))
        self.assertIs(plugin.VibeModelNotOffered.__mro__[1], RuntimeError)
        doc = plugin.VibeModelNotOffered.__doc__
        self.assertIsInstance(doc, str)
        self.assertTrue(doc.strip())
        self.assertNotIn("\n", doc.strip())

    def test_other_errors_keep_the_built_in_verdict(self):
        cases = []
        for status, message, reason, retryable, fallback in [
            (401, "Unauthorized", "auth", False, True),
            (402, "API budget exhausted", "billing", False, True),
            (403, "Forbidden", "auth", False, True),
            (422, "Unprocessable", "format_error", False, True),
            (429, "Requests rate limit exceeded", "rate_limit", True, True),
            (500, "Internal server error", "server_error", True, False),
            (502, "Bad gateway", "server_error", True, False),
            (503, "Service unavailable", "overloaded", True, False),
            (504, "Gateway timeout", "server_error", True, False),
        ]:
            cases.append({
                "label": f"HTTP {status}",
                "answer": {"code": -32603, "message": "Internal error",
                           "data": {"details": "Mistral API error",
                                    "backend": {"status": status, "message": message,
                                                "type": None, "code": None}}},
                "type": warm.VibeBackendError,
                "text": PREFIX + f"HTTP {status}: {message}",
                "provider": TEST_NAME,
                "model": "mistral-5-0-flash",
                "reason": reason,
                "retryable": retryable,
                "fallback": fallback,
            })
        cases.append({
            "label": "sign-in required",
            "answer": {"code": -32603, "message": "Internal error",
                       "data": {"details": "Mistral Vibe sign-in required",
                                "backend": {"status": 401,
                                            "message": "Mistral Vibe sign-in required",
                                            "type": "vibe_auth_required",
                                            "code": "rejected"}}},
            "type": warm.VibeBackendError,
            "text": PREFIX + "HTTP 401: Mistral Vibe sign-in required",
            "provider": TEST_NAME,
            "model": "mistral-5-0-flash",
            "reason": "auth",
            "retryable": False,
            "fallback": True,
        })
        cases.append({
            "label": "network error",
            "answer": {"code": -32603, "message": "Internal error",
                       "data": {"details": "Network error",
                                "backend": {"status": None, "message": "Network error",
                                            "type": None, "code": None}}},
            "type": warm.VibeConnectionError,
            "text": PREFIX + "Network error",
            "provider": TEST_NAME,
            "model": "mistral-5-0-flash",
            "reason": "timeout",
            "retryable": True,
            "fallback": False,
        })
        cases.append({
            "label": "watchdog timeout",
            "answer": {"code": -32602,
                       "message": "Mistral Vibe sent no completion progress for 120 seconds",
                       "data": {"timeout": "firstToken", "seconds": 120.0}},
            "type": TimeoutError,
            "text": PREFIX + "Mistral Vibe sent no completion progress for 120 seconds",
            "provider": TEST_NAME,
            "model": "mistral-5-0-flash",
            "reason": "timeout",
            "retryable": True,
            "fallback": False,
        })
        cases.append({
            "label": "generic internal error",
            "answer": {"code": -32603, "message": "Internal error",
                       "data": {"details": "Hermes native completion failed (StreamStalledError)"}},
            "type": RuntimeError,
            "text": PREFIX + "Internal error",
            "provider": TEST_NAME,
            "model": "mistral-5-0-flash",
            "reason": "unknown",
            "retryable": True,
            "fallback": False,
        })
        refusal_text = ("Unknown model 'overloaded' for Mistral Vibe: "
                        "this Vibe session offers none.")
        # The class does not exist on today's __init__.py and this control must pass there too;
        # on the new code refusal_class is exactly plugin.VibeModelNotOffered.
        refusal_class = getattr(plugin, "VibeModelNotOffered", RuntimeError)
        cases.append({
            "label": "plain RuntimeError under the test provider",
            "exc": RuntimeError(refusal_text),
            "type": RuntimeError,
            "text": refusal_text,
            "provider": TEST_NAME,
            "model": "overloaded",
            "reason": "overloaded",
        })
        cases.append({
            "label": "refusal class under another provider",
            "exc": refusal_class(refusal_text),
            "type": refusal_class,
            "text": refusal_text,
            "provider": "some-other-provider",
            "model": "overloaded",
            "reason": "overloaded",
        })
        self.assertEqual(len(cases), 15)
        for case in cases:
            with self.subTest(case=case["label"]):
                exc = self.raised(case["answer"]) if "answer" in case else case["exc"]
                self.assertIs(type(exc), case["type"])
                self.assertEqual(str(exc), case["text"])
                verdict = classify_api_error(exc, provider=case["provider"], model=case["model"])
                self.assertEqual(verdict.reason.value, case["reason"])
                if "retryable" in case:
                    self.assertIs(verdict.retryable, case["retryable"])
                    self.assertIs(verdict.should_fallback, case["fallback"])

    def test_hook_reads_only_the_class_and_never_raises(self):
        hook = plugin.classify_vibe_error
        EXPECTED = {"reason": "model_not_found", "retryable": False, "should_fallback": True}
        records = []

        class Recorder(logging.Handler):
            def emit(self, record):
                records.append(record)

        handler = Recorder()
        root = logging.getLogger()
        level = root.level
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        try:
            refusal = plugin.VibeModelNotOffered(
                "Unknown model 'x' for Mistral Vibe: this Vibe session offers none.")
            first = hook(refusal)
            second = hook(refusal, status_code=None, error_code=None, message="m",
                          body={}, model="x", unexpected="KEYMARK-extra")
            self.assertEqual(first, EXPECTED)
            self.assertEqual(second, EXPECTED)
            self.assertIsNot(first, second)
            first["reason"] = "changed"
            self.assertEqual(hook(refusal), EXPECTED)
            self.assertIs(type(first["retryable"]), bool)
            self.assertIs(type(first["should_fallback"]), bool)
            self.assertIsNone(hook(None))
            self.assertIsNone(hook(RuntimeError("x")))
            self.assertIsNone(hook(TimeoutError("x"), status_code=504))
            self.assertIsNone(hook(object()))

            READS.clear()

            class Trap:
                def __getattribute__(self, name):
                    READS.append(name)
                    if name == "__class__":
                        return object.__getattribute__(self, name)
                    raise AssertionError(name)

            self.assertIsNone(hook(Trap()))
            for name in READS:
                self.assertEqual(name, "__class__")

            READS.clear()

            class TrapRefusal(plugin.VibeModelNotOffered):
                def __getattribute__(self, name):
                    READS.append(name)
                    if name == "__class__":
                        return object.__getattribute__(self, name)
                    raise AssertionError(name)

            self.assertEqual(hook(TrapRefusal("t")), EXPECTED)
            for name in READS:
                self.assertEqual(name, "__class__")

            class Lying:
                def _lying_class(self):
                    raise RuntimeError("KEYMARK-trap")

                __class__ = property(_lying_class)

            self.assertIsNone(hook(Lying()))
        finally:
            root.removeHandler(handler)
            root.setLevel(level)
        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
