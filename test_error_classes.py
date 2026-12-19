"""r5: Mistral errors that Hermes can classify (brief criteria 1, 6, 7, 9 and 10)."""
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
import json
import os
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import live_stream
import native_provider
import vibe_native_completion
import warm_session

ROOT = Path(__file__).resolve().parent
KEY = "KEYMARK-not-a-real-provider-key"
METHOD = "_hermes/v1/complete"
PREFIX = "Mistral Vibe ACP _hermes/v1/complete failed: "
TIMEOUT_TEXT = "Mistral Vibe sent no completion progress for 1 seconds"
BODY_2303 = ('{"object": "error", "message": "API budget exhausted", "type": "billing_api_budget_exhausted", '
             '"code": "2303"}')
# The backend dicts measured on the wire with the reference (brief, sources/p7-reference-wire.json).
BACKENDS = {
    401: {"status": 401, "message": "Unauthorized", "type": None, "code": None},
    402: {"status": 402, "message": "API budget exhausted", "type": "billing_api_budget_exhausted", "code": "2303"},
    422: {"status": 422, "message": "Unprocessable", "type": "invalid_request_error", "code": None},
    429: {"status": 429, "message": "Requests rate limit exceeded", "type": "rate_limited", "code": "1300"},
    500: {"status": 500, "message": "Internal server error", "type": "internal_error", "code": None},
}
# Criterion 7: (exception text, body) for each measured backend dict.
EXPECTED = {
    401: (PREFIX + "HTTP 401: Unauthorized", {"error": {"message": "Unauthorized"}}),
    402: (PREFIX + "HTTP 402: API budget exhausted",
          {"error": {"message": "API budget exhausted", "type": "billing_api_budget_exhausted", "code": "2303"}}),
    422: (PREFIX + "HTTP 422: Unprocessable", {"error": {"message": "Unprocessable", "type": "invalid_request_error"}}),
    429: (PREFIX + "HTTP 429: Requests rate limit exceeded",
          {"error": {"message": "Requests rate limit exceeded", "type": "rate_limited", "code": "1300"}}),
    500: (PREFIX + "HTTP 500: Internal server error",
          {"error": {"message": "Internal server error", "type": "internal_error"}}),
}
MESSAGES = [dict(role="system", content="Hermes system"), dict(role="user", content="Hi.")]
RESULT = dict(model="fixture", message=dict(content="OK"),
              usage=dict(prompt_tokens=1, completion_tokens=1, cached_tokens=0))


def own_error(method, err):
    """Hermes' _request_error text for a dict error without code -32000 (the brief's E1 owner)."""
    return f"Mistral Vibe ACP {method} failed: {err.get('message')}"


def any_error(method, err):
    """Hermes' _request_error text for any error value (agent/acp_client.py:332-335, without the hint)."""
    return f"Mistral Vibe ACP {method} failed: {(err.get('message') if isinstance(err, dict) else None) or err}"


def backend_answer(backend, details="LLM backend error [mistral]"):
    return {"code": -32603, "message": "Internal error", "data": {"details": details, "backend": backend}}


def expected(status, message=None, kind=None, code=None):
    return {"status": status, "message": message, "type": kind, "code": code}


class FakeBackendError(RuntimeError):
    def __init__(self, status, parsed_error, body_text):
        super().__init__("fake backend error")
        self.status = status
        self.parsed_error = parsed_error
        self.body_text = body_text


class FakeSdkError(Exception):
    def __init__(self, status_code, body, message="SDK message"):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.message = message


def failure(exc):
    return vibe_native_completion.backend_failure(exc, FakeBackendError, FakeSdkError)


class ErrorClassesTest(unittest.TestCase):
    def raised(self, error, request_error=own_error):
        """The exception Worker.request raises for one error answer with our id."""
        worker = warm_session.Worker.__new__(warm_session.Worker)
        worker.ids = count(1)
        worker._write = lambda data, deadline: None
        worker.inbox = Queue()
        worker.owner = SimpleNamespace(label="Mistral Vibe ACP", _request_error=request_error)
        worker.inbox.put(json.dumps({"jsonrpc": "2.0", "id": 1, "error": error}))
        with patch("warm_session.monotonic", return_value=0):
            with self.assertRaises(Exception) as ctx:
                worker.request(METHOD, {"sessionId": "test"}, deadline=10)
        return ctx.exception

    def test_backend_error_answer_becomes_status_error(self):
        exc = self.raised(backend_answer(BACKENDS[402]))
        text = EXPECTED[402][0]
        self.assertIs(type(exc), warm_session.VibeBackendError)
        self.assertIsInstance(exc, RuntimeError)
        self.assertEqual(str(exc), text)
        self.assertEqual(exc.args, (text,))
        self.assertEqual(exc.status_code, 402)
        self.assertIs(type(exc.status_code), int)
        self.assertEqual(exc.body, EXPECTED[402][1])
        direct = warm_session.VibeBackendError("text", 429, {"error": {}})
        self.assertEqual(str(direct), "text")
        self.assertEqual(direct.args, ("text",))
        self.assertEqual(direct.status_code, 429)
        self.assertEqual(direct.body, {"error": {}})
        self.assertTrue(issubclass(warm_session.VibeBackendError, RuntimeError))

    def test_each_measured_status(self):
        for status in (401, 402, 422, 429, 500):
            with self.subTest(status=status):
                exc = self.raised(backend_answer(BACKENDS[status]))
                self.assertIs(type(exc), warm_session.VibeBackendError)
                self.assertEqual(str(exc), EXPECTED[status][0])
                self.assertEqual(exc.status_code, status)
                self.assertEqual(exc.body, EXPECTED[status][1])
        bounds = [
            ({"status": 400, "message": None, "type": None, "code": None},
             PREFIX + "HTTP 400", {"error": {}}),
            ({"status": 599, "message": "m" * 250, "type": "t" * 250, "code": "c" * 250},
             PREFIX + "HTTP 599: " + "m" * 200,
             {"error": {"message": "m" * 200, "type": "t" * 200, "code": "c" * 200}}),
            ({"status": 503, "message": 5, "type": ["x"], "code": 1300},
             PREFIX + "HTTP 503", {"error": {}}),
            ({"status": 402, "message": "", "type": None, "code": None},
             PREFIX + "HTTP 402", None),
        ]
        for backend, text, body in bounds:
            with self.subTest(backend=backend):
                exc = self.raised(backend_answer(backend))
                self.assertIs(type(exc), warm_session.VibeBackendError)
                self.assertEqual(str(exc), text)
                self.assertEqual(exc.status_code, backend["status"])
                if body is not None:
                    self.assertEqual(exc.body, body)
        backend = {"status": 402, "message": "m", "type": None, "code": None,
                   "headers": {"authorization": "Bearer " + KEY}, "key": KEY}
        exc = self.raised(backend_answer(backend, details="details " + KEY))
        self.assertEqual(str(exc), PREFIX + "HTTP 402: m")
        self.assertEqual(exc.body, {"error": {"message": "m"}})
        for shown in (str(exc), repr(exc.args), json.dumps(exc.body), repr(vars(exc))):
            self.assertNotIn(KEY, shown)

    def test_network_failure_becomes_connection_error(self):
        cases = [
            ("Network error", PREFIX + "Network error"),
            (None, PREFIX + "network failure"),
            ("", PREFIX + "network failure"),
            (7, PREFIX + "network failure"),
            ("n" * 250, PREFIX + "n" * 200),
        ]
        for message, text in cases:
            with self.subTest(message=message):
                backend = {"status": None, "message": message, "type": None, "code": None}
                exc = self.raised(backend_answer(backend))
                self.assertIs(type(exc), warm_session.VibeConnectionError)
                self.assertIsInstance(exc, ConnectionError)
                self.assertNotIsInstance(exc, RuntimeError)
                self.assertEqual(str(exc), text)
                self.assertEqual(exc.args, (text,))
                self.assertFalse(hasattr(exc, "status_code"))
                self.assertFalse(hasattr(exc, "body"))
        self.assertTrue(issubclass(warm_session.VibeConnectionError, ConnectionError))
        self.assertFalse(issubclass(warm_session.VibeConnectionError, RuntimeError))

    def test_timeout_answer_becomes_timeout_error(self):
        for name in ("total", "firstToken", "idle"):
            with self.subTest(name=name):
                error = {"code": -32602, "message": TIMEOUT_TEXT,
                         "data": {"timeout": name, "seconds": 1.0}}
                exc = self.raised(error)
                self.assertIs(type(exc), TimeoutError)
                self.assertEqual(str(exc), PREFIX + TIMEOUT_TEXT)

    def test_other_errors_keep_runtime_error(self):
        base = {"code": -32603, "message": "Internal error"}
        cases = [
            ("no data", dict(base)),
            ("data None", {**base, "data": None}),
            ("details only", {**base, "data": {"details": "x"}}),
            ("data list", {**base, "data": [{"backend": BACKENDS[402]}]}),
            ("data str", {**base, "data": "x"}),
            ("backend str", {**base, "data": {"backend": "x"}}),
            ("backend list", {**base, "data": {"backend": [BACKENDS[402]]}}),
            ("backend None", {**base, "data": {"backend": None}}),
        ]
        for status in (True, False, "429", 402.0, 399, 600, 200, 10 ** 30):
            cases.append((f"status {status!r}", backend_answer({**BACKENDS[402], "status": status})))
        cases.extend([
            ("timeout other", {"code": -32602, "message": TIMEOUT_TEXT,
                               "data": {"timeout": "other", "seconds": 1.0}}),
            ("timeout Total", {"code": -32602, "message": TIMEOUT_TEXT,
                               "data": {"timeout": "Total", "seconds": 1.0}}),
            ("timeout None", {"code": -32602, "message": TIMEOUT_TEXT, "data": {"timeout": None}}),
            ("auth required", {"code": -32000, "message": "Authentication required", "data": None}),
        ])
        for label, error in cases:
            with self.subTest(label=label):
                exc = self.raised(error)
                self.assertIs(type(exc), RuntimeError)
                self.assertEqual(str(exc), own_error(METHOD, error))
        for error in ("boom", ["x"], None):
            with self.subTest(error=error):
                exc = self.raised(error, request_error=any_error)
                self.assertIs(type(exc), RuntimeError)
                self.assertEqual(str(exc), any_error(METHOD, error))

    def test_backend_failure(self):
        deep_list = "[" * 100000
        deep_object = '{"a": ' * 100000 + "1" + "}" * 100000
        cases = [
            ("402 budget", FakeBackendError(402, "API budget exhausted", BODY_2303),
             expected(402, "API budget exhausted", "billing_api_budget_exhausted", "2303")),
            ("401 detail", FakeBackendError(401, "Unauthorized", '{"detail": "Unauthorized"}'),
             expected(401, "Unauthorized")),
            ("401 detail, no parsed error", FakeBackendError(401, None, '{"detail": "Unauthorized"}'),
             expected(401, "Unauthorized")),
            ("422 sdk", FakeSdkError(422, '{"object": "error", "message": "Unprocessable", '
                                          '"type": "invalid_request_error"}'),
             expected(422, "Unprocessable", "invalid_request_error")),
            ("drop", FakeBackendError(None, "Network error", ""), expected(None, "Network error")),
            ("nested", FakeSdkError(400, '{"error": {"message": "Nested", "type": "nested_type", "code": 7}}'),
             expected(400, "Nested", "nested_type", "7")),
            ("top before nested", FakeSdkError(400, '{"message": "top", "type": "t1", "code": "c1", '
                                                    '"error": {"message": "inner", "type": "t2", "code": "c2"}}'),
             expected(400, "top", "t1", "c1")),
            ("non-str top", FakeSdkError(400, '{"message": 5, "type": null, "code": true, '
                                              '"error": {"message": "inner", "type": "t2", "code": "c2"}}'),
             expected(400, "inner", "t2", "c2")),
            ("nested before detail", FakeSdkError(400, '{"detail": "D", "error": {"message": "N"}}'),
             expected(400, "N")),
            ("detail list", FakeSdkError(422, '{"detail": [{"loc": ["body"], "msg": "x"}]}'), expected(422)),
            ("error not a dict", FakeSdkError(400, '{"error": "plain", "detail": "D"}'), expected(400, "D")),
            ("parsed error wins", FakeBackendError(500, "Parsed", '{"message": "Body"}'), expected(500, "Parsed")),
            ("parsed error empty str", FakeBackendError(500, "", '{"message": "Body"}'), expected(500, "")),
            ("parsed error not str", FakeBackendError(500, 5, '{"message": "Body"}'), expected(500, "Body")),
            ("sdk message attribute ignored", FakeSdkError(400, '{"type": "t"}', message="SDK says"),
             expected(400, None, "t")),
            ("not json", FakeSdkError(500, "<html>oops</html>"), expected(500)),
            ("json list", FakeSdkError(500, '[{"message": "x"}]'), expected(500)),
            ("json str", FakeSdkError(500, '"x"'), expected(500)),
            ("json null", FakeSdkError(500, "null"), expected(500)),
            ("bytes body", FakeSdkError(500, b'{"message": "x"}'), expected(500)),
            ("none body", FakeBackendError(500, None, None), expected(500)),
            ("int code", FakeSdkError(429, '{"code": 1300}'), expected(429, None, None, "1300")),
            ("long int code", FakeSdkError(429, '{"code": ' + "1" * 300 + "}"),
             expected(429, None, None, "1" * 200)),
            ("giant int body", FakeBackendError(429, "P", '{"message": "m", "code": ' + "9" * 5000 + "}"),
             expected(429, "P")),
            ("bool code", FakeSdkError(400, '{"code": true}'), expected(400)),
            ("float code, int type", FakeSdkError(400, '{"code": 1.5, "type": 3}'), expected(400)),
            ("list code and message", FakeSdkError(400, '{"code": ["x"], "message": ["m"]}'), expected(400)),
            ("NaN values", FakeSdkError(400, '{"message": NaN, "code": Infinity}'), expected(400)),
            ("bool status", FakeBackendError(True, "m", ""), expected(None, "m")),
            ("status 600", FakeSdkError(600, '{"message": "m"}'), expected(None, "m")),
            ("status 99", FakeSdkError(99, "{}"), expected(None)),
            ("status 100", FakeSdkError(100, "{}"), expected(100)),
            ("status 599", FakeSdkError(599, "{}"), expected(599)),
            ("status str", FakeBackendError("402", "m", ""), expected(None, "m")),
            ("status float", FakeBackendError(402.0, "m", ""), expected(None, "m")),
            ("long values", FakeSdkError(400, json.dumps({"message": "m" * 250, "type": "t" * 250,
                                                          "code": "c" * 250})),
             expected(400, "m" * 200, "t" * 200, "c" * 200)),
            ("long parsed error", FakeBackendError(400, "p" * 250, ""), expected(400, "p" * 200)),
            ("deep list", FakeSdkError(400, deep_list), expected(400)),
            ("deep object", FakeBackendError(400, "P", deep_object), expected(400, "P")),
        ]
        for label, exc, result in cases:
            with self.subTest(label=label):
                self.assertEqual(failure(exc), result)
                if result["status"] is not None:
                    self.assertIs(type(result["status"]), int)
        self.assertIsNone(failure(ValueError("x")))
        self.assertIsNone(failure(RuntimeError("x")))
        self.assertIsNone(vibe_native_completion.backend_failure(FakeBackendError(402, "m", ""), None, None))
        self.assertIsNone(vibe_native_completion.backend_failure(FakeSdkError(422, "{}"), None, None))
        self.assertEqual(vibe_native_completion.backend_failure(FakeSdkError(422, "{}"), None, FakeSdkError),
                         expected(422))
        self.assertEqual(vibe_native_completion.backend_failure(FakeBackendError(402, "m", ""),
                         FakeBackendError, None), expected(402, "m"))
        leaky = FakeBackendError(401, "Unauthorized", '{"detail": "Unauthorized"}')
        leaky.headers = {"authorization": "Bearer " + KEY, "x-request-id": KEY}
        leaky.reason = KEY
        leaky.payload_summary = KEY
        self.assertEqual(failure(leaky), expected(401, "Unauthorized"))
        result = failure(FakeSdkError(400, '{"message": "\\ud800x"}'))
        self.assertEqual(result["status"], 400)
        self.assertIsInstance(result["message"], str)
        self.assertLessEqual(len(result["message"]), 200)

    def test_total_is_capped_at_one_day(self):
        calls = []

        class ACPBase:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                if allow_file_requests:
                    raise AssertionError("Native mode must deny ACP filesystem requests")

                def send(method, params, **options):
                    calls.append((method, params))
                    return RESULT

                yield {"sessionId": "session"}, send

            def _select_requested_model(self, session, request, requested):
                self.selected = requested

        cls = native_provider.client_class(ACPBase, ContextVar("t", default=None), live_stream)
        with patch.dict(os.environ, {}):
            os.environ.pop("MISTRAL_ACP_FIRST_TOKEN_TIMEOUT", None)
            os.environ.pop("MISTRAL_ACP_IDLE_TIMEOUT", None)
            with patch("native_provider.monotonic", return_value=100.0):
                for timeout, total in ((100000, 86400.0), (86403, 86400.0), (86402, 86400.0),
                                       (60, 58.0), (2, 1.0)):
                    with self.subTest(timeout=timeout):
                        cls()._create_chat_completion(model="fixture", messages=MESSAGES, timeout=timeout)
                        payload = calls[-1][1]
                        self.assertEqual(payload["timeouts"],
                                         {"firstToken": 120.0, "idle": 35.0, "total": total})
                        for value in payload["timeouts"].values():
                            self.assertIs(type(value), float)

    def test_readme_errors_section(self):
        lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
        headings = [line for line in lines if line.startswith("## ")]
        self.assertEqual(headings.count("## Errors"), 1)
        self.assertEqual(headings[headings.index("## Timeouts") + 1], "## Errors")
        section = []
        for line in lines[lines.index("## Errors") + 1:]:
            if line.startswith("## "):
                break
            section.append(line)
        joined = "\n".join(section)
        self.assertIn("HTTP status", joined)
        self.assertIn("not measured", joined)
        requirements = [
            ("- 401", ["403", "`auth`"]),
            ("- 402", ["`billing`"]),
            ("- 429", ["`rate_limit`", "retried"]),
            ("- 5xx", ["`server_error`", "retried"]),
            ("- network failure", ["`timeout`"]),
            ("- timeout", ["`timeout`"]),
        ]
        for start, words in requirements:
            with self.subTest(start=start):
                lowered = [line.lower() for line in section]
                self.assertTrue(any(line.startswith(start.lower())
                                    and all(word.lower() in line for word in words)
                                    for line in lowered))


if __name__ == "__main__":
    unittest.main()
