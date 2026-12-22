"""r13b contract tests C1 to C4 (brief B1, B3, B10; facts V2, V6, V7, RA3): the temperature and the reasoning
level the real Vibe 3.2.7 wheel puts in the completion body, and an error Mistral reports inside a started
stream, on the real launcher against local fakes.

C1 and C4 select each model with `session/set_config_option` against fake_catalog.CatalogFake carrying a copy of
fake_catalog.REAL7 in which `mistral-5-0-flash` has `parameters.temperature` 0.7. C2 and C3 use
fake_stream_error.StreamErrorFake. On 083626a every body keeps the route's own temperature and reasoning, and
every in-stream error is the generic internal error.
"""
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import fake_catalog
import fake_mistral
import fake_stream_error
from test_contract_wire import VibeContractCase

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
PROCESS_LIMIT = 60.0

CATALOG = [dict(row) for row in fake_catalog.REAL7]
for _row in CATALOG:
    if _row["id"] == "mistral-medium-latest":
        _row["parameters"] = dict(_row["parameters"], temperature=0.7)
LEVELS = {row["id"]: row["parameters"]["reasoning"] for row in fake_catalog.REAL7}

# C1: (model, temperature sent or None) -> the body's temperature ("absent": no key).
TEMPERATURES = [
    ("mistral-medium-latest", None, 0.7),
    ("mistral-medium-latest", 0.2, 0.2),
    ("mistral-medium-latest", 1.8, 0.7),
    ("mistral-5-0-flash", None, "absent"),
    ("mistral-5-0-flash", 0.2, "absent"),
    ("mistral-5-0-flash", 1.8, "absent"),
    ("mistral-large-4-0", None, "absent"),
    ("mistral-large-4-0", 0.2, "absent"),
    ("mistral-large-4-0", 1.8, "absent"),
]

# C4: the body's reasoning_effort for each word Hermes sends (None: no `reasoning` param), per model.
WORDS = (None, "none", "minimal", "low", "medium", "high", "xhigh", "max")
_LOW_HIGH_MAX = dict(zip(WORDS, ("high", "low", "low", "low", "low", "high", "high", "max")))
WIRE = {
    "mistral-large-4-0": dict(zip(WORDS, ("high", "low", "low", "low", "medium", "high", "high", "high"))),
    "mistral-5-0-flash": _LOW_HIGH_MAX,
    "mistral-5-0-nano": _LOW_HIGH_MAX,
    "mistral-medium-latest": dict(zip(WORDS, ("high", "none", "high", "high", "high", "high", "high", "high"))),
    "zai-glm-5-3": _LOW_HIGH_MAX,
    "zai-glm-5-3-flash": _LOW_HIGH_MAX,
    "deepseek-v4-1-flash-1017": dict(zip(WORDS, ("high", "none", "low", "low", "low", "high", "high", "max"))),
}

RATE_LIMIT = {"message": "Rate limit", "type": "rate_limited", "code": 1300, "raw_status_code": 429}
NO_STATUS = {"message": "Upstream failed", "type": "server_error", "code": "x"}
OVERLOADED = {"message": "Overloaded", "type": "service_unavailable", "raw_status_code": 503}
BAD = {"message": "Bad", "type": "invalid_request_error", "raw_status_code": 400}


def backend_error(status, message, kind, code):
    return {"code": -32603, "message": "Internal error",
            "data": {"details": "Mistral API error",
                     "backend": {"status": status, "message": message, "type": kind, "code": code}}}


class ContractSamplingStreamErrorsTest(VibeContractCase):
    def start_catalog(self):
        def make(scenario, **kwargs):
            return fake_catalog.CatalogFake(scenario, CATALOG, **kwargs)
        with patch.object(fake_mistral, "FakeMistral", make):
            self.open_session("text")
        self.assertIs(type(self.fake), fake_catalog.CatalogFake)

    def start_stream_error(self, chunks, error):
        def make(scenario, **kwargs):
            return fake_stream_error.StreamErrorFake(chunks, error, **kwargs)
        with patch.object(fake_mistral, "FakeMistral", make):
            self.open_session("stream")
        self.assertIs(type(self.fake), fake_stream_error.StreamErrorFake)

    def select(self, model):
        answer, _ = self.call("session/set_config_option",
                              {"sessionId": self.session_id, "configId": "model", "value": model})
        self.assertIn("result", answer)

    def complete_with(self, stream, **extra):
        """One _hermes/v1/complete call with `extra` params; return (answer, completion POSTs, notifications)."""
        params = {"sessionId": self.session_id, "model": None,
                  "messages": [{"role": "user", "content": "Reply with OK."}], "tools": [], "toolChoice": None,
                  "stream": stream, "timeouts": {"firstToken": 60, "idle": 30, "total": 60}, **extra}
        posts_before = len(self.fake.completion_posts())
        notes_before = len(self.notifications)
        answer, _ = self.call("_hermes/v1/complete", params)
        return answer, self.fake.completion_posts()[posts_before:], self.notifications[notes_before:]

    def message_texts(self, notes):
        return [params["update"]["content"]["text"] for params in self.updates(notes, "agent_message_chunk")]

    def test_temperature_on_the_wire(self):
        self.assertEqual(len(TEMPERATURES), 9)
        self.start_catalog()
        for model, sent, expected in TEMPERATURES:
            with self.subTest(model=model, sent=sent):
                self.select(model)
                extra = {} if sent is None else {"temperature": sent}
                answer, posts, _ = self.complete_with(False, **extra)
                self.assertIn("result", answer)
                self.assertEqual(len(posts), 1)
                self.assertEqual(posts[0]["json"]["model"], model)
                self.assertEqual(posts[0]["json"].get("temperature", "absent"), expected)

    def test_reasoning_on_the_wire(self):
        self.assertEqual(len(WIRE), 7)
        self.assertEqual(sorted(WIRE), sorted(LEVELS))
        cases = [(model, word) for model in WIRE for word in WORDS]
        self.assertEqual(len(cases), 56)
        self.start_catalog()
        for model in WIRE:
            self.deadline = time.monotonic() + PROCESS_LIMIT
            self.select(model)
            for word in WORDS:
                with self.subTest(model=model, word=word):
                    extra = {} if word is None else {"reasoning": word}
                    answer, posts, _ = self.complete_with(False, **extra)
                    self.assertIn("result", answer)
                    self.assertEqual(len(posts), 1)
                    body = posts[0]["json"]
                    self.assertEqual(body["model"], model)
                    effort = body.get("reasoning_effort", "absent")
                    self.assertEqual(effort, WIRE[model][word])
                    self.assertIn(effort, LEVELS[model])
                    self.assertNotEqual(effort, "minimal")

    def test_stream_error_before_any_chunk(self):
        cases = [(RATE_LIMIT, backend_error(429, "Rate limit", "rate_limited", "1300")),
                 (NO_STATUS, backend_error(502, "Upstream failed", "server_error", "x"))]
        self.assertEqual(len(cases), 2)
        for error, expected in cases:
            with self.subTest(error=error["message"]):
                self.start_stream_error(0, error)
                answer, posts, notes = self.complete_with(True)
                self.assertEqual(answer.get("error"), expected)
                self.assertNotIn("result", answer)
                # Before any chunk Vibe retries within the contract config's 2 s retry budget; its jittered
                # backoff (0.5 s times 1.5 per retry, plus up to 1 s) leaves room for one or two retries.
                self.assertIn(len(posts), (2, 3))
                self.assertEqual(self.message_texts(notes), [])
                self.doCleanups()

    def test_stream_error_after_one_chunk(self):
        cases = [(OVERLOADED, backend_error(503, "Overloaded", "service_unavailable", None)),
                 (BAD, backend_error(400, "Bad", "invalid_request_error", None))]
        self.assertEqual(len(cases), 2)
        for error, expected in cases:
            with self.subTest(error=error["message"]):
                self.start_stream_error(1, error)
                answer, posts, notes = self.complete_with(True)
                self.assertEqual(answer.get("error"), expected)
                self.assertNotIn("result", answer)
                self.assertEqual(len(posts), 1)
                self.assertEqual(self.message_texts(notes), ["O"])
                self.doCleanups()


if __name__ == "__main__":
    unittest.main()
