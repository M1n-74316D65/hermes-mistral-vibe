"""r5: error data on the ACP wire, real launcher and Vibe 3.2.7 against the fake (brief criteria 3, 4 and 11)."""
import http.client
import json
import unittest

import fake_mistral
from test_contract_wire import VibeContractCase

KEY = "KEYMARK-not-a-real-provider-key"
TIMEOUT_TEXT = "Mistral Vibe sent no completion progress for 1 seconds"
BODIES = {
    401: {"detail": "Unauthorized"},
    402: {"object": "error", "message": "API budget exhausted", "type": "billing_api_budget_exhausted", "code": "2303"},
    422: {"object": "error", "message": "Unprocessable", "type": "invalid_request_error"},
    500: {"object": "error", "message": "Internal server error", "type": "internal_error"},
}
# The backend dicts measured on the wire with the reference (brief, sources/p7-reference-wire.json).
BACKENDS = {
    401: {"status": 401, "message": "Unauthorized", "type": None, "code": None},
    402: {"status": 402, "message": "API budget exhausted", "type": "billing_api_budget_exhausted", "code": "2303"},
    422: {"status": 422, "message": "Unprocessable", "type": "invalid_request_error", "code": None},
    429: {"status": 429, "message": "Requests rate limit exceeded", "type": "rate_limited", "code": "1300"},
    500: {"status": 500, "message": "Internal server error", "type": "internal_error", "code": None},
}
NETWORK = {"status": None, "message": "Network error", "type": None, "code": None}


class ContractErrorsTest(VibeContractCase):
    """Error answers on the ACP wire carry the backend dict (criteria 3 and 4) and the timeout bound."""

    def backend_details(self, answer, backend):
        """Check an internal-error answer that carries `backend`; return its details text."""
        self.assertNotIn("result", answer)
        error = answer["error"]
        self.assertEqual(error["code"], -32603)
        self.assertEqual(error["message"], "Internal error")
        self.assertEqual(sorted(error["data"]), ["backend", "details"])
        self.assertEqual(error["data"]["backend"], backend)
        self.assertNotIn(KEY, json.dumps(error))
        return error["data"]["details"]

    def new_session(self):
        """A new ACP session in the same Vibe process; later complete() calls use it."""
        answer, _ = self.call("session/new", {"cwd": str(self.cwd), "mcpServers": []})
        self.session_id = (answer.get("result") or {}).get("sessionId")
        self.assertIsInstance(self.session_id, str)

    def test_http_errors_carry_backend_data(self):
        self.open_session("http_error")
        cases = [(status, stream) for status in (401, 402, 422, 500) for stream in (False, True)]
        self.assertEqual(len(cases), 8)
        for status, stream in cases:
            self.fake.error_status = status
            self.fake.error_body = BODIES[status]
            # A 401 makes every later resolve() of its session fail (static key, F4): one session per case.
            self.new_session()
            with self.subTest(status=status, stream=stream):
                answer, seconds, _ = self.complete(stream)
                details = self.backend_details(answer, BACKENDS[status])
                self.assertLess(seconds, 20)
                self.assertEqual(details, "Mistral API error")
        posts = self.fake.completion_posts()
        self.assertGreater(len(posts), 0)

    def test_429_always_carries_backend_data(self):
        self.open_session("429_always")
        for stream in (False, True):
            with self.subTest(stream=stream):
                answer, seconds, _ = self.complete(stream)
                details = self.backend_details(answer, BACKENDS[429])
                self.assertEqual(details, "Mistral API error")
                self.assertLess(seconds, 20)
        self.assertGreater(len(self.fake.completion_posts()), 0)

    def test_drop_carries_network_backend(self):
        self.open_session("drop")
        for stream in (True, False):
            with self.subTest(stream=stream):
                answer, seconds, _ = self.complete(stream)
                details = self.backend_details(answer, NETWORK)
                self.assertEqual(details, "Network error")
                self.assertLess(seconds, 20)
        self.assertGreater(len(self.fake.completion_posts()), 0)

    def test_timeouts_carry_their_bound(self):
        self.open_session("slow")
        answer, _, _ = self.complete(False, timeouts={"firstToken": 1, "idle": 1, "total": 1})
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"], {"code": -32602, "message": TIMEOUT_TEXT,
                                           "data": {"timeout": "total", "seconds": 1.0}})
        answer, _, _ = self.complete(True, timeouts={"firstToken": 2, "idle": 1, "total": 10})
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"], {"code": -32602, "message": TIMEOUT_TEXT,
                                           "data": {"timeout": "idle", "seconds": 1.0}})


class FakeHttpErrorTest(unittest.TestCase):
    """The http_error scenario of the fake alone, over http.client, with no Vibe process (criterion 11)."""

    def serve(self, scenario, **options):
        fake = fake_mistral.FakeMistral(scenario, **options)
        self.addCleanup(fake.stop)
        return fake

    def post(self, fake, body):
        connection = http.client.HTTPConnection("127.0.0.1", fake.port, timeout=10)
        self.addCleanup(connection.close)
        connection.request("POST", fake_mistral.COMPLETIONS_PATH, body=json.dumps(body),
                           headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
        return connection.getresponse()

    def test_http_error_scenario(self):
        with self.subTest(part="scenario registered, defaults None"):
            self.assertIn("http_error", fake_mistral.SCENARIOS)
            fake = self.serve("text")
            self.assertIsNone(fake.error_status)
            self.assertIsNone(fake.error_body)
            self.assertIsNone(fake.error_times)
        with self.subTest(part="error answered every time"):
            fake = self.serve("http_error", error_status=503, error_body={"detail": "Service unavailable"})
            for _ in range(3):
                response = self.post(fake, {"model": "m", "stream": False, "messages": []})
                self.assertEqual(response.status, 503)
                self.assertEqual(response.getheader("content-type"), "application/json")
                self.assertEqual(json.loads(response.read()), {"detail": "Service unavailable"})
            posts = fake.completion_posts()
            self.assertGreater(len(posts), 0)
            self.assertEqual(len(posts), 3)
            self.assertEqual(fake.error_status, 503)
            self.assertIsNone(fake.error_times)
        with self.subTest(part="error once, then text answers"):
            fake = self.serve("http_error", error_status=429, error_body=fake_mistral.RATE_LIMIT_BODY,
                              error_times=1)
            response = self.post(fake, {"model": "m", "stream": False, "messages": []})
            self.assertEqual(response.status, 429)
            self.assertEqual(json.loads(response.read()), fake_mistral.RATE_LIMIT_BODY)
            response = self.post(fake, {"model": "m", "stream": False, "messages": []})
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["choices"][0]["message"]["content"], "OK")
            response = self.post(fake, {"model": "m", "stream": True, "messages": []})
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("content-type"), "text/event-stream")
            events = response.read().decode("utf-8").split("\n\n")
            self.assertEqual(events[-2:], ["data: [DONE]", ""])
            chunks = [json.loads(event[len("data: "):]) for event in events[:-2]]
            contents = [item["choices"][0]["delta"]["content"] for item in chunks]
            self.assertEqual(contents, ["O", "K"])
        with self.subTest(part="error twice, then text"):
            fake = self.serve("http_error", error_status=500, error_body={"detail": "x"}, error_times=2)
            statuses = []
            for _ in range(3):
                response = self.post(fake, {"model": "m", "stream": False, "messages": []})
                response.read()
                statuses.append(response.status)
            self.assertEqual(statuses, [500, 500, 200])


if __name__ == "__main__":
    unittest.main()
