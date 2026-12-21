"""r11 decision 5 (Codex pass 4): after a reasoning or tool-call delta, a dropped stream is not replayed (real Vibe)."""
import socket
import unittest

import fake_mistral
from test_contract_wire import VibeContractCase

NETWORK = {"status": None, "message": "Network error", "type": None, "code": None}
REASONING_DELTA = {"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "r"}]}]}
TOOL_CALL_DELTA = {"tool_calls": [fake_mistral.tool_call(0)]}
# A short first-token window (N10 bound: min(the config's 2 s, 30 - 10)) and an idle window far longer than the bound.
TIMEOUTS = {"firstToken": 30, "idle": 10, "total": 60}


class ContractDeltaRetryTest(VibeContractCase):
    """The first completion POST of each fake streams self.first_delta in one chunk, then the socket closes."""

    def setUp(self):
        self.first_delta = REASONING_DELTA
        original = fake_mistral.make_handler
        test = self

        def make_handler(fake):
            base = original(fake)

            class Handler(base):
                def do_POST(self):
                    if self.path == fake_mistral.COMPLETIONS_PATH and fake.completions == 0:
                        body = self.rfile.read(int(self.headers.get("content-length") or 0))
                        request = fake.record("POST", self.path, self.headers, body)
                        fake.next_completion()
                        request = request if isinstance(request, dict) else {}
                        model = request.get("model") or fake_mistral.DEFAULT_MODEL
                        self.close_connection = True
                        try:
                            self.start_stream()
                            self.write_chunk(fake_mistral.sse(fake_mistral.chunk(model, test.first_delta)))
                            self.connection.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        return
                    super().do_POST()

            return Handler

        fake_mistral.make_handler = make_handler
        self.addCleanup(setattr, fake_mistral, "make_handler", original)

    def texts(self, notes, kind):
        return [params["update"]["content"]["text"] for params in self.updates(notes, kind)]

    def check_stopped(self, thoughts):
        self.open_session("429_always")
        answer, seconds, notes = self.complete(True, timeouts=TIMEOUTS)
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"]["code"], -32603)
        self.assertEqual(answer["error"]["message"], "Internal error")
        self.assertEqual(answer["error"]["data"], {"details": "Network error", "backend": NETWORK})
        self.assertEqual(self.texts(notes, "agent_thought_chunk"), thoughts)
        self.assertEqual(self.texts(notes, "agent_message_chunk"), [])
        self.assertEqual(len(self.fake.completion_posts()), 1)
        self.assertLess(seconds, TIMEOUTS["idle"] / 2)

    def test_reasoning_then_drop_is_not_replayed(self):
        self.first_delta = REASONING_DELTA
        self.check_stopped(["r"])

    def test_tool_call_then_drop_is_not_replayed(self):
        self.first_delta = TOOL_CALL_DELTA
        self.check_stopped(["inference in progress"])


if __name__ == "__main__":
    unittest.main()
