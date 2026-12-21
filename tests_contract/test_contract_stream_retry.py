"""r11 fix round 1 (Codex pass 1): a streamed attempt that fails after Hermes got text is not replayed (real Vibe 3.2.7)."""
import unittest

import fake_mistral
from test_contract_wire import VibeContractCase

NETWORK = {"status": None, "message": "Network error", "type": None, "code": None}


class ContractStreamRetryTest(VibeContractCase):
    """The first completion POST of each fake fails as self.first says; every later one answers as the scenario."""

    def setUp(self):
        self.first = "drop"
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
                        if test.first == "drop":
                            self.drop(request.get("stream") is True,
                                      request.get("model") or fake_mistral.DEFAULT_MODEL)
                        else:
                            # "silent": the connection closes before any status line.
                            self.close_connection = True
                        return
                    super().do_POST()

            return Handler

        fake_mistral.make_handler = make_handler
        self.addCleanup(setattr, fake_mistral, "make_handler", original)

    def texts(self, notes):
        return [params["update"]["content"]["text"] for params in self.updates(notes, "agent_message_chunk")]

    def test_stream_text_then_drop_is_not_replayed(self):
        self.open_session("text")
        answer, seconds, notes = self.complete(True)
        self.assertNotIn("result", answer)
        self.assertEqual(answer["error"]["code"], -32603)
        self.assertEqual(answer["error"]["message"], "Internal error")
        self.assertEqual(answer["error"]["data"], {"details": "Network error", "backend": NETWORK})
        self.assertEqual(self.texts(notes), ["O"])
        self.assertEqual(len(self.fake.completion_posts()), 1)
        self.assertLess(seconds, 20)
        answer, _, notes = self.complete(True)
        self.assertEqual(answer["result"]["message"], {"content": "OK"})
        self.assertEqual(self.texts(notes), ["O", "K"])
        self.assertEqual(len(self.fake.completion_posts()), 2)

    def test_stream_failure_before_text_is_retried(self):
        self.first = "silent"
        self.open_session("text")
        answer, seconds, notes = self.complete(True)
        self.assertEqual(answer["result"]["message"], {"content": "OK"})
        self.assertEqual(self.texts(notes), ["O", "K"])
        self.assertEqual(len(self.fake.completion_posts()), 2)
        self.assertLess(seconds, 20)

    def test_non_stream_drop_is_retried(self):
        self.open_session("text")
        answer, seconds, notes = self.complete(False)
        self.assertEqual(answer["result"]["message"], {"content": "OK"})
        self.assertEqual(self.texts(notes), [])
        self.assertEqual(len(self.fake.completion_posts()), 2)
        self.assertLess(seconds, 20)


if __name__ == "__main__":
    unittest.main()
