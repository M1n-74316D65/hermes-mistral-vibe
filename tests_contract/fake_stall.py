"""r13a: a fake of Mistral whose streamed completions stall, for the contract tests of brief
E1 (tests_contract/test_contract_stall.py).

Standard library only, on 127.0.0.1, built on fake_mistral.FakeMistral, which is not changed: the parent's
server thread serves every request, and the parent's stop() sets stopping, which ends every held answer at
once. Only the streamed completion answer changes: it stalls, silently or after one chunk.
"""
import fake_mistral

STALLS = ("silent", "one_then_silent")
HOLD = 30.0


class StallFake(fake_mistral.FakeMistral):
    """A FakeMistral whose streamed completions stall instead of finishing.

    `stall` is one of STALLS: "silent" sends the stream headers and no body byte, "one_then_silent" sends
    one chunk ("O") and then nothing. No [DONE], no terminating chunk: the answer is held until stop()
    sets stopping, at most HOLD seconds.
    """

    def __init__(self, stall, **kwargs):
        if stall not in STALLS:
            raise ValueError(f"unknown stall: {stall!r}")
        super().__init__("stream", **kwargs)
        self.stall = stall
        fake = self

        class StallHandler(self.server.RequestHandlerClass):
            def send_stream(self, scenario, model):
                try:
                    self.start_stream()
                except OSError:
                    return
                if fake.stall == "one_then_silent":
                    if not self.write_chunk(fake_mistral.sse(fake_mistral.chunk(
                            model, {"content": "O"}))):
                        return
                fake.stopping.wait(HOLD)
                return

        self.server.RequestHandlerClass = StallHandler
