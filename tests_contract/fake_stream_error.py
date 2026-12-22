"""r13b: a fake of Mistral whose streamed completions report an error inside a started stream, for the contract
tests of brief B3 (tests_contract/test_contract_sampling_stream_errors.py).

Standard library only, on 127.0.0.1, built on fake_mistral.FakeMistral, which is not changed: every other request
is the parent's. A streamed completion sends `chunks` text chunks ("O"), then one error event
`data: {"error": <error>}`, then the terminating empty chunk; no [DONE].
"""
import fake_mistral


class StreamErrorFake(fake_mistral.FakeMistral):
    """A FakeMistral whose streamed completions end with an error event after `chunks` text chunks."""

    def __init__(self, chunks, error, **kwargs):
        if not isinstance(chunks, int) or isinstance(chunks, bool) or chunks < 0:
            raise ValueError(f"chunks must be an int of 0 or more: {chunks!r}")
        if not isinstance(error, dict):
            raise ValueError("error must be a dict")
        super().__init__("stream", **kwargs)
        self.chunks = chunks
        self.error = dict(error)
        fake = self

        class StreamErrorHandler(self.server.RequestHandlerClass):
            def send_stream(self, scenario, model):
                try:
                    self.start_stream()
                except OSError:
                    return
                for _ in range(fake.chunks):
                    if not self.write_chunk(fake_mistral.sse(fake_mistral.chunk(model, {"content": "O"}))):
                        return
                if self.write_chunk(fake_mistral.sse({"error": fake.error})):
                    self.write_chunk(b"")

        self.server.RequestHandlerClass = StreamErrorHandler
