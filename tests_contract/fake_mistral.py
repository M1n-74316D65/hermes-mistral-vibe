"""Local fake of the Mistral endpoints that Vibe 3.2.8 calls, for the contract tests only.

Standard library only. It listens on 127.0.0.1 with a port the system picks, answers per scenario, and records
every request (method, path, lower-cased headers, JSON body).
"""
import base64
import datetime
import email.policy
from email.parser import BytesParser
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BIND = ("127.0.0.1", 0)
SCENARIOS = ("text", "stream", "tool_call", "reasoning_tool_call", "429_once", "429_always", "drop", "slow", "http_error")
COMPLETIONS_PATH = "/v1/chat/completions"
SPEECH_PATH = "/v1/audio/speech"
VOICES_PATH = "/v1/audio/voices"
TRANSCRIPTIONS_PATH = "/v1/audio/transcriptions"
CONVERSATIONS_PATH = "/v1/conversations"
OCR_PATH = "/v1/ocr"
BILLING_SUBSCRIPTION_PATH = "/v1/billing/subscription"
BILLING_BUDGET_PATH = "/v1/billing/budget"
MANAGED_CONFIG_PATH = "/api/v1/code/managed-config"
DEFAULT_MODEL = "mistral-vibe-cli-latest"
FAKE_AUDIO_BYTES = b"OggS\x00\x02fake-opus-payload"
FAKE_STREAM_AUDIO_CHUNKS = (b"pcm-chunk-1", b"pcm-chunk-2")
DEFAULT_VOICES_RESPONSE = {
    "items": [
        {
            "id": "gb_jane_neutral",
            "name": "Jane (GB Neutral)",
            "created_at": "2026-01-01T00:00:00Z",
            "user_id": None,
            "type": "preset",
            "languages": ["en"],
            "gender": "female",
        },
        {
            "id": "fr_marie_neutral",
            "name": "Marie (FR Neutral)",
            "created_at": "2026-01-01T00:00:00Z",
            "user_id": None,
            "type": "preset",
            "languages": ["fr"],
            "gender": "female",
        },
    ],
    "total": 2,
    "page": 0,
    "page_size": 50,
    "total_pages": 1,
}
DEFAULT_TRANSCRIPT_TEXT = "Hello from voice"
DEFAULT_WEB_SEARCH_RESPONSE = {
    "outputs": [
        {"type": "tool.execution", "name": "web_search"},
        {
            "type": "message.output",
            "content": [
                {"type": "text", "text": "Synthesized answer"},
                {"type": "tool_reference", "title": "Example\u202e Title", "url": "https://example.test/article"},
            ],
        },
    ],
}
DEFAULT_OCR_RESPONSE = {
    "model": "mistral-ocr-latest",
    "pages": [
        {
            "index": 0,
            "markdown": "# Sample PDF\n\nExtracted text.",
            "images": [],
            "dimensions": {"dpi": 200, "height": 2200, "width": 1700},
            "header": "Header 1",
            "footer": "Footer 1",
        },
    ],
    "usage_info": {"pages_processed": 1, "doc_size_bytes": 42},
}
DEFAULT_SUBSCRIPTION_RESPONSE = {"plan_name": "Pro", "vibe_payg_enabled": False}
DEFAULT_BUDGET_RESPONSE = {
    "vibe_budget": {
        "usage_percentage": 42.5,
        "included": True,
        "reset_at": "2027-01-01T00:00:00Z",
        "payg_enabled": False,
        "windows": [
            {"name": "week", "usage_percentage": 18.0, "resets_at": "2026-12-28T00:00:00Z"},
        ],
    },
}
USAGE = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
STREAM_PARTS = ("Hel", "lo ", "world")
REASONING_TEXT = "Plan "
TOOL_ARGUMENTS = '{"path": "a.txt"}'
SLOW_ANSWER_DELAY = 2.0
SLOW_CHUNK_GAP = 3.0
RATE_LIMIT_BODY = {"object": "error", "message": "Requests rate limit exceeded", "type": "rate_limited",
                   "code": "1300"}
NOT_FOUND_BODY = {"detail": "Not Found"}
DROP_BODY_START = b'{"id": "fake-1", "object": "chat.'
DROP_CONTENT_LENGTH = 500
SIGN_IN_PATH = "/vibe/sign-in"
SIGN_IN_STATUS_PATH = "/vibe/sign-in/p1/status"
SIGN_IN_EXCHANGE_PATH = "/vibe/sign-in/p1/exchange"
SIGN_IN_OUTCOMES = ("completed", "denied", "expired")


def parse_multipart(content_type, body):
    """Parse multipart/form-data using stdlib email.parser (no cgi)."""
    fields = {}
    file_name = None
    file_bytes = None
    raw = (
        b"Content-Type: " + content_type.encode("latin-1")
        + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
    )
    msg = BytesParser(policy=email.policy.default).parsebytes(raw)
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            filename = part.get_filename()
            payload = part.get_payload(decode=True)
            if payload is None:
                raw_payload = part.get_payload()
                payload = raw_payload.encode("utf-8") if isinstance(raw_payload, str) else b""
            if filename is not None:
                file_name = filename
                file_bytes = payload
            elif name:
                fields[name] = payload.decode("utf-8", errors="replace")
    return {
        "fields": fields,
        "file_name": file_name,
        "file_size": len(file_bytes) if file_bytes is not None else 0,
        "file_bytes": file_bytes if file_bytes is not None else b"",
    }


def tool_call(index=None):
    call = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": TOOL_ARGUMENTS}}
    if index is not None:
        call["index"] = index
    return call


def completion(scenario, model, usage=USAGE, content=None):
    """The non-streamed chat.completion object of a scenario."""
    if scenario == "tool_call":
        message, finish = {"role": "assistant", "content": "", "tool_calls": [tool_call()]}, "tool_calls"
    elif scenario == "reasoning_tool_call":
        message, finish = {"role": "assistant",
                           "content": [{"type": "thinking", "thinking": [{"type": "text", "text": REASONING_TEXT}]}],
                           "tool_calls": [tool_call()]}, "tool_calls"
    elif scenario == "stream":
        message, finish = {"role": "assistant", "content": "".join(STREAM_PARTS)}, "stop"
    else:
        message, finish = {"role": "assistant", "content": "OK" if content is None else content}, "stop"
    return {"id": "fake-1", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage}


def chunk(model, delta, finish=None, usage=None):
    """One chat.completion.chunk object."""
    body = {"id": "fake-1", "object": "chat.completion.chunk", "created": 0, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return body


def stream_chunks(scenario, model, usage=USAGE, content=None):
    """The chunks of a streamed answer, in order; the last one carries finish_reason and usage."""
    if scenario == "tool_call":
        return [chunk(model, {"tool_calls": [tool_call(0)]}), chunk(model, {}, "tool_calls", usage)]
    if scenario == "reasoning_tool_call":
        return [chunk(model, {"content": [{"type": "thinking", "thinking": [{"type": "text", "text": REASONING_TEXT}]}]}),
                chunk(model, {"tool_calls": [tool_call(0)]}),
                chunk(model, {}, "tool_calls", usage)]
    if scenario == "stream":
        parts = [chunk(model, {"content": part}) for part in STREAM_PARTS[:-1]]
        return parts + [chunk(model, {"content": STREAM_PARTS[-1]}, "stop", usage)]
    if content is not None:
        return [chunk(model, {"content": content}, "stop", usage)]
    return [chunk(model, {"content": "O"}), chunk(model, {"content": "K"}, "stop", usage)]


def sse(event):
    return ("data: " + json.dumps(event) + "\n\n").encode("utf-8")


class FakeMistral:
    """A running fake server; call stop() when done (tests register it with addCleanup)."""

    def __init__(self, scenario, error_status=None, error_body=None, error_times=None, sign_in=None, sign_in_key=None,
                 usage=None, audio_bytes=None, transcript_text=None, web_search_response=None, ocr_response=None,
                 subscription_response=None, budget_response=None, budget_status=None):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario!r}")
        if sign_in not in (None, *SIGN_IN_OUTCOMES):
            raise ValueError(f"unknown sign_in: {sign_in!r}")
        self.scenario = scenario
        self.error_status = error_status
        self.error_body = error_body
        self.error_times = error_times
        self.sign_in = sign_in
        self.sign_in_key = sign_in_key
        self.usage = usage
        self.audio_bytes = FAKE_AUDIO_BYTES if audio_bytes is None else audio_bytes
        self.transcript_text = DEFAULT_TRANSCRIPT_TEXT if transcript_text is None else transcript_text
        self.web_search_response = (
            DEFAULT_WEB_SEARCH_RESPONSE if web_search_response is None else web_search_response
        )
        self.ocr_response = DEFAULT_OCR_RESPONSE if ocr_response is None else ocr_response
        self.subscription_response = (
            DEFAULT_SUBSCRIPTION_RESPONSE if subscription_response is None else subscription_response
        )
        self.budget_response = DEFAULT_BUDGET_RESPONSE if budget_response is None else budget_response
        self.budget_status = budget_status
        self.sign_in_polls = 0
        self.requests = []
        self.completions = 0
        self.audio_calls = 0
        self.extras_calls = 0
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.server = ThreadingHTTPServer(BIND, make_handler(self))
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                                       daemon=True)
        self.thread.start()

    def stop(self):
        """Wake every waiting answer, stop serving and close the listening socket."""
        self.stopping.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def record(self, method, path, headers, body):
        lower_headers = {name.lower(): value for name, value in headers.items()}
        content_type = lower_headers.get("content-type", "")
        entry = {"method": method, "path": path, "headers": lower_headers, "json": None}
        data = None
        if content_type.lower().startswith("multipart/form-data"):
            entry["multipart"] = parse_multipart(content_type, body)
        else:
            try:
                data = json.loads(body) if body else None
            except ValueError:
                data = None
            entry["json"] = data
        with self.lock:
            self.requests.append(entry)
        return entry["multipart"] if "multipart" in entry else data

    def answer_usage(self):
        """The usage of every answer: the `usage` dict given to the fake, else USAGE."""
        return self.usage if isinstance(self.usage, dict) else USAGE

    def next_completion(self):
        with self.lock:
            self.completions += 1
            return self.completions

    def next_audio_call(self):
        with self.lock:
            self.audio_calls += 1
            return self.audio_calls

    def next_extras_call(self):
        with self.lock:
            self.extras_calls += 1
            return self.extras_calls

    def snapshot(self):
        """A copy of the requests recorded so far."""
        with self.lock:
            return [dict(entry) for entry in self.requests]

    def completion_posts(self):
        return [entry for entry in self.snapshot()
                if entry["method"] == "POST" and entry["path"] == COMPLETIONS_PATH]

    def speech_posts(self):
        return [entry for entry in self.snapshot()
                if entry["method"] == "POST" and entry["path"] == SPEECH_PATH]

    def voices_gets(self):
        return [entry for entry in self.snapshot()
                if entry["method"] == "GET" and entry["path"].split("?", 1)[0] == VOICES_PATH]

    def transcription_posts(self):
        return [entry for entry in self.snapshot()
                if entry["method"] == "POST" and entry["path"] == TRANSCRIPTIONS_PATH]

    def conversations_posts(self):
        return [entry for entry in self.snapshot()
                if entry["method"] == "POST" and entry["path"] == CONVERSATIONS_PATH]

    def ocr_posts(self):
        return [entry for entry in self.snapshot()
                if entry["method"] == "POST" and entry["path"] == OCR_PATH]

    def billing_gets(self):
        return [entry for entry in self.snapshot()
                if entry["method"] == "GET"
                and entry["path"].split("?", 1)[0] in (BILLING_SUBSCRIPTION_PATH, BILLING_BUDGET_PATH)]

    def sign_in_start(self):
        """The body of POST /vibe/sign-in: attempt p1, its URLs on this fake, an expiry 10 minutes from now."""
        expires = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=10)
        return {"process_id": "p1", "sign_in_url": f"{self.base_url}/vibe/sign-in/p1?challenge=abc",
                "poll_url": f"{self.base_url}{SIGN_IN_STATUS_PATH}",
                "expires_at": expires.isoformat().replace("+00:00", "Z")}

    def next_sign_in_poll(self):
        with self.lock:
            self.sign_in_polls += 1
            return self.sign_in_polls


def make_handler(fake):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 10

        def log_message(self, format, *args):
            pass

        def maybe_fail_extras(self, number):
            if fake.scenario == "http_error" and (fake.error_times is None or number <= fake.error_times):
                self.send_json(fake.error_status, fake.error_body)
                return True
            if fake.scenario == "429_always" or (fake.scenario == "429_once" and number == 1):
                self.send_json(429, RATE_LIMIT_BODY)
                return True
            if fake.scenario == "drop":
                self.drop(False, DEFAULT_MODEL)
                return True
            return False

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            fake.record("GET", self.path, self.headers, b"")
            if fake.sign_in is not None and path == SIGN_IN_STATUS_PATH:
                self.send_sign_in_status()
                return
            if path == VOICES_PATH:
                self.send_json(200, DEFAULT_VOICES_RESPONSE)
                return
            if path == BILLING_SUBSCRIPTION_PATH:
                number = fake.next_extras_call()
                if self.maybe_fail_extras(number):
                    return
                self.send_json(200, fake.subscription_response)
                return
            if path == BILLING_BUDGET_PATH:
                number = fake.next_extras_call()
                if self.maybe_fail_extras(number):
                    return
                if fake.budget_status is not None:
                    self.send_json(fake.budget_status, {"detail": "Forbidden"})
                    return
                self.send_json(200, fake.budget_response)
                return
            self.send_json(404, NOT_FOUND_BODY)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            request = fake.record("POST", self.path, self.headers, body)
            if fake.sign_in is not None and self.path == SIGN_IN_PATH:
                self.send_json(200, fake.sign_in_start())
                return
            if fake.sign_in is not None and self.path == SIGN_IN_EXCHANGE_PATH:
                self.send_json(200, {"api_key": fake.sign_in_key})
                return
            if self.path == CONVERSATIONS_PATH:
                number = fake.next_extras_call()
                if not self.maybe_fail_extras(number):
                    self.send_json(200, fake.web_search_response)
                return
            if self.path == OCR_PATH:
                number = fake.next_extras_call()
                if not self.maybe_fail_extras(number):
                    self.send_json(200, fake.ocr_response)
                return
            if self.path == SPEECH_PATH:
                number = fake.next_audio_call()
                if fake.scenario == "http_error" and (fake.error_times is None or number <= fake.error_times):
                    self.send_json(fake.error_status, fake.error_body)
                elif fake.scenario == "429_always" or (fake.scenario == "429_once" and number == 1):
                    self.send_json(429, RATE_LIMIT_BODY)
                elif fake.scenario == "drop":
                    self.drop(False, DEFAULT_MODEL)
                elif isinstance(request, dict) and request.get("stream") is True:
                    self.send_speech_stream()
                else:
                    self.send_json(200, {"audio_data": base64.b64encode(fake.audio_bytes).decode("ascii")})
                return
            if self.path == TRANSCRIPTIONS_PATH:
                number = fake.next_audio_call()
                if fake.scenario == "http_error" and (fake.error_times is None or number <= fake.error_times):
                    self.send_json(fake.error_status, fake.error_body)
                elif fake.scenario == "429_always" or (fake.scenario == "429_once" and number == 1):
                    self.send_json(429, RATE_LIMIT_BODY)
                elif fake.scenario == "drop":
                    self.drop(False, DEFAULT_MODEL)
                else:
                    fields = request.get("fields") if isinstance(request, dict) else {}
                    fields = fields if isinstance(fields, dict) else {}
                    self.send_json(200, {
                        "model": fields.get("model") or "voxtral-mini-latest",
                        "text": fake.transcript_text,
                        "usage": {"prompt_audio_seconds": 2, "prompt_tokens": 0, "total_tokens": 4},
                        "language": fields.get("language"),
                    })
                return
            if self.path != COMPLETIONS_PATH:
                self.send_json(404, NOT_FOUND_BODY)
                return
            number = fake.next_completion()
            if fake.scenario == "http_error" and (fake.error_times is None or number <= fake.error_times):
                self.send_json(fake.error_status, fake.error_body)
                return
            request = request if isinstance(request, dict) else {}
            stream = request.get("stream") is True
            model = request.get("model") or DEFAULT_MODEL
            scenario = fake.scenario
            resp_fmt = request.get("response_format")
            content = None
            if (scenario == "text" and isinstance(resp_fmt, dict)
                    and resp_fmt.get("type") in ("json_object", "json_schema")):
                content = '{"ok": true}'
            if scenario == "429_always" or (scenario == "429_once" and number == 1):
                self.send_json(429, RATE_LIMIT_BODY)
            elif scenario == "drop":
                self.drop(stream, model)
            elif stream:
                if content is None:
                    self.send_stream(scenario, model)
                else:
                    self.send_stream(scenario, model, content=content)
            elif scenario == "slow" and fake.stopping.wait(SLOW_ANSWER_DELAY):
                return
            else:
                if content is None:
                    payload = completion(scenario, model, fake.answer_usage())
                else:
                    payload = completion(scenario, model, fake.answer_usage(), content=content)
                self.send_json(200, payload)

        def send_json(self, status, payload):
            data = json.dumps(payload).encode("utf-8")
            self.close_connection = True
            try:
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.send_header("connection", "close")
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()
            except OSError:
                pass

        def send_sign_in_status(self):
            """Pending at the first poll, then the outcome of fake.sign_in."""
            if fake.next_sign_in_poll() == 1:
                self.send_json(200, {"status": "pending"})
            elif fake.sign_in == "completed":
                self.send_json(200, {"status": "completed", "exchange_token": "xtok"})
            elif fake.sign_in == "denied":
                self.send_json(200, {"status": "denied", "message": "nope"})
            else:
                self.send_json(410, {"detail": "gone"})

        def start_stream(self):
            self.close_connection = True
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("cache-control", "no-cache")
            self.send_header("transfer-encoding", "chunked")
            self.send_header("connection", "close")
            self.end_headers()

        def write_chunk(self, data):
            """Write one HTTP chunk; False when the client is gone."""
            try:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
            except OSError:
                return False
            return True

        def send_stream(self, scenario, model, content=None):
            try:
                self.start_stream()
            except OSError:
                return
            for index, event in enumerate(stream_chunks(scenario, model, fake.answer_usage(), content=content)):
                if index and scenario == "slow" and fake.stopping.wait(SLOW_CHUNK_GAP):
                    return
                if not self.write_chunk(sse(event)):
                    return
            if self.write_chunk(b"data: [DONE]\n\n"):
                self.write_chunk(b"")

        def send_speech_stream(self):
            """Emit SpeechStreamEvents SSE frames (mistralai's EventStreamAsync uses sentinel=None)."""
            try:
                self.start_stream()
            except OSError:
                return
            for raw_chunk in FAKE_STREAM_AUDIO_CHUNKS:
                event = {
                    "type": "speech.audio.delta",
                    "audio_data": base64.b64encode(raw_chunk).decode("ascii"),
                }
                frame = f"event: speech.audio.delta\ndata: {json.dumps(event)}\n\n".encode("utf-8")
                if not self.write_chunk(frame):
                    return
            done = {
                "type": "speech.audio.done",
                "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
            }
            if self.write_chunk(f"event: speech.audio.done\ndata: {json.dumps(done)}\n\n".encode("utf-8")):
                self.write_chunk(b"")

        def drop(self, stream, model):
            """Headers and one chunk (or the start of the body), then the socket closes."""
            self.close_connection = True
            try:
                if stream:
                    self.start_stream()
                    self.write_chunk(sse(chunk(model, {"content": "O"})))
                else:
                    self.send_response(200)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(DROP_CONTENT_LENGTH))
                    self.send_header("connection", "close")
                    self.end_headers()
                    self.wfile.write(DROP_BODY_START)
                    self.wfile.flush()
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    return Handler
