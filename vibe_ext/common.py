"""Shared constants, validation/sanitization helpers, and internal sentinels for vibe_ext."""
import base64
import binascii
import json
import math
import re
import unicodedata
from urllib.parse import urlsplit, urlunsplit
from weakref import WeakValueDictionary

METHOD = "hermes/v1/complete"
MODELS_METHOD = "hermes/v1/models"
TTS_METHOD = "hermes/v1/tts"
STT_METHOD = "hermes/v1/stt"
VOICES_METHOD = "hermes/v1/voices"
STT_STREAM_START_METHOD = "hermes/v1/stt_stream_start"
STT_STREAM_CHUNK_METHOD = "hermes/v1/stt_stream_chunk"
STT_STREAM_END_METHOD = "hermes/v1/stt_stream_end"
WEB_SEARCH_METHOD = "hermes/v1/web_search"
WEB_FETCH_METHOD = "hermes/v1/web_fetch"
OCR_METHOD = "hermes/v1/ocr"
STATUS_METHOD = "hermes/v1/status"

VALID_TTS_FORMATS = frozenset({"mp3", "wav", "opus", "flac", "pcm"})
MAX_TTS_TEXT_CHARS = 10_000
MAX_STT_AUDIO_BYTES = 25 * 1024 * 1024
MAX_STT_AUDIO_B64_BYTES = 34 * 1024 * 1024
DEFAULT_TTS_MODEL = "voxtral-mini-tts-latest"
DEFAULT_TTS_VOICE = "gb_jane_neutral"
DEFAULT_STT_MODEL = "voxtral-mini-latest"
DEFAULT_REALTIME_STT_MODEL = "voxtral-mini-transcribe-realtime-2602"
DEFAULT_AUDIO_TIMEOUT = 120.0
DEFAULT_VOICES_TIMEOUT = 15.0
DEFAULT_STT_STREAM_TIMEOUT = 120.0
MAX_STT_STREAM_QUEUE = 256
_EMPTY_RECORDING_MARKER = "before sending any audio bytes"
DEFAULT_MISTRAL_SERVER_URL = "https://api.mistral.ai"

DEFAULT_WEB_SEARCH_MODEL = "mistral-medium-latest"
MAX_WEB_SEARCH_QUERY_CHARS = 2_000
MAX_WEB_SEARCH_LIMIT = 20
DEFAULT_WEB_SEARCH_LIMIT = 5
MAX_WEB_FETCH_URLS = 10
DEFAULT_WEB_FETCH_MAX_CHARS = 100_000
MAX_WEB_FETCH_MAX_CHARS = 500_000
DEFAULT_WEB_FETCH_TIMEOUT = 30.0
DEFAULT_OCR_MODEL = "mistral-ocr-latest"
MAX_OCR_DOCUMENT_BYTES = 25 * 1024 * 1024
MAX_OCR_DOCUMENT_B64_BYTES = 34 * 1024 * 1024
ALLOWED_OCR_DOC_MIMES = frozenset({"application/pdf"})
VALID_OCR_TABLE_FORMATS = frozenset({"markdown", "html"})
DEFAULT_STATUS_TIMEOUT = 15.0

DEFAULT_TIMEOUTS = (120.0, 35.0, 120.0)
_AFFINITY = re.compile(r"[0-9a-f]{64}")
ALLOWED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
MAX_IMAGE_B64_BYTES = 20 * 1024 * 1024
_DATA_IMAGE_RE = re.compile(r"^data:([a-z0-9.+-]+/[a-z0-9.+-]+);base64,(.+)\Z", re.IGNORECASE | re.DOTALL)
_ASCII_WS = str.maketrans("", "", " \t\r\n")
_AUDIO_ID_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,80}\Z")
_AUDIO_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}\Z")
_AUDIO_LANG_RE = re.compile(r"^[A-Za-z0-9_-]{2,16}\Z")
_ASR_PREFIX_RE = re.compile(r"^language\s+\S+\s+<asr_text>\s*", re.IGNORECASE)
_VERSION_PATH_RE = re.compile(r"/v\d+(?:/.*)?\Z", re.IGNORECASE)
_OCR_PAGES_STR_RE = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*\Z")
_OCR_MIME_DEFAULT_NAMES = {
    "application/pdf": "document.pdf",
    "image/png": "document.png",
    "image/jpeg": "document.jpg",
    "image/webp": "document.webp",
    "image/gif": "document.gif",
}
_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")
_WS_OR_CTRL_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_NUMERIC_IPV4_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]+|[0-9]+)\Z")
# r13b B10: the reasoning word Hermes sends -> the per-call route copy's request_thinking. Every value is a word
# Vibe 3.2.8 fits to a level the model offers (`lowest`: off where the model can stop, else its lowest level).
REQUEST_THINKING = {"none": "lowest", "minimal": "low", "low": "low", "medium": "medium", "high": "high",
                    "xhigh": "xhigh", "max": "max"}

# session id -> UnifiedHarnessBackendAdapter, filled by the __init__ wrapper install() adds (hook F).
_ADAPTERS = WeakValueDictionary()


class _AuthRequired(Exception):
    """Carries a ProviderAuthRequired (a frozen dataclass, not an exception) to the N7 boundary.

    The dataclass itself can neither be raised nor caught; this wrapper can. Its args stay empty
    so no text of the carried object reaches an answer or a traceback (F7).
    """

    def __init__(self, required):
        super().__init__()
        self.required = required


class _Unauthorized401(Exception):
    """Internal sentinel for HTTP 401 replay decisions; carries no response body or headers."""


class _StreamRestart(Exception):
    """Raised by the retry observer: the harness would retry a stream this call already got a delta of.

    It is raised inside the harness's `except` block for the failed attempt, so its `__context__` is that
    failure; the call answers that failure (N7), never this class. Its args stay empty.
    """


def _attr(obj, name, invalid_exc, runtime_error):
    """Read an attribute of Vibe's runtime objects; a missing one is an invalid request, never AttributeError."""
    try:
        return getattr(obj, name)
    except AttributeError:
        raise invalid_exc(runtime_error) from None


def _is_numeric_host_literal(host):
    """Return True for decimal/octal/hex IPv4 host literals (1 to 4 numeric labels)."""
    if not isinstance(host, str):
        return False
    labels = host.rstrip(".").split(".")
    return 1 <= len(labels) <= 4 and all(_NUMERIC_IPV4_LABEL_RE.fullmatch(label) for label in labels)


def file_result_for_model(raw):
    """Re-encode the read_file display gutter as range metadata, not file text."""
    if not isinstance(raw, str):
        return raw
    try:
        result = json.loads(raw)
    except ValueError:
        return raw
    if (not isinstance(result, dict) or result.get("error") or result.get("success") is False
            or type(result.get("total_lines")) is not int or not isinstance(result.get("content"), str)
            or "first_content_line" in result):
        return raw
    parsed = [line.partition("|") for line in result["content"].split("\n")]
    prefix = parsed[0][0]
    if not prefix.isascii() or not prefix.isdecimal() or len(prefix) > 12:
        return raw
    start = int(prefix)
    if start < 1 or any(number != str(i) or not sep for i, (number, sep, _) in enumerate(parsed, start)):
        return raw
    # This is only the provider's projection. Hermes retains the original
    # numbered result, pagination, truncation markers and all other fields.
    result["content"] = "\n".join(text for _, _, text in parsed)
    result["first_content_line"] = start
    return json.dumps(result, ensure_ascii=False)


def parse_image_url(part):
    """Validate and normalize an image_url content part holding a base64 data URI.

    Never echoes raw URLs, image bytes, or base64 data in exceptions.
    """
    if not isinstance(part, dict) or part.get("type") != "image_url":
        raise ValueError("Invalid image content part")
    image_url = part.get("image_url")
    if not isinstance(image_url, dict):
        raise ValueError("Invalid image content part")
    url = image_url.get("url")
    if not isinstance(url, str):
        raise ValueError("Invalid image content part")
    match = _DATA_IMAGE_RE.fullmatch(url)
    if match is None:
        raise ValueError("Only base64 data:image/... URLs are supported")
    mime = match.group(1).lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime not in ALLOWED_IMAGE_MIMES:
        raise ValueError("Unsupported image media type")
    raw_b64 = match.group(2)
    if len(raw_b64) > MAX_IMAGE_B64_BYTES:
        raise ValueError("Image data exceeds maximum size")
    cleaned = raw_b64.translate(_ASCII_WS)
    if not cleaned:
        raise ValueError("Empty image data")
    try:
        base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("Invalid base64 image data") from None
    return {"type": "image", "mime_type": mime, "data": cleaned}


def prepare_messages(rows, message_type):
    messages = []
    tool_names = {}
    for row in rows:
        role = row["role"]
        content = row.get("content")
        if role == "assistant":
            for call in row.get("tool_calls") or ():
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    tool_names[call["id"]] = (call.get("function") or {}).get("name")
        elif role == "tool" and tool_names.get(row.get("tool_call_id")) == "read_file":
            content = file_result_for_model(content)
        if isinstance(content, list):
            has_image = False
            normalized = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Invalid message content part")
                kind = part.get("type")
                if kind == "text":
                    text = part.get("text")
                    if not isinstance(text, str):
                        raise ValueError("Invalid text content part")
                    normalized.append({"type": "text", "text": text})
                elif kind == "image_url":
                    has_image = True
                    normalized.append(parse_image_url(part))
                else:
                    raise ValueError("Unsupported message content part type")
            if has_image:
                if role not in ("user", "tool"):
                    raise ValueError("Images are only supported in user and tool messages")
                content = normalized
            else:
                content = "\n".join(p["text"] for p in normalized)
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError("Invalid message content")
        messages.append(message_type(
            role="system" if role == "developer" else role,
            content=content,
            name=row.get("name"),
            tool_call_id=row.get("tool_call_id"),
            tool_calls=row.get("tool_calls"),
            reasoning_content=row.get("reasoning_content") or row.get("reasoning"),
        ))
    return messages


def prepare_tools(rows, tool_type):
    tools = []
    for row in rows:
        function = row.get("function") or {}
        if function.get("name") == "read_file":
            description = (function.get("description") or "") + (
                " When first_content_line is present, the content field has no display gutter;"
                " use first_content_line as its starting line number. Otherwise, the LINE_NUM|"
                " prefix is metadata, not part of the file; omit it when returning the contents."
            )
            row = {**row, "function": {**function, "description": description}}
        tools.append(tool_type.model_validate(row))
    return tools


def resolve_timeouts(params):
    """(first_token, idle, total) seconds from params["timeouts"], each bounded, else the default."""
    raw = params.get("timeouts")
    if not isinstance(raw, dict):
        return DEFAULT_TIMEOUTS
    bounds = (("firstToken", 3600), ("idle", 3600), ("total", 86400))
    resolved = []
    for (key, limit), default in zip(bounds, DEFAULT_TIMEOUTS):
        value = raw.get(key)
        if (isinstance(value, (int, float)) and not isinstance(value, bool)
                and 1 <= value <= limit and math.isfinite(value)):
            resolved.append(float(value))
        else:
            resolved.append(default)
    return tuple(resolved)


def resolve_affinity(params):
    """params["affinity"] when it is exactly 64 lowercase hex characters, else None (never an error).

    The strict shape keeps any other text (a newline, a non-ASCII character) out of the x-affinity header.
    """
    value = params.get("affinity")
    if isinstance(value, str) and _AFFINITY.fullmatch(value):
        return value
    return None


def effective_context_length(max_ctx, compact):
    """Return the smaller positive non-bool integer among max_ctx and compact, else None."""
    values = [v for v in (max_ctx, compact)
              if isinstance(v, int) and not isinstance(v, bool) and v > 0]
    return min(values) if values else None


def call_type_for(rows):
    """secondary_call when the last message is a tool result, as Vibe's own loop labels it; else main_call."""
    if isinstance(rows, list) and rows and isinstance(rows[-1], dict) and rows[-1].get("role") == "tool":
        return "secondary_call"
    return "main_call"


def _cut(value):
    """A str cut to its first 200 characters, else None."""
    return value[:200] if isinstance(value, str) else None


def backend_failure(exc, sdk_error):
    """{status, message, type, code} of a Mistral HTTP failure, else None.

    Reads only the status and the body text of the exception: never its headers, the request or the
    key, and never str(exc) (F5: it holds the whole body). Any body that does not parse to a JSON
    object counts as {}.
    """
    if sdk_error is None or not isinstance(exc, sdk_error):
        return None
    return _failure(getattr(exc, "status_code", None), getattr(exc, "body", None))


def stream_failure(exc, stream_error):
    """{status, message, type, code} of an error Mistral reported inside a started stream, else None.

    Reads only `.status` and `.body` (the error event's JSON) of a `stream_error` instance, with
    backend_failure's rules; never str(exc), which holds the provider's message.
    """
    if stream_error is None or not isinstance(exc, stream_error):
        return None
    return _failure(getattr(exc, "status", None), getattr(exc, "body", None))


def _failure(status, text, *, sanitize=None):
    """{status, message, type, code} from a status and a body text (backend_failure's rules)."""
    if not (isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599):
        status = None
    body = {}
    if isinstance(text, str) and text:
        try:
            body = json.loads(text)
        except (ValueError, RecursionError):
            body = {}
    if not isinstance(body, dict):
        body = {}
    nested = body.get("error") if isinstance(body.get("error"), dict) else {}
    message = next((item for item in (body.get("message"), nested.get("message"), body.get("detail"))
                    if isinstance(item, str)), None)
    kind = next((item for item in (body.get("type"), nested.get("type")) if isinstance(item, str)), None)
    code = next((item for item in (body.get("code"), nested.get("code"))
                 if isinstance(item, (str, int)) and not isinstance(item, bool)), None)
    if sanitize is not None:
        return {"status": status, "message": sanitize(message), "type": sanitize(kind),
                "code": None if code is None else sanitize(str(code))}
    return {"status": status, "message": _cut(message), "type": _cut(kind),
            "code": None if code is None else _cut(str(code))}


def _validate_optional_audio_id(value, label):
    """Return validated optional model/voice identifier or raise static ValueError."""
    if value is None:
        return None
    if not isinstance(value, str) or not _AUDIO_ID_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}")
    return value


def _validate_audio_timeout(value, label="audio"):
    """Return bounded finite timeout float in [1, 3600], defaulting to 120.0."""
    if value is None:
        return DEFAULT_AUDIO_TIMEOUT
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and 1 <= value <= 3600 and math.isfinite(value)):
        return float(value)
    raise ValueError(f"Invalid {label} timeout")


def _normalize_http_url(raw):
    """Return stripped http(s) URL without trailing slashes, else None."""
    if not isinstance(raw, str):
        return None
    candidate = raw.strip().rstrip("/")
    if not candidate or any(ch in candidate for ch in "\r\n\t "):
        return None
    parsed = urlsplit(candidate)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None
    return candidate


def _safe_chain(root, *attrs):
    obj = root
    for name in attrs:
        if obj is None:
            return None
        obj = getattr(obj, name, None)
    return obj


def _normalize_for_redaction(text):
    cleaned = "".join(" " if unicodedata.category(ch) in {"Cc", "Cf"} else ch for ch in text)
    return " ".join(cleaned.split())


def _sanitize_error_text(value, secrets=()):
    """Strip Cc/Cf, collapse whitespace, redact Bearer tokens and secrets, THEN cap at 200 chars."""
    if not isinstance(value, str):
        return None
    cleaned = _normalize_for_redaction(value)
    cleaned = _BEARER_RE.sub("Bearer [redacted]", cleaned)
    for secret in secrets:
        if isinstance(secret, str):
            norm_secret = _normalize_for_redaction(secret)
            if len(norm_secret) >= 3:
                cleaned = re.sub(re.escape(norm_secret), "[redacted]", cleaned, flags=re.IGNORECASE)
    return _cut(cleaned) if cleaned else None


def _endpoint_host(url):
    """Return scheme://host[:port] without path, query, fragment, or userinfo."""
    parsed = urlsplit(url)
    host = parsed.hostname
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host
    return f"{parsed.scheme.lower()}://{netloc}"


def platform_server_url(config):
    """Resolve Mistral platform server URL from config.base_url without trailing /vN path."""
    cfg_base = _normalize_http_url(getattr(config, "base_url", None))
    if cfg_base is not None:
        parsed = urlsplit(cfg_base)
        path = _VERSION_PATH_RE.sub("", parsed.path).rstrip("/")
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
    return DEFAULT_MISTRAL_SERVER_URL


def audio_server_url(config, session):
    """Resolve Mistral audio server_url from custom speech api_base, else config.base_url without /vN."""
    speech_raw = _safe_chain(session, "app_server", "resources", "config", "current", "speech", "provider", "api_base")
    speech_base = _normalize_http_url(speech_raw)
    if speech_base is not None and speech_base.lower() != DEFAULT_MISTRAL_SERVER_URL:
        return speech_base
    return platform_server_url(config)


def strip_asr_prefix(text):
    """Strip optional leading Voxtral 'language <lang> <asr_text> ' marker."""
    if not isinstance(text, str):
        return text
    return _ASR_PREFIX_RE.sub("", text, count=1)
