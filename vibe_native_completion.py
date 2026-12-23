"""Opt-in structured completion on the already-authenticated Vibe ACP session."""
import asyncio
import base64
import binascii
import json
import math
import re
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4
from weakref import WeakValueDictionary

METHOD = "hermes/v1/complete"
MODELS_METHOD = "hermes/v1/models"
TTS_METHOD = "hermes/v1/tts"
STT_METHOD = "hermes/v1/stt"

VALID_TTS_FORMATS = frozenset({"mp3", "wav", "opus", "flac", "pcm"})
MAX_TTS_TEXT_CHARS = 10_000
MAX_STT_AUDIO_BYTES = 25 * 1024 * 1024
MAX_STT_AUDIO_B64_BYTES = 34 * 1024 * 1024
DEFAULT_TTS_MODEL = "voxtral-mini-tts-latest"
DEFAULT_TTS_VOICE = "gb_jane_neutral"
DEFAULT_STT_MODEL = "voxtral-mini-latest"
DEFAULT_AUDIO_TIMEOUT = 120.0
DEFAULT_MISTRAL_SERVER_URL = "https://api.mistral.ai"

_timeout = asyncio.timeout  # tests replace this; every timeout of the extension goes through it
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
# r13b B10: the reasoning word Hermes sends -> the per-call route copy's request_thinking. Every value is a word
# Vibe 3.2.7 fits to a level the model offers (`lowest`: off where the model can stop, else its lowest level).
REQUEST_THINKING = {"none": "lowest", "minimal": "low", "low": "low", "medium": "medium", "high": "high",
                    "xhigh": "xhigh", "max": "max"}

# session id -> UnifiedHarnessBackendAdapter, filled by the __init__ wrapper install() adds (hook F).
_ADAPTERS = WeakValueDictionary()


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
    cleaned = match.group(2).translate(_ASCII_WS)
    if not cleaned:
        raise ValueError("Empty image data")
    if len(cleaned) > MAX_IMAGE_B64_BYTES:
        raise ValueError("Image data exceeds maximum size")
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


def _failure(status, text):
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
    return {"status": status, "message": _cut(message), "type": _cut(kind),
            "code": None if code is None else _cut(str(code))}


def _validate_optional_audio_id(value, label):
    """Return validated optional model/voice identifier or raise static ValueError."""
    if value is None:
        return None
    if not isinstance(value, str) or not _AUDIO_ID_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}")
    return value


def _validate_audio_timeout(value):
    """Return bounded finite timeout float in [1, 3600], defaulting to 120.0."""
    if value is None:
        return DEFAULT_AUDIO_TIMEOUT
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and 1 <= value <= 3600 and math.isfinite(value)):
        return float(value)
    raise ValueError("Invalid audio timeout")


def validate_tts_params(params):
    """Validate hermes/v1/tts request params without echoing untrusted payloads."""
    if not isinstance(params, dict):
        raise ValueError("Invalid TTS request parameters")
    text = params.get("text")
    if not isinstance(text, str):
        raise ValueError("Invalid TTS text")
    stripped = text.strip()
    if not stripped:
        raise ValueError("TTS text must not be empty")
    if len(text) > MAX_TTS_TEXT_CHARS:
        raise ValueError("TTS text exceeds maximum length")
    fmt = params.get("format")
    if fmt is None:
        fmt = "mp3"
    elif isinstance(fmt, str):
        fmt = fmt.lower()
    else:
        raise ValueError("Invalid TTS audio format")
    if fmt not in VALID_TTS_FORMATS:
        raise ValueError("Unsupported TTS audio format")
    return {
        "text": stripped,
        "model": _validate_optional_audio_id(params.get("model"), "TTS model"),
        "voice": _validate_optional_audio_id(params.get("voice"), "TTS voice"),
        "format": fmt,
        "timeout": _validate_audio_timeout(params.get("timeout")),
    }


def validate_stt_params(params):
    """Validate hermes/v1/stt request params without echoing base64 or filenames."""
    if not isinstance(params, dict):
        raise ValueError("Invalid STT request parameters")
    raw_b64 = params.get("audioBase64")
    if not isinstance(raw_b64, str):
        raise ValueError("Invalid STT audio data")
    cleaned = raw_b64.translate(_ASCII_WS)
    if not cleaned:
        raise ValueError("Empty STT audio data")
    if len(cleaned) > MAX_STT_AUDIO_B64_BYTES:
        raise ValueError("STT audio data exceeds maximum size")
    try:
        audio_bytes = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("Invalid base64 STT audio data") from None
    if not audio_bytes:
        raise ValueError("Empty STT audio data")
    if len(audio_bytes) > MAX_STT_AUDIO_BYTES:
        raise ValueError("STT audio exceeds maximum size")
    raw_name = params.get("fileName")
    file_name = "audio.ogg"
    if isinstance(raw_name, str):
        base = raw_name.replace("\\", "/").rsplit("/", 1)[-1]
        if base not in (".", "..") and _AUDIO_FILE_NAME_RE.fullmatch(base):
            file_name = base
    raw_lang = params.get("language")
    if raw_lang is None:
        language = None
    elif isinstance(raw_lang, str) and _AUDIO_LANG_RE.fullmatch(raw_lang):
        language = raw_lang
    else:
        raise ValueError("Invalid STT language")
    return {
        "audio_bytes": audio_bytes,
        "file_name": file_name,
        "model": _validate_optional_audio_id(params.get("model"), "STT model"),
        "language": language,
        "timeout": _validate_audio_timeout(params.get("timeout")),
    }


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


def audio_server_url(config, session):
    """Resolve Mistral audio server_url from custom speech api_base, else config.base_url without /vN."""
    speech_raw = _safe_chain(session, "app_server", "resources", "config", "current", "speech", "provider", "api_base")
    speech_base = _normalize_http_url(speech_raw)
    if speech_base is not None and speech_base.lower() != DEFAULT_MISTRAL_SERVER_URL:
        return speech_base
    cfg_base = _normalize_http_url(getattr(config, "base_url", None))
    if cfg_base is not None:
        parsed = urlsplit(cfg_base)
        path = _VERSION_PATH_RE.sub("", parsed.path).rstrip("/")
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
    return DEFAULT_MISTRAL_SERVER_URL


def strip_asr_prefix(text):
    """Strip optional leading Voxtral 'language <lang> <asr_text> ' marker."""
    if not isinstance(text, str):
        return text
    return _ASR_PREFIX_RE.sub("", text, count=1)


def install(agent_class):
    """Hook F: Hermes' completions run on the session's own Vibe 3.2.7 unified runtime."""
    import dataclasses
    import functools
    from types import SimpleNamespace
    from typing import Literal

    import httpx2
    import pydantic
    from acp import RequestError
    from acp.schema import AgentMessageChunk, AgentThoughtChunk, TextContentBlock
    from mistralai.client import Mistral
    from mistralai.client.errors import MistralError
    from mistralai.client.utils.retries import BackoffStrategy, RetryConfig
    from mistralai_vibe_local_harness.protocol import (
        RustCompletionResultToolCallPart,
        RustImageContentBlock,
        RustMessage,
        RustReasoningPart,
        RustReasoningTextContent,
        RustTextContentBlock,
        RustToolDefinition,
    )
    from mistralai_vibe_local_harness.vibe import ProviderAuthRequired
    from mistralai_vibe_local_harness.vibe.adapters.mistral import ProviderStreamError, execute_mistral_completion
    from vibe.acp.exceptions import InvalidRequestError
    from vibe.app_server._unified_harness_backend_adapter import UnifiedHarnessBackendAdapter
    from vibe.utils.http import VibeAsyncHTTPClient, build_ssl_context, get_user_agent

    RUNTIME_ERROR = "Hermes native completion requires Vibe's unified session runtime"

    class _AuthRequired(Exception):
        """Carries a ProviderAuthRequired (a frozen dataclass, not an exception) to the N7 boundary.

        The dataclass itself can neither be raised nor caught; this wrapper can. Its args stay empty
        so no text of the carried object reaches an answer or a traceback (F7).
        """

        def __init__(self, required):
            super().__init__()
            self.required = required

    class _StreamRestart(Exception):
        """Raised by the retry observer: the harness would retry a stream this call already got a delta of.

        It is raised inside the harness's `except` block for the failed attempt, so its `__context__` is that
        failure; the call answers that failure (N7), never this class. Its args stay empty.
        """

    class _ToolFunction(pydantic.BaseModel):
        name: str
        description: str = ""
        parameters: dict = {}

    class _ToolRow(pydantic.BaseModel):
        type: Literal["function"]
        function: _ToolFunction

    rust_message = pydantic.TypeAdapter(RustMessage)

    def _attr(obj, name):
        """Read an attribute of Vibe's runtime objects; a missing one is an invalid request, never AttributeError."""
        try:
            return getattr(obj, name)
        except AttributeError:
            raise InvalidRequestError(RUNTIME_ERROR) from None

    def _constant(value):
        def get():
            return value

        return get

    original_init = UnifiedHarnessBackendAdapter.__init__

    @functools.wraps(original_init)
    def registering_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        session_id = getattr(self, "session_id", None)
        if isinstance(session_id, str):
            _ADAPTERS[session_id] = self

    def no_mcp_discovery(self, *args, **kwargs):
        # F11: no MCP server of Vibe's config starts in native mode; Hermes owns the tool loop.
        return None

    original_extension = getattr(agent_class, "ext_method", None)

    async def complete(agent, params):
        # N5.1: the session's own unified-runtime adapter and its config, checked at call time.
        session = agent._get_session(params.get("sessionId"))
        adapter = _ADAPTERS.get(session.id)
        if adapter is None:
            raise InvalidRequestError(RUNTIME_ERROR)
        config = _attr(adapter, "_adapter_config")
        if not (dataclasses.is_dataclass(config) and not isinstance(config, type)):
            raise InvalidRequestError(RUNTIME_ERROR)
        if _attr(config, "backend") != "mistral":
            raise InvalidRequestError("Hermes native completion requires Vibe's Mistral backend")
        if params.get("model") not in (None, _attr(config, "active_model_alias")):
            raise InvalidRequestError("Vibe runtime did not activate the requested model")
        # N5.4: validation and conversion; every KeyError, TypeError and ValueError is an invalid request.
        try:
            rows = prepare_messages(params["messages"], SimpleNamespace)
            tool_rows = prepare_tools(params.get("tools") or [], _ToolRow)
            choice = params.get("toolChoice")
            if isinstance(choice, dict):
                name = choice["function"]["name"]
                if not any(row.function.name == name for row in tool_rows):
                    raise ValueError("Requested tool was not supplied")
                raise ValueError("Mistral Vibe 3.2.7 cannot force a tool choice")
            if choice in ("required", "any"):
                raise ValueError("Mistral Vibe 3.2.7 cannot force a tool choice")
            if choice not in (None, "auto", "none"):
                raise ValueError("Unsupported tool choice")
            messages = []
            tool_names = {}
            for row in rows:
                if row.role == "assistant":
                    parts = []
                    reasoning = row.reasoning_content
                    if isinstance(reasoning, str) and reasoning:
                        parts.append({"type": "reasoning",
                                      "content": [{"type": "text", "text": reasoning}]})
                    content = row.content
                    if isinstance(content, str) and content:
                        parts.append({"type": "text", "text": content})
                    for call in row.tool_calls or ():
                        call_id = call["id"]
                        function = call["function"]
                        raw = function["arguments"]
                        try:
                            value = json.loads(raw)
                        except ValueError as exc:
                            arguments = {"type": "invalid_json", "raw": raw, "error": str(exc)}
                        else:
                            arguments = {"type": "json", "raw": raw, "value": value}
                        parts.append({"type": "tool_call", "id": call_id,
                                      "name": function["name"], "arguments": arguments})
                        if isinstance(call_id, str) and isinstance(function, dict):
                            tool_names[call_id] = function.get("name")
                    if not parts:
                        parts.append({"type": "text", "text": ""})
                    messages.append(rust_message.validate_python(
                        {"role": "assistant", "content": parts}))
                elif row.role == "tool":
                    if isinstance(row.content, list):
                        tool_content = [
                            RustImageContentBlock(mime_type=part["mime_type"], data=part["data"])
                            if part["type"] == "image" else part
                            for part in row.content
                        ]
                    else:
                        tool_content = ([{"type": "text", "text": row.content}]
                                        if row.content else [])
                    messages.append(rust_message.validate_python({
                        "role": "tool",
                        "tool_call_id": row.tool_call_id,
                        "name": tool_names.get(row.tool_call_id) or row.name or "tool",
                        "outcome": "success",
                        "content": tool_content,
                    }))
                else:
                    if isinstance(row.content, list):
                        if row.role != "user":
                            raise ValueError("Images are only supported in user and tool messages")
                        if not row.content:
                            raise ValueError("Empty user message content")
                        user_content = [
                            RustImageContentBlock(mime_type=part["mime_type"], data=part["data"])
                            if part["type"] == "image" else part
                            for part in row.content
                        ]
                    else:
                        user_content = [{"type": "text", "text": row.content or ""}]
                    messages.append(rust_message.validate_python(
                        {"role": row.role, "content": user_content}))
            tools_to_send = [] if choice == "none" else [
                RustToolDefinition(name=row.function.name,
                                   description=row.function.description,
                                   parameters=row.function.parameters)
                for row in tool_rows]
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidRequestError(str(exc)) from exc
        # N5.5: a per-call copy of the config; the session's own object is never changed.
        first_token, idle, total = resolve_timeouts(params)
        stream = params.get("stream") is True
        window = first_token if stream else total
        changes = {"retry_max_elapsed_time_s": min(
            _attr(config, "retry_max_elapsed_time_s"), max(0.0, window - 10.0))}
        affinity = resolve_affinity(params)
        if affinity is not None:
            changes["affinity_id"] = _constant(affinity)
        max_tokens = params.get("maxTokens")
        if (isinstance(max_tokens, int) and not isinstance(max_tokens, bool)
                and 1 <= max_tokens <= 1_000_000):
            changes["max_tokens"] = max_tokens
        # N2: every changed name must be an init field of the session's config, and the copy must succeed; else
        # the config is not Vibe's runtime config (never a TypeError or AttributeError out of the extension).
        if not set(changes) <= {field.name for field in dataclasses.fields(config) if field.init}:
            raise InvalidRequestError(RUNTIME_ERROR)
        try:
            call_config = dataclasses.replace(config, **changes)
        except (AttributeError, TypeError):
            raise InvalidRequestError(RUNTIME_ERROR) from None
        # N5.6.
        metadata = dict(_attr(config, "completion_metadata")(
            "agent", 1 if call_type_for(params["messages"]) == "secondary_call" else 0))
        metadata["message_id"] = str(uuid4())
        route = _attr(call_config, "active_model")
        # B1, B10: a temperature Hermes sends, from 0 to 1.5 (Mistral's bounds), and the reasoning word it sends go
        # on one per-call copy of the route; any other value leaves the route as it is. The session's route is
        # never changed.
        route_changes = {}
        temperature = params.get("temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool) and 0 <= temperature <= 1.5:
            route_changes["temperature"] = float(temperature)
        reasoning = params.get("reasoning")
        if isinstance(reasoning, str) and reasoning in REQUEST_THINKING:
            route_changes["request_thinking"] = REQUEST_THINKING[reasoning]
        if route_changes:
            # B2: every changed name must be an init field of Vibe's route, and the copy must succeed.
            if not (dataclasses.is_dataclass(route) and not isinstance(route, type)
                    and set(route_changes) <= {field.name for field in dataclasses.fields(route) if field.init}):
                raise InvalidRequestError(RUNTIME_ERROR)
            try:
                route = dataclasses.replace(route, **route_changes)
            except (AttributeError, TypeError):
                raise InvalidRequestError(RUNTIME_ERROR) from None
        # N9: which watchdog window is current, for the timeout error.
        bound, which = (first_token, "firstToken") if stream else (total, "total")
        stream_id = str(uuid4())
        delta_received = False

        async def on_delta(delta):
            nonlocal bound, which, delta_received
            text = _attr(delta, "text")
            reasoning = _attr(delta, "reasoning")
            tool_call = _attr(delta, "tool_call")
            if text or reasoning or tool_call:
                bound, which = idle, "idle"
                watchdog.reschedule(asyncio.get_running_loop().time() + idle)
                delta_received = True
            if reasoning:
                await agent.client.session_update(session_id=session.id, update=AgentThoughtChunk(
                    session_update="agent_thought_chunk", message_id=stream_id,
                    content=TextContentBlock(type="text", text=reasoning)))
            if text:
                await agent.client.session_update(session_id=session.id, update=AgentMessageChunk(
                    session_update="agent_message_chunk", message_id=stream_id,
                    content=TextContentBlock(type="text", text=text)))
            if tool_call:
                # A tool-call delta still resets the stall watchdog; the client shows a keepalive.
                await agent.client.session_update(session_id=session.id, update=AgentThoughtChunk(
                    session_update="agent_thought_chunk", message_id=stream_id,
                    content=TextContentBlock(type="text", text="inference in progress"),
                    field_meta={"hermes_keepalive": True}))

        async def on_retry(retry):
            # The harness replays a restarted stream from its first delta through on_delta (mistral.py:141, 271-277),
            # and a retry backoff after a delta would run inside the idle window (N10): once this call has received
            # a delta of any kind, the failure that caused the retry ends the call instead.
            if retry is not None and delta_received:
                raise _StreamRestart()

        async def run_harness(snapshot, harness_config):
            try:
                return await execute_mistral_completion(
                    messages, tools_to_send, harness_config, snapshot, route,
                    stream=stream, metadata=metadata, on_retry=on_retry if stream else None,
                    on_delta=on_delta if stream else None)
            except _StreamRestart as restart:
                cause = restart.__context__
                if isinstance(cause, Exception):
                    # The failure that caused the retry, mapped by the N7 boundary like any other.
                    raise cause from None
                raise

        async def attempt():
            # N6: the credential comes from the config's own protocol, never from _credential_wait.
            credentials = _attr(config, "credentials")
            credential = await _attr(credentials, "resolve")()
            if isinstance(credential, ProviderAuthRequired):
                raise _AuthRequired(credential)
            try:
                return await run_harness(credential, call_config)
            except MistralError as exc:
                if getattr(exc, "status_code", None) != 401:
                    raise
                # N6: a 401 is replayed once, and only against a different credential revision.
                # Only .revision is read, compared, never output; token and headers are never touched.
                await _attr(credentials, "reject")(
                    observed_revision=_attr(credential, "revision"), reason="http_unauthorized")
                second = await _attr(credentials, "resolve")()
                if isinstance(second, ProviderAuthRequired):
                    raise exc
                if _attr(second, "revision") == _attr(credential, "revision"):
                    raise exc
                # E4: the replay's retries end 10 s before the same window ends (a copy of the first copy).
                replay_config = dataclasses.replace(call_config, retry_max_elapsed_time_s=min(
                    call_config.retry_max_elapsed_time_s, max(0.0, window_end - loop.time() - 10.0)))
                return await run_harness(second, replay_config)

        # E4: the end of the window the retry budget comes from, taken once before the watchdog starts; a 401
        # replay keeps only what is left of it.
        loop = asyncio.get_running_loop()
        window_end = loop.time() + window
        try:
            if stream:
                async with _timeout(first_token) as watchdog:
                    result = await attempt()
            else:
                async with _timeout(total) as watchdog:
                    result = await attempt()
        except httpx2.TransportError as exc:
            raise RequestError.internal_error(
                {"details": "Network error",
                 "backend": {"status": None, "message": "Network error", "type": None, "code": None}}
            ) from exc
        except TimeoutError as exc:
            # E1: only the extension's own watchdog is answered as a timeout; any other TimeoutError (Vibe's
            # StreamStalledError among them) goes unchanged to the generic boundary of extension().
            if not watchdog.expired():
                raise
            error = InvalidRequestError(f"Mistral Vibe sent no completion progress for {bound:g} seconds")
            error.data = {"timeout": which, "seconds": bound}
            raise error from exc
        except _AuthRequired as exc:
            raise RequestError.internal_error(
                {"details": "Mistral Vibe sign-in required",
                 "backend": {"status": 401, "message": "Mistral Vibe sign-in required",
                             "type": "vibe_auth_required",
                             "code": _cut(getattr(exc.required, "reason", None))}})
        except MistralError as exc:
            status = getattr(exc, "status_code", None)
            if not (isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599):
                raise
            raise RequestError.internal_error(
                {"details": "Mistral API error", "backend": backend_failure(exc, MistralError)}
            ) from exc
        except ProviderStreamError as exc:
            # B3: an error Mistral reported inside a started stream keeps its status, as a MistralError does.
            status = getattr(exc, "status", None)
            if not (isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599):
                raise
            raise RequestError.internal_error(
                {"details": "Mistral API error", "backend": stream_failure(exc, ProviderStreamError)}
            ) from exc
        # N8: the answer.
        parts = _attr(result, "parts")
        usage = _attr(result, "usage")
        finish = _attr(result, "finish_reason")
        if usage is None:
            raise InvalidRequestError("Vibe backend returned no accounted completion")
        texts = []
        reasoning_texts = []
        tool_calls = []
        for part in parts:
            if isinstance(part, RustTextContentBlock):
                texts.append(_attr(part, "text"))
            elif isinstance(part, RustReasoningPart):
                for item in _attr(part, "content"):
                    if isinstance(item, RustReasoningTextContent):
                        reasoning_texts.append(_attr(item, "text"))
            elif isinstance(part, RustCompletionResultToolCallPart):
                tool_calls.append({"id": _attr(part, "id"), "type": "function",
                                   "function": {"name": _attr(part, "name"),
                                                "arguments": _attr(part, "arguments_json")}})
        message = {}
        content = "".join(texts)
        if content:
            message["content"] = content
        reasoning_content = "".join(reasoning_texts)
        if reasoning_content:
            message["reasoning_content"] = reasoning_content
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {"message": message,
                "model": _attr(config, "active_model_alias"),
                "usage": {"prompt_tokens": _attr(usage, "input_tokens"),
                          "completion_tokens": _attr(usage, "output_tokens"),
                          "cached_tokens": _attr(usage, "cached_input_tokens")},
                "finishReason": {"stop": "stop", "length": "length", "content_filter": "content_filter",
                                 "tool_call": "tool_calls"}.get(finish)}

    async def list_models(agent, params):
        session = agent._get_session(params.get("sessionId"))
        app_server = _attr(session, "app_server")
        resources = _attr(app_server, "resources")
        config_mgr = _attr(resources, "config")
        current = _attr(config_mgr, "current")
        models = _attr(current, "models")
        rows = []
        for entry in models:
            if getattr(entry, "requires", None) is not None:
                continue
            alias = getattr(entry, "alias", None)
            if not isinstance(alias, str) or not alias:
                continue
            max_ctx = getattr(entry, "max_context_length", None)
            compact = getattr(entry, "auto_compact_threshold", None)
            supports_images = getattr(entry, "supports_images", False)
            rows.append({
                "id": alias,
                "contextLength": effective_context_length(max_ctx, compact),
                "supportsImages": bool(supports_images),
            })
        return {"models": rows}

    async def _run_mistral_audio(agent, params, timeout, call_fn):
        session = agent._get_session(params.get("sessionId"))
        adapter = _ADAPTERS.get(session.id)
        if adapter is None:
            raise InvalidRequestError(RUNTIME_ERROR)
        config = _attr(adapter, "_adapter_config")
        if not (dataclasses.is_dataclass(config) and not isinstance(config, type)):
            raise InvalidRequestError(RUNTIME_ERROR)
        if _attr(config, "backend") != "mistral":
            raise InvalidRequestError("Hermes audio requires Vibe's Mistral backend")
        server_url = audio_server_url(config, session)
        no_retry = RetryConfig(
            strategy="none",
            backoff=BackoffStrategy(0, 0, 0, 0),
            retry_connection_errors=False,
        )

        async def invoke_once(snapshot):
            headers = {"user-agent": get_user_agent("mistral"), **dict(_attr(snapshot, "headers"))}
            follow_redirects = _attr(snapshot, "follow_redirects")
            async with VibeAsyncHTTPClient(
                verify=build_ssl_context(),
                follow_redirects=follow_redirects,
                timeout=httpx2.Timeout(timeout),
            ) as http_client:
                client = Mistral(
                    api_key="",
                    server_url=server_url,
                    async_client=http_client,
                    retry_config=no_retry,
                    timeout_ms=int(timeout * 1000),
                )
                return await call_fn(client, headers, session, config)

        async def attempt():
            credentials = _attr(config, "credentials")
            credential = await _attr(credentials, "resolve")()
            if isinstance(credential, ProviderAuthRequired):
                raise _AuthRequired(credential)
            try:
                return await invoke_once(credential)
            except MistralError as exc:
                if getattr(exc, "status_code", None) != 401:
                    raise
                await _attr(credentials, "reject")(
                    observed_revision=_attr(credential, "revision"), reason="http_unauthorized")
                second = await _attr(credentials, "resolve")()
                if isinstance(second, ProviderAuthRequired):
                    raise exc
                if _attr(second, "revision") == _attr(credential, "revision"):
                    raise exc
                return await invoke_once(second)

        try:
            async with _timeout(timeout) as watchdog:
                return await attempt()
        except httpx2.TransportError as exc:
            raise RequestError.internal_error(
                {"details": "Network error",
                 "backend": {"status": None, "message": "Network error", "type": None, "code": None}}
            ) from exc
        except TimeoutError as exc:
            if not watchdog.expired():
                raise
            error = InvalidRequestError(f"Mistral Vibe sent no audio response for {timeout:g} seconds")
            error.data = {"timeout": "total", "seconds": timeout}
            raise error from exc
        except _AuthRequired as exc:
            raise RequestError.internal_error(
                {"details": "Mistral Vibe sign-in required",
                 "backend": {"status": 401, "message": "Mistral Vibe sign-in required",
                             "type": "vibe_auth_required",
                             "code": _cut(getattr(exc.required, "reason", None))}})
        except MistralError as exc:
            status = getattr(exc, "status_code", None)
            if not (isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599):
                raise
            raise RequestError.internal_error(
                {"details": "Mistral API error", "backend": backend_failure(exc, MistralError)}
            ) from exc

    async def synthesize_speech(agent, params):
        try:
            req = validate_tts_params(params)
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from None

        async def call_tts(client, headers, session, config):
            speech_model = _safe_chain(session, "app_server", "resources", "config", "current", "speech", "model")
            default_model = getattr(speech_model, "name", None)
            default_voice = getattr(speech_model, "voice", None)
            fallback_model = (default_model if isinstance(default_model, str) and _AUDIO_ID_RE.fullmatch(default_model)
                              else DEFAULT_TTS_MODEL)
            fallback_voice = (default_voice if isinstance(default_voice, str) and _AUDIO_ID_RE.fullmatch(default_voice)
                              else DEFAULT_TTS_VOICE)
            model = req["model"] or fallback_model
            voice = req["voice"] or fallback_voice
            response = await client.audio.speech.complete_async(
                model=model,
                input=req["text"],
                voice_id=voice,
                response_format=req["format"],
                http_headers=headers,
                timeout_ms=int(req["timeout"] * 1000),
            )
            audio_b64 = getattr(response, "audio_data", None)
            if not isinstance(audio_b64, str):
                raise RuntimeError("Invalid TTS audio response")
            cleaned = audio_b64.translate(_ASCII_WS)
            if not cleaned:
                raise RuntimeError("Empty TTS audio response")
            try:
                decoded = base64.b64decode(cleaned, validate=True)
            except (binascii.Error, ValueError):
                raise RuntimeError("Invalid TTS audio response") from None
            if not decoded:
                raise RuntimeError("Empty TTS audio response")
            return {"audioBase64": cleaned, "format": req["format"], "model": model, "voice": voice}

        return await _run_mistral_audio(agent, params, req["timeout"], call_tts)

    async def transcribe_audio_rpc(agent, params):
        try:
            req = validate_stt_params(params)
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from None

        async def call_stt(client, headers, session, config):
            stt_model = _safe_chain(
                session, "app_server", "resources", "config", "current", "transcription", "model")
            default_model = getattr(stt_model, "name", None)
            if (isinstance(default_model, str) and _AUDIO_ID_RE.fullmatch(default_model)
                    and "realtime" not in default_model.lower()):
                fallback_model = default_model
            else:
                fallback_model = DEFAULT_STT_MODEL
            model = req["model"] or fallback_model
            kwargs = {
                "model": model,
                "file": {"file_name": req["file_name"], "content": req["audio_bytes"]},
            }
            if req["language"] is not None:
                kwargs["language"] = req["language"]
            response = await client.audio.transcriptions.complete_async(
                **kwargs,
                http_headers=headers,
                timeout_ms=int(req["timeout"] * 1000),
            )
            text = getattr(response, "text", None)
            if not isinstance(text, str):
                raise RuntimeError("Invalid STT transcription response")
            language = getattr(response, "language", None)
            return {
                "text": strip_asr_prefix(text),
                "model": model,
                "language": language if isinstance(language, str) else None,
            }

        return await _run_mistral_audio(agent, params, req["timeout"], call_stt)

    async def extension(self, method, params):
        if method == MODELS_METHOD:
            try:
                return await list_models(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes model listing failed ({type(exc).__name__})"}) from exc
        if method == TTS_METHOD:
            try:
                return await synthesize_speech(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes TTS failed ({type(exc).__name__})"}) from exc
        if method == STT_METHOD:
            try:
                return await transcribe_audio_rpc(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes STT failed ({type(exc).__name__})"}) from exc
        if method != METHOD:
            if original_extension is None:
                raise RequestError.method_not_found(f"_{method}")
            return await original_extension(self, method, params)
        try:
            return await complete(self, params)
        except RequestError:
            # InvalidRequestError and Vibe's own RequestErrors (SessionNotFoundError) pass unchanged.
            raise
        except Exception as exc:
            # F7: no text of the exception reaches the answer, and nothing is printed or logged here.
            raise RequestError.internal_error(
                {"details": f"Hermes native completion failed ({type(exc).__name__})"}) from exc

    async def reject_prompt(self, *args, **kwargs):
        raise InvalidRequestError("The Vibe agent loop is disabled: Hermes owns the tool loop")

    UnifiedHarnessBackendAdapter.__init__ = registering_init
    UnifiedHarnessBackendAdapter._start_mcp_discovery = no_mcp_discovery
    agent_class.ext_method = extension
    agent_class.prompt = reject_prompt
