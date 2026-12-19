"""Opt-in structured completion on the already-authenticated Vibe ACP session."""
import asyncio
from contextlib import aclosing
import json
import math
import re
from time import perf_counter
from uuid import uuid4
from weakref import WeakValueDictionary

METHOD = "hermes/v1/complete"

_timeout = asyncio.timeout  # tests replace this; every timeout of the extension goes through it
DEFAULT_TIMEOUTS = (120.0, 35.0, 120.0)
_AFFINITY = re.compile(r"[0-9a-f]{64}")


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
            if any(not isinstance(p, dict) or p.get("type") != "text" for p in content):
                raise ValueError("Hermes native Vibe mode currently supports text messages only")
            content = "\n".join(p["text"] for p in content)
        if content is not None and not isinstance(content, str):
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


def call_type_for(rows):
    """secondary_call when the last message is a tool result, as Vibe's own loop labels it; else main_call."""
    if isinstance(rows, list) and rows and isinstance(rows[-1], dict) and rows[-1].get("role") == "tool":
        return "secondary_call"
    return "main_call"


def _cut(value):
    """A str cut to its first 200 characters, else None."""
    return value[:200] if isinstance(value, str) else None


def backend_failure(exc, backend_error, sdk_error):
    """{status, message, type, code} of a Mistral HTTP or network failure, else None.

    Reads only the status, Vibe's parsed provider message and the body text of the exception: never its headers,
    the request or the key. Any body that does not parse to a JSON object counts as {}.
    """
    if backend_error is not None and isinstance(exc, backend_error):
        status = getattr(exc, "status", None)
        message = getattr(exc, "parsed_error", None)
        text = getattr(exc, "body_text", None)
    elif sdk_error is not None and isinstance(exc, sdk_error):
        status = getattr(exc, "status_code", None)
        message = None
        text = getattr(exc, "body", None)
    else:
        return None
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
    if not isinstance(message, str):
        message = next((item for item in (body.get("message"), nested.get("message"), body.get("detail"))
                        if isinstance(item, str)), None)
    kind = next((item for item in (body.get("type"), nested.get("type")) if isinstance(item, str)), None)
    code = next((item for item in (body.get("code"), nested.get("code"))
                 if isinstance(item, (str, int)) and not isinstance(item, bool)), None)
    return {"status": status, "message": _cut(message), "type": _cut(kind),
            "code": None if code is None else _cut(str(code))}


def install(agent_class):
    from acp import RequestError
    from acp.schema import AgentMessageChunk, AgentThoughtChunk, TextContentBlock
    from vibe.acp.exceptions import InvalidRequestError
    from vibe.app_server._legacy_session_runtime import LegacySessionRuntimeController
    from vibe.core.config import DEFAULT_MISTRAL_API_ENV_KEY
    from vibe.core.tools.mcp.registry import MCPRegistry
    from vibe.core.types import AvailableTool, LLMMessage
    try:
        from vibe.core.llm.exceptions import BackendError
    except ImportError:
        BackendError = None
    try:
        from mistralai.client.errors import MistralError
    except ImportError:
        MistralError = None

    loops = WeakValueDictionary()
    original_open = LegacySessionRuntimeController._open_runtime
    original_extension = getattr(agent_class, "ext_method", None)

    async def open_runtime(self, *args, **kwargs):
        opened = await original_open(self, *args, **kwargs)
        loop = opened.agent_loop
        loops[loop.session_id] = loop
        return opened

    async def extension(self, method, params):
        if method != METHOD:
            if original_extension is None:
                raise RequestError.method_not_found(f"_{method}")
            return await original_extension(self, method, params)
        session = self._get_session(params.get("sessionId"))
        loop = loops.get(session.id)
        if loop is None:
            raise InvalidRequestError("Hermes native completion requires Vibe's Python session runtime")
        model = loop.config.get_active_model()
        if params.get("model") not in (None, model.alias):
            raise InvalidRequestError("Vibe runtime did not activate the requested model")
        provider = loop.config.get_provider_for_model(model)
        if provider.name != "mistral" or provider.api_key_env_var != DEFAULT_MISTRAL_API_ENV_KEY:
            raise InvalidRequestError("Hermes native completion requires Vibe's standard Mistral sign-in")
        try:
            messages = prepare_messages(params["messages"], LLMMessage)
            tools = prepare_tools(params.get("tools") or [], AvailableTool)
            choice = params.get("toolChoice")
            if isinstance(choice, dict):
                name = choice["function"]["name"]
                choice = next((tool for tool in tools if tool.function.name == name), None)
                if choice is None:
                    raise ValueError("Requested tool was not supplied")
            elif choice not in (None, "none", "auto", "required", "any"):
                raise ValueError("Unsupported tool choice")
            if choice == "required":
                choice = "any"
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidRequestError(str(exc)) from exc
        # Use the authenticated runtime's backend and ordinary request builders.
        # Do not append to its conversation or dispatch through its agent loop.
        metadata = loop._build_backend_metadata(call_type_for(params["messages"])).model_dump(exclude_none=True)
        metadata["message_id"] = str(uuid4())
        # A copy: Vibe's own header dict is never changed; a valid Hermes affinity replaces its session id.
        headers = dict(loop._get_extra_headers(provider))
        if (affinity := resolve_affinity(params)) is not None:
            headers["x-affinity"] = affinity
        request = dict(model=model, messages=messages, tools=tools or None, tool_choice=choice,
                       temperature=params.get("temperature", model.temperature),
                       max_tokens=params.get("maxTokens"), extra_headers=headers,
                       metadata=metadata)
        first_token, idle, total = resolve_timeouts(params)
        bound, which = total, "total"
        started = perf_counter()
        try:
            if params.get("stream"):
                result = None
                message_id = str(uuid4())
                bound, which = first_token, "firstToken"
                async with aclosing(loop.backend.complete_streaming(**request)) as chunks:
                    async with _timeout(first_token) as watchdog:
                        async for part in chunks:
                            message = part.message
                            if message.content or message.reasoning_content or message.tool_calls:
                                bound, which = idle, "idle"
                                watchdog.reschedule(asyncio.get_running_loop().time() + idle)
                            if text := message.content:
                                await self.client.session_update(session_id=session.id, update=AgentMessageChunk(
                                    session_update="agent_message_chunk", message_id=message_id,
                                    content=TextContentBlock(type="text", text=text),
                                ))
                            elif message.reasoning_content or message.tool_calls:
                                # Forward the model's own reasoning so the client can show
                                # progress; fall back to a keepalive when only a tool call
                                # arrived (that still resets the stall watchdog).
                                await self.client.session_update(session_id=session.id, update=AgentThoughtChunk(
                                    session_update="agent_thought_chunk", message_id=message_id,
                                    content=TextContentBlock(type="text",
                                                             text=message.reasoning_content or "inference in progress"),
                                ))
                            result = part if result is None else result + part
            else:
                async with _timeout(total):
                    result = await loop.backend.complete(**request)
        except TimeoutError as exc:
            error = InvalidRequestError(f"Mistral Vibe sent no completion progress for {bound:g} seconds")
            error.data = {"timeout": which, "seconds": bound}
            raise error from exc
        except Exception as exc:
            # A Mistral HTTP or network failure keeps today's -32603 answer and details, plus its status;
            # any other exception is re-raised unchanged.
            failure = backend_failure(exc, BackendError, MistralError)
            if failure is None:
                raise
            raise RequestError.internal_error({"details": str(exc), "backend": failure}) from exc
        if result is None or result.usage is None:
            raise InvalidRequestError("Vibe backend returned no accounted completion")
        loop._update_stats(usage=result.usage, time_seconds=perf_counter() - started)
        reply = result.message.model_dump(include={"content", "reasoning_content", "tool_calls"}, exclude_none=True)
        return dict(message=reply, model=model.alias, usage=result.usage.model_dump(),
                    finishReason=result.stop.reason if result.stop else None)

    async def reject_prompt(self, *args, **kwargs):
        raise InvalidRequestError("The Vibe agent loop is disabled: Hermes owns the tool loop")

    async def no_vibe_mcp_tools(self, *args, **kwargs):
        # Discovery can start a configured stdio server even without a tool call.
        # All MCP processes and tools for this chat belong to Hermes instead.
        return {}

    LegacySessionRuntimeController._open_runtime = open_runtime
    MCPRegistry.get_tools_async = no_vibe_mcp_tools
    agent_class.ext_method = extension
    agent_class.prompt = reject_prompt
