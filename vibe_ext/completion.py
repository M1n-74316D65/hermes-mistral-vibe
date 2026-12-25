"""Completion and model-listing RPC handlers for vibe_ext."""
import asyncio
import dataclasses
import json
import re
from types import SimpleNamespace
from uuid import uuid4

from .common import (
    REQUEST_THINKING,
    _AuthRequired,
    _StreamRestart,
    _cut,
    backend_failure,
    call_type_for,
    effective_context_length,
    prepare_messages,
    prepare_tools,
    resolve_affinity,
    resolve_timeouts,
    stream_failure,
)

_MODEL_ALIAS_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,80}\Z")
_MODEL_ALIASES_LIMIT = 64


def _extract_model_aliases(offered_entries, offered_ids):
    aliases_by_key = {}
    for entry in offered_entries:
        model_id = getattr(entry, "alias", None)
        if not isinstance(model_id, str) or model_id not in offered_ids:
            continue
        raw_aliases = getattr(entry, "aliases", None)
        if not isinstance(raw_aliases, (list, tuple)):
            continue
        bucket = aliases_by_key.setdefault(model_id, [])
        for name in raw_aliases:
            if isinstance(name, str) and _MODEL_ALIAS_RE.fullmatch(name) and name != model_id:
                if name not in bucket:
                    bucket.append(name)
    if not aliases_by_key:
        return {}
    targets = None
    try:
        from vibe.core.config._model_aliases import build_alias_index

        index = build_alias_index(aliases_by_key, set(offered_ids))
        raw_targets = getattr(index, "targets", None)
        if isinstance(raw_targets, dict):
            targets = raw_targets
    except Exception:
        targets = None
    if targets is None:
        claims = {}
        for key, names in aliases_by_key.items():
            for name in names:
                if name in offered_ids:
                    continue
                if name not in claims:
                    claims[name] = key
                elif claims[name] != key:
                    claims[name] = None
        targets = {name: key for name, key in claims.items() if key is not None}
    cleaned = {}
    for name, target in targets.items():
        if (isinstance(name, str) and isinstance(target, str)
                and _MODEL_ALIAS_RE.fullmatch(name) and _MODEL_ALIAS_RE.fullmatch(target)
                and name != target and name not in offered_ids and target in offered_ids):
            cleaned[name] = target
            if len(cleaned) >= _MODEL_ALIASES_LIMIT:
                break
    return cleaned



def _constant(value):
    def get():
        return value

    return get


def make_completion_handlers(deps):
    """Return (complete, list_models) coroutines wired to the installed Vibe runtime dependencies."""
    adapters = deps["adapters"]
    attr_fn = deps["attr_fn"]
    get_timeout = deps["get_timeout"]
    invalid_exc = deps["invalid_exc"]
    request_error = deps["request_error"]
    runtime_error = deps["runtime_error"]
    httpx2_mod = deps["httpx2"]
    agent_message_chunk = deps["agent_message_chunk"]
    agent_thought_chunk = deps["agent_thought_chunk"]
    text_content_block = deps["text_content_block"]
    mistral_error = deps["mistral_error"]
    provider_auth_required = deps["provider_auth_required"]
    provider_stream_error = deps["provider_stream_error"]
    execute_mistral_completion = deps["execute_mistral_completion"]
    rust_message = deps["rust_message"]
    tool_row_cls = deps["tool_row_cls"]
    rust_tool_definition = deps["rust_tool_definition"]
    rust_image_content_block = deps["rust_image_content_block"]
    rust_text_content_block = deps["rust_text_content_block"]
    rust_reasoning_part = deps["rust_reasoning_part"]
    rust_reasoning_text_content = deps["rust_reasoning_text_content"]
    rust_completion_tool_call_part = deps["rust_completion_tool_call_part"]

    async def complete(agent, params):
        # N5.1: the session's own unified-runtime adapter and its config, checked at call time.
        session = agent._get_session(params.get("sessionId"))
        adapter = adapters.get(session.id)
        if adapter is None:
            raise invalid_exc(runtime_error)
        config = attr_fn(adapter, "_adapter_config")
        if not (dataclasses.is_dataclass(config) and not isinstance(config, type)):
            raise invalid_exc(runtime_error)
        if attr_fn(config, "backend") != "mistral":
            raise invalid_exc("Hermes native completion requires Vibe's Mistral backend")
        if params.get("model") not in (None, attr_fn(config, "active_model_alias")):
            raise invalid_exc("Vibe runtime did not activate the requested model")
        # N5.4: validation and conversion; every KeyError, TypeError and ValueError is an invalid request.
        try:
            rows = prepare_messages(params["messages"], SimpleNamespace)
            tool_rows = prepare_tools(params.get("tools") or [], tool_row_cls)
            choice = params.get("toolChoice")
            if isinstance(choice, dict):
                name = choice["function"]["name"]
                if not any(row.function.name == name for row in tool_rows):
                    raise ValueError("Requested tool was not supplied")
                raise ValueError("Mistral Vibe 3.2.8 cannot force a tool choice")
            if choice in ("required", "any"):
                raise ValueError("Mistral Vibe 3.2.8 cannot force a tool choice")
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
                            rust_image_content_block(mime_type=part["mime_type"], data=part["data"])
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
                            rust_image_content_block(mime_type=part["mime_type"], data=part["data"])
                            if part["type"] == "image" else part
                            for part in row.content
                        ]
                    else:
                        user_content = [{"type": "text", "text": row.content or ""}]
                    messages.append(rust_message.validate_python(
                        {"role": row.role, "content": user_content}))
            tools_to_send = [] if choice == "none" else [
                rust_tool_definition(name=row.function.name,
                                     description=row.function.description,
                                     parameters=row.function.parameters)
                for row in tool_rows]
        except (KeyError, TypeError, ValueError) as exc:
            raise invalid_exc(str(exc)) from exc
        # N5.5: a per-call copy of the config; the session's own object is never changed.
        first_token, idle, total = resolve_timeouts(params)
        stream = params.get("stream") is True
        window = first_token if stream else total
        changes = {"retry_max_elapsed_time_s": min(
            attr_fn(config, "retry_max_elapsed_time_s"), max(0.0, window - 10.0))}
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
            raise invalid_exc(runtime_error)
        try:
            call_config = dataclasses.replace(config, **changes)
        except (AttributeError, TypeError):
            raise invalid_exc(runtime_error) from None
        # N5.6.
        metadata = dict(attr_fn(config, "completion_metadata")(
            "agent", 1 if call_type_for(params["messages"]) == "secondary_call" else 0))
        metadata["message_id"] = str(uuid4())
        route = attr_fn(call_config, "active_model")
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
                raise invalid_exc(runtime_error)
            try:
                route = dataclasses.replace(route, **route_changes)
            except (AttributeError, TypeError):
                raise invalid_exc(runtime_error) from None
        # N9: which watchdog window is current, for the timeout error.
        bound, which = (first_token, "firstToken") if stream else (total, "total")
        stream_id = str(uuid4())
        delta_received = False

        async def on_delta(delta):
            nonlocal bound, which, delta_received
            text = attr_fn(delta, "text")
            reasoning = attr_fn(delta, "reasoning")
            tool_call = attr_fn(delta, "tool_call")
            if text or reasoning or tool_call:
                bound, which = idle, "idle"
                watchdog.reschedule(asyncio.get_running_loop().time() + idle)
                delta_received = True
            if reasoning:
                await agent.client.session_update(session_id=session.id, update=agent_thought_chunk(
                    session_update="agent_thought_chunk", message_id=stream_id,
                    content=text_content_block(type="text", text=reasoning)))
            if text:
                await agent.client.session_update(session_id=session.id, update=agent_message_chunk(
                    session_update="agent_message_chunk", message_id=stream_id,
                    content=text_content_block(type="text", text=text)))
            if tool_call:
                # A tool-call delta still resets the stall watchdog; the client shows a keepalive.
                await agent.client.session_update(session_id=session.id, update=agent_thought_chunk(
                    session_update="agent_thought_chunk", message_id=stream_id,
                    content=text_content_block(type="text", text="inference in progress"),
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
            credentials = attr_fn(config, "credentials")
            credential = await attr_fn(credentials, "resolve")()
            if isinstance(credential, provider_auth_required):
                raise _AuthRequired(credential)
            try:
                return await run_harness(credential, call_config)
            except mistral_error as exc:
                if getattr(exc, "status_code", None) != 401:
                    raise
                # N6: a 401 is replayed once, and only against a different credential revision.
                # Only .revision is read, compared, never output; token and headers are never touched.
                await attr_fn(credentials, "reject")(
                    observed_revision=attr_fn(credential, "revision"), reason="http_unauthorized")
                second = await attr_fn(credentials, "resolve")()
                if isinstance(second, provider_auth_required):
                    raise exc
                if attr_fn(second, "revision") == attr_fn(credential, "revision"):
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
                async with get_timeout()(first_token) as watchdog:
                    result = await attempt()
            else:
                async with get_timeout()(total) as watchdog:
                    result = await attempt()
        except httpx2_mod.TransportError as exc:
            raise request_error.internal_error(
                {"details": "Network error",
                 "backend": {"status": None, "message": "Network error", "type": None, "code": None}}
            ) from exc
        except TimeoutError as exc:
            # E1: only the extension's own watchdog is answered as a timeout; any other TimeoutError (Vibe's
            # StreamStalledError among them) goes unchanged to the generic boundary of extension().
            if not watchdog.expired():
                raise
            error = invalid_exc(f"Mistral Vibe sent no completion progress for {bound:g} seconds")
            error.data = {"timeout": which, "seconds": bound}
            raise error from exc
        except _AuthRequired as exc:
            raise request_error.internal_error(
                {"details": "Mistral Vibe sign-in required",
                 "backend": {"status": 401, "message": "Mistral Vibe sign-in required",
                             "type": "vibe_auth_required",
                             "code": _cut(getattr(exc.required, "reason", None))}})
        except mistral_error as exc:
            status = getattr(exc, "status_code", None)
            if not (isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599):
                raise
            raise request_error.internal_error(
                {"details": "Mistral API error", "backend": backend_failure(exc, mistral_error)}
            ) from exc
        except provider_stream_error as exc:
            # B3: an error Mistral reported inside a started stream keeps its status, as a MistralError does.
            status = getattr(exc, "status", None)
            if not (isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599):
                raise
            raise request_error.internal_error(
                {"details": "Mistral API error", "backend": stream_failure(exc, provider_stream_error)}
            ) from exc
        # N8: the answer.
        parts = attr_fn(result, "parts")
        usage = attr_fn(result, "usage")
        finish = attr_fn(result, "finish_reason")
        if usage is None:
            raise invalid_exc("Vibe backend returned no accounted completion")
        texts = []
        reasoning_texts = []
        tool_calls = []
        for part in parts:
            if isinstance(part, rust_text_content_block):
                texts.append(attr_fn(part, "text"))
            elif isinstance(part, rust_reasoning_part):
                for item in attr_fn(part, "content"):
                    if isinstance(item, rust_reasoning_text_content):
                        reasoning_texts.append(attr_fn(item, "text"))
            elif isinstance(part, rust_completion_tool_call_part):
                tool_calls.append({"id": attr_fn(part, "id"), "type": "function",
                                   "function": {"name": attr_fn(part, "name"),
                                                "arguments": attr_fn(part, "arguments_json")}})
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
                "model": attr_fn(config, "active_model_alias"),
                "usage": {"prompt_tokens": attr_fn(usage, "input_tokens"),
                          "completion_tokens": attr_fn(usage, "output_tokens"),
                          "cached_tokens": attr_fn(usage, "cached_input_tokens")},
                "finishReason": {"stop": "stop", "length": "length", "content_filter": "content_filter",
                                 "tool_call": "tool_calls"}.get(finish)}

    async def list_models(agent, params):
        session = agent._get_session(params.get("sessionId"))
        app_server = attr_fn(session, "app_server")
        resources = attr_fn(app_server, "resources")
        config_mgr = attr_fn(resources, "config")
        current = attr_fn(config_mgr, "current")
        models = attr_fn(current, "models")
        rows = []
        offered_entries = []
        offered_ids = set()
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
            offered_entries.append(entry)
            offered_ids.add(alias)
        return {"models": rows, "aliases": _extract_model_aliases(offered_entries, offered_ids)}

    return complete, list_models
