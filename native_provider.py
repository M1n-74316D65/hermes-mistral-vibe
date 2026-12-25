"""Hermes-side client for structured inference through the local Vibe ACP extension."""
import hashlib
import logging
import math
import os
import re
from pathlib import Path
from time import monotonic
from types import SimpleNamespace as NS

METHOD = "_hermes/v1/complete"
MODELS_METHOD = "_hermes/v1/models"
FIRST_TOKEN_ENV = "MISTRAL_ACP_FIRST_TOKEN_TIMEOUT"
IDLE_ENV = "MISTRAL_ACP_IDLE_TIMEOUT"
STALL_MARGIN = 5.0  # lets Vibe report its own timeout first

log = logging.getLogger("agent.vibe_acp")
_MODEL_NAME = re.compile(r"[A-Za-z0-9._:/-]{1,80}")
_AFFINITY = re.compile(r"[0-9a-f]{64}")
OFFERED_LIMIT = 32
# The reasoning words the client passes to Vibe's extension (r13b B9); any other value is not sent.
REASONING_WORDS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def offered_models(session, disabled=None):
    """The models a Vibe session offers, as new {"id": str, "label": str} dicts in Vibe's order.

    Only the first configOptions item whose id or category is "model" is read, and entries are
    read only while fewer than OFFERED_LIMIT rows are kept, so an entry past the limit is never
    touched. An entry is kept when it is a dict, disabled(entry) is false (when disabled is
    given), its value is a str that fully matches _MODEL_NAME and was not kept before. The label
    is the entry's name when that is a str of 1 to 80 printable ASCII characters (space to ~)
    equal to name.strip(), otherwise the id. Pure: it never raises on JSON-shaped input, never
    changes it and keeps no state between calls.
    """
    if not isinstance(session, dict):
        return []
    config_options = session.get("configOptions")
    if not isinstance(config_options, list):
        return []
    option = None
    for item in config_options:
        if isinstance(item, dict) and "model" in (item.get("id"), item.get("category")):
            option = item
            break
    if option is None:
        return []
    options = option.get("options")
    if not isinstance(options, list):
        return []
    rows = []
    kept = set()
    for entry in options:
        if len(rows) >= OFFERED_LIMIT:
            break
        if not isinstance(entry, dict):
            continue
        if disabled is not None and disabled(entry):
            continue
        value = entry.get("value")
        if not isinstance(value, str) or not _MODEL_NAME.fullmatch(value) or value in kept:
            continue
        kept.add(value)
        name = entry.get("name")
        label = value
        if (isinstance(name, str) and 1 <= len(name) <= 80 and name == name.strip()
                and all(" " <= char <= "~" for char in name)):
            label = name
        rows.append({"id": value, "label": label})
    return rows


def parse_model_metadata(payload):
    """Validate _hermes/v1/models output into {id: {"contextLength": int|None, "supportsImages": bool}}.

    Pure: never raises on JSON-shaped input and stops reading once OFFERED_LIMIT models are kept.
    """
    if not isinstance(payload, dict):
        return {}
    models = payload.get("models")
    if not isinstance(models, list):
        return {}
    result = {}
    for entry in models:
        if len(result) >= OFFERED_LIMIT:
            break
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not _MODEL_NAME.fullmatch(model_id) or model_id in result:
            continue
        raw_ctx = entry.get("contextLength")
        ctx = (raw_ctx if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool)
               and 1024 <= raw_ctx <= 10_000_000 else None)
        raw_img = entry.get("supportsImages")
        result[model_id] = {"contextLength": ctx, "supportsImages": raw_img if isinstance(raw_img, bool) else False}
    return result


ALIASES_LIMIT = 64


def parse_model_aliases(payload, offered_ids=None):
    """Validate _hermes/v1/models aliases into {alias: target_id} (at most ALIASES_LIMIT entries).

    Pure: never raises on JSON-shaped input. When offered_ids is given, keys must not be offered
    ids and values must be offered ids.
    """
    if not isinstance(payload, dict):
        return {}
    raw = payload.get("aliases")
    if not isinstance(raw, dict):
        return {}
    offered = set(offered_ids) if offered_ids is not None else None
    result = {}
    for key, value in raw.items():
        if len(result) >= ALIASES_LIMIT:
            break
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if key == value or not _MODEL_NAME.fullmatch(key) or not _MODEL_NAME.fullmatch(value):
            continue
        if offered is not None and (key in offered or value not in offered):
            continue
        result[key] = value
    return result


def repair_launcher(command, default):
    """Only replace a missing Hermes snapshot launcher, not a custom override."""
    if not command:
        return command
    path = Path(command)
    parts = path.parts
    if (len(parts) >= 6 and parts[-6:-4] == ("runtime", "provider-plugins")
            and parts[-4].startswith(("owned-", "unswept-"))
            and parts[-3].startswith("_hermes_user_provider_")
            and parts[-2:] == ("mistral-acp", "vibe-acp-local")
            and not path.exists()):
        return default
    return command


def stable_command_key(command):
    """Pool-key form of a launcher path, stable across Hermes processes.

    Hermes materializes each plugin into a per-process staging directory
    (``runtime/provider-plugins/owned-<random>/...``), so the absolute launcher
    path differs on every start. Keying the warm pool on it would spawn a fresh
    Vibe worker for every process and never reuse one. Collapse the staging
    prefix to a constant; a custom launcher outside that tree keeps its path.
    """
    if not command:
        return command
    parts = Path(command).parts
    if (len(parts) >= 6 and parts[-6:-4] == ("runtime", "provider-plugins")
            and parts[-4].startswith(("owned-", "unswept-"))
            and parts[-3].startswith("_hermes_user_provider_")
            and parts[-2:] == ("mistral-acp", "vibe-acp-local")):
        return "<plugin>/vibe-acp-local"
    return str(command)


def read_timeouts(environ):
    """The stream windows Hermes sends to Vibe, from the operator's environment."""
    timeouts = {}
    for key, name, default in (("firstToken", FIRST_TOKEN_ENV, 120.0), ("idle", IDLE_ENV, 35.0)):
        raw = environ.get(name)
        value = default
        if raw:
            try:
                parsed = float(raw)
            except (TypeError, ValueError, OverflowError):
                parsed = math.nan
            if math.isfinite(parsed) and 1 <= parsed <= 3600:
                value = parsed
            else:
                log.warning("Ignoring invalid %s; using %gs", name, default)
        timeouts[key] = value
    return timeouts


def affinity_key():
    """A SHA-256 of Hermes' conversation scope for Vibe's x-affinity header, else None.

    Only the hash leaves the machine, never the raw Hermes id. Read in the caller's thread, where Hermes'
    ContextVars hold the conversation.
    """
    try:
        from agent.portal_tags import get_affinity_scope, get_conversation_context
    except ImportError:
        return None
    scope = get_affinity_scope() or get_conversation_context()
    if not isinstance(scope, str) or not scope:
        return None
    try:
        data = ("hermes-mistral-acp:" + scope).encode("utf-8")
    except UnicodeEncodeError:
        return None
    return hashlib.sha256(data).hexdigest()


def _count(usage, name):
    """A token count of Vibe's usage as written in the usage line: a non-negative int, else `?`."""
    value = usage.get(name) if isinstance(usage, dict) else None
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return str(value)
    return "?"


def usage_line(result, *, stream, messages, affinity):
    """The usage line of one successful call: a checked model name, fixed words, counts and a hash prefix.

    Built from Vibe's result and the call's own values only: never a key, a session id or any message, tool or
    reasoning text, so the line is safe in agent.log.
    """
    result = result if isinstance(result, dict) else {}
    model = result.get("model")
    if not (isinstance(model, str) and _MODEL_NAME.fullmatch(model)):
        model = "other"
    usage = result.get("usage")
    secondary = (isinstance(messages, list) and messages and isinstance(messages[-1], dict)
                 and messages[-1].get("role") == "tool")
    prefix = affinity[:12] if isinstance(affinity, str) and _AFFINITY.fullmatch(affinity) else "none"
    return (f"Vibe ACP usage: model={model} mode={'stream' if stream else 'nonstream'} "
            f"call_type={'secondary_call' if secondary else 'main_call'} "
            f"prompt_tokens={_count(usage, 'prompt_tokens')} completion_tokens={_count(usage, 'completion_tokens')} "
            f"cached_tokens={_count(usage, 'cached_tokens')} affinity={prefix}")


def response_from_wire(result, *, stream):
    if not isinstance(result, dict) or not isinstance(result.get("message"), dict):
        raise RuntimeError("Vibe returned an invalid structured completion")
    message = result["message"]
    calls = []
    for raw in message.get("tool_calls") or []:
        function = raw["function"]
        call_id, name, args = raw.get("id"), function.get("name"), function.get("arguments")
        if not call_id or not name or not isinstance(args, str):
            raise RuntimeError("Vibe returned an incomplete native tool call")
        calls.append(NS(id=call_id, call_id=call_id, type="function",
                        function=NS(name=name, arguments=args)))
    finish = result.get("finishReason")
    finish = "tool_calls" if calls else "length" if finish in {"length", "max_tokens"} else "stop"
    raw_usage = result["usage"]
    usage = NS(prompt_tokens=raw_usage["prompt_tokens"], completion_tokens=raw_usage["completion_tokens"],
               total_tokens=raw_usage["prompt_tokens"] + raw_usage["completion_tokens"],
               prompt_tokens_details=NS(cached_tokens=raw_usage.get("cached_tokens", 0)))
    model = result["model"]
    answer = NS(content=message.get("content"), reasoning_content=message.get("reasoning_content"),
                reasoning=message.get("reasoning_content"), reasoning_details=None, tool_calls=calls or None)
    if not stream:
        return NS(model=model, usage=usage, choices=[NS(message=answer, finish_reason=finish)])
    answer.tool_calls = [NS(index=i, **vars(call)) for i, call in enumerate(calls)] or None
    return [NS(model=model, usage=None, choices=[NS(index=0, delta=answer, finish_reason=finish)]),
            NS(model=model, usage=usage, choices=[])]


def _pool_home():
    from agent.secret_scope import is_multiplex_active
    from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
    from hermes_scope import current_state

    state = current_state()
    scope, secrets = state.scope, state.secrets
    home = hermes_home_key(get_hermes_home())
    launch = hermes_home_key(get_routing_process_hermes_home())
    if home != launch or (scope is not None and not scope.is_local):
        return None
    if scope is not None and hermes_home_key(scope.home()) != home:
        return None
    if secrets is not None and secrets.profile_home and hermes_home_key(secrets.profile_home) != home:
        return None
    # The launch profile's secrets are deliberately unstamped. A complete,
    # local runtime scope proves identity without allowing unbound reuse.
    if is_multiplex_active() and (scope is None or secrets is None):
        return None
    return home


def client_class(base, stream_context, live, warm=None):
    class NativeVibeClient(base):
        marker_base_url = "process://mistral-vibe-native"
        placeholder_model = "mistral-acp-native"

        def _create_chat_completion(self, *, model=None, messages=None, tools=None,
                                    tool_choice=None, timeout=None, stream=False, **options):
            requested = str(model or "").strip()
            if not requested or requested in {self.placeholder_model, "mistral-acp"}:
                requested = None
            candidates = [timeout] if isinstance(timeout, (int, float)) else [
                getattr(timeout, name, None) for name in ("read", "connect", "write", "pool")
            ]
            seconds = max((t for t in candidates if isinstance(t, (int, float)) and t > 0), default=120.0)
            deadline = monotonic() + seconds
            timeouts = read_timeouts(os.environ)
            affinity = affinity_key()

            def invoke(session, request, sink, *, thoughts=False):
                self._select_requested_model(session, request, requested)
                payload = dict(sessionId=session["sessionId"], model=requested, messages=messages or [],
                               tools=tools or [], toolChoice=tool_choice, stream=stream)
                if options.get("temperature") is not None:
                    payload["temperature"] = options["temperature"]
                effort = options.get("reasoning_effort")
                if isinstance(effort, str) and effort in REASONING_WORDS:
                    payload["reasoning"] = effort
                if (limit := options.get("max_tokens") or options.get("max_completion_tokens")) is not None:
                    payload["maxTokens"] = limit
                if options.get("response_format") is not None:
                    payload["responseFormat"] = options["response_format"]
                if options.get("top_p") is not None:
                    payload["topP"] = options["top_p"]
                if options.get("stop") is not None:
                    payload["stop"] = options["stop"]
                if options.get("parallel_tool_calls") is not None:
                    payload["parallelToolCalls"] = options["parallel_tool_calls"]
                # Vibe refuses a total above one day and would fall back to its 120 s default.
                payload["timeouts"] = dict(timeouts, total=min(86400.0, max(1.0, deadline - monotonic() - 2.0)))
                if affinity is not None:
                    payload["affinity"] = affinity
                request_kwargs = dict(text_parts=live.StreamText(sink) if sink is not None else None)
                if thoughts:
                    request_kwargs["thought_parts"] = live.StreamThought(sink) if sink is not None else None
                result = request(METHOD, payload, **request_kwargs)
                if requested and result.get("model") != requested:
                    raise RuntimeError("Vibe ACP answered with a different model than requested")
                response = response_from_wire(result, stream=stream)
                # One INFO line per successful call (Hermes writes INFO to agent.log): counts only, never content.
                log.info("%s", usage_line(result, stream=stream, messages=messages, affinity=affinity))
                return response

            def complete(sink):
                home = _pool_home() if warm is not None else None
                if warm is not None and home is None:
                    raise RuntimeError('Mistral Vibe ACP is available only in the local launch profile')
                if warm is not None:
                    key = (home, stable_command_key(self._acp_command), tuple(self._acp_args),
                           self._acp_cwd, requested)
                    worker_type = warm.Worker

                    def create():
                        # A pool worker outlives the disposable SDK wrapper for a single call.
                        owner = type(self)(acp_command=self._acp_command, acp_args=self._acp_args,
                                           acp_cwd=self._acp_cwd)
                        return worker_type(owner)

                    with warm.POOL.lease(key, create, deadline, sink) as worker:
                        def request(method, params, **kwargs):
                            if method == METHOD and stream:
                                windows = dict(first_stall_seconds=timeouts["firstToken"] + STALL_MARGIN,
                                               stall_seconds=timeouts["idle"] + STALL_MARGIN)
                            else:
                                windows = dict(first_stall_seconds=None, stall_seconds=None)
                            return worker.request(method, params, deadline=deadline, **windows, **kwargs)
                        result = invoke(worker.session, request, sink, thoughts=True)
                        if requested:
                            option = self._model_option(worker.session)
                            option["currentValue"] = requested
                        return result
                token = stream_context.set(sink)
                started = monotonic()
                try:
                    with self._session(max(0, deadline - monotonic()), allow_file_requests=False) as (session, request):
                        if warm is not None:
                            warm.log_ready('one-shot', started)
                        return invoke(session, request, sink)
                finally:
                    stream_context.reset(token)

            return live.LiveStream(complete, requested or self.placeholder_model, structured=True) if stream else complete(None)

    return NativeVibeClient
