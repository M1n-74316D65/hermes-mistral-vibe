"""Opt-in structured completion on the already-authenticated Vibe ACP session.

Thin facade over vibe_ext/ loaded via importlib.util.spec_from_file_location so
isolated Python mode (`python -I`, script directory absent from sys.path) works.
"""
import asyncio
import importlib.util
from pathlib import Path
import sys
from weakref import WeakKeyDictionary

_EXT_DIR = Path(__file__).resolve().parent / "vibe_ext"
_EXT_PKG = "_hermes_vibe_ext"


def _load_vibe_ext():
    pkg_spec = importlib.util.spec_from_file_location(
        _EXT_PKG, _EXT_DIR / "__init__.py", submodule_search_locations=[str(_EXT_DIR)]
    )
    if pkg_spec is None or pkg_spec.loader is None:
        raise ImportError(f"Cannot load {_EXT_DIR / '__init__.py'}")
    pkg = importlib.util.module_from_spec(pkg_spec)
    sys.modules[_EXT_PKG] = pkg
    loaded = {}
    try:
        pkg_spec.loader.exec_module(pkg)
        for name in ("common", "http_pool", "completion", "audio", "extras"):
            qualname = f"{_EXT_PKG}.{name}"
            path = _EXT_DIR / f"{name}.py"
            spec = importlib.util.spec_from_file_location(qualname, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load {path}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[qualname] = mod
            try:
                spec.loader.exec_module(mod)
            except Exception:
                sys.modules.pop(qualname, None)
                raise
            setattr(pkg, name, mod)
            loaded[name] = mod
        return loaded
    except Exception:
        for name in list(loaded):
            sys.modules.pop(f"{_EXT_PKG}.{name}", None)
        sys.modules.pop(_EXT_PKG, None)
        raise


_ext = _load_vibe_ext()
_common = _ext["common"]
_http_pool = _ext["http_pool"]
_completion = _ext["completion"]
_audio = _ext["audio"]
_extras = _ext["extras"]

METHOD = _common.METHOD
MODELS_METHOD = _common.MODELS_METHOD
TTS_METHOD = _common.TTS_METHOD
STT_METHOD = _common.STT_METHOD
VOICES_METHOD = _common.VOICES_METHOD
STT_STREAM_START_METHOD = _common.STT_STREAM_START_METHOD
STT_STREAM_CHUNK_METHOD = _common.STT_STREAM_CHUNK_METHOD
STT_STREAM_END_METHOD = _common.STT_STREAM_END_METHOD
WEB_SEARCH_METHOD = _common.WEB_SEARCH_METHOD
WEB_FETCH_METHOD = _common.WEB_FETCH_METHOD
OCR_METHOD = _common.OCR_METHOD
STATUS_METHOD = _common.STATUS_METHOD

VALID_TTS_FORMATS = _common.VALID_TTS_FORMATS
MAX_TTS_TEXT_CHARS = _common.MAX_TTS_TEXT_CHARS
MAX_STT_AUDIO_BYTES = _common.MAX_STT_AUDIO_BYTES
MAX_STT_AUDIO_B64_BYTES = _common.MAX_STT_AUDIO_B64_BYTES
DEFAULT_TTS_MODEL = _common.DEFAULT_TTS_MODEL
DEFAULT_TTS_VOICE = _common.DEFAULT_TTS_VOICE
DEFAULT_STT_MODEL = _common.DEFAULT_STT_MODEL
DEFAULT_REALTIME_STT_MODEL = _common.DEFAULT_REALTIME_STT_MODEL
DEFAULT_AUDIO_TIMEOUT = _common.DEFAULT_AUDIO_TIMEOUT
DEFAULT_VOICES_TIMEOUT = _common.DEFAULT_VOICES_TIMEOUT
DEFAULT_STT_STREAM_TIMEOUT = _common.DEFAULT_STT_STREAM_TIMEOUT
MAX_STT_STREAM_QUEUE = _common.MAX_STT_STREAM_QUEUE
_EMPTY_RECORDING_MARKER = _common._EMPTY_RECORDING_MARKER
DEFAULT_MISTRAL_SERVER_URL = _common.DEFAULT_MISTRAL_SERVER_URL

DEFAULT_WEB_SEARCH_MODEL = _common.DEFAULT_WEB_SEARCH_MODEL
MAX_WEB_SEARCH_QUERY_CHARS = _common.MAX_WEB_SEARCH_QUERY_CHARS
MAX_WEB_SEARCH_LIMIT = _common.MAX_WEB_SEARCH_LIMIT
DEFAULT_WEB_SEARCH_LIMIT = _common.DEFAULT_WEB_SEARCH_LIMIT
MAX_WEB_FETCH_URLS = _common.MAX_WEB_FETCH_URLS
DEFAULT_WEB_FETCH_MAX_CHARS = _common.DEFAULT_WEB_FETCH_MAX_CHARS
MAX_WEB_FETCH_MAX_CHARS = _common.MAX_WEB_FETCH_MAX_CHARS
DEFAULT_WEB_FETCH_TIMEOUT = _common.DEFAULT_WEB_FETCH_TIMEOUT
DEFAULT_OCR_MODEL = _common.DEFAULT_OCR_MODEL
MAX_OCR_DOCUMENT_BYTES = _common.MAX_OCR_DOCUMENT_BYTES
MAX_OCR_DOCUMENT_B64_BYTES = _common.MAX_OCR_DOCUMENT_B64_BYTES
ALLOWED_OCR_DOC_MIMES = _common.ALLOWED_OCR_DOC_MIMES
VALID_OCR_TABLE_FORMATS = _common.VALID_OCR_TABLE_FORMATS
DEFAULT_STATUS_TIMEOUT = _common.DEFAULT_STATUS_TIMEOUT

_timeout = asyncio.timeout  # tests replace this; every timeout of the extension goes through it
DEFAULT_TIMEOUTS = _common.DEFAULT_TIMEOUTS
_AFFINITY = _common._AFFINITY
ALLOWED_IMAGE_MIMES = _common.ALLOWED_IMAGE_MIMES
MAX_IMAGE_B64_BYTES = _common.MAX_IMAGE_B64_BYTES
_DATA_IMAGE_RE = _common._DATA_IMAGE_RE
_ASCII_WS = _common._ASCII_WS
_AUDIO_ID_RE = _common._AUDIO_ID_RE
_AUDIO_FILE_NAME_RE = _common._AUDIO_FILE_NAME_RE
_AUDIO_LANG_RE = _common._AUDIO_LANG_RE
_ASR_PREFIX_RE = _common._ASR_PREFIX_RE
_VERSION_PATH_RE = _common._VERSION_PATH_RE
_OCR_PAGES_STR_RE = _common._OCR_PAGES_STR_RE
_OCR_MIME_DEFAULT_NAMES = _common._OCR_MIME_DEFAULT_NAMES
_BEARER_RE = _common._BEARER_RE
_WS_OR_CTRL_RE = _common._WS_OR_CTRL_RE
_NUMERIC_IPV4_LABEL_RE = _common._NUMERIC_IPV4_LABEL_RE
REQUEST_THINKING = _common.REQUEST_THINKING

_ADAPTERS = _common._ADAPTERS
_STT_CLEANUPS = WeakKeyDictionary()

_AuthRequired = _common._AuthRequired
_Unauthorized401 = _common._Unauthorized401
_StreamRestart = _common._StreamRestart

_is_numeric_host_literal = _common._is_numeric_host_literal
file_result_for_model = _common.file_result_for_model
parse_image_url = _common.parse_image_url
prepare_messages = _common.prepare_messages
prepare_tools = _common.prepare_tools
resolve_timeouts = _common.resolve_timeouts
resolve_affinity = _common.resolve_affinity
effective_context_length = _common.effective_context_length
call_type_for = _common.call_type_for
_cut = _common._cut
backend_failure = _common.backend_failure
stream_failure = _common.stream_failure
_failure = _common._failure
_validate_optional_audio_id = _common._validate_optional_audio_id
_validate_audio_timeout = _common._validate_audio_timeout
_normalize_http_url = _common._normalize_http_url
_safe_chain = _common._safe_chain
_normalize_for_redaction = _common._normalize_for_redaction
_sanitize_error_text = _common._sanitize_error_text
_endpoint_host = _common._endpoint_host
platform_server_url = _common.platform_server_url
audio_server_url = _common.audio_server_url
strip_asr_prefix = _common.strip_asr_prefix

borrow_http_client = _http_pool.borrow_http_client

_CHAT_EXTRA_KWARGS = _completion._CHAT_EXTRA_KWARGS
validate_tool_choice = _completion.validate_tool_choice
validate_response_format = _completion.validate_response_format
validate_extra_sampling = _completion.validate_extra_sampling
install_chat_kwarg_wrappers = _completion.install_chat_kwarg_wrappers

validate_voices_params = _audio.validate_voices_params
validate_tts_params = _audio.validate_tts_params
validate_stt_params = _audio.validate_stt_params
validate_stt_stream_start_params = _audio.validate_stt_stream_start_params
validate_stt_stream_chunk_params = _audio.validate_stt_stream_chunk_params
validate_stt_stream_end_params = _audio.validate_stt_stream_end_params

validate_web_search_params = _extras.validate_web_search_params
validate_web_fetch_url = _extras.validate_web_fetch_url
validate_web_fetch_params = _extras.validate_web_fetch_params
_validate_ocr_url = _extras._validate_ocr_url
_validate_ocr_pages = _extras._validate_ocr_pages
validate_ocr_params = _extras.validate_ocr_params
validate_status_params = _extras.validate_status_params


def install(agent_class):
    """Hook F: Hermes' completions run on the session's own Vibe 3.2.8 unified runtime."""
    import functools
    from typing import Literal

    import httpx2
    import pydantic
    from acp import RequestError
    from acp.schema import AgentMessageChunk, AgentThoughtChunk, TextContentBlock
    from mistralai.client import Mistral
    from mistralai.client.chat import Chat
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
    from mistralai_vibe_local_harness.vibe.adapters import mistral as mistral_adapter
    from vibe.acp.exceptions import InvalidRequestError
    from vibe.app_server._billing import BudgetResult, SubscriptionResult
    from vibe.app_server._unified_harness_backend_adapter import UnifiedHarnessBackendAdapter
    from vibe.app_server.web_tools._web_fetch import (
        WebFetchArgs,
        WebFetchError,
        resolved_web_fetch_config,
        run_web_fetch,
    )
    from vibe.app_server.web_tools._web_search import (
        WEB_SEARCH_INSTRUCTIONS,
        WebSearchError,
        parse_web_search_response,
    )
    from vibe.utils.http import VibeAsyncHTTPClient, build_ssl_context, get_user_agent

    provider_stream_error = mistral_adapter.ProviderStreamError
    execute_mistral_completion = mistral_adapter.execute_mistral_completion
    sampling_fn = getattr(mistral_adapter, "_sampling", None)
    unused_sync_client = getattr(mistral_adapter, "UNUSED_SYNC_HTTP_CLIENT", None)

    RUNTIME_ERROR = "Hermes native completion requires Vibe's unified session runtime"

    class _ToolFunction(pydantic.BaseModel):
        name: str
        description: str = ""
        parameters: dict = {}

    class _ToolRow(pydantic.BaseModel):
        type: Literal["function"]
        function: _ToolFunction

    rust_message = pydantic.TypeAdapter(RustMessage)

    def _attr(obj, name):
        return _common._attr(obj, name, InvalidRequestError, RUNTIME_ERROR)

    def get_timeout():
        return _timeout

    deps = {
        "adapters": _ADAPTERS,
        "attr_fn": _attr,
        "get_timeout": get_timeout,
        "invalid_exc": InvalidRequestError,
        "request_error": RequestError,
        "runtime_error": RUNTIME_ERROR,
        "httpx2": httpx2,
        "pydantic": pydantic,
        "agent_message_chunk": AgentMessageChunk,
        "agent_thought_chunk": AgentThoughtChunk,
        "text_content_block": TextContentBlock,
        "mistral_cls": Mistral,
        "mistral_error": MistralError,
        "backoff_strategy": BackoffStrategy,
        "retry_config": RetryConfig,
        "provider_auth_required": ProviderAuthRequired,
        "provider_stream_error": provider_stream_error,
        "execute_mistral_completion": execute_mistral_completion,
        "sampling_fn": sampling_fn,
        "vibe_client_cls": VibeAsyncHTTPClient,
        "build_ssl_context": build_ssl_context,
        "get_user_agent": get_user_agent,
        "unused_sync_client": unused_sync_client,
        "web_search_instructions": WEB_SEARCH_INSTRUCTIONS,
        "web_search_error": WebSearchError,
        "parse_web_search_response": parse_web_search_response,
        "web_fetch_args": WebFetchArgs,
        "web_fetch_error": WebFetchError,
        "resolved_web_fetch_config": resolved_web_fetch_config,
        "run_web_fetch": run_web_fetch,
        "subscription_result": SubscriptionResult,
        "budget_result": BudgetResult,
        "rust_message": rust_message,
        "tool_row_cls": _ToolRow,
        "rust_tool_definition": RustToolDefinition,
        "rust_image_content_block": RustImageContentBlock,
        "rust_text_content_block": RustTextContentBlock,
        "rust_reasoning_part": RustReasoningPart,
        "rust_reasoning_text_content": RustReasoningTextContent,
        "rust_completion_tool_call_part": RustCompletionResultToolCallPart,
    }
    run_mistral_sdk = _http_pool.make_sdk_runner(deps)
    run_mistral_http = _http_pool.make_http_runner(deps)
    deps["run_mistral_sdk"] = run_mistral_sdk
    deps["run_mistral_http"] = run_mistral_http

    complete, list_models = _completion.make_completion_handlers(deps)
    (
        synthesize_speech,
        transcribe_audio_rpc,
        list_voices_rpc,
        stt_stream_start,
        stt_stream_chunk,
        stt_stream_end,
        cleanup_stt_streams,
    ) = _audio.make_audio_handlers(deps)
    run_web_search_rpc, process_ocr_rpc, vibe_status_rpc, run_web_fetch_rpc = _extras.make_extras_handlers(deps)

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

    async def extension(self, method, params):
        if method == MODELS_METHOD:
            try:
                return await list_models(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes model listing failed ({type(exc).__name__})"}) from exc
        if method == VOICES_METHOD:
            try:
                return await list_voices_rpc(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes voices listing failed ({type(exc).__name__})"}) from exc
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
        if method == STT_STREAM_START_METHOD:
            try:
                return await stt_stream_start(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes STT stream start failed ({type(exc).__name__})"}) from exc
        if method == STT_STREAM_CHUNK_METHOD:
            try:
                return await stt_stream_chunk(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes STT stream chunk failed ({type(exc).__name__})"}) from exc
        if method == STT_STREAM_END_METHOD:
            try:
                return await stt_stream_end(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes STT stream end failed ({type(exc).__name__})"}) from exc
        if method == WEB_SEARCH_METHOD:
            try:
                return await run_web_search_rpc(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes web search failed ({type(exc).__name__})"}) from exc
        if method == WEB_FETCH_METHOD:
            try:
                return await run_web_fetch_rpc(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes web fetch failed ({type(exc).__name__})"}) from exc
        if method == OCR_METHOD:
            try:
                return await process_ocr_rpc(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes OCR failed ({type(exc).__name__})"}) from exc
        if method == STATUS_METHOD:
            try:
                return await vibe_status_rpc(self, params)
            except RequestError:
                raise
            except Exception as exc:
                raise RequestError.internal_error(
                    {"details": f"Hermes status failed ({type(exc).__name__})"}) from exc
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
    _completion.install_chat_kwarg_wrappers(Chat)
    original_close = getattr(agent_class, "close_session", None)
    if original_close is not None and not getattr(original_close, "_hermes_stt_close_wrapped", False):
        @functools.wraps(original_close)
        async def closing_session(self, session_id, *args, **kwargs):
            try:
                return await original_close(self, session_id, *args, **kwargs)
            finally:
                for cls in type(self).__mro__:
                    cleanup = _STT_CLEANUPS.get(cls)
                    if callable(cleanup):
                        await cleanup(session_id)
                        break

        closing_session._hermes_stt_close_wrapped = True
        agent_class.close_session = closing_session
    _STT_CLEANUPS[agent_class] = cleanup_stt_streams
    agent_class.ext_method = extension
    agent_class.prompt = reject_prompt
