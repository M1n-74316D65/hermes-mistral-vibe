"""Audio (TTS, STT, voices, and realtime STT) validation and RPC handlers for vibe_ext."""
import asyncio
import base64
import binascii
from contextlib import suppress
from dataclasses import dataclass, field
import math
import re
from uuid import uuid4

from .common import (
    DEFAULT_REALTIME_STT_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_STT_STREAM_TIMEOUT,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    DEFAULT_VOICES_TIMEOUT,
    MAX_STT_AUDIO_B64_BYTES,
    MAX_STT_AUDIO_BYTES,
    MAX_STT_STREAM_QUEUE,
    MAX_TTS_TEXT_CHARS,
    VALID_TTS_FORMATS,
    _ASCII_WS,
    _AUDIO_FILE_NAME_RE,
    _AUDIO_ID_RE,
    _AUDIO_LANG_RE,
    _EMPTY_RECORDING_MARKER,
    _cut,
    _normalize_for_redaction,
    _safe_chain,
    _sanitize_error_text,
    _validate_audio_timeout,
    _validate_optional_audio_id,
    audio_server_url,
    strip_asr_prefix,
)
from .http_pool import borrow_http_client, resolve_adapter_config

_STREAM_ID_RE = re.compile(r"^[0-9a-f]{32}\Z")
_VALID_VOICE_GENDERS = frozenset({"female", "male", "neutral"})
_MAX_STT_STREAMS_PER_SESSION = 4


@dataclass
class _RealtimeSttState:
    session_id: str
    stream_id: str
    model: str
    queue: asyncio.Queue
    deltas: list[str] = field(default_factory=list)
    task: asyncio.Task | None = None
    total_bytes: int = 0
    ending: bool = False
    error: str | None = None


def _validate_bounded_timeout(value, *, default, low, high, label):
    if value is None:
        return default
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and low <= value <= high and math.isfinite(value)):
        return float(value)
    raise ValueError(f"Invalid {label} timeout")


def _validate_stream_id(value):
    if not isinstance(value, str) or not _STREAM_ID_RE.fullmatch(value):
        raise ValueError("Invalid STT stream ID")
    return value


def _decode_stt_audio_b64(raw_b64):
    if not isinstance(raw_b64, str):
        raise ValueError("Invalid STT audio data")
    if len(raw_b64) > MAX_STT_AUDIO_B64_BYTES:
        raise ValueError("STT audio data exceeds maximum size")
    cleaned = raw_b64.translate(_ASCII_WS)
    if not cleaned:
        raise ValueError("Empty STT audio data")
    try:
        audio_bytes = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("Invalid base64 STT audio data") from None
    if not audio_bytes:
        raise ValueError("Empty STT audio data")
    if len(audio_bytes) > MAX_STT_AUDIO_BYTES:
        raise ValueError("STT audio exceeds maximum size")
    return audio_bytes


def _validate_optional_lang(raw_lang):
    if raw_lang is None:
        return None
    if isinstance(raw_lang, str) and _AUDIO_LANG_RE.fullmatch(raw_lang):
        return raw_lang
    raise ValueError("Invalid STT language")


def validate_voices_params(params):
    """Validate hermes/v1/voices request params without echoing untrusted payloads."""
    if not isinstance(params, dict):
        raise ValueError("Invalid voices request parameters")
    raw_limit = params.get("limit")
    if raw_limit is None:
        limit = 50
    elif isinstance(raw_limit, int) and not isinstance(raw_limit, bool) and 1 <= raw_limit <= 100:
        limit = raw_limit
    else:
        raise ValueError("Invalid voices limit")
    timeout = _validate_bounded_timeout(
        params.get("timeout"), default=DEFAULT_VOICES_TIMEOUT, low=1, high=60, label="voices",
    )
    return {"limit": limit, "timeout": float(timeout)}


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
    raw_stream = params.get("stream")
    if raw_stream is None:
        stream = False
    elif isinstance(raw_stream, bool):
        stream = raw_stream
    else:
        raise ValueError("Invalid TTS stream flag")
    return {
        "text": stripped,
        "model": _validate_optional_audio_id(params.get("model"), "TTS model"),
        "voice": _validate_optional_audio_id(params.get("voice"), "TTS voice"),
        "format": fmt,
        "timeout": _validate_audio_timeout(params.get("timeout")),
        "stream": stream,
    }


def validate_stt_params(params):
    """Validate hermes/v1/stt request params without echoing base64 or filenames."""
    if not isinstance(params, dict):
        raise ValueError("Invalid STT request parameters")
    audio_bytes = _decode_stt_audio_b64(params.get("audioBase64"))
    raw_name = params.get("fileName")
    file_name = "audio.ogg"
    if isinstance(raw_name, str):
        base = raw_name.replace("\\", "/").rsplit("/", 1)[-1]
        if base not in (".", "..") and _AUDIO_FILE_NAME_RE.fullmatch(base):
            file_name = base
    return {
        "audio_bytes": audio_bytes,
        "file_name": file_name,
        "model": _validate_optional_audio_id(params.get("model"), "STT model"),
        "language": _validate_optional_lang(params.get("language")),
        "timeout": _validate_audio_timeout(params.get("timeout")),
    }


def validate_stt_stream_start_params(params):
    """Validate hermes/v1/stt_stream_start request params without echoing untrusted payloads."""
    if not isinstance(params, dict):
        raise ValueError("Invalid STT stream request parameters")
    return {
        "model": _validate_optional_audio_id(params.get("model"), "STT model"),
        "language": _validate_optional_lang(params.get("language")),
        "timeout": _validate_bounded_timeout(
            params.get("timeout"), default=DEFAULT_STT_STREAM_TIMEOUT, low=1, high=300, label="STT stream",
        ),
    }


def validate_stt_stream_chunk_params(params):
    """Validate hermes/v1/stt_stream_chunk request params without echoing base64."""
    if not isinstance(params, dict):
        raise ValueError("Invalid STT stream chunk parameters")
    return {
        "stream_id": _validate_stream_id(params.get("streamId")),
        "audio_bytes": _decode_stt_audio_b64(params.get("audioBase64")),
    }


def validate_stt_stream_end_params(params):
    """Validate hermes/v1/stt_stream_end request params without echoing untrusted payloads."""
    if not isinstance(params, dict):
        raise ValueError("Invalid STT stream end parameters")
    return {
        "stream_id": _validate_stream_id(params.get("streamId")),
        "timeout": _validate_bounded_timeout(
            params.get("timeout"), default=30.0, low=1, high=120, label="STT stream",
        ),
    }


def make_audio_handlers(deps):
    """Return audio RPC handlers and session cleanup callback wired to run_mistral_sdk."""
    adapters = deps["adapters"]
    attr_fn = deps["attr_fn"]
    get_timeout = deps["get_timeout"]
    invalid_exc = deps["invalid_exc"]
    request_error = deps["request_error"]
    runtime_error = deps["runtime_error"]
    run_mistral_sdk = deps["run_mistral_sdk"]
    httpx2_mod = deps["httpx2"]
    mistral_cls = deps["mistral_cls"]
    backoff_strategy = deps["backoff_strategy"]
    retry_config = deps["retry_config"]
    provider_auth_required = deps["provider_auth_required"]
    vibe_client_cls = deps["vibe_client_cls"]
    build_ssl_context_fn = deps["build_ssl_context"]
    get_user_agent_fn = deps["get_user_agent"]
    unused_sync_client = deps["unused_sync_client"]
    agent_message_chunk = deps["agent_message_chunk"]
    text_content_block = deps["text_content_block"]

    stt_streams: dict[tuple[str, str], _RealtimeSttState] = {}

    async def cleanup_stt_streams(session_id):
        if not isinstance(session_id, str):
            return
        stale_keys = [key for key in stt_streams if key[0] == session_id]
        tasks = []
        for key in stale_keys:
            state = stt_streams.pop(key, None)
            if state is not None and state.task is not None and not state.task.done():
                state.task.cancel()
                tasks.append(state.task)
        for task in tasks:
            with suppress(asyncio.CancelledError, Exception):
                await task

    async def list_voices_rpc(agent, params):
        try:
            req = validate_voices_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None

        async def call_voices(client, headers, session, config):
            resp = await client.audio.voices.list_async(
                limit=req["limit"],
                offset=0,
                http_headers=headers,
                timeout_ms=int(req["timeout"] * 1000),
            )
            items = getattr(resp, "items", None) or []
            rows = []
            for item in items:
                if len(rows) >= req["limit"]:
                    break
                vid = getattr(item, "id", None)
                if not isinstance(vid, str) or not _AUDIO_ID_RE.fullmatch(vid):
                    continue
                raw_name = getattr(item, "name", None)
                cleaned_name = (
                    _normalize_for_redaction(raw_name)[:120].strip() if isinstance(raw_name, str) else ""
                )
                name = cleaned_name or vid
                raw_langs = getattr(item, "languages", None)
                langs = (
                    [lang for lang in raw_langs if isinstance(lang, str) and _AUDIO_LANG_RE.fullmatch(lang)]
                    if isinstance(raw_langs, (list, tuple)) else []
                )
                raw_gender = getattr(item, "gender", None)
                gender = raw_gender if raw_gender in _VALID_VOICE_GENDERS else None
                rows.append({"id": vid, "name": name, "languages": langs, "gender": gender})
            return {"voices": rows}

        return await run_mistral_sdk(
            agent, params, req["timeout"], call_voices,
            server_url_fn=audio_server_url,
            backend_error="Hermes audio requires Vibe's Mistral backend",
            timeout_label="audio",
        )

    async def synthesize_speech(agent, params):
        try:
            req = validate_tts_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None

        def _resolve_tts_defaults(session):
            speech_model = _safe_chain(session, "app_server", "resources", "config", "current", "speech", "model")
            default_model = getattr(speech_model, "name", None)
            default_voice = getattr(speech_model, "voice", None)
            fallback_model = (default_model if isinstance(default_model, str) and _AUDIO_ID_RE.fullmatch(default_model)
                              else DEFAULT_TTS_MODEL)
            fallback_voice = (default_voice if isinstance(default_voice, str) and _AUDIO_ID_RE.fullmatch(default_voice)
                              else DEFAULT_TTS_VOICE)
            return req["model"] or fallback_model, req["voice"] or fallback_voice

        if not req["stream"]:
            async def call_tts(client, headers, session, config):
                model, voice = _resolve_tts_defaults(session)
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

            return await run_mistral_sdk(
                agent, params, req["timeout"], call_tts,
                server_url_fn=audio_server_url,
                backend_error="Hermes audio requires Vibe's Mistral backend",
                timeout_label="audio",
            )

        async def call_tts_stream(client, headers, session, config, watchdog):
            model, voice = _resolve_tts_defaults(session)
            stream_resp = await client.audio.speech.complete_async(
                model=model,
                input=req["text"],
                voice_id=voice,
                response_format=req["format"],
                stream=True,
                http_headers=headers,
                timeout_ms=int(req["timeout"] * 1000),
            )
            stream_id = uuid4().hex
            chunk_count = 0

            async def _consume(aiter):
                nonlocal chunk_count
                async for event in aiter:
                    payload = getattr(event, "data", None)
                    if payload is None:
                        payload = event
                    if getattr(payload, "type", None) != "speech.audio.delta":
                        continue
                    raw_audio = getattr(payload, "audio_data", None)
                    if not isinstance(raw_audio, str):
                        raise RuntimeError("Invalid TTS audio response")
                    cleaned = raw_audio.translate(_ASCII_WS)
                    if not cleaned:
                        continue
                    try:
                        decoded = base64.b64decode(cleaned, validate=True)
                    except (binascii.Error, ValueError):
                        raise RuntimeError("Invalid TTS audio response") from None
                    if not decoded:
                        continue
                    if watchdog is not None and callable(getattr(watchdog, "reschedule", None)):
                        watchdog.reschedule(asyncio.get_running_loop().time() + req["timeout"])
                    chunk_count += 1
                    await agent.client.session_update(
                        session_id=session.id,
                        update=agent_message_chunk(
                            session_update="agent_message_chunk",
                            message_id=stream_id,
                            content=text_content_block(type="text", text=""),
                            field_meta={"hermes_tts_chunk": cleaned, "streamId": stream_id},
                        ),
                    )

            if hasattr(stream_resp, "__aenter__"):
                async with stream_resp as stream_iter:
                    await _consume(stream_iter)
            else:
                await _consume(stream_resp)
            if chunk_count == 0:
                raise RuntimeError("Empty TTS audio response")
            return {
                "streamed": True,
                "chunks": chunk_count,
                "format": req["format"],
                "model": model,
                "voice": voice,
                "streamId": stream_id,
            }

        return await run_mistral_sdk(
            agent, params, req["timeout"], call_tts_stream,
            server_url_fn=audio_server_url,
            backend_error="Hermes audio requires Vibe's Mistral backend",
            timeout_label="audio",
            pass_watchdog=True,
        )

    async def transcribe_audio_rpc(agent, params):
        try:
            req = validate_stt_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None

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

        return await run_mistral_sdk(
            agent, params, req["timeout"], call_stt,
            server_url_fn=audio_server_url,
            backend_error="Hermes audio requires Vibe's Mistral backend",
            timeout_label="audio",
        )

    async def stt_stream_start(agent, params):
        try:
            req = validate_stt_stream_start_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None
        session, config = resolve_adapter_config(
            agent, params, adapters=adapters, attr_fn=attr_fn,
            invalid_exc=invalid_exc, runtime_error=runtime_error,
            backend_error="Hermes audio requires Vibe's Mistral backend",
        )
        active = sum(1 for (sid, _) in stt_streams if sid == session.id)
        if active >= _MAX_STT_STREAMS_PER_SESSION:
            raise invalid_exc("Too many active STT streams")
        stt_model = _safe_chain(
            session, "app_server", "resources", "config", "current", "transcription", "model"
        )
        default_model = getattr(stt_model, "name", None)
        if (isinstance(default_model, str) and _AUDIO_ID_RE.fullmatch(default_model)
                and "realtime" in default_model.lower()):
            fallback_model = default_model
        else:
            fallback_model = DEFAULT_REALTIME_STT_MODEL
        model = req["model"] or fallback_model

        credentials = attr_fn(config, "credentials")
        try:
            async with get_timeout()(req["timeout"]):
                credential = await attr_fn(credentials, "resolve")()
        except TimeoutError as exc:
            error = invalid_exc(f"Mistral Vibe sent no audio response for {req['timeout']:g} seconds")
            error.data = {"timeout": "total", "seconds": req["timeout"]}
            raise error from exc
        if isinstance(credential, provider_auth_required):
            raise request_error.internal_error({
                "details": "Mistral Vibe sign-in required",
                "backend": {
                    "status": 401,
                    "message": "Mistral Vibe sign-in required",
                    "type": "vibe_auth_required",
                    "code": _cut(getattr(credential, "reason", None)),
                },
            })

        stream_id = uuid4().hex
        queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=MAX_STT_STREAM_QUEUE)
        state = _RealtimeSttState(session_id=session.id, stream_id=stream_id, model=model, queue=queue)
        server_url = audio_server_url(config, session)
        headers = {"user-agent": get_user_agent_fn("mistral"), **dict(attr_fn(credential, "headers"))}
        follow_redirects = attr_fn(credential, "follow_redirects")
        redact_secrets = []
        for hkey, hval in headers.items():
            if not isinstance(hval, str) or hkey.lower() == "user-agent":
                continue
            redact_secrets.append(hval)
            if hkey.lower() == "authorization" and hval.lower().startswith("bearer "):
                bearer_tok = hval[7:].strip()
                if bearer_tok:
                    redact_secrets.append(bearer_tok)
        no_retry = retry_config(
            strategy="none",
            backoff=backoff_strategy(0, 0, 0, 0),
            retry_connection_errors=False,
        )

        async def _run_stream():
            from mistralai.client.models import AudioFormat
            try:
                from mistralai.extra.realtime import UnknownRealtimeEvent
            except ImportError:
                UnknownRealtimeEvent = None

            stream_ended = False

            async def _iter_queue():
                nonlocal stream_ended
                while True:
                    item = await state.queue.get()
                    if item is None:
                        stream_ended = True
                        return
                    yield item

            try:
                async with get_timeout()(req["timeout"]):
                    async with borrow_http_client(
                        config,
                        timeout_s=req["timeout"],
                        follow_redirects=follow_redirects,
                        headers=headers,
                        httpx2_mod=httpx2_mod,
                        vibe_client_cls=vibe_client_cls,
                        build_ssl_context_fn=build_ssl_context_fn,
                        unused_sync_client=unused_sync_client,
                    ) as (http_client, sync_client):
                        client_kwargs = {
                            "api_key": "",
                            "server_url": server_url,
                            "async_client": http_client,
                            "retry_config": no_retry,
                            "timeout_ms": int(req["timeout"] * 1000),
                        }
                        if sync_client is not None:
                            client_kwargs["client"] = sync_client
                        client = mistral_cls(**client_kwargs)
                        async for event in client.audio.realtime.transcribe_stream(
                            audio_stream=_iter_queue(),
                            model=model,
                            audio_format=AudioFormat(encoding="pcm_s16le", sample_rate=16000),
                            http_headers=headers,
                            timeout_ms=int(req["timeout"] * 1000),
                        ):
                            if UnknownRealtimeEvent is not None and isinstance(event, UnknownRealtimeEvent):
                                continue
                            ev_type = getattr(event, "type", None)
                            if ev_type == "transcription.text.delta":
                                text = getattr(event, "text", None)
                                if isinstance(text, str):
                                    state.deltas.append(text)
                                    with suppress(Exception):
                                        await agent.client.session_update(
                                            session_id=session.id,
                                            update=agent_message_chunk(
                                                session_update="agent_message_chunk",
                                                message_id=stream_id,
                                                content=text_content_block(type="text", text=""),
                                                field_meta={"hermes_stt_delta": text, "streamId": stream_id},
                                            ),
                                        )
                            elif ev_type == "transcription.done":
                                break
                            elif ev_type == "error" or type(event).__name__ == "RealtimeTranscriptionError":
                                err = getattr(event, "error", None)
                                err_msg = str(getattr(err, "message", "")) if err is not None else ""
                                if _EMPTY_RECORDING_MARKER in err_msg:
                                    break
                                sanitized = _sanitize_error_text(err_msg, secrets=redact_secrets)
                                state.error = sanitized or "Realtime transcription failed"
                                break
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                state.error = "Realtime transcription timed out"
            except RuntimeError as exc:
                if "Connection is closed" in str(exc) and (stream_ended or state.ending):
                    return
                state.error = "Realtime transcription connection failed"
            except Exception:
                state.error = "Realtime transcription failed"

        state.task = asyncio.create_task(_run_stream())
        stt_streams[(session.id, stream_id)] = state
        return {"streamId": stream_id, "model": model}

    async def stt_stream_chunk(agent, params):
        try:
            req = validate_stt_stream_chunk_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None
        session, _config = resolve_adapter_config(
            agent, params, adapters=adapters, attr_fn=attr_fn,
            invalid_exc=invalid_exc, runtime_error=runtime_error,
            backend_error="Hermes audio requires Vibe's Mistral backend",
        )
        state = stt_streams.get((session.id, req["stream_id"]))
        if state is None:
            raise invalid_exc("Unknown STT stream")
        if state.error or (state.task is not None and state.task.done()):
            raise request_error.internal_error({
                "details": state.error or "Realtime transcription stream ended",
            })
        chunk = req["audio_bytes"]
        if state.total_bytes + len(chunk) > MAX_STT_AUDIO_BYTES:
            raise invalid_exc("STT audio exceeds maximum size")
        state.total_bytes += len(chunk)
        try:
            async with get_timeout()(10.0):
                await state.queue.put(chunk)
        except TimeoutError as exc:
            raise request_error.internal_error({"details": "Realtime transcription queue full"}) from exc
        return {"ok": True}

    async def stt_stream_end(agent, params):
        try:
            req = validate_stt_stream_end_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None
        session, _config = resolve_adapter_config(
            agent, params, adapters=adapters, attr_fn=attr_fn,
            invalid_exc=invalid_exc, runtime_error=runtime_error,
            backend_error="Hermes audio requires Vibe's Mistral backend",
        )
        state = stt_streams.pop((session.id, req["stream_id"]), None)
        if state is None:
            raise invalid_exc("Unknown STT stream")
        state.ending = True
        cancelled_for_full = False
        try:
            state.queue.put_nowait(None)
        except asyncio.QueueFull:
            cancelled_for_full = True
            if state.task is not None:
                state.task.cancel()
        try:
            if state.task is not None:
                async with get_timeout()(req["timeout"]):
                    await state.task
        except asyncio.CancelledError:
            if not (cancelled_for_full and state.task is not None and state.task.cancelled()):
                raise
        except TimeoutError as exc:
            error = invalid_exc(f"Mistral Vibe sent no audio response for {req['timeout']:g} seconds")
            error.data = {"timeout": "total", "seconds": req["timeout"]}
            raise error from exc
        finally:
            if state.task is not None and not state.task.done():
                state.task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await state.task
        if state.error:
            raise request_error.internal_error({"details": state.error})
        return {"text": strip_asr_prefix("".join(state.deltas)), "model": state.model}

    return (
        synthesize_speech,
        transcribe_audio_rpc,
        list_voices_rpc,
        stt_stream_start,
        stt_stream_chunk,
        stt_stream_end,
        cleanup_stt_streams,
    )
