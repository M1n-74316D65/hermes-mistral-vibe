"""Audio (TTS and STT) validation and RPC handlers for vibe_ext."""
import base64
import binascii

from .common import (
    DEFAULT_STT_MODEL,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    MAX_STT_AUDIO_B64_BYTES,
    MAX_STT_AUDIO_BYTES,
    MAX_TTS_TEXT_CHARS,
    VALID_TTS_FORMATS,
    _ASCII_WS,
    _AUDIO_FILE_NAME_RE,
    _AUDIO_ID_RE,
    _AUDIO_LANG_RE,
    _safe_chain,
    _validate_audio_timeout,
    _validate_optional_audio_id,
    audio_server_url,
    strip_asr_prefix,
)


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


def make_audio_handlers(deps):
    """Return (synthesize_speech, transcribe_audio_rpc) wired to run_mistral_sdk."""
    invalid_exc = deps["invalid_exc"]
    run_mistral_sdk = deps["run_mistral_sdk"]

    async def synthesize_speech(agent, params):
        try:
            req = validate_tts_params(params)
        except ValueError as exc:
            raise invalid_exc(str(exc)) from None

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

        return await run_mistral_sdk(
            agent, params, req["timeout"], call_tts,
            server_url_fn=audio_server_url,
            backend_error="Hermes audio requires Vibe's Mistral backend",
            timeout_label="audio",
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

    return synthesize_speech, transcribe_audio_rpc
