"""Standalone Hermes voice companion plugin (Voxtral TTS & STT via local Vibe ACP)."""
from contextlib import suppress
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
from time import monotonic

from agent.transcription_provider import TranscriptionProvider, TranscriptionStreamSession
from agent.tts_provider import TTSProvider


def _load_sibling(name):
    spec = importlib.util.spec_from_file_location(f"{__name__}.{name}", Path(__file__).with_name(f"{name}.py"))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Mistral ACP voice component: {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_audio = _load_sibling("acp_audio")

DEFAULT_VOICE_ENTRY = {"id": "gb_jane_neutral", "display": "Jane (GB Neutral)", "language": "en"}
VOICES_CACHE_TTL = 600.0
STT_STREAM_CHUNK_BYTES = 3200
_VOICES_CACHE: dict[str, tuple[float, list[dict]]] = {}
_VOICES_LOCK = threading.Lock()

_LOCAL_PROFILE_ERROR = "Mistral Vibe audio is available only in the local launch profile"
_NOT_STARTED_ERROR = (
    "Mistral Vibe could not start. Run vibe-acp-local --doctor to diagnose the installation."
)
_HTTP_ERROR_MESSAGES = {
    401: "Mistral Vibe sign-in required (HTTP 401)",
    402: "Mistral API budget exhausted (HTTP 402)",
    429: "Mistral API rate limit exceeded (HTTP 429)",
}


def _is_available():
    try:
        return bool(_audio.pool_home() is not None and _audio.resolve_launcher() is not None)
    except Exception:
        return False


def _write_atomic(output_path, data):
    target = Path(output_path)
    parent = target.parent if str(target.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=parent, prefix=".mistral-acp-tts-", delete=False) as handle:
            tmp_path = handle.name
            handle.write(data)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                os.unlink(tmp_path)


def _stt_error(error_message):
    return {
        "success": False,
        "transcript": "",
        "provider": _audio.PROVIDER_NAME,
        "error": error_message,
    }


def _format_stt_exception(exc):
    if isinstance(exc, _audio.AudioNotStarted):
        return _NOT_STARTED_ERROR
    if isinstance(exc, _audio.AudioBackendError):
        return _HTTP_ERROR_MESSAGES.get(exc.status_code, f"Mistral API error (HTTP {exc.status_code})")
    if isinstance(exc, _audio.AudioConnectionError):
        return "Mistral Vibe audio network error"
    if isinstance(exc, TimeoutError):
        return "Mistral Vibe audio request timed out"
    return f"Mistral Vibe transcription failed ({type(exc).__name__})"


def _cfg_value(ctx, key, default):
    getter = getattr(ctx, "get_config", None)
    if not callable(getter):
        return default
    try:
        val = getter(key, default)
    except Exception:
        return default
    return default if val is None else val


class MistralACPTTSProvider(TTSProvider):
    """Voxtral TTS backed by the local authenticated Mistral Vibe ACP session."""

    def __init__(self, *, enable_pcm_streaming=True, pcm_sample_rate=24000):
        self._enable_pcm_streaming = bool(enable_pcm_streaming)
        self._pcm_sample_rate = pcm_sample_rate

    @property
    def name(self):
        return _audio.PROVIDER_NAME

    @property
    def display_name(self):
        return "Mistral Vibe ACP (Voxtral TTS)"

    @property
    def voice_compatible(self):
        return True

    @property
    def streams_pcm(self):
        return bool(self._enable_pcm_streaming)

    @property
    def stream_sample_rate(self):
        rate = self._pcm_sample_rate
        if isinstance(rate, int) and not isinstance(rate, bool) and rate > 0:
            return int(rate)
        return 24000

    def is_available(self):
        return _is_available()

    def list_models(self):
        return [
            {
                "id": "voxtral-mini-tts-latest",
                "display": "Voxtral Mini TTS (latest)",
                "max_text_length": _audio.MAX_TTS_TEXT_CHARS,
            }
        ]

    def list_voices(self):
        try:
            home = _audio.pool_home()
        except Exception:
            home = None
        if home is None:
            return [dict(DEFAULT_VOICE_ENTRY)]
        now = monotonic()
        with _VOICES_LOCK:
            cached = _VOICES_CACHE.get(home)
            if cached is not None and now - cached[0] < VOICES_CACHE_TTL:
                return [dict(entry) for entry in cached[1]]
        try:
            raw_voices = _audio.call_voices()
        except Exception:
            return [dict(DEFAULT_VOICE_ENTRY)]
        mapped = []
        for item in raw_voices or ():
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            entry = {"id": item["id"], "display": item.get("name") or item["id"]}
            langs = item.get("languages")
            if isinstance(langs, (list, tuple)) and langs and isinstance(langs[0], str):
                entry["language"] = langs[0]
            gender = item.get("gender")
            if gender in ("female", "male", "neutral"):
                entry["gender"] = gender
            mapped.append(entry)
        if not mapped:
            return [dict(DEFAULT_VOICE_ENTRY)]
        with _VOICES_LOCK:
            _VOICES_CACHE[home] = (monotonic(), mapped)
        return [dict(entry) for entry in mapped]

    def synthesize(self, text, output_path, *, voice=None, model=None, speed=None, format="mp3", **extra):
        if _audio.pool_home() is None:
            raise RuntimeError(_LOCAL_PROFILE_ERROR)
        resolved_fmt = _audio.resolve_tts_format(output_path, format)
        audio_bytes = _audio.call_tts(text, voice=voice, model=model, fmt=resolved_fmt)
        _write_atomic(output_path, audio_bytes)
        return output_path

    def stream(self, text, *, voice=None, model=None, format="opus", **extra):
        if _audio.pool_home() is None:
            raise RuntimeError(_LOCAL_PROFILE_ERROR)
        if format is None:
            norm_fmt = "opus"
        elif isinstance(format, str):
            norm_fmt = format.strip().lower()
            if norm_fmt == "ogg":
                norm_fmt = "opus"
        else:
            norm_fmt = ""
        if norm_fmt not in _audio.VALID_TTS_FORMATS:
            raise ValueError("Unsupported TTS audio format")
        yield from _audio.stream_tts(text, voice=voice, model=model, fmt=norm_fmt)

    def warm(self):
        with suppress(Exception):
            home = _audio.pool_home()
            launcher = _audio.resolve_launcher()
            if home is not None and launcher is not None:
                with _audio._lease_worker(home, launcher, monotonic() + 15.0):
                    pass

    def release(self):
        return None


class MistralACPTranscriptionStreamSession(TranscriptionStreamSession):
    """Single-use live 16 kHz mono s16le PCM session backed by Vibe realtime STT."""

    def __init__(self, *, language=None, prompt=None):
        del prompt
        self._language = language
        self._buf = bytearray()
        self._handle = None
        self._error = None
        self._saw_audio = False
        self._closed = False

    def _ensure_handle(self):
        if self._handle is None:
            self._handle = _audio.start_stt_stream(language=self._language)
        return self._handle

    def push_audio(self, chunk):
        if self._closed or self._error is not None or not chunk:
            return
        try:
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise ValueError("Invalid STT audio chunk")
            self._buf.extend(chunk)
            if self._buf:
                self._saw_audio = True
            while len(self._buf) >= STT_STREAM_CHUNK_BYTES:
                piece = bytes(self._buf[:STT_STREAM_CHUNK_BYTES])
                del self._buf[:STT_STREAM_CHUNK_BYTES]
                self._ensure_handle().push_chunk(piece)
        except Exception as exc:
            self._error = exc
            handle, self._handle = self._handle, None
            if handle is not None:
                with suppress(Exception):
                    handle.close()

    def partial_transcript(self):
        handle = self._handle
        if handle is None:
            return ""
        with suppress(Exception):
            return handle.partial_text()
        return ""

    def finalize(self):
        if self._closed:
            return _stt_error("Transcription stream already finalized")
        self._closed = True
        handle, self._handle = self._handle, None
        try:
            if self._error is not None:
                if handle is not None:
                    with suppress(Exception):
                        handle.close()
                return _stt_error(_format_stt_exception(self._error))
            if not self._saw_audio and not self._buf:
                if handle is not None:
                    with suppress(Exception):
                        handle.close()
                return {
                    "success": True,
                    "transcript": "",
                    "provider": _audio.PROVIDER_NAME,
                }
            if self._buf:
                if handle is None:
                    handle = _audio.start_stt_stream(language=self._language)
                handle.push_chunk(bytes(self._buf))
                self._buf.clear()
            if handle is None:
                return {
                    "success": True,
                    "transcript": "",
                    "provider": _audio.PROVIDER_NAME,
                }
            result = handle.finish()
            return {
                "success": True,
                "transcript": result["text"],
                "provider": _audio.PROVIDER_NAME,
            }
        except Exception as exc:
            if handle is not None:
                with suppress(Exception):
                    handle.close()
            return _stt_error(_format_stt_exception(exc))


class MistralACPSTTProvider(TranscriptionProvider):
    """Voxtral STT backed by the local authenticated Mistral Vibe ACP session."""

    def __init__(self, *, enable_realtime_stt=True):
        self._enable_realtime_stt = bool(enable_realtime_stt)

    @property
    def name(self):
        return _audio.PROVIDER_NAME

    @property
    def display_name(self):
        return "Mistral Vibe ACP (Voxtral STT)"

    @property
    def streaming_capable(self):
        return bool(self._enable_realtime_stt)

    def is_available(self):
        return _is_available()

    def list_models(self):
        return [
            {
                "id": "voxtral-mini-latest",
                "display": "Voxtral Mini Transcribe (latest)",
            },
            {
                "id": _audio.DEFAULT_REALTIME_STT_MODEL,
                "display": "Voxtral Mini Transcribe Realtime",
            },
        ]

    def open_stream_session(self, *, language=None, prompt=None):
        if _audio.pool_home() is None:
            raise RuntimeError(_LOCAL_PROFILE_ERROR)
        if not self._enable_realtime_stt:
            raise RuntimeError("Realtime STT is disabled")
        return MistralACPTranscriptionStreamSession(language=language, prompt=prompt)

    def transcribe(self, file_path, *, model=None, language=None, **extra):
        try:
            if _audio.pool_home() is None:
                return _stt_error(_LOCAL_PROFILE_ERROR)
            if not isinstance(file_path, (str, os.PathLike)):
                return _stt_error("Invalid audio file path")
            path = Path(os.fspath(file_path))
            if not path.is_file():
                return _stt_error("Audio file not found")
            size = path.stat().st_size
            if size <= 0:
                return _stt_error("Audio file is empty")
            if size > _audio.MAX_STT_AUDIO_BYTES:
                return _stt_error("Audio file exceeds maximum size")
            with open(path, "rb") as handle:
                data = handle.read(_audio.MAX_STT_AUDIO_BYTES + 1)
            if not data:
                return _stt_error("Audio file is empty")
            if len(data) > _audio.MAX_STT_AUDIO_BYTES:
                return _stt_error("Audio file exceeds maximum size")
            result = _audio.call_stt(data, file_name=path.name, model=model, language=language)
            return {
                "success": True,
                "transcript": result["text"],
                "provider": _audio.PROVIDER_NAME,
            }
        except Exception as exc:
            return _stt_error(_format_stt_exception(exc))


def register(ctx):
    enable_pcm_streaming = _cfg_value(ctx, "enable_pcm_streaming", True)
    pcm_sample_rate = _cfg_value(ctx, "pcm_sample_rate", 24000)
    enable_realtime_stt = _cfg_value(ctx, "enable_realtime_stt", True)
    ctx.register_tts_provider(
        MistralACPTTSProvider(
            enable_pcm_streaming=enable_pcm_streaming,
            pcm_sample_rate=pcm_sample_rate,
        )
    )
    ctx.register_transcription_provider(
        MistralACPSTTProvider(enable_realtime_stt=enable_realtime_stt)
    )
