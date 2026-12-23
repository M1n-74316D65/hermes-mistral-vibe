"""Standalone Hermes voice companion plugin (Voxtral TTS & STT via local Vibe ACP)."""
from contextlib import suppress
import importlib.util
import os
from pathlib import Path
import sys
import tempfile

from agent.transcription_provider import TranscriptionProvider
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


class MistralACPTTSProvider(TTSProvider):
    """Voxtral TTS backed by the local authenticated Mistral Vibe ACP session."""

    @property
    def name(self):
        return _audio.PROVIDER_NAME

    @property
    def display_name(self):
        return "Mistral Vibe ACP (Voxtral TTS)"

    @property
    def voice_compatible(self):
        return True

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
        return [
            {
                "id": "gb_jane_neutral",
                "display": "Jane (GB Neutral)",
                "language": "en",
            }
        ]

    def synthesize(self, text, output_path, *, voice=None, model=None, speed=None, format="mp3", **extra):
        if _audio.pool_home() is None:
            raise RuntimeError(_LOCAL_PROFILE_ERROR)
        resolved_fmt = _audio.resolve_tts_format(output_path, format)
        audio_bytes = _audio.call_tts(text, voice=voice, model=model, fmt=resolved_fmt)
        _write_atomic(output_path, audio_bytes)
        return output_path

    def warm(self):
        return None

    def release(self):
        return None


class MistralACPSTTProvider(TranscriptionProvider):
    """Voxtral STT backed by the local authenticated Mistral Vibe ACP session."""

    @property
    def name(self):
        return _audio.PROVIDER_NAME

    @property
    def display_name(self):
        return "Mistral Vibe ACP (Voxtral STT)"

    @property
    def streaming_capable(self):
        return False

    def is_available(self):
        return _is_available()

    def list_models(self):
        return [
            {
                "id": "voxtral-mini-latest",
                "display": "Voxtral Mini Transcribe (latest)",
            }
        ]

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
    ctx.register_tts_provider(MistralACPTTSProvider())
    ctx.register_transcription_provider(MistralACPSTTProvider())
