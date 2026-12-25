"""Stdlib + lazy Hermes-core ACP stdio client for local Mistral Vibe TTS/STT."""
import atexit
import base64
import binascii
from collections import OrderedDict, deque
from contextlib import contextmanager, suppress
from contextvars import copy_context
from itertools import count
import json
import logging
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import selectors
import subprocess
import tempfile
from threading import BoundedSemaphore, Lock, Thread, Timer
from time import monotonic
import unicodedata

PROVIDER_NAME = "mistral-acp"
TTS_RPC = "_hermes/v1/tts"
STT_RPC = "_hermes/v1/stt"
VOICES_RPC = "_hermes/v1/voices"
STT_STREAM_START_RPC = "_hermes/v1/stt_stream_start"
STT_STREAM_CHUNK_RPC = "_hermes/v1/stt_stream_chunk"
STT_STREAM_END_RPC = "_hermes/v1/stt_stream_end"
LAUNCH_REFUSED = 78
DEFAULT_TIMEOUT = 120.0
DEFAULT_VOICES_TIMEOUT = 15.0
DEFAULT_REALTIME_STT_MODEL = "voxtral-mini-transcribe-realtime-2602"
CLOSE_SECONDS = 5.0
MAX_TTS_TEXT_CHARS = 10_000
MAX_STT_AUDIO_BYTES = 25 * 1024 * 1024
MAX_STT_AUDIO_B64_BYTES = 34 * 1024 * 1024
VALID_TTS_FORMATS = frozenset({"mp3", "wav", "opus", "flac", "pcm"})

_INIT = {
    "protocolVersion": 1,
    "clientCapabilities": {},
    "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
}
_EOF = object()
_END = object()
_ASCII_WS = str.maketrans("", "", " \t\r\n")
_AUDIO_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}\Z")
_AUDIO_ID_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,80}\Z")
_AUDIO_LANG_RE = re.compile(r"^[A-Za-z0-9_-]{2,16}\Z")
_VALID_VOICE_GENDERS = frozenset({"female", "male", "neutral"})
_TIMEOUT_NAMES = ("total", "firstToken", "idle")
_EXT_TO_FORMAT = {
    ".ogg": "opus",
    ".opus": "opus",
    ".wav": "wav",
    ".flac": "flac",
    ".pcm": "pcm",
    ".mp3": "mp3",
}
_NOT_STARTED_MESSAGE = (
    "Mistral Vibe could not start. Run vibe-acp-local --doctor with the environment "
    "Hermes runs in to diagnose the installation."
)
_LOCAL_PROFILE_MESSAGE = "Mistral Vibe audio is available only in the local launch profile"

log = logging.getLogger("agent.vibe_acp.voice")


def _wait_fd(fd, events, timeout):
    if timeout <= 0:
        return False
    with selectors.DefaultSelector() as selector:
        selector.register(fd, events)
        return bool(selector.select(timeout))


class AudioNotStarted(RuntimeError):
    """The launcher refused to start Vibe (exit 78) before any stdout line was read."""


class AudioBackendError(RuntimeError):
    """A Mistral HTTP error reported by Vibe with an HTTP status code."""

    def __init__(self, message, status_code, body):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class AudioConnectionError(RuntimeError):
    """A network failure reported by Vibe without an HTTP status code."""


def pool_home():
    """Return the local launch profile home key, or None when isolated/unbound (fail closed)."""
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
    if is_multiplex_active() and (scope is None or secrets is None):
        return None
    return home


def _valid_launcher(candidate):
    if not isinstance(candidate, (str, os.PathLike)):
        return None
    text = os.fspath(candidate)
    if not text or not os.path.isabs(text):
        return None
    if os.path.isfile(text) and os.access(text, os.X_OK):
        return text
    return None


def resolve_launcher():
    """Resolve the absolute executable path of vibe-acp-local, or None."""
    # 1. Explicit env override (absolute executable file only).
    override = _valid_launcher(os.environ.get("MISTRAL_ACP_LAUNCHER"))
    if override is not None:
        return override
    # 2. Registered mistral-acp model provider profile.
    try:
        import providers

        profile = providers.get_provider_profile(PROVIDER_NAME)
        cmd = getattr(profile, "process_command", None)
        found = _valid_launcher(cmd)
        if found is not None:
            return found
    except Exception:
        pass
    # 3 & 4. Standard Hermes plugin install directories.
    try:
        from hermes_constants import get_hermes_home

        raw_home = get_hermes_home()
        if isinstance(raw_home, (str, os.PathLike)):
            home_str = os.fspath(raw_home)
            if home_str and os.path.isabs(home_str):
                home_path = Path(home_str)
                for candidate in (
                    home_path / "plugins" / "model-providers" / PROVIDER_NAME / "vibe-acp-local",
                    home_path / "plugins" / PROVIDER_NAME / "vibe-acp-local",
                ):
                    found = _valid_launcher(candidate)
                    if found is not None:
                        return found
    except Exception:
        pass
    # 5. Sibling launcher in the repository root.
    return _valid_launcher(Path(__file__).resolve().parent.parent / "vibe-acp-local")


def resolve_tts_format(output_path, fmt):
    """Pick Voxtral speech output format, prioritizing output_path extension."""
    if isinstance(output_path, (str, os.PathLike)):
        ext = Path(os.fspath(output_path)).suffix.lower()
        if ext in _EXT_TO_FORMAT:
            return _EXT_TO_FORMAT[ext]
    if isinstance(fmt, str):
        norm = fmt.strip().lower()
        if norm == "ogg":
            return "opus"
        if norm in VALID_TTS_FORMATS:
            return norm
    return "mp3"


def _sanitize_file_name(raw_name):
    if isinstance(raw_name, str):
        base = raw_name.replace("\\", "/").rsplit("/", 1)[-1]
        if base not in (".", "..") and _AUDIO_FILE_NAME_RE.fullmatch(base):
            return base
    return "audio.ogg"


def _validate_timeout(timeout):
    if (isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
            and 1 <= timeout <= 3600 and math.isfinite(timeout)):
        return float(timeout)
    raise ValueError("Invalid audio timeout")


def _validate_bounded_timeout(timeout, low, high, label="audio"):
    if (isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
            and low <= timeout <= high and math.isfinite(timeout)):
        return float(timeout)
    raise ValueError(f"Invalid {label} timeout")


def _clean_voice_name(raw_name, fallback_id):
    if not isinstance(raw_name, str):
        return fallback_id
    cleaned = "".join(" " if unicodedata.category(ch) in {"Cc", "Cf"} else ch for ch in raw_name)
    cleaned = " ".join(cleaned.split())[:120].strip()
    return cleaned or fallback_id


def _normalize_voices(raw_voices, limit):
    if not isinstance(raw_voices, list):
        raise RuntimeError("Mistral Vibe returned an invalid voices response")
    rows = []
    for entry in raw_voices:
        if len(rows) >= limit:
            break
        if not isinstance(entry, dict):
            continue
        vid = entry.get("id")
        if not isinstance(vid, str) or not _AUDIO_ID_RE.fullmatch(vid):
            continue
        raw_langs = entry.get("languages")
        langs = (
            [lang for lang in raw_langs if isinstance(lang, str) and _AUDIO_LANG_RE.fullmatch(lang)]
            if isinstance(raw_langs, (list, tuple)) else []
        )
        raw_gender = entry.get("gender")
        gender = raw_gender if raw_gender in _VALID_VOICE_GENDERS else None
        rows.append({
            "id": vid,
            "name": _clean_voice_name(entry.get("name"), vid),
            "languages": langs,
            "gender": gender,
        })
    return rows


class _StreamCancel:
    """Minimal cancel handle matching LiveStream's attach/detach/close contract for pool leases."""

    def __init__(self):
        self._lock = Lock()
        self._closed = False
        self._cancel = None

    @property
    def is_closed(self):
        with self._lock:
            return self._closed

    def attach(self, cancel):
        with self._lock:
            if not self._closed:
                self._cancel = cancel
                return
        self._abort(cancel)

    def detach(self):
        with self._lock:
            self._cancel = None
            return not self._closed

    @staticmethod
    def _abort(cancel):
        if cancel is not None:
            with suppress(OSError):
                cancel()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            cancel, self._cancel = self._cancel, None
        self._abort(cancel)


class AudioWorker:
    """Single warm stdio JSON-RPC subprocess running vibe-acp-local --hermes-native."""

    answered = False
    initialized = False

    def __init__(self, launcher, *, cwd=None):
        self.launcher = launcher
        self.cwd = cwd if (isinstance(cwd, str) and os.path.isdir(cwd)) else tempfile.gettempdir()
        self.proc = subprocess.Popen(
            [launcher, "--hermes-native"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self.cwd,
            start_new_session=True,
        )
        self._errors_started = False
        self.inbox = Queue()
        self.stderr = deque(maxlen=16)
        self.ids = count(1)
        self.session = None
        self.idle_timer = None
        self._note_lock = Lock()
        self._note_listener = None
        try:
            self.fd = self.proc.stdin.fileno()
            os.set_blocking(self.fd, False)
            self.errors = Thread(target=self._pump, args=(self.proc.stderr, self.stderr.append), daemon=True)
            self.errors.start()
            self._errors_started = True
            Thread(target=self._read, daemon=True).start()
        except BaseException:
            self.close()
            raise

    def set_notification_listener(self, session_id, callback):
        """Dispatch matching session/update notifications live on the reader thread.

        Consumed notifications skip ``inbox`` so ``request()`` does not see them twice.
        """
        with self._note_lock:
            self._note_listener = (session_id, callback) if (session_id and callback is not None) else None

    @staticmethod
    def _pump(pipe, sink):
        with pipe:
            for line in pipe:
                sink(line.rstrip())

    def _on_stdout_line(self, line):
        with self._note_lock:
            listener = self._note_listener
        if listener is not None:
            listener_sid, callback = listener
            try:
                msg = json.loads(line)
            except (ValueError, RecursionError):
                msg = None
            if isinstance(msg, dict) and msg.get("method") == "session/update" and "id" not in msg:
                envelope = msg.get("params")
                if isinstance(envelope, dict) and envelope.get("sessionId") == listener_sid:
                    update = envelope.get("update")
                    if isinstance(update, dict):
                        self.answered = True
                        with suppress(Exception):
                            callback(update)
                        return
        self.inbox.put(line)

    def _read(self):
        try:
            self._pump(self.proc.stdout, self._on_stdout_line)
        finally:
            self.inbox.put(_EOF)

    def abort(self):
        with suppress(OSError):
            self.proc.terminate()

    def close(self):
        with suppress(Exception):
            self.proc.stdin.close()
        with suppress(Exception):
            self.proc.terminate()
        try:
            self.proc.wait(timeout=2.0)
        except Exception:
            with suppress(Exception):
                self.proc.kill()
            with suppress(Exception):
                self.proc.wait(timeout=2.0)
        with suppress(Exception):
            self.proc.stdout.close()
        if not getattr(self, "_errors_started", False):
            with suppress(Exception):
                self.proc.stderr.close()

    def _failed(self):
        self.errors.join(timeout=0.2)
        code = self.proc.poll()
        if not self.answered and code is None:
            with suppress(Exception):
                code = self.proc.wait(timeout=0.5)
        if not self.answered and code == LAUNCH_REFUSED:
            return AudioNotStarted(_NOT_STARTED_MESSAGE)
        return RuntimeError(f"Mistral Vibe audio worker exited (status {code})")

    def _write(self, data, deadline):
        payload = memoryview((json.dumps(data) + "\n").encode("utf-8"))
        while payload:
            remaining = deadline - monotonic()
            if not _wait_fd(self.fd, selectors.EVENT_WRITE, remaining):
                raise TimeoutError("Timed out writing to Vibe ACP audio worker")
            try:
                sent = os.write(self.fd, payload)
            except BlockingIOError:
                continue
            except BrokenPipeError as exc:
                raise self._failed() from exc
            payload = payload[sent:]

    def _error(self, method, err):
        data = err.get("data") if isinstance(err, dict) else None
        backend = data.get("backend") if isinstance(data, dict) else None
        if isinstance(backend, dict):
            prefix = f"Mistral Vibe {method} failed: "
            status = backend.get("status")
            message = backend.get("message")
            message = message[:200] if isinstance(message, str) and message else None
            if isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599:
                body = {
                    key: backend[key][:200]
                    for key in ("message", "type", "code")
                    if isinstance(backend.get(key), str)
                }
                text = f"{prefix}HTTP {status}" + (f": {message}" if message else "")
                return AudioBackendError(text, status, {"error": body})
            if status is None:
                return AudioConnectionError(prefix + (message or "network failure"))
        if isinstance(data, dict) and data.get("timeout") in _TIMEOUT_NAMES:
            return TimeoutError(f"Mistral Vibe {method} timed out")
        return RuntimeError(f"Mistral Vibe {method} failed")

    def request(self, method, params, *, deadline, on_notification=None):
        request_id = next(self.ids)
        self._write(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
            deadline,
        )
        warned = False
        while (remaining := deadline - monotonic()) > 0:
            try:
                line = self.inbox.get(timeout=remaining)
            except Empty:
                break
            if line is _EOF:
                raise self._failed()
            self.answered = True
            try:
                msg = json.loads(line)
            except (ValueError, RecursionError):
                msg = None
            if not isinstance(msg, dict):
                if not warned:
                    warned = True
                    log.warning("Ignored non-JSON output from Vibe ACP audio worker (%d chars)", len(line))
                continue
            notification = msg.get("method")
            if notification:
                if "id" in msg:
                    self._write(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "error": {
                                "code": -32601,
                                "message": "Only Hermes may execute tools or access files",
                            },
                        },
                        deadline,
                    )
                elif notification == "session/update" and on_notification is not None:
                    envelope = msg.get("params")
                    if isinstance(envelope, dict) and envelope.get("sessionId") == params.get("sessionId"):
                        update = envelope.get("update")
                        if isinstance(update, dict):
                            on_notification(update)
                continue
            if type(msg.get("id")) is int and msg.get("id") == request_id:
                if "error" in msg:
                    raise self._error(method, msg["error"])
                return msg.get("result")
        raise TimeoutError(f"Timed out waiting for Vibe ACP {method}")


class AudioPool:
    """Bounded warm pool of Vibe ACP audio workers, initialized once per process lifetime."""

    def __init__(self, *, limit=2, idle_seconds=300, max_leases=500):
        self.idle = OrderedDict()
        self.lock = Lock()
        self.active = BoundedSemaphore(limit)
        self.limit = limit
        self.idle_seconds = idle_seconds
        self.max_leases = max_leases

    def _expire(self, key, worker, timer):
        with self.lock:
            if self.idle.get(key) is not worker or worker.idle_timer is not timer:
                return
            self.idle.pop(key)
        worker.close()

    def _stash(self, key, worker):
        previous = []
        with self.lock:
            if key in self.idle:
                previous.append(self.idle.pop(key))
            if len(self.idle) >= self.limit:
                previous.append(self.idle.popitem(last=False)[1])
            timer = Timer(self.idle_seconds, lambda: self._expire(key, worker, timer))
            timer.daemon = True
            worker.idle_timer = timer
            self.idle[key] = worker
            timer.start()
        for stale in previous:
            stale.idle_timer.cancel()
            stale.close()

    @contextmanager
    def lease(self, key, create, deadline, stream=None):
        if not self.active.acquire(timeout=max(0.0, deadline - monotonic())):
            raise TimeoutError("All Vibe ACP audio workers are busy")
        worker = None
        session_id = None
        good = False
        attached = False
        try:
            with self.lock:
                worker = self.idle.pop(key, None)
                if worker is not None:
                    worker.idle_timer.cancel()
            if worker is not None and worker.proc.poll() is not None:
                worker.close()
                worker = None
            reused = worker is not None
            if worker is None:
                worker = create()
            worker.leases = getattr(worker, "leases", 0) + 1
            if stream is not None:
                stream.attach(getattr(worker, "abort", None))
                attached = True

            def _open_session(w):
                if not getattr(w, "initialized", False):
                    w.request("initialize", _INIT, deadline=deadline)
                    w.initialized = True
                cwd = getattr(w, "cwd", tempfile.gettempdir())
                w.session = w.request("session/new", {"cwd": cwd, "mcpServers": []}, deadline=deadline)
                if not isinstance(w.session, dict) or not w.session.get("sessionId"):
                    raise RuntimeError("Vibe ACP did not return a session ID")
                return w.session["sessionId"]

            try:
                session_id = _open_session(worker)
            except (RuntimeError, TimeoutError, OSError) as exc:
                if not reused or isinstance(exc, AudioNotStarted):
                    raise
                if stream is not None and attached:
                    attached = False
                    if not stream.detach():
                        raise
                stale = worker
                worker = None
                stale.close()
                worker = create()
                worker.leases = 1
                if stream is not None:
                    stream.attach(getattr(worker, "abort", None))
                    attached = True
                    if getattr(stream, "_closed", False):
                        abort = getattr(worker, "abort", None)
                        if callable(abort):
                            abort()
                        raise
                session_id = _open_session(worker)
            yield worker
            good = True
        finally:
            try:
                if worker is not None:
                    if stream is not None and attached:
                        good = stream.detach() and good
                    reusable = False
                    try:
                        if good and worker.proc.poll() is None:
                            try:
                                worker.request(
                                    "session/close",
                                    {"sessionId": session_id},
                                    deadline=monotonic() + CLOSE_SECONDS,
                                )
                            except (RuntimeError, TimeoutError, OSError):
                                good = False
                            else:
                                worker.session = None
                                reusable = worker.proc.poll() is None and worker.leases < self.max_leases
                    finally:
                        clear_listener = getattr(worker, "set_notification_listener", None)
                        if callable(clear_listener):
                            with suppress(Exception):
                                clear_listener(None, None)
                        if reusable:
                            self._stash(key, worker)
                        else:
                            worker.close()
            finally:
                self.active.release()

    def close(self):
        with self.lock:
            workers = list(self.idle.values())
            self.idle.clear()
        for worker in workers:
            worker.idle_timer.cancel()
            worker.close()


POOL = AudioPool()
_DEFAULT_POOL = POOL
atexit.register(POOL.close)


def _find_shared_worker_lease(launcher):
    if POOL is not _DEFAULT_POOL:
        return None
    if os.environ.get("MISTRAL_ACP_LAUNCHER"):
        return None
    try:
        import providers

        profile = providers.get_provider_profile(PROVIDER_NAME)
    except Exception:
        return None
    lease_fn = getattr(profile, "lease_shared_worker", None)
    if not callable(lease_fn):
        return None
    prof_cmd = _valid_launcher(getattr(profile, "process_command", None))
    if prof_cmd is None or os.path.realpath(prof_cmd) != os.path.realpath(launcher):
        return None
    return lease_fn


def _translate_shared_error(exc):
    name = type(exc).__name__
    if name == "VibeNotStarted":
        return AudioNotStarted(_NOT_STARTED_MESSAGE)
    if name == "VibeBackendError":
        return AudioBackendError(
            str(exc),
            getattr(exc, "status_code", 500),
            getattr(exc, "body", {"error": {}}),
        )
    if name == "VibeConnectionError":
        return AudioConnectionError(str(exc))
    return None


@contextmanager
def _lease_worker(home, launcher, deadline, stream=None):
    cwd = home if os.path.isdir(home) else None
    lease_fn = _find_shared_worker_lease(launcher)
    if lease_fn is not None:
        try:
            with lease_fn(deadline=deadline, stream=stream, cwd=cwd) as worker:
                yield worker
        except Exception as exc:
            translated = _translate_shared_error(exc)
            if translated is not None:
                raise translated from None
            raise
        return
    with POOL.lease(
        (home, launcher), lambda: AudioWorker(launcher, cwd=cwd), deadline, stream=stream
    ) as worker:
        yield worker


def call_voices(*, limit=50, timeout=DEFAULT_VOICES_TIMEOUT):
    """Fetch dynamic Voxtral voice entries from local Vibe ACP."""
    home = pool_home()
    if home is None:
        raise RuntimeError(_LOCAL_PROFILE_MESSAGE)
    launcher = resolve_launcher()
    if launcher is None:
        raise RuntimeError("Mistral Vibe launcher not found")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100:
        raise ValueError("Invalid voices limit")
    bounded_timeout = _validate_bounded_timeout(timeout, 1, 60, label="voices")
    deadline = monotonic() + bounded_timeout
    with _lease_worker(home, launcher, deadline) as worker:
        result = worker.request(
            VOICES_RPC,
            {
                "sessionId": worker.session["sessionId"],
                "limit": limit,
                "timeout": bounded_timeout,
            },
            deadline=deadline,
        )
    if not isinstance(result, dict):
        raise RuntimeError("Mistral Vibe returned an invalid voices response")
    return _normalize_voices(result.get("voices"), limit)


def call_tts(text, *, voice=None, model=None, fmt="mp3", timeout=DEFAULT_TIMEOUT):
    """Synthesize speech via local Vibe ACP and return decoded audio bytes."""
    home = pool_home()
    if home is None:
        raise RuntimeError(_LOCAL_PROFILE_MESSAGE)
    launcher = resolve_launcher()
    if launcher is None:
        raise RuntimeError("Mistral Vibe launcher not found")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("TTS text must not be empty")
    if len(text) > MAX_TTS_TEXT_CHARS:
        raise ValueError("TTS text exceeds maximum length")
    resolved_fmt = "mp3" if fmt is None else (fmt.lower() if isinstance(fmt, str) else "")
    if resolved_fmt not in VALID_TTS_FORMATS:
        raise ValueError("Unsupported TTS audio format")
    bounded_timeout = _validate_timeout(timeout)
    deadline = monotonic() + bounded_timeout
    with _lease_worker(home, launcher, deadline) as worker:
        params = {
            "sessionId": worker.session["sessionId"],
            "text": text,
            "format": resolved_fmt,
            "timeout": bounded_timeout,
        }
        if voice is not None:
            params["voice"] = voice
        if model is not None:
            params["model"] = model
        result = worker.request(TTS_RPC, params, deadline=deadline)
    if not isinstance(result, dict):
        raise RuntimeError("Mistral Vibe returned an invalid TTS response")
    raw_b64 = result.get("audioBase64")
    if not isinstance(raw_b64, str):
        raise RuntimeError("Mistral Vibe returned invalid TTS audio data")
    cleaned = raw_b64.translate(_ASCII_WS)
    if not cleaned:
        raise RuntimeError("Mistral Vibe returned empty TTS audio data")
    try:
        audio_bytes = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError):
        raise RuntimeError("Mistral Vibe returned invalid base64 audio data") from None
    if not audio_bytes:
        raise RuntimeError("Mistral Vibe returned empty TTS audio data")
    return audio_bytes


def stream_tts(text, *, voice=None, model=None, fmt="opus", timeout=DEFAULT_TIMEOUT):
    """Stream synthesized TTS audio chunks from local Vibe ACP; closing early aborts the worker."""
    home = pool_home()
    if home is None:
        raise RuntimeError(_LOCAL_PROFILE_MESSAGE)
    launcher = resolve_launcher()
    if launcher is None:
        raise RuntimeError("Mistral Vibe launcher not found")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("TTS text must not be empty")
    if len(text) > MAX_TTS_TEXT_CHARS:
        raise ValueError("TTS text exceeds maximum length")
    if fmt is None:
        resolved_fmt = "opus"
    elif isinstance(fmt, str):
        resolved_fmt = fmt.strip().lower()
        if resolved_fmt == "ogg":
            resolved_fmt = "opus"
    else:
        resolved_fmt = ""
    if resolved_fmt not in VALID_TTS_FORMATS:
        raise ValueError("Unsupported TTS audio format")
    bounded_timeout = _validate_timeout(timeout)

    queue = Queue()
    cancel = _StreamCancel()
    active_stream_id = None
    seen_chunks = 0

    def on_note(update):
        nonlocal active_stream_id, seen_chunks
        meta = update.get("_meta") or update.get("field_meta")
        if not isinstance(meta, dict):
            return False
        raw_chunk = meta.get("hermes_tts_chunk")
        if not isinstance(raw_chunk, str):
            return False
        sid = meta.get("streamId")
        if isinstance(sid, str) and sid:
            if active_stream_id is None:
                active_stream_id = sid
            elif sid != active_stream_id:
                return False
        cleaned = raw_chunk.translate(_ASCII_WS)
        if not cleaned:
            return False
        try:
            decoded = base64.b64decode(cleaned, validate=True)
        except (binascii.Error, ValueError):
            raise RuntimeError("Mistral Vibe returned invalid base64 audio data") from None
        if not decoded:
            return False
        seen_chunks += 1
        if not cancel.is_closed:
            queue.put(decoded)
        return True

    def _produce():
        deadline = monotonic() + bounded_timeout
        try:
            with _lease_worker(home, launcher, deadline, stream=cancel) as worker:
                params = {
                    "sessionId": worker.session["sessionId"],
                    "text": text,
                    "format": resolved_fmt,
                    "timeout": bounded_timeout,
                    "stream": True,
                }
                if voice is not None:
                    params["voice"] = voice
                if model is not None:
                    params["model"] = model
                worker.request(TTS_RPC, params, deadline=deadline, on_notification=on_note)
            if not cancel.is_closed and seen_chunks == 0:
                raise RuntimeError("Mistral Vibe returned empty TTS audio stream")
        except Exception as exc:
            if not cancel.is_closed:
                queue.put(exc)
        finally:
            queue.put(_END)

    context = copy_context()
    Thread(target=context.run, args=(_produce,), name="mistral-acp-tts-stream", daemon=True).start()
    try:
        while True:
            item = queue.get()
            if item is _END:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        cancel.close()


class RealtimeSttHandle:
    """Held Vibe ACP lease streaming live 16 kHz mono s16le PCM chunks."""

    def __init__(self, *, home, launcher, language=None, model=None, timeout=DEFAULT_TIMEOUT):
        if pool_home() is None:
            raise RuntimeError(_LOCAL_PROFILE_MESSAGE)
        self._lock = Lock()
        self._deltas = []
        self._closed = False
        self._timeout = timeout
        self._stream_id = None
        self._model = None
        deadline = monotonic() + timeout
        lease = _lease_worker(home, launcher, deadline)
        worker = lease.__enter__()
        live_listener = callable(getattr(worker, "set_notification_listener", None))
        req_on_note = None if live_listener else self._on_notification
        self._live_listener = live_listener
        try:
            if live_listener:
                worker.set_notification_listener(worker.session["sessionId"], self._on_notification)
            params = {
                "sessionId": worker.session["sessionId"],
                "timeout": timeout,
            }
            if language is not None:
                params["language"] = language
            if model is not None:
                params["model"] = model
            result = worker.request(
                STT_STREAM_START_RPC, params, deadline=deadline, on_notification=req_on_note
            )
            if not isinstance(result, dict) or not isinstance(result.get("streamId"), str) or not result["streamId"]:
                raise RuntimeError("Mistral Vibe returned an invalid STT stream response")
            self._stream_id = result["streamId"]
            resp_model = result.get("model")
            self._model = resp_model if isinstance(resp_model, str) else None
            self._lease = lease
            self._worker = worker
        except BaseException as exc:
            if live_listener:
                with suppress(Exception):
                    worker.set_notification_listener(None, None)
            with suppress(Exception):
                lease.__exit__(type(exc), exc, exc.__traceback__)
            raise

    def _on_notification(self, update):
        meta = update.get("_meta") or update.get("field_meta")
        if not isinstance(meta, dict):
            return False
        delta = meta.get("hermes_stt_delta")
        if not isinstance(delta, str):
            return False
        sid = meta.get("streamId")
        with self._lock:
            if self._stream_id is not None and isinstance(sid, str) and sid and sid != self._stream_id:
                return False
            self._deltas.append(delta)
        return True

    def push_chunk(self, chunk):
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise ValueError("Invalid STT audio data")
        raw = bytes(chunk)
        if not raw:
            return
        if len(raw) > MAX_STT_AUDIO_BYTES:
            raise ValueError("STT audio exceeds maximum size")
        with self._lock:
            if self._closed or self._worker is None or self._stream_id is None:
                raise RuntimeError("Realtime STT stream is closed")
            worker = self._worker
            stream_id = self._stream_id
            req_on_note = None if self._live_listener else self._on_notification
        b64 = base64.b64encode(raw).decode("ascii")
        if len(b64) > MAX_STT_AUDIO_B64_BYTES:
            raise ValueError("STT audio data exceeds maximum size")
        worker.request(
            STT_STREAM_CHUNK_RPC,
            {
                "sessionId": worker.session["sessionId"],
                "streamId": stream_id,
                "audioBase64": b64,
            },
            deadline=monotonic() + self._timeout,
            on_notification=req_on_note,
        )

    def partial_text(self):
        with self._lock:
            return "".join(self._deltas)

    def finish(self):
        with self._lock:
            if self._closed or self._worker is None or self._lease is None:
                raise RuntimeError("Realtime STT stream is closed")
            self._closed = True
            worker, self._worker = self._worker, None
            lease, self._lease = self._lease, None
            stream_id = self._stream_id
            default_model = self._model
            live_listener = self._live_listener
            req_on_note = None if live_listener else self._on_notification
        end_timeout = min(self._timeout, 120.0)
        exc_info = (None, None, None)
        try:
            result = worker.request(
                STT_STREAM_END_RPC,
                {
                    "sessionId": worker.session["sessionId"],
                    "streamId": stream_id,
                    "timeout": end_timeout,
                },
                deadline=monotonic() + end_timeout,
                on_notification=req_on_note,
            )
            if not isinstance(result, dict) or not isinstance(result.get("text"), str):
                raise RuntimeError("Mistral Vibe returned an invalid STT stream response")
            resp_model = result.get("model")
            return {
                "text": result["text"],
                "model": resp_model if isinstance(resp_model, str) else default_model,
            }
        except BaseException as exc:
            exc_info = (type(exc), exc, exc.__traceback__)
            raise
        finally:
            if live_listener:
                with suppress(Exception):
                    worker.set_notification_listener(None, None)
            with suppress(Exception):
                lease.__exit__(*exc_info)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            worker, self._worker = self._worker, None
            lease, self._lease = self._lease, None
            live_listener = self._live_listener
        if worker is not None:
            if live_listener:
                with suppress(Exception):
                    worker.set_notification_listener(None, None)
            with suppress(Exception):
                abort = getattr(worker, "abort", None)
                if callable(abort):
                    abort()
        if lease is not None:
            with suppress(Exception):
                err = RuntimeError("Realtime STT stream aborted")
                lease.__exit__(RuntimeError, err, None)


def start_stt_stream(*, language=None, model=None, timeout=DEFAULT_TIMEOUT):
    """Open a live 16 kHz mono s16le PCM realtime STT stream on local Vibe ACP."""
    home = pool_home()
    if home is None:
        raise RuntimeError(_LOCAL_PROFILE_MESSAGE)
    launcher = resolve_launcher()
    if launcher is None:
        raise RuntimeError("Mistral Vibe launcher not found")
    bounded_timeout = _validate_bounded_timeout(timeout, 1, 300, label="STT stream")
    return RealtimeSttHandle(
        home=home, launcher=launcher, language=language, model=model, timeout=bounded_timeout
    )


def call_stt(audio_bytes, *, file_name="audio.ogg", model=None, language=None, timeout=DEFAULT_TIMEOUT):
    """Transcribe audio bytes via local Vibe ACP and return {'text', 'model', 'language'}."""
    home = pool_home()
    if home is None:
        raise RuntimeError(_LOCAL_PROFILE_MESSAGE)
    launcher = resolve_launcher()
    if launcher is None:
        raise RuntimeError("Mistral Vibe launcher not found")
    if not isinstance(audio_bytes, (bytes, bytearray)):
        raise ValueError("Invalid STT audio data")
    if not audio_bytes:
        raise ValueError("STT audio data is empty")
    if len(audio_bytes) > MAX_STT_AUDIO_BYTES:
        raise ValueError("STT audio exceeds maximum size")
    bounded_timeout = _validate_timeout(timeout)
    b64 = base64.b64encode(bytes(audio_bytes)).decode("ascii")
    if len(b64) > MAX_STT_AUDIO_B64_BYTES:
        raise ValueError("STT audio data exceeds maximum size")
    safe_name = _sanitize_file_name(file_name)
    deadline = monotonic() + bounded_timeout
    with _lease_worker(home, launcher, deadline) as worker:
        params = {
            "sessionId": worker.session["sessionId"],
            "audioBase64": b64,
            "fileName": safe_name,
            "timeout": bounded_timeout,
        }
        if model is not None:
            params["model"] = model
        if language is not None:
            params["language"] = language
        result = worker.request(STT_RPC, params, deadline=deadline)
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        raise RuntimeError("Mistral Vibe returned an invalid STT response")
    resp_model = result.get("model")
    resp_lang = result.get("language")
    return {
        "text": result["text"],
        "model": resp_model if isinstance(resp_model, str) else None,
        "language": resp_lang if isinstance(resp_lang, str) else None,
    }
