"""Stdlib + lazy Hermes-core ACP stdio client for local Mistral Vibe TTS/STT."""
import atexit
import base64
import binascii
from collections import OrderedDict, deque
from contextlib import contextmanager, suppress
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

PROVIDER_NAME = "mistral-acp"
TTS_RPC = "_hermes/v1/tts"
STT_RPC = "_hermes/v1/stt"
LAUNCH_REFUSED = 78
DEFAULT_TIMEOUT = 120.0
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
_ASCII_WS = str.maketrans("", "", " \t\r\n")
_AUDIO_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}\Z")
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

    @staticmethod
    def _pump(pipe, sink):
        with pipe:
            for line in pipe:
                sink(line.rstrip())

    def _read(self):
        try:
            self._pump(self.proc.stdout, self.inbox.put)
        finally:
            self.inbox.put(_EOF)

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

    def request(self, method, params, *, deadline):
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
    def lease(self, key, create, deadline):
        if not self.active.acquire(timeout=max(0.0, deadline - monotonic())):
            raise TimeoutError("All Vibe ACP audio workers are busy")
        worker = None
        session_id = None
        good = False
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
                stale = worker
                worker = None
                stale.close()
                worker = create()
                worker.leases = 1
                session_id = _open_session(worker)
            yield worker
            good = True
        finally:
            try:
                if worker is not None:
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
def _lease_worker(home, launcher, deadline):
    cwd = home if os.path.isdir(home) else None
    lease_fn = _find_shared_worker_lease(launcher)
    if lease_fn is not None:
        try:
            with lease_fn(deadline=deadline, cwd=cwd) as worker:
                yield worker
        except Exception as exc:
            translated = _translate_shared_error(exc)
            if translated is not None:
                raise translated from None
            raise
        return
    with POOL.lease((home, launcher), lambda: AudioWorker(launcher, cwd=cwd), deadline) as worker:
        yield worker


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
