"""Stdlib + lazy Hermes-core ACP stdio client for local Mistral Vibe extras."""
import atexit
import base64
from collections import OrderedDict, deque
from contextlib import contextmanager, suppress
import ipaddress
from itertools import count
import json
import logging
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import selectors
import signal
import subprocess
import tempfile
from threading import BoundedSemaphore, Lock, Thread, Timer
from time import monotonic
import unicodedata
from urllib.parse import urlsplit

PROVIDER_NAME = "mistral-acp"
WEB_SEARCH_RPC = "_hermes/v1/web_search"
WEB_FETCH_RPC = "_hermes/v1/web_fetch"
OCR_RPC = "_hermes/v1/ocr"
STATUS_RPC = "_hermes/v1/status"
MODELS_RPC = "_hermes/v1/models"
LAUNCH_REFUSED = 78
DEFAULT_TIMEOUT = 120.0
DEFAULT_STATUS_TIMEOUT = 15.0
DEFAULT_MODELS_TIMEOUT = 30.0
DEFAULT_DOCTOR_TIMEOUT = 30.0
CLOSE_SECONDS = 5.0
MAX_DOCTOR_OUTPUT_BYTES = 16 * 1024
MAX_WEB_SEARCH_QUERY_CHARS = 2_000
MAX_WEB_SEARCH_LIMIT = 20
MAX_WEB_FETCH_URLS = 10
DEFAULT_WEB_FETCH_MAX_CHARS = 100_000
MAX_WEB_FETCH_MAX_CHARS = 500_000
DEFAULT_WEB_FETCH_TIMEOUT = 30.0
MAX_OCR_DOCUMENT_BYTES = 25 * 1024 * 1024
MAX_OCR_DOCUMENT_B64_BYTES = 34 * 1024 * 1024
ALLOWED_OCR_MIMES = frozenset({"application/pdf", "image/png", "image/jpeg", "image/webp", "image/gif"})
VALID_OCR_TABLE_FORMATS = frozenset({"markdown", "html"})

_INIT = {
    "protocolVersion": 1,
    "clientCapabilities": {},
    "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
}
_EOF = object()
_ID_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,80}\Z")
_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}\Z")
_OCR_PAGES_STR_RE = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*\Z")
_WS_OR_CTRL_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_NUMERIC_IPV4_LABEL_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]+|[0-9]+)\Z")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")
_TIMEOUT_NAMES = ("total", "firstToken", "idle")
_OCR_MIME_DEFAULT_NAMES = {
    "application/pdf": "document.pdf",
    "image/png": "document.png",
    "image/jpeg": "document.jpg",
    "image/webp": "document.webp",
    "image/gif": "document.gif",
}
_NOT_STARTED_MESSAGE = (
    "Mistral Vibe could not start. Run vibe-acp-local --doctor with the environment "
    "Hermes runs in to diagnose the installation."
)
_LOCAL_PROFILE_MESSAGE = "Mistral Vibe extras are available only in the local launch profile"

log = logging.getLogger("agent.vibe_acp.extras")


def _wait_fd(fd, events, timeout):
    if timeout <= 0:
        return False
    with selectors.DefaultSelector() as selector:
        selector.register(fd, events)
        return bool(selector.select(timeout))


class ExtrasNotStarted(RuntimeError):
    """The launcher refused to start Vibe (exit 78) before any stdout line was read."""


class ExtrasBackendError(RuntimeError):
    """A Mistral HTTP error reported by Vibe with an HTTP status code."""

    def __init__(self, message, status_code, body):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class ExtrasConnectionError(RuntimeError):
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


def _require_local_launcher():
    home = pool_home()
    if home is None:
        raise RuntimeError(_LOCAL_PROFILE_MESSAGE)
    launcher = resolve_launcher()
    if launcher is None:
        raise RuntimeError("Mistral Vibe launcher not found")
    return home, launcher


def _sanitize_error_text(value):
    if not isinstance(value, str):
        return None
    cleaned = "".join(" " if unicodedata.category(ch) in {"Cc", "Cf"} else ch for ch in value)
    cleaned = " ".join(cleaned.split())
    cleaned = _BEARER_RE.sub("Bearer [redacted]", cleaned)
    return cleaned[:200] if cleaned else None


def _sanitize_file_name(raw_name, fallback):
    if isinstance(raw_name, str):
        base = raw_name.replace("\\", "/").rsplit("/", 1)[-1]
        if base not in (".", "..") and _FILE_NAME_RE.fullmatch(base):
            return base
    return fallback


def _validate_optional_id(value, label):
    if value is None:
        return None
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}")
    return value


def _validate_timeout(timeout, *, minimum=1, maximum=3600, label="extras"):
    if (isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
            and minimum <= timeout <= maximum and math.isfinite(timeout)):
        return float(timeout)
    raise ValueError(f"Invalid {label} timeout")


def _is_numeric_host_literal(host):
    """Return True for decimal/octal/hex IPv4 host literals (1 to 4 numeric labels)."""
    if not isinstance(host, str):
        return False
    labels = host.rstrip(".").split(".")
    return 1 <= len(labels) <= 4 and all(_NUMERIC_IPV4_LABEL_RE.fullmatch(label) for label in labels)


def _validate_ocr_url(raw_url):
    """Validate a public https:// document URL without echoing it in errors."""
    if not isinstance(raw_url, str):
        raise ValueError("Invalid OCR document URL")
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in raw_url):
        raise ValueError("Invalid OCR document URL")
    url = raw_url.strip()
    if not url or len(url) > 2048 or _WS_OR_CTRL_RE.search(url):
        raise ValueError("Invalid OCR document URL")
    try:
        parsed = urlsplit(url)
    except ValueError:
        raise ValueError("Invalid OCR document URL") from None
    if parsed.scheme.lower() != "https":
        raise ValueError("OCR document URL must use https")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("OCR document URL must not include credentials")
    try:
        _ = parsed.port
    except ValueError:
        raise ValueError("Invalid OCR document URL") from None
    hostname = parsed.hostname
    if not hostname or "%" in hostname:
        raise ValueError("Invalid OCR document URL")
    host_cmp = hostname.lower().rstrip(".")
    if host_cmp == "localhost" or host_cmp.endswith(".localhost"):
        raise ValueError("OCR document URL host is not allowed")
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        if _is_numeric_host_literal(host_cmp):
            raise ValueError("OCR document URL host is not allowed") from None
        addr = None
    if addr is not None:
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        if (not addr.is_global or addr.is_loopback or addr.is_private or addr.is_link_local
                or addr.is_multicast or addr.is_reserved or addr.is_unspecified):
            raise ValueError("OCR document URL host is not allowed")
    return url


def validate_web_fetch_url(raw_url):
    """Validate a public http(s):// web fetch URL without echoing it in errors."""
    if not isinstance(raw_url, str):
        raise ValueError("Invalid web fetch URL")
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in raw_url):
        raise ValueError("Invalid web fetch URL")
    url = raw_url.strip()
    if not url or len(url) > 2048 or _WS_OR_CTRL_RE.search(url):
        raise ValueError("Invalid web fetch URL")
    try:
        parsed = urlsplit(url)
    except ValueError:
        raise ValueError("Invalid web fetch URL") from None
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Invalid web fetch URL")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Invalid web fetch URL")
    try:
        _ = parsed.port
    except ValueError:
        raise ValueError("Invalid web fetch URL") from None
    hostname = parsed.hostname
    if not hostname or "%" in hostname:
        raise ValueError("Invalid web fetch URL")
    host_cmp = hostname.lower().rstrip(".")
    if host_cmp == "localhost" or host_cmp.endswith(".localhost"):
        raise ValueError("Web fetch URL host is not allowed")
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        if _is_numeric_host_literal(host_cmp):
            raise ValueError("Web fetch URL host is not allowed") from None
        addr = None
    if addr is not None:
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        if (not addr.is_global or addr.is_loopback or addr.is_private or addr.is_link_local
                or addr.is_multicast or addr.is_reserved or addr.is_unspecified):
            raise ValueError("Web fetch URL host is not allowed")
    return url


def _validate_ocr_pages(raw_pages):
    """Validate optional OCR pages selector (range string or list of ints)."""
    if raw_pages is None:
        return None
    if isinstance(raw_pages, str):
        if len(raw_pages) <= 100 and _OCR_PAGES_STR_RE.fullmatch(raw_pages):
            return raw_pages
        raise ValueError("Invalid OCR pages parameter")
    if isinstance(raw_pages, list):
        if not (1 <= len(raw_pages) <= 200):
            raise ValueError("Invalid OCR pages parameter")
        for item in raw_pages:
            if not (isinstance(item, int) and not isinstance(item, bool) and 0 <= item <= 10_000):
                raise ValueError("Invalid OCR pages parameter")
        return list(raw_pages)
    raise ValueError("Invalid OCR pages parameter")


class ExtrasWorker:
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
            return ExtrasNotStarted(_NOT_STARTED_MESSAGE)
        return RuntimeError(f"Mistral Vibe extras worker exited (status {code})")

    def _write(self, data, deadline):
        payload = memoryview((json.dumps(data) + "\n").encode("utf-8"))
        while payload:
            remaining = deadline - monotonic()
            if not _wait_fd(self.fd, selectors.EVENT_WRITE, remaining):
                raise TimeoutError("Timed out writing to Vibe ACP extras worker")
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
            message = _sanitize_error_text(backend.get("message"))
            if isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599:
                body = {}
                for key in ("message", "type", "code"):
                    cleaned = _sanitize_error_text(backend.get(key))
                    if cleaned is not None:
                        body[key] = cleaned
                text = f"{prefix}HTTP {status}" + (f": {message}" if message else "")
                return ExtrasBackendError(text, status, {"error": body})
            if status is None:
                return ExtrasConnectionError(prefix + (message or "network failure"))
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
                    log.warning("Ignored non-JSON output from Vibe ACP extras worker (%d chars)", len(line))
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


class ExtrasPool:
    """Bounded warm pool of Vibe ACP extras workers, initialized once per process lifetime."""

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
            if stale.idle_timer is not None:
                stale.idle_timer.cancel()
            stale.close()

    @contextmanager
    def lease(self, key, create, deadline):
        if not self.active.acquire(timeout=max(0.0, deadline - monotonic())):
            raise TimeoutError("All Vibe ACP extras workers are busy")
        worker = None
        session_id = None
        good = False
        try:
            with self.lock:
                worker = self.idle.pop(key, None)
                if worker is not None and worker.idle_timer is not None:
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
                if not reused or isinstance(exc, ExtrasNotStarted):
                    raise
                # Detach before close/create so a failed create() never double-closes the old worker.
                stale_worker = worker
                worker = None
                stale_worker.close()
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
            if worker.idle_timer is not None:
                worker.idle_timer.cancel()
            worker.close()


POOL = ExtrasPool()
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
        return ExtrasNotStarted(_NOT_STARTED_MESSAGE)
    if name == "VibeBackendError":
        status = getattr(exc, "status_code", 500)
        if not (isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599):
            status = 500
        raw_body = getattr(exc, "body", None)
        raw_err = raw_body.get("error") if isinstance(raw_body, dict) else None
        body = {}
        if isinstance(raw_err, dict):
            for key in ("message", "type", "code"):
                cleaned = _sanitize_error_text(raw_err.get(key))
                if cleaned is not None:
                    body[key] = cleaned
        message = _sanitize_error_text(str(exc)) or f"Mistral Vibe backend failed: HTTP {status}"
        return ExtrasBackendError(message, status, {"error": body})
    if name == "VibeConnectionError":
        message = _sanitize_error_text(str(exc)) or "Mistral Vibe connection failed"
        return ExtrasConnectionError(message)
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
    with POOL.lease((home, launcher), lambda: ExtrasWorker(launcher, cwd=cwd), deadline) as worker:
        yield worker


def _is_valid_source_url(url):
    if not isinstance(url, str) or not url:
        return False
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in url):
        return False
    if _WS_OR_CTRL_RE.search(url):
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


def call_web_search(query, *, limit=5, model=None, timeout=DEFAULT_TIMEOUT):
    """Run web search via local Vibe ACP and return {'query', 'answer', 'sources', 'model'}."""
    home, launcher = _require_local_launcher()
    if not isinstance(query, str) or "\x00" in query:
        raise ValueError("Invalid web search query")
    stripped = query.strip()
    if not stripped:
        raise ValueError("Web search query must not be empty")
    if len(query) > MAX_WEB_SEARCH_QUERY_CHARS:
        raise ValueError("Web search query exceeds maximum length")
    if not (isinstance(limit, int) and not isinstance(limit, bool) and 1 <= limit <= 100):
        raise ValueError("Invalid web search limit")
    clamped_limit = min(limit, MAX_WEB_SEARCH_LIMIT)
    validated_model = _validate_optional_id(model, "web search model")
    bounded_timeout = _validate_timeout(timeout, label="web search")
    deadline = monotonic() + bounded_timeout
    with _lease_worker(home, launcher, deadline) as worker:
        params = {
            "sessionId": worker.session["sessionId"],
            "query": stripped,
            "limit": clamped_limit,
            "timeout": bounded_timeout,
        }
        if validated_model is not None:
            params["model"] = validated_model
        result = worker.request(WEB_SEARCH_RPC, params, deadline=deadline)
    if not isinstance(result, dict):
        raise RuntimeError("Mistral Vibe returned an invalid web search response")
    resp_query = result.get("query")
    answer = result.get("answer")
    raw_sources = result.get("sources")
    if not isinstance(resp_query, str) or not isinstance(answer, str) or not isinstance(raw_sources, list):
        raise RuntimeError("Mistral Vibe returned an invalid web search response")
    sources = []
    for entry in raw_sources[:clamped_limit]:
        if not isinstance(entry, dict):
            raise RuntimeError("Mistral Vibe returned an invalid web search response")
        url = entry.get("url")
        if not _is_valid_source_url(url):
            raise RuntimeError("Mistral Vibe returned an invalid web search response")
        title = entry.get("title")
        sources.append({"title": title if isinstance(title, str) else "", "url": url})
    resp_model = result.get("model")
    return {
        "query": resp_query,
        "answer": answer,
        "sources": sources,
        "model": resp_model if isinstance(resp_model, str) and resp_model else validated_model,
    }


def call_web_fetch(urls, *, max_chars=DEFAULT_WEB_FETCH_MAX_CHARS, timeout=DEFAULT_WEB_FETCH_TIMEOUT):
    """Fetch public http(s) URLs via local Vibe ACP SSRF-safe web_fetch."""
    home, launcher = _require_local_launcher()
    if not isinstance(urls, list) or not (1 <= len(urls) <= MAX_WEB_FETCH_URLS):
        raise ValueError("Invalid web fetch request parameters")
    validated_urls = [validate_web_fetch_url(u) for u in urls]
    if not (isinstance(max_chars, int) and not isinstance(max_chars, bool)
            and 100 <= max_chars <= MAX_WEB_FETCH_MAX_CHARS):
        raise ValueError("Invalid web fetch maxChars")
    bounded_timeout = _validate_timeout(timeout, minimum=1, maximum=120, label="web fetch")
    deadline = monotonic() + bounded_timeout
    with _lease_worker(home, launcher, deadline) as worker:
        result = worker.request(
            WEB_FETCH_RPC,
            {
                "sessionId": worker.session["sessionId"],
                "urls": validated_urls,
                "maxChars": max_chars,
                "timeout": bounded_timeout,
            },
            deadline=deadline,
        )
    if not isinstance(result, dict) or not isinstance(result.get("results"), list):
        raise RuntimeError("Mistral Vibe returned an invalid web fetch response")
    raw_results = result["results"]
    if len(raw_results) != len(validated_urls):
        raise RuntimeError("Mistral Vibe returned an invalid web fetch response")
    items = []
    for req_url, entry in zip(validated_urls, raw_results):
        if not isinstance(entry, dict):
            raise RuntimeError("Mistral Vibe returned an invalid web fetch response")
        title = entry.get("title")
        content = entry.get("content")
        err = entry.get("error")
        item = {
            "url": req_url,
            "title": title if isinstance(title, str) else "",
            "content": content if isinstance(content, str) else "",
        }
        if isinstance(err, str) and err:
            item["error"] = _sanitize_error_text(err) or "Web fetch failed"
        items.append(item)
    return items


def call_ocr(
    *,
    document_bytes=None,
    mime_type=None,
    file_name=None,
    document_url=None,
    is_image=False,
    pages=None,
    table_format=None,
    extract_header=False,
    extract_footer=False,
    model=None,
    timeout=DEFAULT_TIMEOUT,
):
    """Run Mistral OCR via local Vibe ACP and return normalized page/markdown metadata."""
    home, launcher = _require_local_launcher()
    has_bytes = document_bytes is not None
    has_url = document_url is not None
    if has_bytes and has_url:
        raise ValueError("Provide either document_bytes or document_url, not both")
    if not has_bytes and not has_url:
        raise ValueError("Either document_bytes or document_url is required")

    doc_params = {}
    if has_bytes:
        if not isinstance(document_bytes, (bytes, bytearray)):
            raise ValueError("Invalid OCR document data")
        if not document_bytes:
            raise ValueError("OCR document data is empty")
        if len(document_bytes) > MAX_OCR_DOCUMENT_BYTES:
            raise ValueError("OCR document exceeds maximum size")
        if not isinstance(mime_type, str):
            raise ValueError("OCR mime_type is required")
        mime = mime_type.strip().lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        if mime not in ALLOWED_OCR_MIMES:
            raise ValueError("Unsupported OCR document media type")
        b64 = base64.b64encode(bytes(document_bytes)).decode("ascii")
        if len(b64) > MAX_OCR_DOCUMENT_B64_BYTES:
            raise ValueError("OCR document data exceeds maximum size")
        resolved_is_image = mime.startswith("image/")
        safe_name = _sanitize_file_name(file_name, _OCR_MIME_DEFAULT_NAMES[mime])
        doc_params.update({
            "documentBase64": b64,
            "mimeType": mime,
            "fileName": safe_name,
            "isImage": resolved_is_image,
        })
    else:
        validated_url = _validate_ocr_url(document_url)
        if not isinstance(is_image, bool):
            raise ValueError("Invalid OCR is_image flag")
        doc_params.update({"documentUrl": validated_url, "isImage": is_image})

    validated_pages = _validate_ocr_pages(pages)
    if table_format is None:
        validated_table_format = None
    elif isinstance(table_format, str) and table_format.lower() in VALID_OCR_TABLE_FORMATS:
        validated_table_format = table_format.lower()
    else:
        raise ValueError("Invalid OCR table format")
    if not isinstance(extract_header, bool):
        raise ValueError("Invalid OCR extract_header flag")
    if not isinstance(extract_footer, bool):
        raise ValueError("Invalid OCR extract_footer flag")
    validated_model = _validate_optional_id(model, "OCR model")
    bounded_timeout = _validate_timeout(timeout, label="OCR")

    deadline = monotonic() + bounded_timeout
    with _lease_worker(home, launcher, deadline) as worker:
        params = {
            "sessionId": worker.session["sessionId"],
            **doc_params,
            "extractHeader": extract_header,
            "extractFooter": extract_footer,
            "timeout": bounded_timeout,
        }
        if validated_pages is not None:
            params["pages"] = validated_pages
        if validated_table_format is not None:
            params["tableFormat"] = validated_table_format
        if validated_model is not None:
            params["model"] = validated_model
        result = worker.request(OCR_RPC, params, deadline=deadline)

    if not isinstance(result, dict):
        raise RuntimeError("Mistral Vibe returned an invalid OCR response")
    raw_pages = result.get("pages")
    markdown = result.get("markdown")
    if not isinstance(raw_pages, list) or not isinstance(markdown, str):
        raise RuntimeError("Mistral Vibe returned an invalid OCR response")
    parsed_pages = []
    for fallback_idx, page in enumerate(raw_pages):
        if not isinstance(page, dict) or not isinstance(page.get("markdown"), str):
            raise RuntimeError("Mistral Vibe returned an invalid OCR response")
        idx = page.get("index")
        if not (isinstance(idx, int) and not isinstance(idx, bool)):
            idx = fallback_idx
        hdr = page.get("header")
        ftr = page.get("footer")
        parsed_pages.append({
            "index": idx,
            "markdown": page["markdown"],
            "header": hdr if isinstance(hdr, str) else None,
            "footer": ftr if isinstance(ftr, str) else None,
        })
    page_count = result.get("pageCount")
    if not (isinstance(page_count, int) and not isinstance(page_count, bool) and page_count >= 0):
        page_count = len(parsed_pages)
    resp_model = result.get("model")
    pages_processed = result.get("pagesProcessed")
    return {
        "model": resp_model if isinstance(resp_model, str) and resp_model else validated_model,
        "pageCount": page_count,
        "pages": parsed_pages,
        "markdown": markdown,
        "pagesProcessed": (
            pages_processed
            if isinstance(pages_processed, int) and not isinstance(pages_processed, bool) and pages_processed >= 0
            else None
        ),
    }


def _normalize_budget(raw_budget):
    if not isinstance(raw_budget, dict):
        return None
    pct = raw_budget.get("usagePercentage")
    if not (isinstance(pct, (int, float)) and not isinstance(pct, bool) and math.isfinite(pct)):
        pct = None
    windows = []
    raw_windows = raw_budget.get("windows")
    if isinstance(raw_windows, list):
        for item in raw_windows:
            if not isinstance(item, dict):
                continue
            wpct = item.get("usagePercentage")
            if not (isinstance(wpct, (int, float)) and not isinstance(wpct, bool) and math.isfinite(wpct)):
                continue
            windows.append({
                "name": item["name"] if isinstance(item.get("name"), str) else None,
                "usagePercentage": float(wpct),
                "resetsAt": item["resetsAt"] if isinstance(item.get("resetsAt"), str) else None,
            })
    return {
        "hasAllowance": raw_budget["hasAllowance"] if isinstance(raw_budget.get("hasAllowance"), bool) else None,
        "usagePercentage": float(pct) if pct is not None else None,
        "resetAt": raw_budget["resetAt"] if isinstance(raw_budget.get("resetAt"), str) else None,
        "paygEnabled": raw_budget["paygEnabled"] if isinstance(raw_budget.get("paygEnabled"), bool) else None,
        "windows": windows,
    }


def call_status(*, include_billing=True, timeout=DEFAULT_STATUS_TIMEOUT):
    """Fetch Vibe runtime, sign-in, and optional billing status via local Vibe ACP."""
    home, launcher = _require_local_launcher()
    if not isinstance(include_billing, bool):
        raise ValueError("Invalid include_billing flag")
    bounded_timeout = _validate_timeout(timeout, minimum=1, maximum=120, label="status")
    deadline = monotonic() + bounded_timeout
    with _lease_worker(home, launcher, deadline) as worker:
        result = worker.request(
            STATUS_RPC,
            {
                "sessionId": worker.session["sessionId"],
                "includeBilling": include_billing,
                "timeout": bounded_timeout,
            },
            deadline=deadline,
        )
    if not isinstance(result, dict) or not isinstance(result.get("signedIn"), bool):
        raise RuntimeError("Mistral Vibe returned an invalid status response")
    raw_sub = result.get("subscription")
    subscription = (
        {
            "planName": raw_sub["planName"] if isinstance(raw_sub.get("planName"), str) else None,
            "vibePaygEnabled": (
                raw_sub["vibePaygEnabled"] if isinstance(raw_sub.get("vibePaygEnabled"), bool) else None
            ),
        }
        if isinstance(raw_sub, dict)
        else None
    )
    models_count = result.get("modelsCount")
    return {
        "vibeVersion": result["vibeVersion"] if isinstance(result.get("vibeVersion"), str) else "unknown",
        "backend": result["backend"] if isinstance(result.get("backend"), str) else None,
        "activeModel": result["activeModel"] if isinstance(result.get("activeModel"), str) else None,
        "modelsCount": (
            models_count if isinstance(models_count, int) and not isinstance(models_count, bool) and models_count >= 0
            else 0
        ),
        "endpointHost": result["endpointHost"] if isinstance(result.get("endpointHost"), str) else None,
        "signedIn": result["signedIn"],
        "authReason": result["authReason"] if isinstance(result.get("authReason"), str) else None,
        "billingAvailable": result["billingAvailable"] if isinstance(result.get("billingAvailable"), bool) else False,
        "subscription": subscription,
        "budget": _normalize_budget(result.get("budget")),
    }


def call_models(*, timeout=DEFAULT_MODELS_TIMEOUT):
    """List available Vibe models via local Vibe ACP."""
    home, launcher = _require_local_launcher()
    bounded_timeout = _validate_timeout(timeout, label="models")
    deadline = monotonic() + bounded_timeout
    with _lease_worker(home, launcher, deadline) as worker:
        result = worker.request(
            MODELS_RPC,
            {"sessionId": worker.session["sessionId"]},
            deadline=deadline,
        )
    if not isinstance(result, dict) or not isinstance(result.get("models"), list):
        raise RuntimeError("Mistral Vibe returned an invalid models response")
    models = []
    for entry in result["models"]:
        if not isinstance(entry, dict):
            raise RuntimeError("Mistral Vibe returned an invalid models response")
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise RuntimeError("Mistral Vibe returned an invalid models response")
        ctx = entry.get("contextLength")
        models.append({
            "id": model_id,
            "contextLength": ctx if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0 else None,
            "supportsImages": entry.get("supportsImages") is True,
        })
    return models


def _decode_bounded_utf8(raw_bytes, max_bytes):
    data = raw_bytes[:max_bytes]
    text = data.decode("utf-8", errors="replace")
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    # Slice valid UTF-8 and ignore any split trailing codepoint to stay O(N) and <= max_bytes.
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def run_doctor(*, timeout=DEFAULT_DOCTOR_TIMEOUT):
    """Run vibe-acp-local --doctor and return (exit_code, output) truncated to MAX_DOCTOR_OUTPUT_BYTES."""
    home = pool_home()
    if home is None:
        return 1, _LOCAL_PROFILE_MESSAGE
    launcher = resolve_launcher()
    if launcher is None:
        return 1, "Mistral Vibe launcher not found."
    bounded_timeout = _validate_timeout(timeout, minimum=0.01, maximum=300, label="doctor")
    cwd = home if os.path.isdir(home) else tempfile.gettempdir()
    try:
        proc = subprocess.Popen(
            [launcher, "--doctor"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=False,
            cwd=cwd,
            start_new_session=True,
        )
    except OSError:
        return 1, "Failed to launch Mistral Vibe doctor."

    def _kill_doctor():
        sigkill = getattr(signal, "SIGKILL", None)
        if sigkill is not None:
            with suppress(OSError):
                os.killpg(proc.pid, sigkill)
        with suppress(Exception):
            proc.kill()
        with suppress(Exception):
            proc.wait(timeout=2.0)
        with suppress(Exception):
            if proc.stdout is not None:
                proc.stdout.close()

    deadline = monotonic() + bounded_timeout
    buf = bytearray()
    try:
        fd = proc.stdout.fileno()
        os.set_blocking(fd, False)
        while True:
            remaining = deadline - monotonic()
            if not _wait_fd(fd, selectors.EVENT_READ, remaining):
                _kill_doctor()
                return 124, f"Mistral Vibe doctor timed out after {bounded_timeout:g}s."
            try:
                chunk = os.read(fd, 8192)
            except BlockingIOError:
                continue
            if not chunk:
                break
            space = MAX_DOCTOR_OUTPUT_BYTES - len(buf)
            if space > 0:
                buf.extend(chunk[:space])
        remaining = deadline - monotonic()
        if remaining <= 0:
            _kill_doctor()
            return 124, f"Mistral Vibe doctor timed out after {bounded_timeout:g}s."
        code = proc.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        _kill_doctor()
        return 124, f"Mistral Vibe doctor timed out after {bounded_timeout:g}s."
    except OSError:
        _kill_doctor()
        return 1, "Failed to read Mistral Vibe doctor output."
    finally:
        with suppress(Exception):
            if proc.stdout is not None:
                proc.stdout.close()
    text = _decode_bounded_utf8(bytes(buf), MAX_DOCTOR_OUTPUT_BYTES)
    return code if code is not None else 1, text
