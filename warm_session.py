"""Exclusive, short-lived leases for stateless native Vibe ACP requests."""
import atexit
from collections import OrderedDict, deque
from contextlib import contextmanager, suppress
from itertools import count
import json
import logging
import os
from queue import Empty, Queue
import selectors
from threading import BoundedSemaphore, Lock, Thread, Timer
from time import monotonic

_INIT = {"protocolVersion": 1, "clientCapabilities": {},
         "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"}}
_EOF = object()
CLOSE_SECONDS = 5.0
MAX_LEASES = 500
log = logging.getLogger('agent.vibe_acp')


def _wait_fd(fd, events, timeout):
    if timeout <= 0:
        return False
    with selectors.DefaultSelector() as selector:
        selector.register(fd, events)
        return bool(selector.select(timeout))


def log_ready(kind, started):
    log.info('Vibe ACP worker %s; ready in %.3fs (host pid=%d)', kind, monotonic() - started, os.getpid())


class VibeBackendError(RuntimeError):
    """A Mistral HTTP failure that Vibe reported with its status: Hermes classifies it by status_code and body."""

    def __init__(self, message, status_code, body):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class VibeNotStarted(RuntimeError):
    """The plugin refused to start Vibe: its process ended with LAUNCH_REFUSED before any line of it was read."""


# The exit status of vibe-acp-local and vibe_session_model.py when they refuse to start Vibe.
LAUNCH_REFUSED = 78


class VibeConnectionError(RuntimeError):
    """A Mistral network failure that Vibe reported without an HTTP status.

    Not a ConnectionError (r13b B12): Hermes' stream layer would reconnect it inside each of its attempts. Hermes
    still classifies it `timeout` by its class name.
    """


_TIMEOUT_NAMES = ('total', 'firstToken', 'idle')


class Worker:
    answered = False  # True once a request read a line Vibe wrote on stdout
    initialized = False  # True once initialize succeeded for this worker

    def __init__(self, owner):
        self.owner = owner
        self.proc = owner._spawn()
        self._errors_started = False
        self._read_started = False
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
            self._read_started = True
        except BaseException:
            self.close()
            raise

    def set_notification_listener(self, session_id, callback):
        """Dispatch matching session/update notifications live on the reader thread.

        Consumed notifications skip ``inbox`` so ``request()`` does not see them twice;
        do not combine with ``request(stall_seconds=..., text_parts=..., thought_parts=...)``.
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
            if isinstance(msg, dict) and msg.get('method') == 'session/update' and 'id' not in msg:
                envelope = msg.get('params')
                if isinstance(envelope, dict) and envelope.get('sessionId') == listener_sid:
                    update = envelope.get('update')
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
        self.owner._release_process(self.proc)
        with suppress(Exception):
            self.proc.stdin.close()
        if not getattr(self, '_errors_started', False):
            with suppress(Exception):
                self.proc.stderr.close()
        if not getattr(self, '_read_started', True):
            with suppress(Exception):
                self.proc.stdout.close()

    def _failed(self):
        self.errors.join(timeout=0.2)
        text = '\n'.join(self.stderr)
        if not self.answered:
            code = self.proc.poll()
            if code is None:
                with suppress(Exception):
                    code = self.proc.wait(timeout=0.5)
            if code == LAUNCH_REFUSED:
                return VibeNotStarted(f'{self.owner.label} could not start Vibe: {text or code}')
        return RuntimeError(self.owner.early_exit_error(text) or
                            f'{self.owner.label} worker exited: {text or self.proc.poll()}')

    def _write(self, data, deadline):
        payload = memoryview((json.dumps(data) + '\n').encode())
        while payload:
            remaining = deadline - monotonic()
            if not _wait_fd(self.fd, selectors.EVENT_WRITE, remaining):
                raise TimeoutError('Timed out writing to Vibe ACP')
            try:
                sent = os.write(self.fd, payload)
            except BlockingIOError:
                continue
            except BrokenPipeError as exc:
                raise self._failed() from exc
            payload = payload[sent:]

    def _error(self, method, err):
        """The exception for an error answer: classified only when Vibe sent backend or timeout data."""
        data = err.get('data') if isinstance(err, dict) else None
        backend = data.get('backend') if isinstance(data, dict) else None
        if isinstance(backend, dict):
            prefix = f'{self.owner.label} {method} failed: '
            status = backend.get('status')
            message = backend.get('message')
            message = message[:200] if isinstance(message, str) and message else None
            if isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599:
                # Only these three short text fields reach Hermes, never Vibe's details.
                body = {key: backend[key][:200] for key in ('message', 'type', 'code')
                        if isinstance(backend.get(key), str)}
                text = f'{prefix}HTTP {status}' + (f': {message}' if message else '')
                return VibeBackendError(text, status, {'error': body})
            if status is None:
                return VibeConnectionError(prefix + (message or 'network failure'))
        if isinstance(data, dict) and data.get('timeout') in _TIMEOUT_NAMES:
            return TimeoutError(self.owner._request_error(method, err))
        return RuntimeError(self.owner._request_error(method, err))

    def request(self, method, params, *, deadline, text_parts=None, thought_parts=None,
                stall_seconds=None, first_stall_seconds=None, on_notification=None):
        request_id = next(self.ids)
        window = stall_seconds if first_stall_seconds is None else first_stall_seconds
        progress_deadline = monotonic() + window if window else deadline
        self._write(dict(jsonrpc='2.0', id=request_id, method=method, params=params),
                    min(deadline, progress_deadline))
        warned = False
        while (remaining := min(deadline, progress_deadline) - monotonic()) > 0:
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
                    log.warning('Ignored non-JSON output from Vibe ACP (%d chars)', len(line))
                continue
            notification = msg.get('method')
            if notification:
                if 'id' in msg:
                    self._write(dict(jsonrpc='2.0', id=msg['id'], error={
                        'code': -32601, 'message': 'Only Hermes may execute tools or access files',
                    }), min(deadline, progress_deadline))
                elif notification == 'session/update':
                    envelope = msg.get('params') or {}
                    update = envelope.get('update') or {}
                    kind = update.get('sessionUpdate')
                    text = (update.get('content') or {}).get('text')
                    if envelope.get('sessionId') == params.get('sessionId'):
                        bumped = False
                        if (isinstance(text, str) and text
                                and kind in ('agent_message_chunk', 'agent_thought_chunk')):
                            if stall_seconds:
                                progress_deadline = monotonic() + stall_seconds
                                window = stall_seconds
                                bumped = True
                            if kind == 'agent_message_chunk' and text_parts is not None:
                                text_parts.append(text)
                            elif kind == 'agent_thought_chunk' and thought_parts is not None:
                                meta = update.get('_meta')
                                if not (isinstance(meta, dict) and meta.get('hermes_keepalive') is True):
                                    thought_parts.append(text)
                        if on_notification is not None:
                            did_progress = bool(on_notification(update))
                            if did_progress and stall_seconds and not bumped:
                                progress_deadline = monotonic() + stall_seconds
                                window = stall_seconds
                continue
            if type(msg.get('id')) is int and msg.get('id') == request_id:
                if 'error' in msg:
                    raise self._error(method, msg['error'])
                return msg.get('result')
        if progress_deadline < deadline:
            raise TimeoutError(f'Vibe ACP sent no completion progress for {window:g}s')
        raise TimeoutError(f'Timed out waiting for Vibe ACP {method}')


class Pool:
    def __init__(self, *, limit=4, idle_seconds=3600, max_leases=MAX_LEASES):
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
    def lease(self, key, create, deadline, stream):
        if not self.active.acquire(timeout=max(0, deadline - monotonic())):
            raise TimeoutError('All Vibe ACP workers are busy')
        worker = None
        session_id = None
        good = False
        attached = False
        started = monotonic()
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
            worker.leases = getattr(worker, 'leases', 0) + 1
            if stream is not None:
                stream.attach(worker.abort)
                attached = True

            # Fresh ACP session per lease: the process stays warm (no re-import, no
            # re-spawn) and initialized once, with no conversation state carrying between
            # turns so the prompt prefix stays byte-identical and server-side caching still hits.
            def _open_session(w):
                if not getattr(w, 'initialized', False):
                    w.request('initialize', _INIT, deadline=deadline)
                    w.initialized = True
                w.session = w.request('session/new', {
                    'cwd': w.owner._acp_cwd, 'mcpServers': [],
                }, deadline=deadline)
                if not (w.session or {}).get('sessionId'):
                    raise RuntimeError('Vibe ACP did not return a session ID')
                return w.session['sessionId']

            try:
                session_id = _open_session(worker)
            except (RuntimeError, TimeoutError, OSError) as exc:
                if not reused or isinstance(exc, VibeNotStarted):
                    raise
                if stream is not None:
                    attached = False
                    if not stream.detach():
                        raise
                worker.close()
                worker = None
                reused = False
                worker = create()
                worker.leases = 1
                if stream is not None:
                    stream.attach(worker.abort)
                    attached = True
                    if getattr(stream, '_closed', False):
                        worker.abort()
                        raise
                session_id = _open_session(worker)
            log_ready('reused' if reused else 'started', started)
            yield worker
            good = True
        finally:
            try:
                if worker is not None:
                    # Detach atomically before another request can borrow the child.
                    if stream is not None and attached:
                        good = stream.detach() and good
                    reusable = False
                    try:
                        if good and worker.proc.poll() is None:
                            # Close the lease's own session so Vibe frees it; a worker whose close fails is ended.
                            try:
                                worker.request('session/close', {'sessionId': session_id},
                                               deadline=monotonic() + CLOSE_SECONDS)
                            except (RuntimeError, TimeoutError, OSError):
                                good = False
                            else:
                                worker.session = None
                                reusable = worker.proc.poll() is None and worker.leases < self.max_leases
                    finally:
                        clear_listener = getattr(worker, 'set_notification_listener', None)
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


POOL = Pool()
atexit.register(POOL.close)
