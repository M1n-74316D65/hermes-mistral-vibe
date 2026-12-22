"""r8: close each warm session at the end of a good lease, recycle a warm process after max_leases (brief criteria
1 to 5, tests L1 to L5 and the lifecycle cases around them)."""
import hashlib
import inspect
import json
import threading
import unittest
from collections import deque
from itertools import count
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import warm_session
from warm_session import Pool, VibeBackendError, VibeConnectionError, Worker as WireWorker

ROOT = Path(__file__).resolve().parent
KEY = ('profile', 'model')
READY = 'Vibe ACP worker %s; ready in %.3fs (host pid=%d)'
NON_JSON = 'Ignored non-JSON output from Vibe ACP (%d chars)'
OLD_SENTENCE = ('Each turn gets a fresh ACP session on a warm process, so no conversation state carries between turns '
                'and the prompt prefix stays byte-identical for server-side caching.')
NEW_SENTENCES = ('Each turn gets a fresh ACP session on a warm process, and the session is closed at the end of the '
                 'turn, so no conversation state carries between turns and the prompt prefix stays byte-identical for '
                 'server-side caching. A warm process is replaced after 500 turns.')
# sha256 of the `## Security, privacy and compatibility` section (heading to the line before the next `## `, joined
# by "\n") once the sentence above is changed, and of its third bullet before the change (86865f8).
SECTION_AFTER = '98f23b4cb979a5b14526555090918977b07b57e1fecfbfeda377472094fd1fd1'
THIRD_BEFORE = '8bf2d3f20a088086979efe8c8f2afbd10124257e1b3abc2168fbc950ac5112b2'


class Stop(BaseException):
    """An interruption that no code may swallow (like KeyboardInterrupt)."""


class Worker:
    """The fake of test_warm_session.py, plus recorded params, numbered sessions and a scripted session/close."""

    def __init__(self):
        self.session = None
        self.closed = False
        self.requests = []
        self.params = []
        self.session_ids = None
        self.close_error = None
        self.on_close = None
        self.dies_on_close = False
        self.proc = SimpleNamespace(poll=lambda: 1 if self.closed else None)
        self.owner = SimpleNamespace(_acp_cwd='/test')

    def request(self, method, params, *, deadline):
        self.requests.append((method, deadline))
        self.params.append((method, params))
        if method == 'session/new':
            return {'sessionId': 'test' if self.session_ids is None else next(self.session_ids)}
        if method == 'session/close':
            if self.on_close is not None:
                self.on_close(self)
            if self.dies_on_close:
                self.closed = True
            if self.close_error is not None:
                raise self.close_error
        return {}

    def close(self):
        self.closed = True

    abort = close


class ClosedSink:
    """The cancelled stream of test_warm_session.py: the lease is cancelled as soon as it attaches."""

    def attach(self, cancel):
        cancel()

    def detach(self):
        return False


class RecordingStream:
    """A live stream that records attach and detach in a shared event list."""

    def __init__(self, events, *, open_at_detach=True):
        self.events = events
        self.open_at_detach = open_at_detach

    def attach(self, cancel):
        self.events.append(('attach', getattr(cancel.__self__, 'leases', None)))

    def detach(self):
        self.events.append(('detach', None))
        return self.open_at_detach


class Clock:
    """A patched warm_session.monotonic: returns `now`, which the test moves by hand."""

    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


class Owner:
    """What the real Worker needs from its owner, without a process."""

    label = 'Mistral Vibe ACP'
    _acp_cwd = '/test'

    def __init__(self):
        self.released = []

    def early_exit_error(self, text):
        return None

    def _request_error(self, method, err):
        return f'{self.label} {method} failed: {err.get("message")}'

    def _release_process(self, proc):
        self.released.append(proc)


class WireFake(WireWorker):
    """The real Worker.request, _error, _failed and close over a scripted wire: no process, no thread.

    `close_lines(request_id)` returns the lines Vibe sends after the session/close request: str lines, or
    warm_session._EOF for a process that ends. `clock` (a Clock) jumps to `jump_to` when session/close is written.
    """

    def __init__(self, close_lines, clock=None, jump_to=None):
        self.owner = Owner()
        self.ids = count(1)
        self.inbox = Queue()
        self.stderr = deque(maxlen=16)
        self.errors = SimpleNamespace(join=self._joined)
        self.session = None
        self.idle_timer = None
        self.exit_code = None
        self.stdin_closed = False
        self.proc = SimpleNamespace(poll=self._poll, stdin=SimpleNamespace(close=self._close_stdin))
        self.written = []
        self.close_lines = close_lines
        self.clock = clock
        self.jump_to = jump_to

    def _joined(self, timeout=None):
        return None

    def _poll(self):
        return self.exit_code

    def _close_stdin(self):
        self.stdin_closed = True

    def _write(self, data, deadline):
        self.written.append(data)
        method = data.get('method')
        if method == 'initialize':
            self.inbox.put(json.dumps({'jsonrpc': '2.0', 'id': data['id'], 'result': {'protocolVersion': 1}}))
        elif method == 'session/new':
            self.inbox.put(json.dumps({'jsonrpc': '2.0', 'id': data['id'], 'result': {'sessionId': 'wire-1'}}))
        elif method == 'session/close':
            if self.clock is not None:
                self.clock.now = self.jump_to
            for line in self.close_lines(data['id']):
                if line is warm_session._EOF:
                    self.exit_code = 1
                self.inbox.put(line)


def answer(request_id, **body):
    return json.dumps({'jsonrpc': '2.0', 'id': request_id, **body})


class LifecycleCase(unittest.TestCase):
    """Helpers only, no tests."""

    def pool(self, **options):
        pool = Pool(**options)
        self.addCleanup(pool.close)
        return pool

    def methods(self, worker):
        return [method for method, _ in worker.requests]

    def close_params(self, worker):
        return [params for method, params in worker.params if method == 'session/close']

    def run_lease(self, pool, worker, key=KEY, stream=None, body=None):
        """One lease on `worker` (created if the pool has none for `key`); return what the body returned."""
        with pool.lease(key, lambda: worker, warm_session.monotonic() + 60, stream) as leased:
            return body(leased) if body is not None else leased

    def assert_slots_free(self, pool, limit):
        """Every slot of the pool's semaphore can be taken at once (none leaked), then they are given back."""
        taken = [pool.active.acquire(blocking=False) for _ in range(limit)]
        for ok in taken:
            if ok:
                pool.active.release()
        self.assertEqual(taken, [True] * limit)


class SessionCloseTest(LifecycleCase):
    """L1 to L3 and the close path (criteria 3 and 4)."""

    def test_good_lease_closes_its_session(self):
        pool = self.pool(limit=2)
        worker = Worker()
        clock = Clock(1000.0)

        def body(leased):
            clock.now = 1234.0
            return 'answer'

        with patch('warm_session.monotonic', clock):
            with pool.lease(KEY, lambda: worker, 1001.0, None) as leased:
                self.assertIs(leased, worker)
                self.assertEqual(worker.session, {'sessionId': 'test'})
                result = body(leased)
        self.assertEqual(result, 'answer')
        self.assertEqual(self.methods(worker), ['initialize', 'session/new', 'session/close'])
        self.assertEqual(self.close_params(worker), [{'sessionId': 'test'}])
        self.assertEqual(worker.requests[2], ('session/close', 1239.0))
        self.assertIsNone(worker.session)
        self.assertFalse(worker.closed)
        self.assertIs(pool.idle[KEY], worker)
        self.assertEqual(list(pool.idle), [KEY])

    def test_each_lease_closes_its_own_session(self):
        pool = self.pool(limit=2)
        worker = Worker()
        worker.session_ids = iter(['s1', 's2', 's3'])
        seen = []
        for _ in range(3):
            self.assertIs(self.run_lease(pool, worker, body=lambda leased: seen.append(dict(leased.session))), None)
        self.assertEqual(seen, [{'sessionId': 's1'}, {'sessionId': 's2'}, {'sessionId': 's3'}])
        self.assertEqual(self.close_params(worker), [{'sessionId': 's1'}, {'sessionId': 's2'}, {'sessionId': 's3'}])
        self.assertEqual(self.methods(worker), ['initialize'] + ['session/new', 'session/close'] * 3)
        self.assertIs(pool.idle[KEY], worker)

    def test_close_uses_the_session_id_of_the_lease(self):
        pool = self.pool(limit=2)
        worker = Worker()

        def body(leased):
            # Another answer replaces the session object during the lease: the close still names the lease's session.
            leased.session = {'sessionId': 'other'}
            return 'answer'

        self.assertEqual(self.run_lease(pool, worker, body=body), 'answer')
        self.assertEqual(self.close_params(worker), [{'sessionId': 'test'}])
        self.assertIsNone(worker.session)

    def test_close_happens_after_the_stream_is_detached(self):
        pool = self.pool(limit=2)
        worker = Worker()
        events = []
        worker.on_close = lambda leased: events.append(('close', None))
        self.run_lease(pool, worker, stream=RecordingStream(events))
        self.assertEqual(events, [('attach', 1), ('detach', None), ('close', None)])
        self.assertIs(pool.idle[KEY], worker)

    def test_failed_close_ends_the_worker(self):
        cases = [RuntimeError('close failed'), TimeoutError('Timed out waiting for Vibe ACP session/close'),
                 OSError('pipe'), BrokenPipeError('pipe'), ConnectionResetError('reset'),
                 VibeBackendError('Mistral Vibe ACP session/close failed: HTTP 500', 500, {'error': {}}),
                 VibeConnectionError('Mistral Vibe ACP session/close failed: network failure')]
        for error in cases:
            with self.subTest(error=type(error).__name__):
                pool = self.pool(limit=2)
                failed = Worker()
                failed.close_error = error
                self.assertEqual(self.run_lease(pool, failed, body=lambda leased: 'answer'), 'answer')
                self.assertEqual(self.methods(failed), ['initialize', 'session/new', 'session/close'])
                self.assertTrue(failed.closed)
                self.assertNotIn(KEY, pool.idle)
                created = []

                def create():
                    created.append(Worker())
                    return created[-1]

                with pool.lease(KEY, create, warm_session.monotonic() + 60, None) as fresh:
                    self.assertIsNot(fresh, failed)
                self.assertEqual(len(created), 1)
                self.assertIs(pool.idle[KEY], fresh)
                self.assert_slots_free(pool, 2)

    def test_failed_closes_never_leak_a_slot(self):
        pool = self.pool(limit=2)
        workers = []
        for error in (RuntimeError('a'), TimeoutError('b'), OSError('c'), RuntimeError('d'), TimeoutError('e')):
            worker = Worker()
            worker.close_error = error
            workers.append(worker)
            # A deadline already reached: the slot is taken without waiting, or the lease fails at once.
            with pool.lease(KEY, lambda: worker, warm_session.monotonic(), None):
                pass
        self.assertEqual([worker.closed for worker in workers], [True] * 5)
        self.assertEqual(len(pool.idle), 0)
        self.assert_slots_free(pool, 2)

    def test_close_on_a_process_that_ends_during_the_call(self):
        pool = self.pool(limit=2)
        worker = Worker()
        worker.dies_on_close = True
        self.assertEqual(self.run_lease(pool, worker, body=lambda leased: 'answer'), 'answer')
        self.assertEqual(self.methods(worker), ['initialize', 'session/new', 'session/close'])
        self.assertNotIn(KEY, pool.idle)
        self.assert_slots_free(pool, 2)

    def test_interruption_during_close_still_ends_the_worker(self):
        pool = self.pool(limit=2)
        worker = Worker()
        worker.close_error = Stop()
        with self.assertRaises(Stop):
            self.run_lease(pool, worker)
        self.assertTrue(worker.closed)
        self.assertNotIn(KEY, pool.idle)
        self.assert_slots_free(pool, 2)

    def test_bad_lease_sends_no_close(self):
        pool = self.pool(limit=2)
        failed = Worker()
        with self.assertRaisesRegex(RuntimeError, 'broken'):
            with pool.lease('test', lambda: failed, warm_session.monotonic() + 1, None):
                raise RuntimeError('broken')
        self.assertTrue(failed.closed)
        self.assertEqual(self.methods(failed), ['initialize', 'session/new'])
        cancelled = Worker()
        with pool.lease('test', lambda: cancelled, warm_session.monotonic() + 1, ClosedSink()) as leased:
            self.assertIs(leased, cancelled)
        self.assertTrue(cancelled.closed)
        self.assertEqual(self.methods(cancelled), ['initialize', 'session/new'])
        self.assertNotIn('test', pool.idle)
        self.assert_slots_free(pool, 2)

    def test_other_bad_leases_send_no_close(self):
        def no_session(leased):
            leased.session_ids = iter([''])

        def session_new_fails(leased):
            original = leased.request

            def request(method, params, *, deadline):
                if method == 'session/new':
                    leased.requests.append((method, deadline))
                    raise TimeoutError('Timed out waiting for Vibe ACP session/new')
                return original(method, params, deadline=deadline)
            leased.request = request

        cases = {
            'stream closed during the lease': dict(stream=RecordingStream([], open_at_detach=False)),
            'process ended during the lease': dict(body=lambda leased: leased.close()),
            'no session id': dict(setup=no_session, error=RuntimeError),
            'session/new failed': dict(setup=session_new_fails, error=TimeoutError),
            'interrupted lease': dict(body=Stop, error=Stop),
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                pool = self.pool(limit=2)
                worker = Worker()
                if 'setup' in case:
                    case['setup'](worker)

                def body(leased, case=case):
                    if 'body' in case:
                        outcome = case['body'](leased)
                        if isinstance(outcome, BaseException):
                            raise outcome

                if 'error' in case:
                    with self.assertRaises(case['error']):
                        self.run_lease(pool, worker, stream=case.get('stream'), body=body)
                else:
                    self.run_lease(pool, worker, stream=case.get('stream'), body=body)
                self.assertNotIn('session/close', self.methods(worker))
                self.assertTrue(worker.closed)
                self.assertNotIn(KEY, pool.idle)
                self.assert_slots_free(pool, 2)

    def test_worker_is_not_leasable_during_close(self):
        pool = self.pool(limit=2)
        worker = Worker()
        seen = {}

        def during_close(leased):
            seen['idle'] = list(pool.idle)
            seen['lock_free'] = pool.lock.acquire(blocking=False)
            if seen['lock_free']:  # a lease under a held lock would wait forever
                pool.lock.release()
                with pool.lease(KEY, Worker, warm_session.monotonic() + 60, None) as other:
                    seen['other'] = other

        worker.on_close = during_close
        self.run_lease(pool, worker)
        self.assertEqual(seen['idle'], [])
        self.assertTrue(seen['lock_free'])
        self.assertIsNot(seen['other'], worker)
        self.assertEqual(self.methods(seen['other']), ['initialize', 'session/new', 'session/close'])
        # The later stash of the same key replaces the other worker.
        self.assertIs(pool.idle[KEY], worker)
        self.assertTrue(seen['other'].closed)

    def test_close_keeps_the_lease_slot(self):
        pool = self.pool(limit=1)
        worker = Worker()
        seen = []
        worker.on_close = lambda leased: seen.append(pool.active.acquire(blocking=False))
        self.run_lease(pool, worker)
        self.assertEqual(seen, [False])
        self.assert_slots_free(pool, 1)

    def test_pool_close_is_not_blocked_by_a_close(self):
        pool = self.pool(limit=2)
        idle = Worker()
        self.run_lease(pool, idle, key='idle')
        worker = Worker()
        seen = []

        def during_close(leased):
            free = pool.lock.acquire(blocking=False)
            if free:
                pool.lock.release()
                pool.close()
            seen.append((free, idle.closed, leased.closed))

        worker.on_close = during_close
        self.run_lease(pool, worker)
        self.assertEqual(seen, [(True, True, False)])

    def test_nested_leases_close_their_own_sessions(self):
        pool = self.pool(limit=2)
        a, b = Worker(), Worker()
        a.session_ids = iter(['a-1'])
        b.session_ids = iter(['b-1'])
        with pool.lease('a', lambda: a, warm_session.monotonic() + 60, None):
            with pool.lease('b', lambda: b, warm_session.monotonic() + 60, None):
                pass
            self.assertEqual(self.close_params(b), [{'sessionId': 'b-1'}])
            self.assertEqual(self.close_params(a), [])
        self.assertEqual(self.close_params(a), [{'sessionId': 'a-1'}])
        self.assertEqual(self.close_params(b), [{'sessionId': 'b-1'}])
        self.assertEqual((pool.idle['a'], pool.idle['b']), (a, b))

    def test_concurrent_leases_close_their_own_sessions(self):
        pool = self.pool(limit=2)
        barrier = threading.Barrier(2, timeout=10)
        workers = {'a': Worker(), 'b': Worker()}
        errors = []
        for name, worker in workers.items():
            worker.session_ids = iter([name + '-1'])
            worker.on_close = lambda leased: barrier.wait()

        def run(name):
            try:
                with pool.lease(name, lambda: workers[name], warm_session.monotonic() + 60, None):
                    pass
            except BaseException as exc:  # reported below
                errors.append(exc)

        threads = [threading.Thread(target=run, args=(name,)) for name in workers]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual([thread.is_alive() for thread in threads], [False, False])
        self.assertEqual(errors, [])
        for name, worker in workers.items():
            self.assertEqual(self.close_params(worker), [{'sessionId': name + '-1'}])
            self.assertIs(pool.idle[name], worker)
        self.assert_slots_free(pool, 2)

    def test_nothing_new_is_logged(self):
        for error in (None, RuntimeError('a'), TimeoutError('b'), OSError('c')):
            with self.subTest(error=error):
                pool = self.pool(limit=2, max_leases=2)
                worker = Worker()
                worker.close_error = error
                with self.assertLogs(level='DEBUG') as logs:
                    self.run_lease(pool, worker)
                    if error is None:
                        self.run_lease(pool, worker)
                expected = 1 if error is not None else 2
                self.assertEqual([record.msg for record in logs.records], [READY] * expected)
                self.assertTrue(worker.closed)


class WireCloseTest(LifecycleCase):
    """session/close goes through the real Worker.request: tolerant reading (r1) and error classes (r5)."""

    def lease_on_wire(self, worker, pool=None):
        pool = pool or self.pool(limit=2)
        with self.assertLogs(level='DEBUG') as logs:
            result = self.run_lease(pool, worker, body=lambda leased: 'answer')
        self.assertEqual(result, 'answer')
        return pool, [(record.levelname, record.msg) for record in logs.records]

    def close_request(self, worker):
        requests = [data for data in worker.written if data.get('method') == 'session/close']
        self.assertEqual(len(requests), 1)
        return requests[0]

    def test_late_lines_and_notifications_during_close(self):
        def lines(request_id):
            update = {'jsonrpc': '2.0', 'method': 'session/update', 'params': {'sessionId': 'wire-1', 'update': {
                'sessionUpdate': 'agent_message_chunk', 'content': {'type': 'text', 'text': 'late'}}}}
            ask = {'jsonrpc': '2.0', 'id': 'srv-1', 'method': 'fs/read_text_file', 'params': {'path': '/etc/hosts'}}
            return ['not json', '[1]', answer(1, result={'late': True}), json.dumps(update), json.dumps(ask),
                    answer(request_id, result={})]

        worker = WireFake(lines)
        pool, records = self.lease_on_wire(worker)
        self.assertEqual(records, [('INFO', READY), ('WARNING', NON_JSON)])
        request = self.close_request(worker)
        self.assertEqual(request, {'jsonrpc': '2.0', 'id': 3, 'method': 'session/close',
                                   'params': {'sessionId': 'wire-1'}})
        self.assertEqual(worker.written[-1], {'jsonrpc': '2.0', 'id': 'srv-1', 'error': {
            'code': -32601, 'message': 'Only Hermes may execute tools or access files'}})
        self.assertIsNone(worker.session)
        self.assertIs(pool.idle[KEY], worker)
        self.assertFalse(worker.stdin_closed)
        self.assertEqual(worker.owner.released, [])

    def test_close_errors_end_the_worker(self):
        not_found = {'code': -32602, 'message': 'Session not found: wire-1', 'data': {'session_id': 'wire-1'}}
        backend = {'code': -32603, 'message': 'Internal error', 'data': {'details': 'x', 'backend': {
            'status': 500, 'message': 'boom', 'type': 'server_error', 'code': '1000'}}}
        network = {'code': -32603, 'message': 'Internal error', 'data': {'details': 'x', 'backend': {
            'status': None, 'message': 'peer closed connection'}}}
        timeout = {'code': -32602, 'message': 'Timed out', 'data': {'timeout': 'total', 'seconds': 5.0}}
        cases = {
            'session not found': lambda request_id: [answer(request_id, error=not_found)],
            'backend status': lambda request_id: [answer(request_id, error=backend)],
            'network failure': lambda request_id: [answer(request_id, error=network)],
            'vibe timeout': lambda request_id: [answer(request_id, error=timeout)],
            'process ended': lambda request_id: ['partial', warm_session._EOF],
        }
        for name, lines in cases.items():
            with self.subTest(case=name):
                worker = WireFake(lines)
                pool, records = self.lease_on_wire(worker)
                expected = [('INFO', READY)] + ([('WARNING', NON_JSON)] if name == 'process ended' else [])
                self.assertEqual(records, expected)
                self.assertEqual(self.close_request(worker)['params'], {'sessionId': 'wire-1'})
                self.assertNotIn(KEY, pool.idle)
                self.assertTrue(worker.stdin_closed)
                self.assertEqual(worker.owner.released, [worker.proc])
                self.assert_slots_free(pool, 2)

    def test_silent_close_times_out_after_close_seconds(self):
        clock = Clock(500.0)
        worker = WireFake(lambda request_id: [], clock=clock, jump_to=505.0)
        pool = self.pool(limit=2)
        with patch('warm_session.monotonic', clock):
            with self.assertLogs(level='DEBUG') as logs:
                with pool.lease(KEY, lambda: worker, 501.0, None):
                    clock.now = 500.0
        self.assertEqual([record.msg for record in logs.records], [READY])
        self.assertNotIn(KEY, pool.idle)
        self.assertTrue(worker.stdin_closed)
        self.assert_slots_free(pool, 2)

    def test_close_waits_up_to_close_seconds(self):
        clock = Clock(500.0)
        worker = WireFake(lambda request_id: [answer(request_id, result={})], clock=clock, jump_to=504.999)
        pool = self.pool(limit=2)
        with patch('warm_session.monotonic', clock):
            with pool.lease(KEY, lambda: worker, 501.0, None):
                clock.now = 500.0
        self.assertIs(pool.idle[KEY], worker)
        self.assertFalse(worker.stdin_closed)


class RecycleTest(LifecycleCase):
    """L4 and L5 (criteria 1, 2 and 4)."""

    def test_recycled_after_max_leases(self):
        pool = self.pool(limit=2, max_leases=3)
        created = []

        def create():
            created.append(Worker())
            return created[-1]

        counts = []
        for _ in range(3):
            with pool.lease(KEY, create, warm_session.monotonic() + 60, None) as worker:
                counts.append(worker.leases)
        first = created[0]
        self.assertEqual(len(created), 1)
        self.assertEqual(counts, [1, 2, 3])
        self.assertTrue(first.closed)
        self.assertNotIn(KEY, pool.idle)
        self.assertEqual(self.methods(first), ['initialize'] + ['session/new', 'session/close'] * 3)
        with pool.lease(KEY, create, warm_session.monotonic() + 60, None) as worker:
            self.assertEqual(worker.leases, 1)
        self.assertEqual(len(created), 2)
        self.assertIsNot(created[1], first)
        self.assertIs(pool.idle[KEY], created[1])

    def test_one_lease_per_process(self):
        pool = self.pool(limit=2, max_leases=1)
        workers = [Worker(), Worker(), Worker()]
        for worker in workers:
            self.run_lease(pool, worker)
            self.assertNotIn(KEY, pool.idle)
        self.assertEqual([worker.leases for worker in workers], [1, 1, 1])
        self.assertEqual([worker.closed for worker in workers], [True, True, True])
        self.assertEqual([self.methods(worker) for worker in workers],
                         [['initialize', 'session/new', 'session/close']] * 3)

    def test_count_read_from_the_worker(self):
        pool = self.pool(limit=2)
        worker = Worker()
        self.assertFalse(hasattr(worker, 'leases'))
        self.run_lease(pool, worker)
        self.assertEqual(worker.leases, 1)
        self.assertIs(pool.idle[KEY], worker)
        worn = Worker()
        worn.leases = 498
        self.run_lease(pool, worn, key='worn')
        self.assertEqual(worn.leases, 499)
        self.assertIs(pool.idle['worn'], worn)
        self.run_lease(pool, worn, key='worn')
        self.assertEqual(worn.leases, 500)
        self.assertTrue(worn.closed)
        self.assertNotIn('worn', pool.idle)
        self.assertEqual(self.methods(worn)[-1], 'session/close')

    def test_count_set_before_the_stream_attaches(self):
        pool = self.pool(limit=2, max_leases=5)
        worker = Worker()
        events = []
        for _ in range(2):
            self.run_lease(pool, worker, stream=RecordingStream(events))
        self.assertEqual([event for event in events if event[0] == 'attach'], [('attach', 1), ('attach', 2)])

    def test_dead_idle_worker_is_replaced_by_a_fresh_count(self):
        pool = self.pool(limit=2, max_leases=3)
        worker = Worker()
        self.run_lease(pool, worker)
        self.run_lease(pool, worker)
        self.assertEqual(worker.leases, 2)
        worker.closed = True  # the idle process ended by itself
        fresh = Worker()
        self.assertIs(self.run_lease(pool, fresh), fresh)
        self.assertEqual(fresh.leases, 1)
        self.assertEqual(worker.leases, 2)
        self.assertIs(pool.idle[KEY], fresh)

    def test_defaults(self):
        self.assertEqual(warm_session.CLOSE_SECONDS, 5.0)
        self.assertIs(type(warm_session.CLOSE_SECONDS), float)
        self.assertEqual(warm_session.MAX_LEASES, 500)
        self.assertIs(type(warm_session.MAX_LEASES), int)
        pool = self.pool()
        self.assertEqual(pool.max_leases, 500)
        self.assertEqual(pool.limit, 4)
        self.assertEqual(pool.idle_seconds, 3600)
        self.assertEqual(self.pool(max_leases=7).max_leases, 7)
        parameters = inspect.signature(Pool.__init__).parameters
        self.assertEqual(list(parameters), ['self', 'limit', 'idle_seconds', 'max_leases'])
        for name, default in (('limit', 4), ('idle_seconds', 3600), ('max_leases', 500)):
            self.assertIs(parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertEqual(parameters[name].default, default)
        self.assertEqual(warm_session.POOL.max_leases, 500)

    def test_readme_lifecycle_sentence(self):
        lines = (ROOT / 'README.md').read_text(encoding='utf-8').splitlines()
        start = lines.index('## Security, privacy and compatibility')
        end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith('## '))
        bullets = [line for line in lines[start + 1:end] if line.startswith('- ')]
        self.assertEqual(len(bullets), 4)
        third = bullets[2]
        self.assertEqual(third.count(NEW_SENTENCES), 1)
        self.assertNotIn(OLD_SENTENCE, third)
        self.assertEqual(hashlib.sha256(third.replace(NEW_SENTENCES, OLD_SENTENCE).encode('utf-8')).hexdigest(),
                         THIRD_BEFORE)
        self.assertEqual(hashlib.sha256('\n'.join(lines[start:end]).encode('utf-8')).hexdigest(), SECTION_AFTER)


if __name__ == '__main__':
    unittest.main()
