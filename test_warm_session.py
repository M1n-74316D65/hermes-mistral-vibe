import ast
from itertools import count
import json
import os
from pathlib import Path
from queue import Queue
import select
import selectors
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import warm_session
from warm_session import Pool, Worker as WireWorker


class Worker:
    def __init__(self):
        self.session = None
        self.closed = False
        self.requests = []
        self.proc = SimpleNamespace(poll=lambda: 1 if self.closed else None)
        self.owner = SimpleNamespace(_acp_cwd='/test')

    def request(self, method, params, *, deadline):
        self.requests.append((method, deadline))
        return {'sessionId': 'test'} if method == 'session/new' else {}

    def close(self):
        self.closed = True

    abort = close


class WireWatchdogTest(unittest.TestCase):
    def worker(self):
        worker = WireWorker.__new__(WireWorker)
        worker.ids = count(1)
        worker._write = lambda data, deadline: None
        worker.inbox = Queue()
        return worker

    def test_silent_inference_ends_before_outer_deadline(self):
        with self.assertRaisesRegex(TimeoutError, 'no completion progress'):
            self.worker().request('_hermes/v1/complete', {'sessionId': 'test'},
                                  deadline=monotonic() + 1, stall_seconds=.015)

    def test_thought_renews_window_without_leaking_to_visible_text(self):
        worker = self.worker()
        worker.inbox.put(json.dumps({'method': 'session/update', 'params': {'sessionId': 'test',
            'update': {'sessionUpdate': 'agent_thought_chunk', 'content': {'text': 'internal'}}}}))
        worker.inbox.put(json.dumps({'id': 1, 'result': {'done': True}}))
        text = []
        with patch('warm_session.monotonic', side_effect=[0, .8, .9, 1.2]):
            result = worker.request('_hermes/v1/complete', {'sessionId': 'test'},
                                    deadline=5, stall_seconds=1, text_parts=text)
        self.assertEqual(result, {'done': True})
        self.assertEqual(text, [])

    def test_thought_forwards_to_thought_parts_but_keepalive_does_not(self):
        worker = self.worker()
        worker.inbox.put(json.dumps({'method': 'session/update', 'params': {'sessionId': 'test',
            'update': {'sessionUpdate': 'agent_thought_chunk', 'content': {'text': 'real thought'}}}}))
        worker.inbox.put(json.dumps({'method': 'session/update', 'params': {'sessionId': 'test',
            'update': {'sessionUpdate': 'agent_thought_chunk', 'content': {'text': 'inference in progress'},
                       '_meta': {'hermes_keepalive': True}}}}))
        worker.inbox.put(json.dumps({'id': 1, 'result': {'done': True}}))
        text = []
        thoughts = []
        with patch('warm_session.monotonic', side_effect=[0, .8, .9, 1.2, 1.3, 2.1]):
            result = worker.request('_hermes/v1/complete', {'sessionId': 'test'},
                                    deadline=5, stall_seconds=1, text_parts=text, thought_parts=thoughts)
        self.assertEqual(result, {'done': True})
        self.assertEqual(text, [])
        self.assertEqual(thoughts, ['real thought'])

    def test_on_notification_fires_for_empty_meta_update_and_renews_only_when_true(self):
        worker = self.worker()
        meta_update = {'sessionUpdate': 'agent_message_chunk', 'content': {'text': ''},
                       '_meta': {'hermes_tts_chunk': 'YWJj'}}
        stt_update = {'sessionUpdate': 'agent_message_chunk', 'content': {'text': ''},
                      '_meta': {'hermes_stt_delta': 'hi'}}
        wrong_update = {'sessionUpdate': 'agent_message_chunk', 'content': {'text': ''},
                        '_meta': {'hermes_tts_chunk': 'wrong'}}
        worker.inbox.put(json.dumps({'method': 'session/update', 'params': {
            'sessionId': 'other', 'update': wrong_update}}))
        worker.inbox.put(json.dumps({'method': 'session/update', 'params': {
            'sessionId': 'test', 'update': meta_update}}))
        worker.inbox.put(json.dumps({'method': 'session/update', 'params': {
            'sessionId': 'test', 'update': stt_update}}))
        worker.inbox.put(json.dumps({'id': 1, 'result': {'done': True}}))
        seen = []

        def callback(update):
            seen.append(update)
            return 'hermes_tts_chunk' in (update.get('_meta') or {})

        # t=0 start -> progress_deadline=1.0; t=0.8 wrong session (ignored);
        # t=0.9 meta_update returns True -> progress_deadline=1.9;
        # t=1.5 stt_update returns False -> progress_deadline stays 1.9;
        # t=1.7 result arrives before 1.9.
        with patch('warm_session.monotonic', side_effect=[0, .8, .85, .9, 1.5, 1.7]):
            result = worker.request('_hermes/v1/tts', {'sessionId': 'test'},
                                    deadline=5, stall_seconds=1, on_notification=callback)
        self.assertEqual(result, {'done': True})
        self.assertEqual(seen, [meta_update, stt_update])

    def test_on_notification_returning_false_does_not_renew_stall_deadline(self):
        worker = self.worker()
        worker.inbox.put(json.dumps({'method': 'session/update', 'params': {
            'sessionId': 'test', 'update': {'sessionUpdate': 'agent_message_chunk',
                                            'content': {'text': ''}, '_meta': {'noop': True}}}}))
        seen = []
        with self.assertRaisesRegex(TimeoutError, 'no completion progress'):
            worker.request('_hermes/v1/tts', {'sessionId': 'test'},
                           deadline=monotonic() + 2.0, stall_seconds=0.02,
                           on_notification=lambda u: (seen.append(u), False)[1])
        self.assertEqual(len(seen), 1)



class PoolTest(unittest.TestCase):
    def setUp(self):
        self.pool = Pool(limit=2)
        self.addCleanup(self.pool.close)

    def test_warm_process_gets_fresh_session_each_lease(self):
        with self.pool.lease(('profile', 'model'), Worker, monotonic() + 1, None) as cold:
            self.assertEqual([m for m, _ in cold.requests], ['initialize', 'session/new'])
        with self.pool.lease(('profile', 'model'), Worker, monotonic() + 2, None) as warm:
            self.assertIs(warm, cold)
            # Same process (no respawn), initialized once, with a clean session
            # so no conversation state carries over and the prompt prefix stays cacheable.
            self.assertEqual([m for m, _ in warm.requests],
                             ['initialize', 'session/new', 'session/close', 'session/new'])

    def test_reused_worker_dying_on_session_new_recovers_with_cold_worker(self):
        for exc in (RuntimeError('pipe closed'), TimeoutError('timed out'), OSError('broken pipe')):
            with self.subTest(exc=type(exc).__name__):
                pool = Pool(limit=2)
                self.addCleanup(pool.close)
                stale = Worker()
                fresh = Worker()
                created = iter([stale, fresh])
                create_calls = 0

                def create():
                    nonlocal create_calls
                    create_calls += 1
                    return next(created)

                with pool.lease(('profile', 'model'), create, monotonic() + 1, None) as first:
                    self.assertIs(first, stale)
                    self.assertEqual(first.leases, 1)

                orig_request = stale.request

                def fail_session_new(method, params, *, deadline):
                    if method == 'session/new':
                        stale.requests.append((method, deadline))
                        raise exc
                    return orig_request(method, params, deadline=deadline)

                stale.request = fail_session_new
                with pool.lease(('profile', 'model'), create, monotonic() + 2, None) as second:
                    self.assertIs(second, fresh)
                    self.assertEqual(second.leases, 1)
                self.assertEqual(create_calls, 2)
                self.assertTrue(stale.closed)
                self.assertFalse(fresh.closed)
                self.assertEqual([m for m, _ in stale.requests],
                                 ['initialize', 'session/new', 'session/close', 'session/new'])
                self.assertEqual([m for m, _ in fresh.requests],
                                 ['initialize', 'session/new', 'session/close'])
                self.assertIs(pool.idle[('profile', 'model')], fresh)

    def test_cold_worker_failing_on_session_new_is_not_retried(self):
        created = []

        def create():
            w = Worker()
            orig_request = w.request

            def fail_session_new(method, params, *, deadline):
                if method == 'session/new':
                    w.requests.append((method, deadline))
                    raise RuntimeError('session/new failed')
                return orig_request(method, params, deadline=deadline)

            w.request = fail_session_new
            created.append(w)
            return w

        with self.assertRaisesRegex(RuntimeError, 'session/new failed'):
            with self.pool.lease(('profile', 'model'), create, monotonic() + 1, None):
                self.fail('should not yield a failed cold worker')
        self.assertEqual(len(created), 1)
        self.assertTrue(created[0].closed)
        self.assertNotIn(('profile', 'model'), self.pool.idle)

    def test_reused_worker_recovery_respects_closed_stream(self):
        class Stream:
            def __init__(self, *, close_on_detach=False, close_on_second_attach=False):
                self.close_on_detach = close_on_detach
                self.close_on_second_attach = close_on_second_attach
                self.attaches = 0
                self.detaches = 0
                self._closed = False

            def attach(self, cancel):
                self.attaches += 1
                if self.close_on_second_attach and self.attaches == 2:
                    self._closed = True
                    cancel()

            def detach(self):
                self.detaches += 1
                if self.close_on_detach:
                    self._closed = True
                    return False
                return not self._closed

        for mode in ('close_on_detach', 'close_on_second_attach'):
            with self.subTest(mode=mode):
                pool = Pool(limit=2)
                self.addCleanup(pool.close)
                stale = Worker()
                fresh = Worker()
                created = []

                def create():
                    w = stale if not created else fresh
                    created.append(w)
                    return w

                with pool.lease('k', create, monotonic() + 1, None):
                    pass

                def fail_session_new(method, params, *, deadline):
                    stale.requests.append((method, deadline))
                    raise RuntimeError('stale dead')

                stale.request = fail_session_new
                stream = Stream(**{mode: True})
                with self.assertRaisesRegex(RuntimeError, 'stale dead'):
                    with pool.lease('k', create, monotonic() + 2, stream):
                        self.fail('should not yield when stream is closed')
                self.assertTrue(stale.closed)
                self.assertNotIn('k', pool.idle)
                if mode == 'close_on_detach':
                    self.assertEqual(len(created), 1)
                    self.assertEqual(stream.detaches, 1)
                else:
                    self.assertEqual(len(created), 2)
                    self.assertTrue(fresh.closed)
                    self.assertEqual(fresh.requests, [])

    def test_cold_replacement_crash_is_not_masked_by_stale_error(self):
        class OpenStream:
            def __init__(self):
                self._closed = False

            def attach(self, cancel):
                pass

            def detach(self):
                return True

        pool = Pool(limit=2)
        self.addCleanup(pool.close)
        stale = Worker()
        fresh = Worker()
        fresh.proc = SimpleNamespace(poll=lambda: 1)
        created = []

        def create():
            w = stale if not created else fresh
            created.append(w)
            return w

        with pool.lease('k', create, monotonic() + 1, None):
            pass

        def fail_stale(method, params, *, deadline):
            stale.requests.append((method, deadline))
            raise TimeoutError('stale timed out')

        def fail_fresh(method, params, *, deadline):
            fresh.requests.append((method, deadline))
            raise RuntimeError('replacement exited 1')

        stale.request = fail_stale
        fresh.request = fail_fresh

        with self.assertRaisesRegex(RuntimeError, 'replacement exited 1'):
            with pool.lease('k', create, monotonic() + 2, OpenStream()):
                self.fail('should not yield crashed replacement')
        self.assertEqual(len(created), 2)
        self.assertTrue(stale.closed)
        self.assertTrue(fresh.closed)
        self.assertEqual([m for m, _ in fresh.requests], ['initialize'])
        self.assertNotIn('k', pool.idle)

    def test_idle_expiration_closes_only_the_current_idle_worker(self):
        self.assertEqual(self.pool.idle_seconds, 3600)
        with self.pool.lease('key', Worker, monotonic() + 1, None) as worker:
            pass
        original_timer = worker.idle_timer
        with self.pool.lease('key', Worker, monotonic() + 1, None) as reused:
            self.assertIs(reused, worker)
        self.pool._expire('key', worker, original_timer)
        self.assertFalse(worker.closed)
        worker.idle_timer.cancel()
        self.pool._expire('key', worker, worker.idle_timer)
        self.assertTrue(worker.closed)
        with self.pool.lease('key', Worker, monotonic() + 1, None) as replacement:
            self.assertIsNot(replacement, worker)

    def test_exclusive_and_profile_keyed(self):
        with self.pool.lease(('a', 'model'), Worker, monotonic() + 1, None) as a:
            with self.pool.lease(('a', 'model'), Worker, monotonic() + 1, None) as b:
                self.assertIsNot(a, b)
                with self.assertRaises(TimeoutError):
                    with self.pool.lease(('b', 'model'), Worker, monotonic() + .01, None):
                        self.fail('pool limit exceeded')
        with self.pool.lease(('b', 'model'), Worker, monotonic() + 1, None) as c:
            self.assertNotIn(c, (a, b))

    def test_failed_or_cancelled_lease_is_not_reused(self):
        failed = Worker()
        with self.assertRaisesRegex(RuntimeError, 'broken'):
            with self.pool.lease('test', lambda: failed, monotonic() + 1, None):
                raise RuntimeError('broken')
        self.assertTrue(failed.closed)
        class ClosedSink:
            def attach(self, cancel):
                cancel()
            def detach(self):
                return False
        with self.pool.lease('test', Worker, monotonic() + 1, ClosedSink()) as cancelled:
            self.assertIsNot(cancelled, failed)
        self.assertTrue(cancelled.closed)
        self.assertNotIn('test', self.pool.idle)


class WorkerHardeningTest(unittest.TestCase):
    def test_no_select_import_and_uses_default_selector(self):
        src = (Path(__file__).resolve().parent / 'warm_session.py').read_text(encoding='utf-8')
        tree = ast.parse(src)
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module.split('.')[0])
        self.assertNotIn('select', imported)
        self.assertIn('selectors', imported)
        rfd, wfd = os.pipe()
        self.addCleanup(os.close, rfd)
        self.addCleanup(os.close, wfd)
        os.set_blocking(wfd, False)
        worker = WireWorker.__new__(WireWorker)
        worker.fd = wfd
        with patch.object(select, 'select', side_effect=ValueError('fd out of range')):
            self.assertFalse(warm_session._wait_fd(wfd, selectors.EVENT_WRITE, 0))
            self.assertTrue(warm_session._wait_fd(wfd, selectors.EVENT_WRITE, 1.0))
            worker._write({'ping': True}, monotonic() + 2.0)
        self.assertEqual(json.loads(os.read(rfd, 1024).decode('utf-8')), {'ping': True})

    def test_worker_closes_proc_if_set_blocking_raises(self):
        class Pipe:
            def __init__(self, fd):
                self._fd = fd
                self.closed = False

            def fileno(self):
                return self._fd

            def close(self):
                self.closed = True

        proc = SimpleNamespace(stdin=Pipe(42), stdout=Pipe(43), stderr=Pipe(44))
        released = []
        owner = SimpleNamespace(_spawn=lambda: proc, _release_process=released.append)
        with patch('warm_session.os.set_blocking', side_effect=OSError('set_blocking failed')):
            with self.assertRaises(OSError):
                WireWorker(owner)
        self.assertEqual(released, [proc])
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)

    def test_worker_request_ignores_bool_true_id(self):
        worker = WireWorker.__new__(WireWorker)
        worker.ids = count(1)
        worker._write = lambda data, deadline: None
        worker.inbox = Queue()
        worker.inbox.put(json.dumps({'jsonrpc': '2.0', 'id': True, 'result': {'wrong': True}}))
        worker.inbox.put(json.dumps({'jsonrpc': '2.0', 'id': 1, 'result': {'right': True}}))
        result = worker.request('initialize', {}, deadline=monotonic() + 5)
        self.assertEqual(result, {'right': True})

    def test_notification_listener_edge_cases(self):
        from threading import Lock

        worker = WireWorker.__new__(WireWorker)
        worker.inbox = Queue()
        worker.answered = False
        worker._note_lock = Lock()
        worker._note_listener = None
        seen = []

        def callback(update):
            seen.append(update)
            if update.get('boom'):
                raise RuntimeError('ignored')

        worker.set_notification_listener('sess-1', callback)
        non_json = 'not json banner'
        wrong_sid = json.dumps({'jsonrpc': '2.0', 'method': 'session/update',
                                'params': {'sessionId': 'sess-2', 'update': {'k': 1}}})
        with_id = json.dumps({'jsonrpc': '2.0', 'id': 7, 'method': 'session/update',
                              'params': {'sessionId': 'sess-1', 'update': {'k': 2}}})
        matching = json.dumps({'jsonrpc': '2.0', 'method': 'session/update',
                               'params': {'sessionId': 'sess-1', 'update': {'boom': True}}})
        response = json.dumps({'jsonrpc': '2.0', 'id': 1, 'result': {'ok': True}})
        for line in (non_json, wrong_sid, with_id, matching, response):
            worker._on_stdout_line(line)

        self.assertEqual(seen, [{'boom': True}])
        self.assertTrue(worker.answered)
        queued = []
        while not worker.inbox.empty():
            queued.append(worker.inbox.get_nowait())
        self.assertEqual(queued, [non_json, wrong_sid, with_id, response])

        worker.set_notification_listener(None, None)
        worker._on_stdout_line(matching)
        self.assertEqual(len(seen), 1)
        self.assertEqual(worker.inbox.get_nowait(), matching)

    def test_pool_lease_clears_notification_listener_on_exit(self):
        pool = Pool()
        self.addCleanup(pool.close)
        worker = Worker()
        cleared = []
        worker.set_notification_listener = lambda sid, cb: cleared.append((sid, cb))
        with pool.lease(('k',), lambda: worker, monotonic() + 5, None):
            worker.set_notification_listener('s1', lambda u: None)
        self.assertEqual(cleared[-1], (None, None))
        self.assertEqual(len(pool.idle), 1)
