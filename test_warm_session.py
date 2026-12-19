from itertools import count
import json
from queue import Queue
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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


class PoolTest(unittest.TestCase):
    def setUp(self):
        self.pool = Pool(limit=2)
        self.addCleanup(self.pool.close)

    def test_warm_process_gets_fresh_session_each_lease(self):
        with self.pool.lease(('profile', 'model'), Worker, monotonic() + 1, None) as cold:
            self.assertEqual([m for m, _ in cold.requests], ['initialize', 'session/new'])
        with self.pool.lease(('profile', 'model'), Worker, monotonic() + 2, None) as warm:
            self.assertIs(warm, cold)
            # Same process (no respawn), but a clean session so no conversation
            # state carries over and the prompt prefix stays cacheable.
            self.assertEqual([m for m, _ in warm.requests],
                             ['initialize', 'session/new', 'session/close', 'initialize', 'session/new'])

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
