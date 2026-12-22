import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import json
from itertools import count
import os
from queue import Queue
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import live_stream
import native_provider
import vibe_native_completion
from warm_session import Worker as WireWorker

ANSWER = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})

MESSAGES = [dict(role="system", content="Hermes system"), dict(role="user", content="Please read it.")]
RESULT = dict(model="fixture", message=dict(tool_calls=[dict(
    id="tool-call", function=dict(name="read_file", arguments='{"path":"fixture"}'),
)]), usage=dict(prompt_tokens=12, completion_tokens=4, cached_tokens=3))


class WarmReadTest(unittest.TestCase):
    def worker(self):
        worker = WireWorker.__new__(WireWorker)
        worker.ids = count(1)
        worker._write = lambda data, deadline: None
        worker.inbox = Queue()
        return worker

    def test_non_json_line_is_skipped(self):
        worker = self.worker()
        worker.inbox.put('Warning: deprecated option')
        worker.inbox.put('[' * 100000)
        worker.inbox.put(ANSWER)
        text_parts = []
        with patch('warm_session.monotonic', return_value=0):
            result = worker.request('_hermes/v1/complete', {'sessionId': 'test'},
                                    deadline=10, text_parts=text_parts)
        self.assertEqual(result, {'ok': True})
        self.assertEqual(text_parts, [])

    def test_non_object_json_is_skipped(self):
        worker = self.worker()
        for line in ('42', '"text"', '[1]', 'null'):
            worker.inbox.put(line)
        worker.inbox.put(ANSWER)
        with patch('warm_session.monotonic', return_value=0):
            with self.assertLogs('agent.vibe_acp', 'WARNING'):
                result = worker.request('_hermes/v1/complete', {'sessionId': 'test'},
                                        deadline=10)
        self.assertEqual(result, {'ok': True})

    def test_skipped_line_logged_once_without_text(self):
        worker = self.worker()
        line1 = 'warning KEYMARK-not-a-real-provider-key a'
        line2 = 'KEYMARK-not-a-real-provider-key bb'
        worker.inbox.put(line1)
        worker.inbox.put(line2)
        worker.inbox.put(ANSWER)
        with patch('warm_session.monotonic', return_value=0):
            with self.assertLogs('agent.vibe_acp', 'WARNING') as cm:
                result = worker.request('_hermes/v1/complete', {'sessionId': 'test'},
                                        deadline=10)
            self.assertEqual(result, {'ok': True})
            self.assertEqual(cm.output, [
                f'WARNING:agent.vibe_acp:Ignored non-JSON output from Vibe ACP ({len(line1)} chars)'])
            for entry in cm.output:
                self.assertNotIn('KEYMARK', entry)
            worker.inbox.put('not json')
            worker.inbox.put(json.dumps({'jsonrpc': '2.0', 'id': 2, 'result': {'ok': 2}}))
            with self.assertLogs('agent.vibe_acp', 'WARNING') as cm:
                result = worker.request('_hermes/v1/complete', {'sessionId': 'test'},
                                        deadline=10)
            self.assertEqual(result, {'ok': 2})
            self.assertEqual(cm.output, [
                'WARNING:agent.vibe_acp:Ignored non-JSON output from Vibe ACP (8 chars)'])

    def test_skipped_line_does_not_renew_progress(self):
        worker = self.worker()
        worker.inbox.put('noise')
        with patch('warm_session.monotonic', side_effect=[0, 0.5, 1.2]):
            with self.assertLogs('agent.vibe_acp', 'WARNING'):
                with self.assertRaises(TimeoutError) as ctx:
                    worker.request('_hermes/v1/complete', {'sessionId': 'test'},
                                   deadline=10, stall_seconds=1)
        self.assertEqual(str(ctx.exception), 'Vibe ACP sent no completion progress for 1s')

    def test_first_window_then_idle_window(self):
        # a) the first window is first_stall_seconds, not stall_seconds.
        worker = self.worker()
        worker.inbox.put(ANSWER)
        with patch('warm_session.monotonic', side_effect=[0, 2.0]):
            result = worker.request('_hermes/v1/complete', {'sessionId': 'test'}, deadline=10,
                                    stall_seconds=1, first_stall_seconds=3)
        self.assertEqual(result, {'ok': True})

        # b) an expired first window is named with its own length.
        worker = self.worker()
        worker.inbox.put(ANSWER)
        with patch('warm_session.monotonic', side_effect=[0, 3.5]):
            with self.assertRaises(TimeoutError) as ctx:
                worker.request('_hermes/v1/complete', {'sessionId': 'test'}, deadline=10,
                               stall_seconds=1, first_stall_seconds=3)
        self.assertEqual(str(ctx.exception), 'Vibe ACP sent no completion progress for 3s')

        # c) after a renewal the window is stall_seconds again.
        worker = self.worker()
        worker.inbox.put(json.dumps({'method': 'session/update', 'params': {'sessionId': 'test',
            'update': {'sessionUpdate': 'agent_message_chunk', 'content': {'text': 'hi'}}}}))
        text_parts = []
        with patch('warm_session.monotonic', side_effect=[0, 2.0, 2.5, 3.6]):
            with self.assertRaises(TimeoutError) as ctx:
                worker.request('_hermes/v1/complete', {'sessionId': 'test'}, deadline=10,
                               stall_seconds=1, first_stall_seconds=3, text_parts=text_parts)
        self.assertEqual(str(ctx.exception), 'Vibe ACP sent no completion progress for 1s')
        self.assertEqual(text_parts, ['hi'])


class TimeoutsTest(unittest.TestCase):
    def warm_fakes(self):
        calls = []

        class FakeWorker:
            def __init__(self, owner):
                self.owner = owner
                self.session = {"sessionId": "s"}

            def request(self, method, params, **kwargs):
                calls.append((method, params, kwargs))
                return RESULT

        @contextmanager
        def lease(key, create, deadline, sink):
            yield create()

        class WarmBase:
            _acp_command = "/x/vibe-acp-local"
            _acp_args = ()
            _acp_cwd = "/test"

            def __init__(self, **kwargs):
                pass

            def _select_requested_model(self, session, request, requested):
                pass

        warm = SimpleNamespace(POOL=SimpleNamespace(lease=lease), Worker=FakeWorker,
                               log_ready=lambda *a: None)
        return warm, WarmBase, calls

    def test_read_timeouts_defaults_and_valid_values(self):
        cases = [
            ({}, {"firstToken": 120.0, "idle": 35.0}),
            ({"MISTRAL_ACP_IDLE_TIMEOUT": "90"}, {"firstToken": 120.0, "idle": 90.0}),
            ({"MISTRAL_ACP_FIRST_TOKEN_TIMEOUT": "50"}, {"firstToken": 50.0, "idle": 35.0}),
            ({"MISTRAL_ACP_FIRST_TOKEN_TIMEOUT": "1", "MISTRAL_ACP_IDLE_TIMEOUT": "3600"},
             {"firstToken": 1.0, "idle": 3600.0}),
            ({"MISTRAL_ACP_FIRST_TOKEN_TIMEOUT": "", "MISTRAL_ACP_IDLE_TIMEOUT": ""},
             {"firstToken": 120.0, "idle": 35.0}),
        ]
        for environ, expected in cases:
            with patch.dict(os.environ, {}):
                os.environ.pop("MISTRAL_ACP_FIRST_TOKEN_TIMEOUT", None)
                os.environ.pop("MISTRAL_ACP_IDLE_TIMEOUT", None)
                with self.assertNoLogs("agent.vibe_acp"):
                    result = native_provider.read_timeouts(environ)
            self.assertEqual(result, expected)
            for value in result.values():
                self.assertIs(type(value), float)

    def test_read_timeouts_rejects_bad_values(self):
        variables = (
            ("MISTRAL_ACP_FIRST_TOKEN_TIMEOUT", "firstToken", 120.0, "120"),
            ("MISTRAL_ACP_IDLE_TIMEOUT", "idle", 35.0, "35"),
        )
        for variable, key, default, shown in variables:
            for value in ["nan", "inf", "-inf", "0", "0.5", "-5", "abc", "3601", "1e309"]:
                with self.subTest(variable=variable, value=value):
                    with patch.dict(os.environ, {}):
                        os.environ.pop("MISTRAL_ACP_FIRST_TOKEN_TIMEOUT", None)
                        os.environ.pop("MISTRAL_ACP_IDLE_TIMEOUT", None)
                        with self.assertLogs("agent.vibe_acp", "WARNING") as cm:
                            result = native_provider.read_timeouts({variable: value})
                    self.assertEqual(result, {"firstToken": 120.0, "idle": 35.0})
                    self.assertEqual(result[key], default)
                    for item in result.values():
                        self.assertIs(type(item), float)
                    self.assertEqual(cm.output, [
                        f"WARNING:agent.vibe_acp:Ignoring invalid {variable}; using {shown}s"])
                    if value == "abc":
                        self.assertNotIn(value, cm.records[0].getMessage())

    def test_payload_carries_timeouts(self):
        calls = []

        class ACPBase:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                if allow_file_requests:
                    raise AssertionError("Native mode must deny ACP filesystem requests")

                def send(method, params, **options):
                    calls.append((method, params))
                    return RESULT

                yield {"sessionId": "session"}, send

            def _select_requested_model(self, session, request, requested):
                self.selected = requested

        cls = native_provider.client_class(ACPBase, ContextVar("t", default=None), live_stream)
        with patch.dict(os.environ, {"MISTRAL_ACP_IDLE_TIMEOUT": "90"}):
            os.environ.pop("MISTRAL_ACP_FIRST_TOKEN_TIMEOUT", None)
            with patch("native_provider.monotonic", return_value=100.0):
                cls()._create_chat_completion(model="fixture", messages=MESSAGES, timeout=60)
                method, payload = calls[0]
                self.assertEqual(method, native_provider.METHOD)
                self.assertEqual(payload["timeouts"],
                                 {"firstToken": 120.0, "idle": 90.0, "total": 58.0})
                for value in payload["timeouts"].values():
                    self.assertIs(type(value), float)
                self.assertEqual(sorted(payload),
                                 ["messages", "model", "sessionId", "stream", "timeouts",
                                  "toolChoice", "tools"])
                cls()._create_chat_completion(model="fixture", messages=MESSAGES, timeout=2)
                self.assertEqual(calls[1][1]["timeouts"],
                                 {"firstToken": 120.0, "idle": 90.0, "total": 1.0})
                for value in calls[1][1]["timeouts"].values():
                    self.assertIs(type(value), float)

    def test_non_stream_warm_request_has_no_stall_window(self):
        warm, WarmBase, calls = self.warm_fakes()
        cls = native_provider.client_class(WarmBase, ContextVar("t", default=None),
                                           live_stream, warm)
        with patch.dict(os.environ, {}):
            os.environ.pop("MISTRAL_ACP_FIRST_TOKEN_TIMEOUT", None)
            os.environ.pop("MISTRAL_ACP_IDLE_TIMEOUT", None)
            with patch("native_provider._pool_home", return_value="home"):
                with patch("native_provider.monotonic", return_value=100.0):
                    cls()._create_chat_completion(messages=MESSAGES, timeout=60, stream=False)
        self.assertEqual(len(calls), 1)
        method, _, kwargs = calls[0]
        self.assertEqual(method, native_provider.METHOD)
        self.assertEqual({k: v for k, v in kwargs.items() if k not in ("text_parts", "thought_parts")},
                         {"deadline": 160.0, "stall_seconds": None, "first_stall_seconds": None})
        self.assertIsNone(kwargs["thought_parts"])
        self.assertIs(type(kwargs["deadline"]), float)
        self.assertFalse(hasattr(native_provider, "STALL_SECONDS"))

    def test_stream_warm_request_windows(self):
        warm, WarmBase, calls = self.warm_fakes()
        cls = native_provider.client_class(WarmBase, ContextVar("t", default=None),
                                           live_stream, warm)
        with patch.dict(os.environ, {"MISTRAL_ACP_FIRST_TOKEN_TIMEOUT": "50",
                                     "MISTRAL_ACP_IDLE_TIMEOUT": "10"}):
            with patch("native_provider._pool_home", return_value="home"):
                with patch("native_provider.monotonic", return_value=100.0):
                    stream = cls()._create_chat_completion(messages=MESSAGES, timeout=60,
                                                           stream=True)
                    list(stream)
        self.assertEqual(len(calls), 1)
        method, params, kwargs = calls[0]
        self.assertEqual(method, native_provider.METHOD)
        self.assertEqual(kwargs["first_stall_seconds"], 55.0)
        self.assertIs(type(kwargs["first_stall_seconds"]), float)
        self.assertEqual(kwargs["stall_seconds"], 15.0)
        self.assertIs(type(kwargs["stall_seconds"]), float)
        self.assertEqual(kwargs["deadline"], 160.0)
        self.assertIs(type(kwargs["deadline"]), float)
        self.assertEqual(params["timeouts"], {"firstToken": 50.0, "idle": 10.0, "total": 58.0})
        for value in params["timeouts"].values():
            self.assertIs(type(value), float)

    def test_resolve_timeouts(self):
        f = vibe_native_completion.resolve_timeouts
        defaults = (120.0, 35.0, 120.0)

        def check(params, expected):
            result = f(params)
            self.assertEqual(result, expected)
            for value in result:
                self.assertIs(type(value), float)

        check({}, defaults)
        check({"timeouts": {"firstToken": 50, "idle": 10, "total": 300}}, (50.0, 10.0, 300.0))
        check({"timeouts": {"idle": True}}, defaults)
        check({"timeouts": "x"}, defaults)
        check({"timeouts": None}, defaults)
        check({"timeouts": {"firstToken": 3600, "idle": 1, "total": 86400}},
              (3600.0, 1.0, 86400.0))
        for timeouts in ({"firstToken": 3601}, {"idle": 0.5}, {"total": 86401}, {"total": 0},
                         {"firstToken": float("nan")}, {"idle": float("inf")}, {"total": "300"},
                         {"firstToken": False}):
            with self.subTest(timeouts=timeouts):
                check({"timeouts": timeouts}, defaults)
        self.assertIs(vibe_native_completion._timeout, asyncio.timeout)


if __name__ == '__main__':
    unittest.main()
