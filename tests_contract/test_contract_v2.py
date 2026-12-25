"""V2 end-to-end contract tests: real vibe-acp-local subprocesses + real Vibe wheel + local fake servers.

Covers:
1. Shared warm worker pool reuse across LLM completion, /usage, voices, streaming TTS, and web search.
2. Forced tool_choice, response_format (json_schema), stop, and parallel_tool_calls wire parity (stream & non-stream).
3. In-app delegated login lifecycle (start -> poll -> save -> status -> disconnect).
4. Realtime WebSocket STT streaming via mistralai.extra.realtime.
5. web_extract SSRF fail-closed behavior with zero loopback requests.
"""
import asyncio
import base64
from http import HTTPStatus
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from time import monotonic
import unittest
from unittest.mock import patch

import fake_mistral
from test_contract_wire import CONFIG, KEY, VibeContractCase

ROOT = Path(__file__).resolve().parent.parent
PING_TOOL = {
    "type": "function",
    "function": {
        "name": "ping",
        "description": "Ping the target.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

_ROOT_MOD_NAME = "mistral_acp_v2_contract_root"
_VOICE_MOD_NAME = "mistral_acp_v2_contract_voice"
_EXTRAS_MOD_NAME = "mistral_acp_v2_contract_extras"

_MODULES = None


def _vibe_tool_prefix():
    return os.environ.get("MISTRAL_ACP_VIBE_TEST_PREFIX") or sys.prefix


def _has_hermes_runtime():
    try:
        importlib.import_module("providers")
        importlib.import_module("agent.acp_client")
        importlib.import_module("agent.account_usage")
        return True
    except ImportError:
        return False


def _find_hermes_runtime():
    for raw in sys.path:
        if not raw:
            continue
        candidate = Path(raw)
        if not (candidate / "agent" / "account_usage.py").is_file():
            continue
        hermes_py = candidate / ".venv" / "bin" / "python"
        if hermes_py.is_file() and os.access(hermes_py, os.X_OK):
            return candidate, hermes_py
    raise RuntimeError("Hermes runtime dependencies not found in current Python and no hermes-agent/.venv located")


def _load_pkg_module(name, path, search_dir):
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[str(search_dir)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _ensure_modules():
    global _MODULES
    if _MODULES is not None:
        return _MODULES
    root_mod = _load_pkg_module(_ROOT_MOD_NAME, ROOT / "__init__.py", ROOT)
    voice_mod = _load_pkg_module(_VOICE_MOD_NAME, ROOT / "voice" / "__init__.py", ROOT / "voice")
    extras_mod = _load_pkg_module(_EXTRAS_MOD_NAME, ROOT / "extras" / "__init__.py", ROOT / "extras")
    _MODULES = (root_mod, voice_mod, extras_mod)
    return _MODULES


class _FakeRealtimeSTTServer:
    """Minimal loopback WebSocket server speaking mistralai's realtime transcription protocol."""

    def __init__(self, expected_chunks=("Hello ", "realtime")):
        self.expected_chunks = list(expected_chunks)
        self.headers = []
        self.paths = []
        self.client_events = []
        self.audio_bytes = bytearray()
        self._ready = threading.Event()
        self._stop_event = None
        self._loop = None
        self._error = None
        self.port = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10.0):
            raise RuntimeError("Fake realtime STT WebSocket server failed to start")
        if self._error is not None:
            raise self._error

    def _run(self):
        asyncio.run(self._serve())

    def _process_request(self, connection, request):
        # Answer non-WebSocket HTTP probes (e.g. managed-config or /v1/models) cleanly with 404.
        upgrade = request.headers.get("Upgrade", "")
        if upgrade.lower() != "websocket":
            return connection.respond(HTTPStatus.NOT_FOUND, "Not Found\n")
        return None

    async def _handler(self, websocket):
        req = websocket.request
        self.paths.append(req.path)
        self.headers.append({k.lower(): v for k, v in req.headers.items()})
        await websocket.send(json.dumps({
            "type": "session.created",
            "session": {
                "request_id": "req-contract-v2",
                "model": "voxtral-mini-transcribe-realtime-2602",
                "audio_format": {"encoding": "pcm_s16le", "sample_rate": 16000},
            },
        }))
        sent = 0
        async for raw in websocket:
            payload = json.loads(raw)
            ev_type = payload.get("type")
            self.client_events.append(ev_type)
            if ev_type == "input_audio.append":
                decoded = base64.b64decode(payload["audio"])
                self.audio_bytes.extend(decoded)
                if sent < len(self.expected_chunks):
                    await websocket.send(json.dumps({
                        "type": "transcription.text.delta",
                        "text": self.expected_chunks[sent],
                    }))
                    sent += 1
            elif ev_type == "input_audio.end":
                while sent < len(self.expected_chunks):
                    await websocket.send(json.dumps({
                        "type": "transcription.text.delta",
                        "text": self.expected_chunks[sent],
                    }))
                    sent += 1
                await websocket.send(json.dumps({
                    "type": "transcription.done",
                    "model": "voxtral-mini-transcribe-realtime-2602",
                    "text": "".join(self.expected_chunks),
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
                    "language": "en",
                }))
                return

    async def _serve(self):
        from websockets.asyncio.server import serve

        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        try:
            async with serve(
                self._handler,
                "127.0.0.1",
                0,
                process_request=self._process_request,
            ) as server:
                self.port = server.sockets[0].getsockname()[1]
                self._ready.set()
                await self._stop_event.wait()
        except Exception as exc:
            self._error = exc
            self._ready.set()

    def stop(self):
        if self._loop is not None and self._stop_event is not None:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        self._thread.join(timeout=5.0)


class ContractV2Test(VibeContractCase):
    def _setup_v2_env(self, *, scenario="text", sign_in=None, sign_in_key=None, with_key=True, base_url=None):
        root_mod, voice_mod, extras_mod = _ensure_modules()
        fake = None
        if base_url is None:
            fake = fake_mistral.FakeMistral(scenario, sign_in=sign_in, sign_in_key=sign_in_key)
            self.addCleanup(fake.stop)
            target_base = fake.base_url
        else:
            target_base = base_url

        tmp = Path(tempfile.mkdtemp(prefix="v2-contract-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        vibe_home = tmp / "vibe-home"
        tools = tmp / "tools"
        home = tmp / "home"
        hermes_home = tmp / "hermes-home"
        cwd = tmp / "cwd"
        for folder in (vibe_home, tools, home, hermes_home, cwd):
            folder.mkdir()
        if with_key:
            (vibe_home / ".env").write_text(f"MISTRAL_API_KEY={KEY}\n", encoding="utf-8")
        (vibe_home / "config.toml").write_text(CONFIG.format(base=target_base), encoding="utf-8")
        (tools / "mistral-vibe").symlink_to(_vibe_tool_prefix())

        def _cleanup_pools():
            root_mod._warm.POOL.close()
            voice_mod._audio.POOL.close()
            extras_mod._extras.POOL.close()
            root_mod._account._cleanup_login_sessions()
            root_mod._account._AUTH_CACHE.clear()
            root_mod._registered_profile.invalidate_catalog_cache()
            with voice_mod._VOICES_LOCK:
                voice_mod._VOICES_CACHE.clear()

        self.addCleanup(_cleanup_pools)
        env = {
            "HOME": str(home),
            "PATH": "/usr/bin:/bin",
            "HERMES_HOME": str(hermes_home),
            "VIBE_HOME": str(vibe_home),
            "MISTRAL_ACP_VIBE_TOOL_DIR": str(tools),
            "VIBE_TEST_DISABLE_KEYRING": "1",
        }
        return root_mod, voice_mod, extras_mod, fake, tmp, vibe_home, str(hermes_home), env

    def _delegate_if_needed(self, method_name):
        if _has_hermes_runtime():
            return False
        hermes_dir, hermes_py = _find_hermes_runtime()
        tmp = Path(tempfile.mkdtemp(prefix="v2-hermes-delegate-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        hhome = tmp / "hermes-home"
        vhome = tmp / "vibe-home"
        hhome.mkdir()
        vhome.mkdir()
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "tests_contract"), str(hermes_dir)]),
            "HERMES_HOME": str(hhome),
            "VIBE_HOME": str(vhome),
            "VIBE_TEST_DISABLE_KEYRING": "1",
            "MISTRAL_ACP_VIBE_TEST_PREFIX": _vibe_tool_prefix(),
        }
        result = subprocess.run(
            [str(hermes_py), "-B", "-m", "unittest", f"test_contract_v2.ContractV2Test.{method_name}", "-v"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Delegated test {method_name} failed in Hermes venv:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        return True

    def _enter_v2_patches(self, root_mod, voice_mod, extras_mod, hhome, env):
        cleaned = dict(os.environ)
        cleaned.pop("MISTRAL_ACP_LAUNCHER", None)
        cleaned.pop("MISTRAL_ACP_VIBE_HOME", None)
        cleaned.update(env)
        env_patch = patch.dict(os.environ, cleaned, clear=True)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        for mod, attr in (
            (root_mod._native, "_pool_home"),
            (voice_mod._audio, "pool_home"),
            (extras_mod._extras, "pool_home"),
        ):
            p = patch.object(mod, attr, return_value=hhome)
            p.start()
            self.addCleanup(p.stop)

    def test_shared_pool_reuses_single_worker_across_llm_usage_voice_and_extras(self):
        if self._delegate_if_needed("test_shared_pool_reuses_single_worker_across_llm_usage_voice_and_extras"):
            return
        providers = importlib.import_module("providers")
        from agent.account_usage import AccountUsageSnapshot

        root_mod, voice_mod, extras_mod, fake, _, _, hhome, env = self._setup_v2_env()
        self._enter_v2_patches(root_mod, voice_mod, extras_mod, hhome, env)

        profile = providers.get_provider_profile("mistral-acp")
        self.assertIs(type(profile), root_mod.MistralACPProfile)
        self.assertEqual(
            os.path.realpath(profile.process_command),
            os.path.realpath(ROOT / "vibe-acp-local"),
        )

        observed_pids = []
        voice_spawns = []
        extras_spawns = []
        orig_warm_lease = root_mod._warm.POOL.lease
        orig_voice_lease = voice_mod._audio.POOL.lease
        orig_extras_lease = extras_mod._extras.POOL.lease

        def spy_warm_lease(key, create, deadline, stream):
            cm = orig_warm_lease(key, create, deadline, stream)

            class _Wrap:
                def __enter__(self_inner):
                    worker = cm.__enter__()
                    observed_pids.append(worker.proc.pid)
                    return worker

                def __exit__(self_inner, exc_type, exc, tb):
                    return cm.__exit__(exc_type, exc, tb)

            return _Wrap()

        def fail_voice_lease(*args, **kwargs):
            voice_spawns.append((args, kwargs))
            return orig_voice_lease(*args, **kwargs)

        def fail_extras_lease(*args, **kwargs):
            extras_spawns.append((args, kwargs))
            return orig_extras_lease(*args, **kwargs)

        with patch.object(root_mod._warm.POOL, "lease", side_effect=spy_warm_lease), \
                patch.object(voice_mod._audio.POOL, "lease", side_effect=fail_voice_lease), \
                patch.object(extras_mod._extras.POOL, "lease", side_effect=fail_extras_lease):
            deadline = monotonic() + 30.0
            with profile.lease_shared_worker(deadline=deadline) as worker:
                llm_res = worker.request(
                    "_hermes/v1/complete",
                    {
                        "sessionId": worker.session["sessionId"],
                        "model": None,
                        "messages": [{"role": "user", "content": "Reply with OK."}],
                        "tools": [],
                        "toolChoice": None,
                        "stream": False,
                    },
                    deadline=deadline,
                )
            self.assertEqual(llm_res["message"]["content"], "OK")

            snap = profile.fetch_account_usage()
            self.assertIsInstance(snap, AccountUsageSnapshot)
            self.assertEqual(snap.plan, "Pro")
            self.assertEqual(len(snap.windows), 1)
            self.assertEqual(snap.windows[0].label, "week")
            self.assertAlmostEqual(snap.windows[0].used_percent, 18.0)

            voices = voice_mod._audio.call_voices(timeout=30.0)
            self.assertEqual([v["id"] for v in voices], ["gb_jane_neutral", "fr_marie_neutral"])

            pcm_audio = b"".join(voice_mod._audio.stream_tts("Hello pcm", fmt="pcm", timeout=30.0))
            opus_audio = b"".join(voice_mod._audio.stream_tts("Hello opus", fmt="opus", timeout=30.0))
            self.assertEqual(pcm_audio, b"pcm-chunk-1pcm-chunk-2")
            self.assertEqual(opus_audio, b"pcm-chunk-1pcm-chunk-2")

            search_res = extras_mod._extras.call_web_search("hermes v2 contract", limit=3, timeout=30.0)
            self.assertEqual(search_res["answer"], "Synthesized answer")
            self.assertEqual(len(search_res["sources"]), 1)

        self.assertEqual(len(observed_pids), 6)
        self.assertEqual(len(set(observed_pids)), 1)
        self.assertEqual(voice_spawns, [])
        self.assertEqual(extras_spawns, [])
        self.assertEqual(len(voice_mod._audio.POOL.idle), 0)
        self.assertEqual(len(extras_mod._extras.POOL.idle), 0)
        self.assertEqual(len(root_mod._warm.POOL.idle), 1)

        voices_gets = fake.voices_gets()
        self.assertEqual(len(voices_gets), 1)
        self.assertEqual(voices_gets[0]["headers"]["authorization"], f"Bearer {KEY}")

        speech_posts = fake.speech_posts()
        self.assertEqual(len(speech_posts), 2)
        self.assertEqual([p["json"]["response_format"] for p in speech_posts], ["pcm", "opus"])
        self.assertTrue(all(p["json"].get("stream") is True for p in speech_posts))

    def test_forced_tool_choice_response_format_and_sampling_wire_e2e(self):
        self.open_session("text")
        schema_fmt = {"type": "json_schema", "json_schema": {"name": "ans", "schema": {"type": "object"}}}

        for stream in (False, True):
            with self.subTest(stream=stream, case="tool_choice_required"):
                answer, _ = self.call("_hermes/v1/complete", {
                    "sessionId": self.session_id,
                    "model": None,
                    "messages": [{"role": "user", "content": "Call ping."}],
                    "tools": [PING_TOOL],
                    "toolChoice": "required",
                    "stream": stream,
                })
                self.assertNotIn("error", answer)
                body = self.fake.completion_posts()[-1]["json"]
                self.assertEqual(body["tool_choice"], "required")
                self.assertEqual([t["function"]["name"] for t in body["tools"]], ["ping"])

            with self.subTest(stream=stream, case="tool_choice_function"):
                forced = {"type": "function", "function": {"name": "ping"}}
                answer, _ = self.call("_hermes/v1/complete", {
                    "sessionId": self.session_id,
                    "model": None,
                    "messages": [{"role": "user", "content": "Call ping."}],
                    "tools": [PING_TOOL],
                    "toolChoice": forced,
                    "stream": stream,
                })
                self.assertNotIn("error", answer)
                body = self.fake.completion_posts()[-1]["json"]
                self.assertEqual(body["tool_choice"], forced)

            with self.subTest(stream=stream, case="response_format_stop_parallel"):
                answer, _ = self.call("_hermes/v1/complete", {
                    "sessionId": self.session_id,
                    "model": None,
                    "messages": [{"role": "user", "content": "Return JSON."}],
                    "tools": [PING_TOOL],
                    "toolChoice": None,
                    "responseFormat": schema_fmt,
                    "stop": ["END"],
                    "parallelToolCalls": False,
                    "stream": stream,
                })
                self.assertNotIn("error", answer)
                self.assertEqual(json.loads(answer["result"]["message"]["content"]), {"ok": True})
                body = self.fake.completion_posts()[-1]["json"]
                self.assertEqual(body["response_format"], schema_fmt)
                self.assertEqual(body["stop"], ["END"])
                self.assertIs(body["parallel_tool_calls"], False)

    def test_in_app_device_login_and_disconnect_e2e(self):
        if self._delegate_if_needed("test_in_app_device_login_and_disconnect_e2e"):
            return
        providers = importlib.import_module("providers")
        root_mod, voice_mod, extras_mod, fake, _, vibe_home, hhome, env = self._setup_v2_env(
            scenario="text",
            sign_in="completed",
            sign_in_key=KEY,
            with_key=False,
        )
        self._enter_v2_patches(root_mod, voice_mod, extras_mod, hhome, env)

        profile = providers.get_provider_profile("mistral-acp")
        self.assertIs(profile.account_status()["logged_in"], False)

        started = profile.start_device_login()
        self.assertIn("user_code", started)
        self.assertIsInstance(started["user_code"], str)
        self.assertTrue(started["verification_url"].startswith(fake.base_url))
        self.assertTrue(started["state"])
        self.assertNotIn(KEY, json.dumps(started))

        deadline = monotonic() + 30.0
        outcome = None
        while monotonic() < deadline:
            outcome = profile.poll_device_login(started["state"])
            if outcome["status"] != "pending":
                break
            time.sleep(0.1)
        self.assertIsNotNone(outcome)
        self.assertEqual(outcome["status"], "approved")
        self.assertNotIn(KEY, json.dumps(outcome))
        self.assertIs(profile.account_status()["logged_in"], False)

        profile.save_device_login(outcome["credential"])
        self.assertIs(profile.account_status()["logged_in"], True)
        self.assertTrue((vibe_home / ".env").is_file())

        disconnected = profile.disconnect_account(mode="disconnect")
        self.assertIs(disconnected["revoked"], True)
        self.assertEqual(disconnected["removed_pool_entries"], 1)
        self.assertIs(profile.account_status()["logged_in"], False)
        env_file = vibe_home / ".env"
        if env_file.exists():
            self.assertNotIn(KEY, env_file.read_text(encoding="utf-8"))

    def test_realtime_websocket_stt_streaming_e2e(self):
        if self._delegate_if_needed("test_realtime_websocket_stt_streaming_e2e"):
            return
        ws_server = _FakeRealtimeSTTServer(expected_chunks=("Hello ", "realtime"))
        self.addCleanup(ws_server.stop)
        ws_base = f"http://127.0.0.1:{ws_server.port}"

        root_mod, voice_mod, extras_mod, _, _, _, hhome, env = self._setup_v2_env(base_url=ws_base)
        self._enter_v2_patches(root_mod, voice_mod, extras_mod, hhome, env)

        session = voice_mod.MistralACPSTTProvider().open_stream_session(language="en")
        session.push_audio(b"\x00\x01" * 1600)
        deadline = monotonic() + 10.0
        partial_1 = ""
        while monotonic() < deadline:
            partial_1 = session.partial_transcript()
            if "Hello " in partial_1:
                break
            time.sleep(0.05)
        self.assertIn("Hello ", partial_1)

        session.push_audio(b"\x02\x03" * 1600)
        deadline = monotonic() + 10.0
        partial_2 = ""
        while monotonic() < deadline:
            partial_2 = session.partial_transcript()
            if "Hello realtime" in partial_2:
                break
            time.sleep(0.05)
        self.assertIn("Hello realtime", partial_2)

        final = session.finalize()
        self.assertEqual(final, {"success": True, "transcript": "Hello realtime", "provider": "mistral-acp"})
        self.assertEqual(len(ws_server.headers), 1)
        self.assertEqual(ws_server.headers[0].get("authorization"), f"Bearer {KEY}")
        self.assertIn("session.update", ws_server.client_events)
        self.assertGreaterEqual(ws_server.client_events.count("input_audio.append"), 2)
        self.assertIn("input_audio.flush", ws_server.client_events)
        self.assertIn("input_audio.end", ws_server.client_events)
        self.assertEqual(len(ws_server.audio_bytes), 6400)

    def test_web_fetch_extract_ssrf_fails_closed_e2e(self):
        if self._delegate_if_needed("test_web_fetch_extract_ssrf_fails_closed_e2e"):
            return
        root_mod, voice_mod, extras_mod, fake, _, _, hhome, env = self._setup_v2_env()
        self._enter_v2_patches(root_mod, voice_mod, extras_mod, hhome, env)

        targets = [f"http://127.0.0.1:{fake.port}/secret", "http://localhost/foo", "file:///etc/passwd"]
        results = extras_mod.MistralACPWebSearchProvider().extract(targets)
        self.assertEqual(len(results), 3)
        for entry in results:
            self.assertTrue(entry.get("error"), f"expected error for {entry!r}")
            self.assertEqual(entry.get("content", ""), "")

        leaked = [
            req for req in fake.snapshot()
            if req["path"].startswith("/secret") or req["path"].startswith("/foo")
        ]
        self.assertEqual(leaked, [])


if __name__ == "__main__":
    unittest.main()
