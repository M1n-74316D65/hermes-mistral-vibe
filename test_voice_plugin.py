"""Unit tests for the standalone mistral-acp-voice companion plugin (voice/)."""
import ast
import base64
import importlib.util
from itertools import count
import json
import os
from pathlib import Path
from queue import Queue
import select
import selectors
import shutil
import stat
import sys
import tempfile
from time import monotonic
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
VOICE_DIR = ROOT / "voice"


def _install_hermes_stubs():
    """Install minimal stubs for Hermes provider/scope modules only when absent."""
    injected = {}

    def ensure(name, attrs):
        if name in sys.modules:
            return
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        injected[name] = mod

    try:
        import agent.tts_provider  # noqa: F401
        import agent.transcription_provider  # noqa: F401
        return injected
    except ImportError:
        pass

    class _Base:
        @property
        def name(self):
            raise NotImplementedError

        @property
        def display_name(self):
            return self.name.title()

        def is_available(self):
            return True

        def list_models(self):
            return []

        def default_model(self):
            models = self.list_models()
            return models[0].get("id") if models else None

    class _TTSProvider(_Base):
        voice_compatible = False

        def list_voices(self):
            return []

        def default_voice(self):
            voices = self.list_voices()
            return voices[0].get("id") if voices else None

        def warm(self):
            pass

        def release(self):
            pass

    class _TranscriptionProvider(_Base):
        streaming_capable = False

    class _TranscriptionStreamSession:
        def push_audio(self, chunk):
            raise NotImplementedError

        def finalize(self):
            raise NotImplementedError

        def partial_transcript(self):
            return ""

    ensure("agent", {"__path__": []})
    ensure("agent.tts_provider", {"TTSProvider": _TTSProvider})
    ensure("agent.transcription_provider", {
        "TranscriptionProvider": _TranscriptionProvider,
        "TranscriptionStreamSession": _TranscriptionStreamSession,
    })
    return injected


def _load_voice_package():
    injected = _install_hermes_stubs()
    # Ensure fresh load of voice package under a dedicated module name.
    pkg_name = "_voice_under_test"
    for name in list(sys.modules):
        if name == pkg_name or name.startswith(pkg_name + "."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        pkg_name, VOICE_DIR / "__init__.py", submodule_search_locations=[str(VOICE_DIR)]
    )
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load voice/__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module, injected


class FakeProc:
    def __init__(self, exit_code=None):
        self._exit_code = exit_code

    def poll(self):
        return self._exit_code

    def terminate(self):
        if self._exit_code is None:
            self._exit_code = -15

    def kill(self):
        if self._exit_code is None:
            self._exit_code = -9

    def wait(self, timeout=None):
        return self._exit_code


class FakeWorker:
    def __init__(self, *, session_id="s-1", fail_on=None, fail_exc=None):
        self.proc = FakeProc()
        self.initialized = False
        self.session = None
        self.calls = []
        self.closed = False
        self.aborted = False
        self.session_id = session_id
        self.fail_on = fail_on
        self.fail_exc = fail_exc

    def request(self, method, params, *, deadline, on_notification=None):
        self.calls.append(method)
        if method == self.fail_on:
            raise self.fail_exc
        if method == "initialize":
            return {"protocolVersion": 1}
        if method == "session/new":
            return {"sessionId": self.session_id}
        if method == "session/close":
            return {}
        return {}

    def abort(self):
        self.aborted = True
        self.proc.terminate()

    def close(self):
        self.closed = True
        self.proc.terminate()


class VoicePluginTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.voice, self._stubs = _load_voice_package()
        self.audio = self.voice._audio
        self.addCleanup(self._cleanup_stubs)

    def _cleanup_stubs(self):
        for name in self._stubs:
            sys.modules.pop(name, None)

    def _make_exec(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    def test_resolve_tts_format_prioritizes_ogg_extension_for_voice_bubbles(self):
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply.ogg", "mp3"), "opus")
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply.OPUS", "wav"), "opus")
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply.wav", "mp3"), "wav")
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply.flac", "mp3"), "flac")
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply.pcm", "mp3"), "pcm")
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply.mp3", "wav"), "mp3")
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply.bin", "ogg"), "opus")
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply", "FLAC"), "flac")
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply", "bogus"), "mp3")
        self.assertEqual(self.audio.resolve_tts_format("/tmp/reply", None), "mp3")

    def test_resolve_launcher_precedence_and_rejects_relative_override(self):
        env_exec = self._make_exec(self.tmp / "env" / "vibe-acp-local")
        non_exec = self.tmp / "env" / "not-exec"
        non_exec.write_text("#!/bin/sh\n", encoding="utf-8")
        prof_exec = self._make_exec(self.tmp / "prof" / "vibe-acp-local")
        hermes_home = self.tmp / "hermes-home"
        mp_exec = self._make_exec(
            hermes_home / "plugins" / "model-providers" / "mistral-acp" / "vibe-acp-local"
        )
        plugin_exec = self._make_exec(hermes_home / "plugins" / "mistral-acp" / "vibe-acp-local")

        fake_providers = types.ModuleType("providers")
        fake_providers.get_provider_profile = lambda name: types.SimpleNamespace(
            process_command=prof_exec if name == "mistral-acp" else None
        )
        fake_hc = types.ModuleType("hermes_constants")
        fake_hc.get_hermes_home = lambda: str(hermes_home)

        with patch.dict(sys.modules, {"providers": fake_providers, "hermes_constants": fake_hc}):
            # 1. Absolute executable env override wins.
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": env_exec}, clear=False):
                self.assertEqual(self.audio.resolve_launcher(), env_exec)
            # 2. Relative or non-executable env override is ignored -> profile command wins.
            for bad in ("relative/vibe-acp-local", str(non_exec)):
                with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": bad}, clear=False):
                    self.assertEqual(self.audio.resolve_launcher(), prof_exec)
            # 3. Missing profile command -> model-providers path.
            fake_providers.get_provider_profile = lambda name: (_ for _ in ()).throw(RuntimeError("no profile"))
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": ""}, clear=False):
                self.assertEqual(self.audio.resolve_launcher(), mp_exec)
            # 4. Remove model-providers -> plugins/mistral-acp path.
            os.unlink(mp_exec)
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": ""}, clear=False):
                self.assertEqual(self.audio.resolve_launcher(), plugin_exec)
            # 5. Remove plugins/mistral-acp -> sibling vibe-acp-local in repo root.
            os.unlink(plugin_exec)
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": ""}, clear=False):
                resolved = self.audio.resolve_launcher()
                self.assertEqual(resolved, str(ROOT / "vibe-acp-local"))

    def test_audio_pool_initializes_once_closes_session_and_recovers_stale_worker(self):
        pool = self.audio.AudioPool(limit=2, idle_seconds=300, max_leases=10)
        self.addCleanup(pool.close)

        # Two healthy leases initialize once and close each session.
        w1 = FakeWorker(session_id="s-1")
        created = [w1]
        with pool.lease(("h", "l"), lambda: created.pop(0), deadline=1e12) as leased:
            self.assertIs(leased, w1)
            self.assertEqual(leased.session["sessionId"], "s-1")
        with pool.lease(("h", "l"), lambda: FakeWorker("unexpected"), deadline=1e12) as leased:
            self.assertIs(leased, w1)
            self.assertEqual(leased.session["sessionId"], "s-1")
        self.assertEqual(w1.calls, ["initialize", "session/new", "session/close", "session/new", "session/close"])
        self.assertFalse(w1.closed)

        # Stale worker dies on session/new -> ONE cold replacement recovers.
        w2 = FakeWorker(session_id="s-2")
        w1.fail_on = "session/new"
        w1.fail_exc = RuntimeError("broken pipe")
        spawns = [w2]
        with pool.lease(("h", "l"), lambda: spawns.pop(0), deadline=1e12) as leased:
            self.assertIs(leased, w2)
            self.assertEqual(leased.session["sessionId"], "s-2")
        self.assertTrue(w1.closed)
        self.assertEqual(w2.calls, ["initialize", "session/new", "session/close"])

        # AudioNotStarted on reused worker is NOT retried.
        w2.fail_on = "session/new"
        w2.fail_exc = self.audio.AudioNotStarted("refused")
        spawn_count = 0

        def count_create():
            nonlocal spawn_count
            spawn_count += 1
            return FakeWorker()

        with self.assertRaises(self.audio.AudioNotStarted):
            with pool.lease(("h", "l"), count_create, deadline=1e12):
                pass
        self.assertEqual(spawn_count, 0)

        # Cold worker failure is NOT retried.
        cold = FakeWorker(fail_on="session/new", fail_exc=RuntimeError("cold crash"))
        cold_spawns = 0

        def cold_create():
            nonlocal cold_spawns
            cold_spawns += 1
            return cold

        with self.assertRaises(RuntimeError):
            with pool.lease(("h", "l"), cold_create, deadline=1e12):
                pass
        self.assertEqual(cold_spawns, 1)
        self.assertTrue(cold.closed)

    def test_tts_provider_synthesize_writes_decoded_bytes_atomically_and_rejects_foreign_scope(self):
        provider = self.voice.MistralACPTTSProvider()
        self.assertEqual(provider.name, "mistral-acp")
        self.assertTrue(provider.voice_compatible)
        self.assertEqual(provider.list_models()[0]["id"], "voxtral-mini-tts-latest")
        self.assertEqual(provider.list_voices()[0]["id"], "gb_jane_neutral")

        # Foreign/unbound scope -> is_available() False and synthesize raises.
        out = self.tmp / "out.ogg"
        with patch.object(self.audio, "pool_home", return_value=None), \
                patch.object(self.audio, "resolve_launcher", return_value="/usr/bin/true"):
            self.assertFalse(provider.is_available())
            with self.assertRaises(RuntimeError):
                provider.synthesize("hello", str(out))
        self.assertFalse(out.exists())

        # Happy path writes atomically and resolves .ogg -> opus.
        seen = {}

        def fake_call_tts(text, *, voice=None, model=None, fmt="mp3", timeout=120.0):
            seen.update(text=text, voice=voice, model=model, fmt=fmt, timeout=timeout)
            return b"OggS-decoded-opus"

        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(self.audio, "call_tts", side_effect=fake_call_tts):
            self.assertTrue(provider.is_available())
            returned = provider.synthesize("Hello", str(out), voice="gb_jane_neutral", speed=1.5, format="mp3", extra_key=1)
        self.assertEqual(returned, str(out))
        self.assertEqual(out.read_bytes(), b"OggS-decoded-opus")
        self.assertEqual(seen["fmt"], "opus")
        self.assertEqual(list(self.tmp.glob(".mistral-acp-tts-*")), [])

    def test_stt_provider_transcribe_never_raises_on_missing_oversized_or_rpc_errors(self):
        provider = self.voice.MistralACPSTTProvider()
        self.assertEqual(provider.name, "mistral-acp")
        self.assertTrue(provider.streaming_capable)
        model_ids = [m["id"] for m in provider.list_models()]
        self.assertEqual(model_ids, ["voxtral-mini-latest", self.audio.DEFAULT_REALTIME_STT_MODEL])

        # Foreign scope
        with patch.object(self.audio, "pool_home", return_value=None):
            res = provider.transcribe(str(self.tmp / "missing.ogg"))
        self.assertFalse(res["success"])
        self.assertEqual(res["transcript"], "")
        self.assertEqual(res["provider"], "mistral-acp")

        # Missing file
        with patch.object(self.audio, "pool_home", return_value="/home/local"):
            res = provider.transcribe(str(self.tmp / "missing.ogg"))
            self.assertFalse(res["success"])
            self.assertEqual(res["provider"], "mistral-acp")

            # Empty file
            empty = self.tmp / "empty.ogg"
            empty.write_bytes(b"")
            res = provider.transcribe(str(empty))
            self.assertFalse(res["success"])

            # Oversized (> 25 MiB) without writing 25 MiB to disk: sparse file
            big = self.tmp / "big.ogg"
            with open(big, "wb") as f:
                f.truncate(self.audio.MAX_STT_AUDIO_BYTES + 1)
            res = provider.transcribe(str(big))
            self.assertFalse(res["success"])

            # Valid file + error mapping (never raises, never echoes secrets)
            good = self.tmp / "clip.ogg"
            good.write_bytes(b"OggS-audio-sample")
            secret = "KEYMARK-secret-audio-error"
            for exc in (
                self.audio.AudioNotStarted("not started"),
                self.audio.AudioBackendError(secret, 401, {"error": {"message": secret}}),
                self.audio.AudioBackendError(secret, 402, {"error": {"message": secret}}),
                self.audio.AudioBackendError(secret, 429, {"error": {"message": secret}}),
                self.audio.AudioConnectionError(secret),
                TimeoutError(secret),
                ValueError(secret),
            ):
                with self.subTest(exc=type(exc).__name__):
                    with patch.object(self.audio, "call_stt", side_effect=exc):
                        res = provider.transcribe(str(good), prompt="ignore me")
                    self.assertFalse(res["success"])
                    self.assertEqual(res["transcript"], "")
                    self.assertEqual(res["provider"], "mistral-acp")
                    self.assertNotIn(secret, str(res))

            # Happy path safely ignores prompt kwarg
            seen = {}

            def fake_call_stt(data, *, file_name="audio.ogg", model=None, language=None, timeout=120.0):
                seen.update(data=data, file_name=file_name, model=model, language=language)
                return {"text": "Transcribed hello", "model": "voxtral-mini-latest", "language": "en"}

            with patch.object(self.audio, "call_stt", side_effect=fake_call_stt):
                res = provider.transcribe(str(good), language="en", prompt="hint ignored", unknown=True)
            self.assertEqual(res, {
                "success": True,
                "transcript": "Transcribed hello",
                "provider": "mistral-acp",
            })
            self.assertEqual(seen["data"], b"OggS-audio-sample")
            self.assertEqual(seen["file_name"], "clip.ogg")
            self.assertEqual(seen["language"], "en")

        # register() registers both TTS and STT providers
        registered = {}
        ctx = types.SimpleNamespace(
            register_tts_provider=lambda p: registered.__setitem__("tts", p),
            register_transcription_provider=lambda p: registered.__setitem__("stt", p),
        )
        self.voice.register(ctx)
        self.assertIsInstance(registered["tts"], self.voice.MistralACPTTSProvider)
        self.assertIsInstance(registered["stt"], self.voice.MistralACPSTTProvider)

        # Confirm base64 roundtrip inside call_tts and call_stt (no echo)
        fake_w = FakeWorker(session_id="s-ok")
        raw_audio = b"ID3-mp3-bytes"
        b64_audio = base64.b64encode(raw_audio).decode("ascii")
        orig_req = fake_w.request

        def audio_req(method, params, *, deadline):
            if method == self.audio.TTS_RPC:
                return {"audioBase64": b64_audio, "format": "mp3"}
            if method == self.audio.STT_RPC:
                return {"text": "ok text", "model": "voxtral-mini-latest", "language": "en"}
            return orig_req(method, params, deadline=deadline)

        fake_w.request = audio_req
        tmp_pool = self.audio.AudioPool()
        self.addCleanup(tmp_pool.close)
        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(self.audio, "POOL", tmp_pool), \
                patch.object(self.audio, "AudioWorker", return_value=fake_w):
            self.assertEqual(self.audio.call_tts("hi"), raw_audio)
            self.assertEqual(
                self.audio.call_stt(raw_audio, file_name="note.mp3"),
                {"text": "ok text", "model": "voxtral-mini-latest", "language": "en"},
            )

    def test_voice_package_imports_only_stdlib_and_hermes_core(self):
        allowed_hermes_roots = {
            "agent", "hermes_constants", "hermes_scope", "providers",
        }
        parent_modules = {p.stem for p in ROOT.glob("*.py")}
        py_files = sorted(VOICE_DIR.glob("*.py"))
        self.assertTrue(py_files)
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, parent_modules, f"{path.name} imports parent module {alias.name}")
                        self.assertTrue(
                            top in sys.stdlib_module_names or top in allowed_hermes_roots,
                            f"{path.name} imports disallowed module {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0, f"{path.name} uses relative import")
                    if node.module:
                        top = node.module.split(".")[0]
                        self.assertNotIn(top, parent_modules, f"{path.name} imports parent module {node.module}")
                        self.assertTrue(
                            top in sys.stdlib_module_names or top in allowed_hermes_roots,
                            f"{path.name} imports disallowed module {node.module}",
                        )

    def test_audio_no_select_import_and_uses_default_selector(self):
        src = (VOICE_DIR / "acp_audio.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module.split(".")[0])
        self.assertNotIn("select", imported)
        self.assertIn("selectors", imported)
        rfd, wfd = os.pipe()
        self.addCleanup(os.close, rfd)
        self.addCleanup(os.close, wfd)
        os.set_blocking(wfd, False)
        worker = self.audio.AudioWorker.__new__(self.audio.AudioWorker)
        worker.fd = wfd
        with patch.object(select, "select", side_effect=ValueError("fd out of range")):
            self.assertFalse(self.audio._wait_fd(wfd, selectors.EVENT_WRITE, 0))
            self.assertTrue(self.audio._wait_fd(wfd, selectors.EVENT_WRITE, 1.0))
            worker._write({"ping": True}, monotonic() + 2.0)
        self.assertEqual(json.loads(os.read(rfd, 1024).decode("utf-8")), {"ping": True})

    def test_audio_worker_closes_proc_if_set_blocking_raises(self):
        class Pipe:
            def __init__(self, fd):
                self._fd = fd
                self.closed = False

            def fileno(self):
                return self._fd

            def close(self):
                self.closed = True

        proc = FakeProc()
        proc.stdin = Pipe(42)
        proc.stdout = Pipe(43)
        proc.stderr = Pipe(44)
        with patch.object(self.audio.subprocess, "Popen", return_value=proc), \
                patch.object(self.audio.os, "set_blocking", side_effect=OSError("set_blocking failed")):
            with self.assertRaises(OSError):
                self.audio.AudioWorker("/usr/bin/true", cwd=str(self.tmp))
        self.assertEqual(proc.poll(), -15)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)

    def test_audio_worker_request_ignores_bool_true_id(self):
        worker = self.audio.AudioWorker.__new__(self.audio.AudioWorker)
        worker.ids = count(1)
        worker._write = lambda data, deadline: None
        worker.inbox = Queue()
        worker.inbox.put(json.dumps({"jsonrpc": "2.0", "id": True, "result": {"wrong": True}}))
        worker.inbox.put(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"right": True}}))
        self.assertEqual(worker.request("initialize", {}, deadline=monotonic() + 5.0), {"right": True})

    def test_audio_pool_recovery_does_not_double_close_when_create_raises(self):
        pool = self.audio.AudioPool(limit=1, idle_seconds=300, max_leases=10)
        self.addCleanup(pool.close)

        class CountingWorker(FakeWorker):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.close_calls = 0

            def close(self):
                self.close_calls += 1
                super().close()

        stale = CountingWorker(session_id="s-1")
        with pool.lease(("h", "l"), lambda: stale, deadline=1e12):
            pass
        stale.fail_on = "session/new"
        stale.fail_exc = RuntimeError("stale boom")

        def failing_create():
            raise OSError("cannot spawn")

        with self.assertRaises(OSError):
            with pool.lease(("h", "l"), failing_create, deadline=1e12):
                pass
        self.assertEqual(stale.close_calls, 1)
        fresh = CountingWorker(session_id="s-2")
        with pool.lease(("h", "l"), lambda: fresh, deadline=1e12) as leased:
            self.assertIs(leased, fresh)

    def test_lease_worker_borrows_shared_profile_and_translates_errors(self):
        from contextlib import contextmanager

        launcher = self._make_exec(self.tmp / "vibe-acp-local")
        symlink_launcher = self.tmp / "vibe-acp-link"
        symlink_launcher.symlink_to(launcher)
        other_launcher = self._make_exec(self.tmp / "other-vibe")

        borrowed_calls = []
        enter_exc = None
        req_exc = None

        class SharedWorker:
            def __init__(self):
                self.session = {"sessionId": "shared-audio"}

            def request(self, method, params, *, deadline):
                if req_exc is not None:
                    raise req_exc
                if method == self.audio_ref.TTS_RPC:
                    return {"audioBase64": base64.b64encode(b"shared-mp3").decode("ascii")}
                return {"text": "shared transcript", "model": "voxtral-mini-latest", "language": "en"}

        class VibeNotStarted(RuntimeError):
            pass

        class VibeBackendError(RuntimeError):
            def __init__(self, msg, status_code, body):
                super().__init__(msg)
                self.status_code = status_code
                self.body = body

        class VibeConnectionError(RuntimeError):
            pass

        @contextmanager
        def lease_shared_worker(*, deadline, requested_model=None, stream=None, cwd=None):
            borrowed_calls.append({"deadline": deadline, "cwd": cwd})
            if enter_exc is not None:
                raise enter_exc
            w = SharedWorker()
            w.audio_ref = self.audio
            yield w

        profile = types.SimpleNamespace(
            process_command=str(symlink_launcher),
            lease_shared_worker=lease_shared_worker,
        )
        fake_providers = types.ModuleType("providers")
        fake_providers.get_provider_profile = lambda name: profile if name == "mistral-acp" else None

        with patch.dict(sys.modules, {"providers": fake_providers}), \
                patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": ""}, clear=False), \
                patch.object(self.audio, "pool_home", return_value=str(self.tmp)), \
                patch.object(self.audio, "resolve_launcher", return_value=launcher):
            self.assertEqual(self.audio.call_tts("hi"), b"shared-mp3")
            self.assertEqual(len(borrowed_calls), 1)
            self.assertEqual(borrowed_calls[0]["cwd"], str(self.tmp))

            # Translate enter-time VibeNotStarted.
            enter_exc = VibeNotStarted("secret raw path")
            with self.assertRaises(self.audio.AudioNotStarted) as ctx:
                self.audio.call_tts("hi")
            self.assertNotIn("secret raw path", str(ctx.exception))
            enter_exc = None

            # Translate request-time VibeBackendError and VibeConnectionError.
            req_exc = VibeBackendError("HTTP 429", 429, {"error": {"message": "slow down"}})
            with self.assertRaises(self.audio.AudioBackendError) as ctx:
                self.audio.call_stt(b"audio")
            self.assertEqual(ctx.exception.status_code, 429)
            self.assertEqual(ctx.exception.body, {"error": {"message": "slow down"}})

            req_exc = VibeConnectionError("conn lost")
            with self.assertRaisesRegex(self.audio.AudioConnectionError, "conn lost"):
                self.audio.call_stt(b"audio")
            req_exc = None

            # Falls back to local POOL when MISTRAL_ACP_LAUNCHER override is set.
            local_pool = self.audio.AudioPool()
            self.addCleanup(local_pool.close)
            local_w = FakeWorker(session_id="local-s")
            local_w.request = lambda method, params, *, deadline: (
                {"audioBase64": base64.b64encode(b"local-mp3").decode("ascii")}
                if method == self.audio.TTS_RPC else ({"protocolVersion": 1} if method == "initialize"
                                                      else ({"sessionId": "local-s"} if method == "session/new" else {}))
            )
            calls_before = len(borrowed_calls)
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": launcher}, clear=False), \
                    patch.object(self.audio, "AudioWorker", return_value=local_w), \
                    patch.object(self.audio, "_DEFAULT_POOL", self.audio.POOL):
                # Force override path on default pool via monkeypatched _lease_worker helper.
                with self.audio._lease_worker(str(self.tmp), launcher, monotonic() + 5.0) as w:
                    self.assertIs(w, local_w)
            self.assertEqual(len(borrowed_calls), calls_before)
            self.audio.POOL.close()

            # Falls back when process_command differs or lease_shared_worker is absent.
            for alt_profile in (
                types.SimpleNamespace(process_command=other_launcher, lease_shared_worker=lease_shared_worker),
                types.SimpleNamespace(process_command=launcher),
            ):
                with patch.dict(fake_providers.__dict__, {"get_provider_profile": lambda name, p=alt_profile: p}), \
                        patch.object(self.audio, "AudioWorker", return_value=FakeWorker(session_id="fb")):
                    with self.audio._lease_worker(str(self.tmp), launcher, monotonic() + 5.0) as w:
                        self.assertEqual(w.session["sessionId"], "fb")
                self.audio.POOL.close()
            self.assertEqual(len(borrowed_calls), calls_before)

    def test_audio_worker_request_invokes_on_notification_even_for_empty_text(self):
        worker = self.audio.AudioWorker.__new__(self.audio.AudioWorker)
        worker.ids = count(1)
        worker._write = lambda data, deadline: None
        worker.inbox = Queue()
        seen = []
        worker.inbox.put(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "other-session",
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": ""}, "_meta": {"hermes_tts_chunk": "QQ=="}},
            },
        }))
        worker.inbox.put(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": "s-1",
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": ""}, "_meta": {"hermes_tts_chunk": "QUI="}},
            },
        }))
        worker.inbox.put(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"streamed": True}}))
        result = worker.request(
            self.audio.TTS_RPC,
            {"sessionId": "s-1", "stream": True},
            deadline=monotonic() + 5.0,
            on_notification=lambda u: seen.append(u) or True,
        )
        self.assertEqual(result, {"streamed": True})
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["_meta"]["hermes_tts_chunk"], "QUI=")

    def test_call_voices_and_tts_provider_list_voices_ttl_memo_and_fallback(self):
        self.voice._VOICES_CACHE.clear()
        calls = []

        def fake_call_voices(*, limit=50, timeout=15.0):
            calls.append((limit, timeout))
            return [
                {"id": "v_alpha", "name": "Voice Alpha", "languages": ["en", "fr"], "gender": "female"},
                {"id": "v_beta", "name": "Voice Beta", "languages": [], "gender": None},
            ]

        provider = self.voice.MistralACPTTSProvider()
        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "call_voices", side_effect=fake_call_voices):
            first = provider.list_voices()
            second = provider.list_voices()
        self.assertEqual(calls, [(50, 15.0)])
        self.assertEqual(first, [
            {"id": "v_alpha", "display": "Voice Alpha", "language": "en", "gender": "female"},
            {"id": "v_beta", "display": "Voice Beta"},
        ])
        self.assertEqual(second, first)

        # Isolated scope falls back immediately without calling call_voices.
        with patch.object(self.audio, "pool_home", return_value=None), \
                patch.object(self.audio, "call_voices", side_effect=AssertionError("must not call")):
            self.assertEqual(provider.list_voices(), [dict(self.voice.DEFAULT_VOICE_ENTRY)])

        # Error and empty list fall back cleanly.
        self.voice._VOICES_CACHE.clear()
        with patch.object(self.audio, "pool_home", return_value="/home/local-2"), \
                patch.object(self.audio, "call_voices", side_effect=RuntimeError("boom")):
            self.assertEqual(provider.list_voices(), [dict(self.voice.DEFAULT_VOICE_ENTRY)])
        with patch.object(self.audio, "pool_home", return_value="/home/local-3"), \
                patch.object(self.audio, "call_voices", return_value=[]):
            self.assertEqual(provider.list_voices(), [dict(self.voice.DEFAULT_VOICE_ENTRY)])

        # call_voices validates worker response entries and fails closed when pool_home is None.
        with patch.object(self.audio, "pool_home", return_value=None):
            with self.assertRaises(RuntimeError):
                self.audio.call_voices()

        fake_w = FakeWorker(session_id="s-v")
        fake_w.request = lambda method, params, *, deadline, on_notification=None: (
            {"voices": [
                {"id": "bad id!", "name": "Drop", "languages": ["en"], "gender": "female"},
                {"id": "v_ok", "name": "Clean\x00\x85\x9b\u200b\u202e\ufeffName", "languages": ["en", "bad lang!"], "gender": "neutral"},
                {"id": "v_two", "name": "Second", "languages": "oops", "gender": "unknown"},
            ]} if method == self.audio.VOICES_RPC else (
                {"protocolVersion": 1} if method == "initialize" else (
                    {"sessionId": "s-v"} if method == "session/new" else {}
                )
            )
        )
        tmp_pool = self.audio.AudioPool()
        self.addCleanup(tmp_pool.close)
        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(self.audio, "POOL", tmp_pool), \
                patch.object(self.audio, "AudioWorker", return_value=fake_w):
            rows = self.audio.call_voices(limit=10, timeout=5.0)
        self.assertEqual(rows, [
            {"id": "v_ok", "name": "Clean Name", "languages": ["en"], "gender": "neutral"},
            {"id": "v_two", "name": "Second", "languages": [], "gender": None},
        ])

    def test_stream_tts_local_pool_early_close_aborts_worker_and_rejects_bad_base64(self):
        import threading

        # Provider properties and ogg -> opus normalization.
        provider = self.voice.MistralACPTTSProvider(enable_pcm_streaming=True, pcm_sample_rate=24000)
        self.assertTrue(provider.streams_pcm)
        self.assertEqual(provider.stream_sample_rate, 24000)
        self.assertEqual(self.voice.MistralACPTTSProvider(pcm_sample_rate=True).stream_sample_rate, 24000)
        self.assertEqual(self.voice.MistralACPTTSProvider(pcm_sample_rate=-1).stream_sample_rate, 24000)
        self.assertFalse(self.voice.MistralACPTTSProvider(enable_pcm_streaming=False).streams_pcm)

        seen_fmt = {}

        def fake_stream(text, *, voice=None, model=None, fmt="opus", timeout=120.0):
            seen_fmt["fmt"] = fmt
            yield b"a"
            yield b"b"

        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "stream_tts", side_effect=fake_stream):
            self.assertEqual(list(provider.stream("hi", format="ogg")), [b"a", b"b"])
        self.assertEqual(seen_fmt["fmt"], "opus")

        with patch.object(self.audio, "pool_home", return_value=None):
            with self.assertRaises(RuntimeError):
                list(provider.stream("hi"))

        # Happy path + early close on local POOL fallback branch calls worker.abort().
        aborted_ev = threading.Event()
        closed_ev = threading.Event()
        release_ev = threading.Event()
        c1 = base64.b64encode(b"pcm-1").decode("ascii")
        c2 = base64.b64encode(b"pcm-2").decode("ascii")

        class BlockingStreamWorker(FakeWorker):
            def request(self, method, params, *, deadline, on_notification=None):
                if method == self.audio_ref.TTS_RPC:
                    on_notification({"_meta": {"hermes_tts_chunk": c1, "streamId": "sid-1"}})
                    release_ev.wait(timeout=2.0)
                    on_notification({"_meta": {"hermes_tts_chunk": c2, "streamId": "sid-1"}})
                    return {"streamed": True, "chunks": 2}
                return super().request(method, params, deadline=deadline)

            def abort(self):
                self.aborted = True
                release_ev.set()
                aborted_ev.set()

            def close(self):
                super().close()
                closed_ev.set()

        w_abort = BlockingStreamWorker(session_id="s-stream")
        w_abort.audio_ref = self.audio
        tmp_pool = self.audio.AudioPool()
        self.addCleanup(tmp_pool.close)
        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(self.audio, "POOL", tmp_pool), \
                patch.object(self.audio, "AudioWorker", return_value=w_abort):
            gen = self.audio.stream_tts("hello", fmt="pcm")
            first = next(gen)
            self.assertEqual(first, b"pcm-1")
            gen.close()
            self.assertTrue(aborted_ev.wait(timeout=2.0))
            self.assertTrue(closed_ev.wait(timeout=2.0))
        self.assertTrue(w_abort.aborted)
        self.assertTrue(w_abort.closed)

        # Invalid base64 raises RuntimeError without echoing payload.
        secret_b64 = "KEYMARKbadb64!!!"

        class BadB64Worker(FakeWorker):
            def request(self, method, params, *, deadline, on_notification=None):
                if method == self.audio_ref.TTS_RPC:
                    on_notification({"_meta": {"hermes_tts_chunk": secret_b64, "streamId": "sid-2"}})
                    return {"streamed": True, "chunks": 1}
                return super().request(method, params, deadline=deadline)

        w_bad = BadB64Worker(session_id="s-bad")
        w_bad.audio_ref = self.audio
        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(self.audio, "POOL", tmp_pool), \
                patch.object(self.audio, "AudioWorker", return_value=w_bad):
            with self.assertRaises(RuntimeError) as ctx:
                list(self.audio.stream_tts("hello", fmt="pcm"))
        self.assertNotIn(secret_b64, str(ctx.exception))

        # Shared-pool lease receives cancel stream object and inherits caller ContextVars.
        from contextlib import contextmanager
        from contextvars import ContextVar

        scope_var = ContextVar("test_hermes_scope", default="unset")
        received = {}

        @contextmanager
        def shared_lease(*, deadline, requested_model=None, stream=None, cwd=None):
            received["stream"] = stream
            received["scope"] = scope_var.get()
            sw = types.SimpleNamespace(session={"sessionId": "shared-s"})

            def req(method, params, *, deadline, on_notification=None):
                on_notification({"field_meta": {"hermes_tts_chunk": c1, "streamId": "sid-3"}})
                return {"streamed": True, "chunks": 1}

            sw.request = req
            yield sw

        launcher = self._make_exec(self.tmp / "vibe-shared")
        prof = types.SimpleNamespace(process_command=launcher, lease_shared_worker=shared_lease)
        fake_providers = types.ModuleType("providers")
        fake_providers.get_provider_profile = lambda name: prof if name == "mistral-acp" else None
        tok = scope_var.set("local-profile-ctx")
        try:
            with patch.dict(sys.modules, {"providers": fake_providers}), \
                    patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": ""}, clear=False), \
                    patch.object(self.audio, "pool_home", return_value=str(self.tmp)), \
                    patch.object(self.audio, "resolve_launcher", return_value=launcher):
                self.assertEqual(list(self.audio.stream_tts("hi")), [b"pcm-1"])
        finally:
            scope_var.reset(tok)
        self.assertEqual(received["scope"], "local-profile-ctx")
        self.assertTrue(callable(getattr(received["stream"], "attach", None)))
        self.assertTrue(callable(getattr(received["stream"], "detach", None)))
        self.assertTrue(callable(getattr(received["stream"], "close", None)))

    def test_realtime_stt_handle_and_open_stream_session(self):
        provider = self.voice.MistralACPSTTProvider()
        # Fail closed when pool_home() is None (including direct RealtimeSttHandle construction).
        with patch.object(self.audio, "pool_home", return_value=None):
            with self.assertRaises(RuntimeError):
                provider.open_stream_session()
            with self.assertRaises(RuntimeError):
                self.audio.start_stt_stream()
            with patch.object(self.audio, "_lease_worker", side_effect=AssertionError("must not lease")):
                with self.assertRaises(RuntimeError):
                    self.audio.RealtimeSttHandle(home="/home/local", launcher="/usr/bin/true")

        # Zero audio -> empty success, never spawns handle.
        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "start_stt_stream", side_effect=AssertionError("must not start")):
            sess = provider.open_stream_session()
            self.assertEqual(sess.partial_transcript(), "")
            self.assertEqual(sess.finalize(), {"success": True, "transcript": "", "provider": "mistral-acp"})

        # 3200-byte buffering, partial deltas, and finalize via real RealtimeSttHandle.
        sent_chunks = []
        w_stt = FakeWorker(session_id="s-rt")

        def stt_req(method, params, *, deadline, on_notification=None):
            if method == self.audio.STT_STREAM_START_RPC:
                return {"streamId": "a" * 32, "model": self.audio.DEFAULT_REALTIME_STT_MODEL}
            if method == self.audio.STT_STREAM_CHUNK_RPC:
                sent_chunks.append(base64.b64decode(params["audioBase64"]))
                on_notification({"_meta": {"hermes_stt_delta": f"p{len(sent_chunks)} ", "streamId": "a" * 32}})
                return {"ok": True}
            if method == self.audio.STT_STREAM_END_RPC:
                on_notification({"_meta": {"hermes_stt_delta": "done", "streamId": "a" * 32}})
                return {"text": "p1 p2 done", "model": self.audio.DEFAULT_REALTIME_STT_MODEL}
            return FakeWorker.request(w_stt, method, params, deadline=deadline)

        w_stt.request = stt_req
        tmp_pool = self.audio.AudioPool()
        self.addCleanup(tmp_pool.close)
        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(self.audio, "POOL", tmp_pool), \
                patch.object(self.audio, "AudioWorker", return_value=w_stt):
            sess = provider.open_stream_session(language="en")
            sess.push_audio(b"\x01" * 1000)
            self.assertEqual(sent_chunks, [])
            sess.push_audio(b"\x02" * 2500)
            self.assertEqual(len(sent_chunks), 1)
            self.assertEqual(len(sent_chunks[0]), 3200)
            self.assertEqual(sess.partial_transcript(), "p1 ")
            res = sess.finalize()
        self.assertEqual(len(sent_chunks), 2)
        self.assertEqual(len(sent_chunks[1]), 300)
        self.assertEqual(res, {"success": True, "transcript": "p1 p2 done", "provider": "mistral-acp"})

        # Error during push_audio/finalize NEVER raises; returns sanitized error envelope.
        with patch.object(self.audio, "pool_home", return_value="/home/local"), \
                patch.object(self.audio, "start_stt_stream", side_effect=self.audio.AudioBackendError("KEYMARK", 429, {})):
            sess = provider.open_stream_session()
            sess.push_audio(b"\x00" * 3200)
            err = sess.finalize()
        self.assertFalse(err["success"])
        self.assertEqual(err["provider"], "mistral-acp")
        self.assertNotIn("KEYMARK", str(err))

    def test_audio_worker_notification_listener_edge_cases_and_pool_clear(self):
        from threading import Lock

        worker = self.audio.AudioWorker.__new__(self.audio.AudioWorker)
        worker.inbox = Queue()
        worker.answered = False
        worker._note_lock = Lock()
        worker._note_listener = None
        seen = []

        def callback(update):
            seen.append(update)
            if update.get("boom"):
                raise RuntimeError("ignored")

        worker.set_notification_listener("sess-a", callback)
        non_json = "audio banner"
        wrong_sid = json.dumps({"jsonrpc": "2.0", "method": "session/update",
                                "params": {"sessionId": "sess-b", "update": {"k": 1}}})
        with_id = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "session/update",
                              "params": {"sessionId": "sess-a", "update": {"k": 2}}})
        matching = json.dumps({"jsonrpc": "2.0", "method": "session/update",
                               "params": {"sessionId": "sess-a", "update": {"boom": True}}})
        response = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})
        for line in (non_json, wrong_sid, with_id, matching, response):
            worker._on_stdout_line(line)

        self.assertEqual(seen, [{"boom": True}])
        self.assertTrue(worker.answered)
        queued = []
        while not worker.inbox.empty():
            queued.append(worker.inbox.get_nowait())
        self.assertEqual(queued, [non_json, wrong_sid, with_id, response])

        worker.set_notification_listener(None, None)
        worker._on_stdout_line(matching)
        self.assertEqual(len(seen), 1)
        self.assertEqual(worker.inbox.get_nowait(), matching)

        pool = self.audio.AudioPool()
        self.addCleanup(pool.close)
        fake_w = FakeWorker(session_id="s-clear")
        cleared = []
        fake_w.set_notification_listener = lambda sid, cb: cleared.append((sid, cb))
        with pool.lease(("k",), lambda: fake_w, monotonic() + 5):
            fake_w.set_notification_listener("s-clear", lambda u: None)
        self.assertEqual(cleared[-1], (None, None))
        self.assertEqual(len(pool.idle), 1)


if __name__ == "__main__":
    unittest.main()

