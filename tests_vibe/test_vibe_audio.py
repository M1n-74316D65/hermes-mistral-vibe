"""Tests for hermes/v1/tts and hermes/v1/stt extensions on the real Vibe 3.2.8 wheel."""
import asyncio
import base64
import dataclasses
import importlib
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

SECRET_TEXT = "KEYMARK-secret-tts-text-do-not-echo"
SECRET_B64 = "KEYMARKnotvalidbase64$$$"
SECRET_HEADER = "KEYMARK-bearer-header-token"
SECRET_EXC = "KEYMARK-unexpected-exception-body"


def setUpModule():
    global VNC, VibeAcpAgent, Adapter, InvalidRequestError, RequestError
    global LocalRuntimeAdapterConfig, ProviderCredentialSnapshot, ProviderAuthRequired
    global MistralError, httpx2, VIBE_HOME_DIR
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VIBE_HOME_DIR = home
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    InvalidRequestError = importlib.import_module("vibe.acp.exceptions").InvalidRequestError
    RequestError = importlib.import_module("acp").RequestError
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter"
    ).UnifiedHarnessBackendAdapter
    runtime_cfg = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    creds = importlib.import_module("mistralai_vibe_local_harness.vibe._credentials")
    LocalRuntimeAdapterConfig = runtime_cfg.LocalRuntimeAdapterConfig
    ProviderCredentialSnapshot = creds.ProviderCredentialSnapshot
    ProviderAuthRequired = creds.ProviderAuthRequired
    MistralError = importlib.import_module("mistralai.client.errors").MistralError
    httpx2 = importlib.import_module("httpx2")


class FakeCredentials:
    def __init__(self, responses):
        self._responses = list(responses)
        self.resolve_calls = 0
        self.reject_calls = []

    async def resolve(self):
        idx = min(self.resolve_calls, len(self._responses) - 1)
        self.resolve_calls += 1
        return self._responses[idx]

    async def reject(self, *, observed_revision, reason):
        self.reject_calls.append((observed_revision, reason))


def make_snapshot(token=SECRET_HEADER, revision="rev-1", follow_redirects=False):
    return ProviderCredentialSnapshot(
        token=token,
        headers={"Authorization": f"Bearer {token}"},
        revision=revision,
        follow_redirects=follow_redirects,
    )


def make_config(credentials, base_url="https://api.mistral.ai/v1", backend="mistral"):
    fields = {f.name: f for f in dataclasses.fields(LocalRuntimeAdapterConfig) if f.init}
    # Build minimal LocalRuntimeAdapterConfig via object.__new__? No, use a dataclass copy of real class fields.
    defaults = {}
    for name, field in fields.items():
        if field.default is not dataclasses.MISSING:
            defaults[name] = field.default
        elif field.default_factory is not dataclasses.MISSING:
            defaults[name] = field.default_factory()
        else:
            defaults[name] = None
    defaults.update(
        provider="mistral",
        backend=backend,
        api_style="chat_completions",
        base_url=base_url,
        credentials=credentials,
        model="mistral-small-latest",
        temperature=0.0,
        thinking="none",
        active_model_alias="mistral-small-latest",
        retry_max_elapsed_time_s=60.0,
        timeout_s=120.0,
    )
    return LocalRuntimeAdapterConfig(**defaults)


def make_session(
    session_id="sess-audio",
    speech_api_base="https://api.mistral.ai",
    speech_model="voxtral-session-tts",
    speech_voice="fr_alice_neutral",
    stt_model="voxtral-mini-transcribe-realtime-2602",
):
    speech = SimpleNamespace(
        model=SimpleNamespace(name=speech_model, voice=speech_voice, response_format="wav"),
        provider=SimpleNamespace(api_base=speech_api_base),
    )
    transcription = SimpleNamespace(
        model=SimpleNamespace(name=stt_model),
        provider=SimpleNamespace(api_base="wss://api.mistral.ai"),
    )
    current = SimpleNamespace(speech=speech, transcription=transcription)
    return SimpleNamespace(
        id=session_id,
        app_server=SimpleNamespace(resources=SimpleNamespace(config=SimpleNamespace(current=current))),
    )


def make_mistral_error(status_code, body='{"message":"boom","type":"err","code":"123"}'):
    req = httpx2.Request("POST", "https://api.mistral.ai/v1/audio/speech")
    res = httpx2.Response(status_code=status_code, content=body.encode("utf-8"), request=req)
    return MistralError("mistral error " + SECRET_EXC, res, body)


class FakeAudioMistral:
    def __init__(self, speech_fn=None, stt_fn=None, voices_fn=None, realtime_fn=None, instances=None):
        self.speech_fn = speech_fn
        self.stt_fn = stt_fn
        self.voices_fn = voices_fn
        self.realtime_fn = realtime_fn
        self.instances = instances if instances is not None else []

    def __call__(self, **kwargs):
        recorder = SimpleNamespace(
            kwargs=kwargs, speech_calls=[], stt_calls=[], voices_calls=[], realtime_calls=[],
        )
        self.instances.append(recorder)

        async def speech_complete(**ckwargs):
            recorder.speech_calls.append(ckwargs)
            return await self.speech_fn(**ckwargs)

        async def stt_complete(**ckwargs):
            recorder.stt_calls.append(ckwargs)
            return await self.stt_fn(**ckwargs)

        async def voices_list(**ckwargs):
            recorder.voices_calls.append(ckwargs)
            return await self.voices_fn(**ckwargs)

        async def transcribe_stream(**ckwargs):
            recorder.realtime_calls.append(ckwargs)
            async for ev in self.realtime_fn(**ckwargs):
                yield ev

        return SimpleNamespace(
            audio=SimpleNamespace(
                speech=SimpleNamespace(complete_async=speech_complete),
                transcriptions=SimpleNamespace(complete_async=stt_complete),
                voices=SimpleNamespace(list_async=voices_list),
                realtime=SimpleNamespace(transcribe_stream=transcribe_stream),
            )
        )


class FakeHttpClient:
    def __init__(self, instances):
        self.instances = instances

    def __call__(self, **kwargs):
        client = self
        recorder = SimpleNamespace(kwargs=kwargs, entered=False, exited=False)
        client.instances.append(recorder)

        class _CM:
            async def __aenter__(self):
                recorder.entered = True
                return recorder

            async def __aexit__(self, exc_type, exc, tb):
                recorder.exited = True
                return False

        return _CM()


class VibeAudioTest(unittest.TestCase):
    def setUp(self):
        class LocalAgent(VibeAcpAgent):
            async def ext_method(self, method, params):
                raise RequestError.method_not_found(f"_{method}")

            def _get_session(self, session_id):
                if session_id != self._session.id:
                    raise InvalidRequestError("Unknown session")
                return self._session

        self.agent_class = LocalAgent
        self.orig_init = Adapter.__init__
        self.orig_mcp = Adapter._start_mcp_discovery
        self.addCleanup(self._restore_adapter)

        def stub_init(adapter_self, session_id, config):
            adapter_self._session = SimpleNamespace(session_id=session_id)
            adapter_self._adapter_config = config

        Adapter.__init__ = stub_init
        VNC.install(self.agent_class)
        self.agent = self.agent_class.__new__(self.agent_class)

    def _restore_adapter(self):
        Adapter.__init__ = self.orig_init
        Adapter._start_mcp_discovery = self.orig_mcp

    def _attach(self, session, config):
        self.agent._session = session
        self._adapter = Adapter(session.id, config)
        return self._adapter

    def test_validate_tts_params_accepts_valid_and_rejects_bad_without_echo(self):
        valid = VNC.validate_tts_params({"text": "  Hello world  "})
        self.assertEqual(
            valid,
            {
                "text": "Hello world",
                "model": None,
                "voice": None,
                "format": "mp3",
                "timeout": 120.0,
                "stream": False,
            },
        )
        valid_stream = VNC.validate_tts_params({"text": "hi", "stream": True})
        self.assertTrue(valid_stream["stream"])
        valid_full = VNC.validate_tts_params({
            "text": "a" * VNC.MAX_TTS_TEXT_CHARS,
            "model": "voxtral-mini-tts-latest:v1",
            "voice": "gb_jane_neutral",
            "format": "OPUS",
            "timeout": 45,
        })
        self.assertEqual(valid_full["format"], "opus")
        self.assertEqual(valid_full["timeout"], 45.0)

        bad_cases = [
            "not-a-dict",
            {},
            {"text": "   \t\n  "},
            {"text": 123},
            {"text": SECRET_TEXT * 400},
            {"text": "ok", "format": "ogg"},
            {"text": "ok", "format": SECRET_TEXT},
            {"text": "ok", "format": 42},
            {"text": "ok", "model": "bad model;rm"},
            {"text": "ok", "model": "m" * 81},
            {"text": "ok", "model": SECRET_TEXT + "\n"},
            {"text": "ok", "voice": "bad voice!"},
            {"text": "ok", "voice": "v" * 81},
            {"text": "ok", "timeout": True},
            {"text": "ok", "timeout": 0},
            {"text": "ok", "timeout": 3601},
            {"text": "ok", "timeout": float("nan")},
            {"text": "ok", "timeout": float("inf")},
            {"text": "ok", "timeout": "10"},
        ]
        for case in bad_cases:
            with self.subTest(case=type(case).__name__ if isinstance(case, dict) else case):
                with self.assertRaises(ValueError) as ctx:
                    VNC.validate_tts_params(case)
                self.assertNotIn(SECRET_TEXT, str(ctx.exception))

    def test_validate_stt_params_accepts_valid_and_rejects_bad_without_echo(self):
        raw = b"OggS-fake-audio-bytes"
        b64 = base64.b64encode(raw).decode("ascii")
        b64_wrapped = f" {b64[:8]}\n\t{b64[8:]}\r\n"
        valid = VNC.validate_stt_params({
            "audioBase64": b64_wrapped,
            "fileName": r"C:\tmp\..\voice_note-1.wav",
            "model": "voxtral-mini-latest",
            "language": "en-US",
            "timeout": 30,
        })
        self.assertEqual(valid["audio_bytes"], raw)
        self.assertEqual(valid["file_name"], "voice_note-1.wav")
        self.assertEqual(valid["model"], "voxtral-mini-latest")
        self.assertEqual(valid["language"], "en-US")
        self.assertEqual(valid["timeout"], 30.0)

        for odd_name in ("..", ".", "bad name\r\n.mp3", "x" * 121, "", None, 123, "dir/"):
            with self.subTest(fileName=odd_name):
                res = VNC.validate_stt_params({"audioBase64": b64, "fileName": odd_name})
                self.assertEqual(res["file_name"], "audio.ogg")

        oversized_b64 = "A" * (VNC.MAX_STT_AUDIO_B64_BYTES + 4)
        decoded_too_big = base64.b64encode(b"\x00" * (VNC.MAX_STT_AUDIO_BYTES + 1)).decode("ascii")
        self.assertLessEqual(len(decoded_too_big), VNC.MAX_STT_AUDIO_B64_BYTES)

        bad_cases = [
            "not-a-dict",
            {},
            {"audioBase64": 123},
            {"audioBase64": "  \n  "},
            {"audioBase64": SECRET_B64},
            {"audioBase64": oversized_b64},
            {"audioBase64": decoded_too_big},
            {"audioBase64": b64, "model": "bad model!"},
            {"audioBase64": b64, "language": "a"},
            {"audioBase64": b64, "language": "en;drop"},
            {"audioBase64": b64, "language": "x" * 17},
            {"audioBase64": b64, "timeout": False},
            {"audioBase64": b64, "timeout": 0.5},
            {"audioBase64": b64, "timeout": 4000},
            {"audioBase64": b64, "timeout": float("inf")},
        ]
        for case in bad_cases:
            with self.subTest(case=list(case.keys()) if isinstance(case, dict) else case):
                with self.assertRaises(ValueError) as ctx:
                    VNC.validate_stt_params(case)
                self.assertNotIn(SECRET_B64, str(ctx.exception))

    def test_validate_stt_params_checks_raw_b64_length_before_stripping_whitespace(self):
        padded = (" " * (VNC.MAX_STT_AUDIO_B64_BYTES + 1)) + "QQ=="
        with self.assertRaises(ValueError) as ctx:
            VNC.validate_stt_params({"audioBase64": padded})
        self.assertEqual(str(ctx.exception), "STT audio data exceeds maximum size")

    def test_audio_server_url_prefers_custom_speech_base_else_strips_v1(self):
        cfg = SimpleNamespace(base_url="http://127.0.0.1:8080/v1")
        custom_sess = make_session(speech_api_base="https://speech.example.test/")
        self.assertEqual(VNC.audio_server_url(cfg, custom_sess), "https://speech.example.test")

        default_sess = make_session(speech_api_base="https://api.mistral.ai")
        self.assertEqual(VNC.audio_server_url(cfg, default_sess), "http://127.0.0.1:8080")

        default_slash_sess = make_session(speech_api_base="https://api.mistral.ai/")
        self.assertEqual(VNC.audio_server_url(cfg, default_slash_sess), "http://127.0.0.1:8080")

        wss_sess = make_session(speech_api_base="wss://speech.example.test")
        cfg_v2 = SimpleNamespace(base_url="https://proxy.example.test/mistral/v2/chat/completions")
        self.assertEqual(VNC.audio_server_url(cfg_v2, wss_sess), "https://proxy.example.test/mistral")

        bad_cfg = SimpleNamespace(base_url="wss://api.mistral.ai")
        self.assertEqual(VNC.audio_server_url(bad_cfg, wss_sess), "https://api.mistral.ai")
        self.assertEqual(VNC.audio_server_url(SimpleNamespace(), None), "https://api.mistral.ai")

    def _make_patched_agent(self, session, config, mistral_cls, http_cls, user_agent="vibe-test-ua"):
        class PatchedAgent(VibeAcpAgent):
            async def ext_method(self, method, params):
                raise RequestError.method_not_found(f"_{method}")

            def _get_session(self, session_id):
                if session_id != self._session.id:
                    raise InvalidRequestError("Unknown session")
                return self._session

        Adapter.__init__ = self.orig_init

        def stub_init(adapter_self, session_id, cfg):
            adapter_self._session = SimpleNamespace(session_id=session_id)
            adapter_self._adapter_config = cfg

        Adapter.__init__ = stub_init
        with patch("mistralai.client.Mistral", mistral_cls), \
                patch("vibe.utils.http.VibeAsyncHTTPClient", http_cls), \
                patch("vibe.utils.http.get_user_agent", return_value=user_agent):
            VNC.install(PatchedAgent)
        agent = PatchedAgent.__new__(PatchedAgent)
        agent._session = session
        self._adapter = Adapter(session.id, config)
        return agent

    def test_tts_happy_path_uses_session_defaults_and_headers(self):
        creds = FakeCredentials([make_snapshot(follow_redirects=False)])
        session = make_session(speech_api_base="https://custom-tts.example.test/")
        config = make_config(creds)

        expected_audio = base64.b64encode(b"ID3fake-mp3").decode("ascii")
        mistral_instances = []
        http_instances = []

        async def speech_fn(**kwargs):
            return SimpleNamespace(audio_data=expected_audio)

        agent = self._make_patched_agent(
            session, config, FakeAudioMistral(speech_fn=speech_fn, instances=mistral_instances),
            FakeHttpClient(http_instances))
        result = asyncio.run(agent.ext_method(VNC.TTS_METHOD, {
            "sessionId": session.id,
            "text": "Hello from Voxtral",
            "format": "mp3",
        }))

        self.assertEqual(result, {
            "audioBase64": expected_audio,
            "format": "mp3",
            "model": "voxtral-session-tts",
            "voice": "fr_alice_neutral",
        })
        self.assertEqual(len(http_instances), 1)
        self.assertTrue(http_instances[0].entered and http_instances[0].exited)
        self.assertFalse(http_instances[0].kwargs["follow_redirects"])
        self.assertEqual(len(mistral_instances), 1)
        mk = mistral_instances[0].kwargs
        self.assertEqual(mk["api_key"], "")
        self.assertEqual(mk["server_url"], "https://custom-tts.example.test")
        self.assertEqual(mk["retry_config"].strategy, "none")
        self.assertFalse(mk["retry_config"].retry_connection_errors)
        self.assertEqual(mk["timeout_ms"], 120_000)
        sc = mistral_instances[0].speech_calls[0]
        self.assertEqual(sc["model"], "voxtral-session-tts")
        self.assertEqual(sc["input"], "Hello from Voxtral")
        self.assertEqual(sc["voice_id"], "fr_alice_neutral")
        self.assertEqual(sc["response_format"], "mp3")
        self.assertEqual(sc["http_headers"]["user-agent"], "vibe-test-ua")
        self.assertEqual(sc["http_headers"]["Authorization"], f"Bearer {SECRET_HEADER}")

    def test_stt_happy_path_uploads_bytes_and_strips_asr_prefix(self):
        creds = FakeCredentials([make_snapshot(follow_redirects=True)])
        session = make_session(stt_model="voxtral-mini-transcribe-realtime-2602")
        config = make_config(creds, base_url="http://127.0.0.1:9090/v1")

        raw_audio = b"RIFFfakewavbytes"
        audio_b64 = base64.b64encode(raw_audio).decode("ascii")
        mistral_instances = []
        http_instances = []

        async def stt_fn(**kwargs):
            return SimpleNamespace(text="Language en-US <ASR_TEXT>  Testing one two.", language="en-US")

        agent = self._make_patched_agent(
            session, config, FakeAudioMistral(stt_fn=stt_fn, instances=mistral_instances),
            FakeHttpClient(http_instances))
        result = asyncio.run(agent.ext_method(VNC.STT_METHOD, {
            "sessionId": session.id,
            "audioBase64": audio_b64,
            "fileName": "../../dir/note.wav",
            "language": "en",
        }))

        self.assertEqual(result, {
            "text": "Testing one two.",
            "model": VNC.DEFAULT_STT_MODEL,
            "language": "en-US",
        })
        self.assertEqual(mistral_instances[0].kwargs["server_url"], "http://127.0.0.1:9090")
        call = mistral_instances[0].stt_calls[0]
        self.assertEqual(call["model"], VNC.DEFAULT_STT_MODEL)
        self.assertEqual(call["file"], {"file_name": "note.wav", "content": raw_audio})
        self.assertEqual(call["language"], "en")
        self.assertEqual(call["http_headers"]["Authorization"], f"Bearer {SECRET_HEADER}")

        # Non-realtime session default is honored.
        session_batch = make_session(stt_model="voxtral-custom-batch")
        mistral_batch = []
        agent_batch = self._make_patched_agent(
            session_batch, config, FakeAudioMistral(stt_fn=stt_fn, instances=mistral_batch),
            FakeHttpClient([]))
        res_batch = asyncio.run(agent_batch.ext_method(VNC.STT_METHOD, {
            "sessionId": session_batch.id,
            "audioBase64": audio_b64,
        }))
        self.assertEqual(res_batch["model"], "voxtral-custom-batch")
        self.assertNotIn("language", mistral_batch[0].stt_calls[0])

    def test_audio_401_replays_once_only_on_revision_change(self):
        session = make_session()
        expected_audio = base64.b64encode(b"ok-mp3").decode("ascii")

        # Revision changed -> replay succeeds once.
        creds_changed = FakeCredentials([
            make_snapshot(token="tok-1", revision="rev-1"),
            make_snapshot(token="tok-2", revision="rev-2"),
        ])
        attempts = []

        async def speech_changed(**kwargs):
            attempts.append(kwargs["http_headers"]["Authorization"])
            if len(attempts) == 1:
                raise make_mistral_error(401, '{"detail":"Unauthorized"}')
            return SimpleNamespace(audio_data=expected_audio)

        agent = self._make_patched_agent(
            session, make_config(creds_changed), FakeAudioMistral(speech_fn=speech_changed),
            FakeHttpClient([]))
        res = asyncio.run(agent.ext_method(VNC.TTS_METHOD, {
            "sessionId": session.id, "text": "retry me",
        }))
        self.assertEqual(res["audioBase64"], expected_audio)
        self.assertEqual(attempts, ["Bearer tok-1", "Bearer tok-2"])
        self.assertEqual(creds_changed.reject_calls, [("rev-1", "http_unauthorized")])

        # Revision unchanged -> no replay, original 401 surfaces.
        creds_same = FakeCredentials([
            make_snapshot(token="tok-1", revision="rev-1"),
            make_snapshot(token="tok-1", revision="rev-1"),
        ])
        same_attempts = []

        async def speech_same(**kwargs):
            same_attempts.append(1)
            raise make_mistral_error(401, '{"detail":"Unauthorized"}')

        agent_same = self._make_patched_agent(
            session, make_config(creds_same), FakeAudioMistral(speech_fn=speech_same),
            FakeHttpClient([]))
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_same.ext_method(VNC.TTS_METHOD, {
                "sessionId": session.id, "text": "no retry",
            }))
        self.assertEqual(same_attempts, [1])
        self.assertEqual(creds_same.reject_calls, [("rev-1", "http_unauthorized")])
        self.assertEqual(ctx.exception.data["backend"]["status"], 401)
        self.assertNotIn(SECRET_EXC, str(ctx.exception.data))

    def test_audio_maps_auth_required_http_errors_network_and_watchdog_timeout(self):
        session = make_session()

        # Auth required
        auth_req = ProviderAuthRequired(
            reason="missing_token", provider="mistral", message="sign in required")
        agent = self._make_patched_agent(
            session, make_config(FakeCredentials([auth_req])), FakeAudioMistral(), FakeHttpClient([]))
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent.ext_method(VNC.TTS_METHOD, {"sessionId": session.id, "text": "hi"}))
        self.assertEqual(ctx.exception.data["backend"], {
            "status": 401,
            "message": "Mistral Vibe sign-in required",
            "type": "vibe_auth_required",
            "code": "missing_token",
        })

        # HTTP 429
        async def raise_429(**kwargs):
            raise make_mistral_error(429, '{"message":"Rate limited","type":"rate_limited","code":"1300"}')

        agent = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            FakeAudioMistral(speech_fn=raise_429), FakeHttpClient([]))
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent.ext_method(VNC.TTS_METHOD, {"sessionId": session.id, "text": "hi"}))
        self.assertEqual(ctx.exception.data["details"], "Mistral API error")
        self.assertEqual(ctx.exception.data["backend"], {
            "status": 429, "message": "Rate limited", "type": "rate_limited", "code": "1300",
        })
        self.assertNotIn(SECRET_EXC, repr(ctx.exception.data))

        # TransportError -> Network error
        async def raise_net(**kwargs):
            raise httpx2.ConnectError("secret host details " + SECRET_EXC)

        agent = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            FakeAudioMistral(speech_fn=raise_net), FakeHttpClient([]))
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent.ext_method(VNC.TTS_METHOD, {"sessionId": session.id, "text": "hi"}))
        self.assertEqual(ctx.exception.data["details"], "Network error")
        self.assertEqual(ctx.exception.data["backend"]["status"], None)
        self.assertNotIn(SECRET_EXC, repr(ctx.exception.data))

        # Watchdog timeout
        async def hang(**kwargs):
            await asyncio.sleep(5)

        class ShortWatchdog:
            def __init__(self, secs):
                self._cm = asyncio.timeout(0.02)

            async def __aenter__(self):
                return await self._cm.__aenter__()

            async def __aexit__(self, *args):
                return await self._cm.__aexit__(*args)

        agent = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            FakeAudioMistral(speech_fn=hang), FakeHttpClient([]))
        with patch.object(VNC, "_timeout", ShortWatchdog):
            with self.assertRaises(InvalidRequestError) as ctx:
                asyncio.run(agent.ext_method(VNC.TTS_METHOD, {
                    "sessionId": session.id, "text": "slow", "timeout": 17,
                }))
        self.assertEqual(ctx.exception.data, {"timeout": "total", "seconds": 17.0})

        # Unexpected exception sanitized to type(exc).__name__ only.
        async def boom(**kwargs):
            raise RuntimeError(SECRET_EXC)

        agent = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            FakeAudioMistral(speech_fn=boom), FakeHttpClient([]))
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent.ext_method(VNC.TTS_METHOD, {"sessionId": session.id, "text": "hi"}))
        self.assertEqual(ctx.exception.data, {"details": "Hermes TTS failed (RuntimeError)"})
        self.assertNotIn(SECRET_EXC, repr(ctx.exception.data))

        # Corrupt TTS response sanitized without echoing audio_data.
        async def corrupt(**kwargs):
            return SimpleNamespace(audio_data=SECRET_B64)

        agent = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            FakeAudioMistral(speech_fn=corrupt), FakeHttpClient([]))
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent.ext_method(VNC.TTS_METHOD, {"sessionId": session.id, "text": "hi"}))
        self.assertEqual(ctx.exception.data, {"details": "Hermes TTS failed (RuntimeError)"})
        self.assertNotIn(SECRET_B64, repr(ctx.exception.data))

    def test_validate_tts_stream_rejects_non_bool(self):
        for bad in ("true", 1, 0, [], {}):
            with self.subTest(stream=bad):
                with self.assertRaises(ValueError):
                    VNC.validate_tts_params({"text": "ok", "stream": bad})

    def test_validate_voices_params_and_list_voices_rpc_filters_sanitizes_caps(self):
        self.assertEqual(VNC.validate_voices_params({}), {"limit": 50, "timeout": 15.0})
        self.assertEqual(VNC.validate_voices_params({"limit": 10, "timeout": 30}), {"limit": 10, "timeout": 30.0})
        for bad in ("bad", {"limit": True}, {"limit": 0}, {"limit": 101}, {"limit": 1.5},
                    {"timeout": False}, {"timeout": 0.5}, {"timeout": 61}, {"timeout": float("nan")},
                    {"timeout": float("inf")}, {"timeout": "15"}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    VNC.validate_voices_params(bad)

        long_name = "Voice\x00\x1b\nBeta\t" + ("x" * 150)
        items = [
            SimpleNamespace(id="bad id!", name="Should Drop", languages=["en"], gender="female"),
            SimpleNamespace(id="v_one", name=long_name, languages=["en", "bad lang!", "fr-FR", 12], gender="female"),
            SimpleNamespace(id="v_two", name="   \x00\x07  ", languages="not-a-list", gender="other"),
            SimpleNamespace(id="v_three", name="Voice Gamma", languages=["de"], gender="neutral"),
        ]
        mistral_instances = []

        async def voices_fn(**kwargs):
            return SimpleNamespace(items=items)

        session = make_session()
        config = make_config(FakeCredentials([make_snapshot()]))
        agent = self._make_patched_agent(
            session, config, FakeAudioMistral(voices_fn=voices_fn, instances=mistral_instances),
            FakeHttpClient([]))
        res = asyncio.run(agent.ext_method(VNC.VOICES_METHOD, {"sessionId": session.id, "limit": 2, "timeout": 12}))
        expected_name = VNC._normalize_for_redaction(long_name)[:120].strip()
        self.assertEqual(res, {
            "voices": [
                {"id": "v_one", "name": expected_name, "languages": ["en", "fr-FR"], "gender": "female"},
                {"id": "v_two", "name": "v_two", "languages": [], "gender": None},
            ]
        })
        self.assertNotIn("\x00", res["voices"][0]["name"])
        self.assertNotIn("\x1b", res["voices"][0]["name"])
        self.assertNotIn("\n", res["voices"][0]["name"])
        call = mistral_instances[0].voices_calls[0]
        self.assertEqual(call["limit"], 2)
        self.assertEqual(call["offset"], 0)
        self.assertEqual(call["timeout_ms"], 12_000)
        self.assertEqual(call["http_headers"]["Authorization"], f"Bearer {SECRET_HEADER}")

    def test_tts_stream_supports_async_cm_and_bare_aiter_and_reschedules_watchdog(self):
        c1 = base64.b64encode(b"chunk-one").decode("ascii")
        c2 = base64.b64encode(b"chunk-two").decode("ascii")
        events = [
            SimpleNamespace(type="speech.audio.delta", audio_data=f" {c1}\n"),
            SimpleNamespace(type="speech.audio.delta", audio_data="   "),
            SimpleNamespace(type="speech.audio.done"),
            SimpleNamespace(type="speech.audio.delta", audio_data=c2),
        ]

        class AsyncCMEvents:
            def __init__(self, evs):
                self._evs = evs
                self.entered = False
                self.exited = False

            async def __aenter__(self):
                self.entered = True
                return self

            async def __aexit__(self, *args):
                self.exited = True
                return False

            def __aiter__(self):
                async def gen():
                    for ev in self._evs:
                        yield ev
                return gen()

        async def bare_aiter(evs):
            for ev in evs:
                yield ev

        class RecordingWatchdog:
            def __init__(self, secs):
                self._secs = secs
                self.rescheduled = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def reschedule(self, when):
                self.rescheduled.append(when)

            def expired(self):
                return False

        for mode in ("cm", "bare"):
            with self.subTest(mode=mode):
                updates = []
                watchdogs = []
                cm_obj = AsyncCMEvents(events)

                def make_wd(secs):
                    wd = RecordingWatchdog(secs)
                    watchdogs.append(wd)
                    return wd

                async def speech_fn(**kwargs):
                    self.assertTrue(kwargs["stream"])
                    return cm_obj if mode == "cm" else bare_aiter(events)

                session = make_session()
                agent = self._make_patched_agent(
                    session, make_config(FakeCredentials([make_snapshot()])),
                    FakeAudioMistral(speech_fn=speech_fn), FakeHttpClient([]))

                class FakeClient:
                    async def session_update(self, *, session_id, update):
                        updates.append((session_id, update))

                agent.client = FakeClient()
                with patch.object(VNC, "_timeout", make_wd):
                    res = asyncio.run(agent.ext_method(VNC.TTS_METHOD, {
                        "sessionId": session.id, "text": "Stream me", "format": "pcm",
                        "stream": True, "timeout": 20,
                    }))
                self.assertTrue(res["streamed"])
                self.assertEqual(res["chunks"], 2)
                self.assertEqual(res["format"], "pcm")
                self.assertEqual(res["model"], "voxtral-session-tts")
                self.assertEqual(res["voice"], "fr_alice_neutral")
                self.assertEqual(len(res["streamId"]), 32)
                self.assertEqual(len(updates), 2)
                self.assertEqual(updates[0][0], session.id)
                self.assertEqual(updates[0][1].field_meta, {"hermes_tts_chunk": c1, "streamId": res["streamId"]})
                self.assertEqual(updates[1][1].field_meta, {"hermes_tts_chunk": c2, "streamId": res["streamId"]})
                dumped = updates[0][1].model_dump(by_alias=True, exclude_none=True)
                self.assertEqual(dumped["_meta"]["hermes_tts_chunk"], c1)
                self.assertEqual(len(watchdogs[0].rescheduled), 2)
                if mode == "cm":
                    self.assertTrue(cm_obj.entered and cm_obj.exited)

    def test_tts_stream_unwraps_speech_stream_events_wrapper(self):
        from mistralai.client.models import (
            SpeechStreamAudioDelta,
            SpeechStreamDone,
            SpeechStreamEvents,
        )
        from mistralai.client.models.speech_v1_audio_speech_postop import (
            UnknownSpeechV1AudioSpeechPostData,
        )

        c1 = base64.b64encode(b"wrapped-1").decode("ascii")
        c2 = base64.b64encode(b"wrapped-2").decode("ascii")
        wrapped = [
            SpeechStreamEvents(
                event="speech.audio.delta",
                data=SpeechStreamAudioDelta(type="speech.audio.delta", audio_data=c1),
            ),
            SpeechStreamEvents(
                event="speech.audio.delta",
                data=UnknownSpeechV1AudioSpeechPostData(raw={"x": 1}),
            ),
            SpeechStreamEvents(
                event="speech.audio.done",
                data=SpeechStreamDone(
                    type="speech.audio.done",
                    usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
                ),
            ),
            SpeechStreamEvents(
                event="speech.audio.delta",
                data=SpeechStreamAudioDelta(type="speech.audio.delta", audio_data=c2),
            ),
        ]

        async def gen():
            for ev in wrapped:
                yield ev

        async def speech_fn(**kwargs):
            return gen()

        updates = []
        session = make_session()
        agent = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            FakeAudioMistral(speech_fn=speech_fn), FakeHttpClient([]))

        class FakeClient:
            async def session_update(self, *, session_id, update):
                updates.append(update)

        agent.client = FakeClient()
        res = asyncio.run(agent.ext_method(VNC.TTS_METHOD, {
            "sessionId": session.id, "text": "Wrap me", "format": "pcm", "stream": True, "timeout": 20,
        }))
        self.assertEqual(res["chunks"], 2)
        self.assertEqual([u.field_meta["hermes_tts_chunk"] for u in updates], [c1, c2])

    def test_tts_stream_rejects_invalid_base64_and_zero_chunks_without_echo(self):
        async def bad_b64_fn(**kwargs):
            async def gen():
                yield SimpleNamespace(type="speech.audio.delta", audio_data=SECRET_B64)
            return gen()

        async def empty_fn(**kwargs):
            async def gen():
                yield SimpleNamespace(type="speech.audio.done")
            return gen()

        session = make_session()
        for fn in (bad_b64_fn, empty_fn):
            with self.subTest(fn=fn.__name__):
                agent = self._make_patched_agent(
                    session, make_config(FakeCredentials([make_snapshot()])),
                    FakeAudioMistral(speech_fn=fn), FakeHttpClient([]))
                with self.assertRaises(RequestError) as ctx:
                    asyncio.run(agent.ext_method(VNC.TTS_METHOD, {
                        "sessionId": session.id, "text": "hi", "stream": True,
                    }))
                self.assertEqual(ctx.exception.data, {"details": "Hermes TTS failed (RuntimeError)"})
                self.assertNotIn(SECRET_B64, repr(ctx.exception.data))

    def test_validate_stt_stream_params_without_echo(self):
        sid = "a" * 32
        self.assertEqual(
            VNC.validate_stt_stream_start_params({}),
            {"model": None, "language": None, "timeout": 120.0},
        )
        self.assertEqual(
            VNC.validate_stt_stream_start_params({"model": "voxtral-rt", "language": "es", "timeout": 90}),
            {"model": "voxtral-rt", "language": "es", "timeout": 90.0},
        )
        for bad in ("bad", {"model": "bad model!"}, {"language": "x"}, {"timeout": True},
                    {"timeout": 0.5}, {"timeout": 301}, {"timeout": float("inf")}):
            with self.subTest(start_bad=bad):
                with self.assertRaises(ValueError):
                    VNC.validate_stt_stream_start_params(bad)

        raw = b"\x01\x02\x03\x04"
        b64 = base64.b64encode(raw).decode("ascii")
        self.assertEqual(
            VNC.validate_stt_stream_chunk_params({"streamId": sid, "audioBase64": f" {b64}\n"}),
            {"stream_id": sid, "audio_bytes": raw},
        )
        for bad in ("bad", {}, {"streamId": "A" * 32, "audioBase64": b64},
                    {"streamId": "abc", "audioBase64": b64},
                    {"streamId": sid, "audioBase64": SECRET_B64},
                    {"streamId": sid, "audioBase64": "   "}):
            with self.subTest(chunk_bad=type(bad).__name__):
                with self.assertRaises(ValueError) as ctx:
                    VNC.validate_stt_stream_chunk_params(bad)
                self.assertNotIn(SECRET_B64, str(ctx.exception))

        self.assertEqual(VNC.validate_stt_stream_end_params({"streamId": sid}), {"stream_id": sid, "timeout": 30.0})
        self.assertEqual(
            VNC.validate_stt_stream_end_params({"streamId": sid, "timeout": 60}),
            {"stream_id": sid, "timeout": 60.0},
        )
        for bad in ("bad", {}, {"streamId": "xyz"}, {"streamId": sid, "timeout": True},
                    {"streamId": sid, "timeout": 0}, {"streamId": sid, "timeout": 121}):
            with self.subTest(end_bad=bad):
                with self.assertRaises(ValueError):
                    VNC.validate_stt_stream_end_params(bad)

    def test_realtime_stt_lifecycle_deltas_empty_marker_benign_close_and_errors(self):
        from mistralai.extra.realtime import UnknownRealtimeEvent

        async def run_lifecycle():
            session = make_session(stt_model="voxtral-mini-transcribe-realtime-2602")
            pcm1 = b"\x00\x01" * 100
            pcm2 = b"\x02\x03" * 100
            seen_chunks = []
            seen_calls = []
            updates = []

            async def rt_happy(*, audio_stream, model, audio_format, http_headers, timeout_ms):
                seen_calls.append((model, audio_format.encoding, audio_format.sample_rate, http_headers, timeout_ms))
                async for chunk in audio_stream:
                    seen_chunks.append(chunk)
                    yield UnknownRealtimeEvent(type="session.created", content={})
                    yield SimpleNamespace(type="transcription.text.delta", text="Language en <asr_text> hello " if len(seen_chunks) == 1 else "world")
                yield SimpleNamespace(type="transcription.done")

            agent = self._make_patched_agent(
                session, make_config(FakeCredentials([make_snapshot()])),
                FakeAudioMistral(realtime_fn=rt_happy), FakeHttpClient([]))

            class FakeClient:
                async def session_update(self, *, session_id, update):
                    updates.append((session_id, update))

            agent.client = FakeClient()
            started = await agent.ext_method(VNC.STT_STREAM_START_METHOD, {"sessionId": session.id})
            sid = started["streamId"]
            self.assertEqual(started["model"], "voxtral-mini-transcribe-realtime-2602")
            for chunk in (pcm1, pcm2):
                ok = await agent.ext_method(VNC.STT_STREAM_CHUNK_METHOD, {
                    "sessionId": session.id, "streamId": sid,
                    "audioBase64": base64.b64encode(chunk).decode("ascii"),
                })
                self.assertEqual(ok, {"ok": True})
            ended = await agent.ext_method(VNC.STT_STREAM_END_METHOD, {"sessionId": session.id, "streamId": sid})
            self.assertEqual(ended, {"text": "hello world", "model": "voxtral-mini-transcribe-realtime-2602"})
            self.assertEqual(seen_chunks, [pcm1, pcm2])
            self.assertEqual(seen_calls[0][1], "pcm_s16le")
            self.assertEqual(seen_calls[0][2], 16000)
            self.assertEqual(len(updates), 2)
            self.assertEqual(updates[1][1].field_meta, {"hermes_stt_delta": "world", "streamId": sid})

            # Unknown streamId rejected.
            with self.assertRaises(InvalidRequestError):
                await agent.ext_method(VNC.STT_STREAM_END_METHOD, {"sessionId": session.id, "streamId": sid})

            # _EMPTY_RECORDING_MARKER -> benign empty completion.
            async def rt_empty(*, audio_stream, **kwargs):
                async for _ in audio_stream:
                    pass
                yield SimpleNamespace(
                    type="error",
                    error=SimpleNamespace(message="Cannot finalize before sending any audio bytes."),
                )

            agent_empty = self._make_patched_agent(
                session, make_config(FakeCredentials([make_snapshot()])),
                FakeAudioMistral(realtime_fn=rt_empty), FakeHttpClient([]))
            s_empty = await agent_empty.ext_method(VNC.STT_STREAM_START_METHOD, {"sessionId": session.id})
            end_empty = await agent_empty.ext_method(
                VNC.STT_STREAM_END_METHOD, {"sessionId": session.id, "streamId": s_empty["streamId"]})
            self.assertEqual(end_empty["text"], "")

            # Post-EOF "Connection is closed" -> benign teardown.
            async def rt_closed(*, audio_stream, **kwargs):
                async for _ in audio_stream:
                    pass
                yield SimpleNamespace(type="transcription.text.delta", text="partial ok")
                raise RuntimeError("Connection is closed")

            agent_closed = self._make_patched_agent(
                session, make_config(FakeCredentials([make_snapshot()])),
                FakeAudioMistral(realtime_fn=rt_closed), FakeHttpClient([]))
            s_closed = await agent_closed.ext_method(VNC.STT_STREAM_START_METHOD, {"sessionId": session.id})
            await agent_closed.ext_method(VNC.STT_STREAM_CHUNK_METHOD, {
                "sessionId": session.id, "streamId": s_closed["streamId"],
                "audioBase64": base64.b64encode(pcm1).decode("ascii"),
            })
            end_closed = await agent_closed.ext_method(
                VNC.STT_STREAM_END_METHOD, {"sessionId": session.id, "streamId": s_closed["streamId"]})
            self.assertEqual(end_closed["text"], "partial ok")

            # Mid-stream error -> propagated (sanitized from headers, never reads credential.token).
            class NoTokenSnapshot:
                headers = {"Authorization": f"Bearer {SECRET_HEADER}", "X-Custom-Key": "KEYMARK-custom-hdr"}
                revision = "rev-no-tok"
                follow_redirects = False

                @property
                def token(self):
                    raise AssertionError("credential.token must not be read")

            async def rt_err(*, audio_stream, **kwargs):
                yield SimpleNamespace(
                    type="error",
                    error=SimpleNamespace(message=f"Bad input {SECRET_HEADER} KEYMARK-custom-hdr"),
                )

            agent_err = self._make_patched_agent(
                session, make_config(FakeCredentials([NoTokenSnapshot()])),
                FakeAudioMistral(realtime_fn=rt_err), FakeHttpClient([]))
            s_err = await agent_err.ext_method(VNC.STT_STREAM_START_METHOD, {"sessionId": session.id})
            await asyncio.sleep(0.02)
            with self.assertRaises(RequestError) as ctx:
                await agent_err.ext_method(
                    VNC.STT_STREAM_END_METHOD, {"sessionId": session.id, "streamId": s_err["streamId"]})
            self.assertNotIn(SECRET_HEADER, repr(ctx.exception.data))
            self.assertNotIn("KEYMARK-custom-hdr", repr(ctx.exception.data))

        asyncio.run(run_lifecycle())

    def test_realtime_stt_lifetime_timeout_closes_http_client_and_sets_error(self):
        class ShortWatchdog:
            def __init__(self, secs):
                self._cm = asyncio.timeout(0.02)

            async def __aenter__(self):
                return await self._cm.__aenter__()

            async def __aexit__(self, *args):
                return await self._cm.__aexit__(*args)

        async def rt_hang(*, audio_stream, **kwargs):
            await asyncio.sleep(5)
            yield SimpleNamespace(type="transcription.done")

        async def run_timeout():
            session = make_session()
            http_instances = []
            agent = self._make_patched_agent(
                session, make_config(FakeCredentials([make_snapshot()])),
                FakeAudioMistral(realtime_fn=rt_hang), FakeHttpClient(http_instances))
            with patch.object(VNC, "_timeout", ShortWatchdog):
                started = await agent.ext_method(
                    VNC.STT_STREAM_START_METHOD, {"sessionId": session.id, "timeout": 10})
                await asyncio.sleep(0.08)
                self.assertEqual(len(http_instances), 1)
                self.assertTrue(http_instances[0].exited)
                with self.assertRaises(RequestError) as ctx:
                    await agent.ext_method(
                        VNC.STT_STREAM_END_METHOD,
                        {"sessionId": session.id, "streamId": started["streamId"]},
                    )
                self.assertEqual(ctx.exception.data, {"details": "Realtime transcription timed out"})

        asyncio.run(run_timeout())

    def test_realtime_stt_max_4_per_session_and_close_session_cleanup(self):
        async def run_limit_and_close():
            session = make_session()
            cancelled = []

            async def rt_hang(*, audio_stream, **kwargs):
                try:
                    async for _ in audio_stream:
                        pass
                except asyncio.CancelledError:
                    cancelled.append(True)
                    raise
                yield SimpleNamespace(type="transcription.done")

            closed_sessions = []

            class CloseableAgent(VibeAcpAgent):
                async def ext_method(self, method, params):
                    raise RequestError.method_not_found(f"_{method}")

                def _get_session(self, session_id):
                    if session_id != self._session.id:
                        raise InvalidRequestError("Unknown session")
                    return self._session

                async def close_session(self, session_id, **kwargs):
                    closed_sessions.append(session_id)
                    return None

            with patch("mistralai.client.Mistral", FakeAudioMistral(realtime_fn=rt_hang)), \
                    patch("vibe.utils.http.VibeAsyncHTTPClient", FakeHttpClient([])), \
                    patch("vibe.utils.http.get_user_agent", return_value="vibe-test-ua"):
                VNC.install(CloseableAgent)
                # Second install is idempotent for close_session wrapping.
                first_close = CloseableAgent.close_session
                VNC.install(CloseableAgent)
                self.assertIs(CloseableAgent.close_session, first_close)

            agent = CloseableAgent.__new__(CloseableAgent)
            agent._session = session
            self._adapter = Adapter(session.id, make_config(FakeCredentials([make_snapshot()])))

            sids = []
            for _ in range(4):
                res = await agent.ext_method(VNC.STT_STREAM_START_METHOD, {"sessionId": session.id})
                sids.append(res["streamId"])
            with self.assertRaises(InvalidRequestError):
                await agent.ext_method(VNC.STT_STREAM_START_METHOD, {"sessionId": session.id})

            await asyncio.sleep(0.01)
            await agent.close_session(session.id)
            self.assertEqual(closed_sessions, [session.id])
            self.assertEqual(len(cancelled), 4)
            # After cleanup, new stream can start immediately.
            fresh = await agent.ext_method(VNC.STT_STREAM_START_METHOD, {"sessionId": session.id})
            await agent.ext_method(VNC.STT_STREAM_END_METHOD, {"sessionId": session.id, "streamId": fresh["streamId"]})

        asyncio.run(run_limit_and_close())


if __name__ == "__main__":
    unittest.main()
