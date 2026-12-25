"""Hermes v1.0.8 integration tests for the standalone mistral-acp-voice companion plugin."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
VOICE_DIR = ROOT / "voice"
FAKE_OGG_OPUS = b"OggS\x00\x02" + b"\x00" * 20 + b"\x01\x13OpusHead\x01\x01\x38\x01\x80\xbb\x00\x00\x00\x00\x00"


def _load_voice_plugin(module_name="mistral_acp_voice_hermes_test"):
    for name in list(sys.modules):
        if name == module_name or name.startswith(module_name + "."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        module_name, VOICE_DIR / "__init__.py", submodule_search_locations=[str(VOICE_DIR)]
    )
    if spec is None or spec.loader is None:
        raise ImportError("Could not load voice/__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class VoiceHermesIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _register_voice(self):
        import agent.transcription_registry as stt_reg
        import agent.tts_registry as tts_reg

        tts_prev = tts_reg.snapshot_registration("mistral-acp")
        stt_prev = stt_reg.snapshot_registration("mistral-acp")

        voice = _load_voice_plugin()
        ctx = types.SimpleNamespace(
            register_tts_provider=tts_reg.register_provider,
            register_transcription_provider=stt_reg.register_provider,
        )
        voice.register(ctx)
        self.addCleanup(tts_reg.restore_registration, "mistral-acp", tts_reg.get_provider("mistral-acp"), tts_prev)
        self.addCleanup(stt_reg.restore_registration, "mistral-acp", stt_reg.get_provider("mistral-acp"), stt_prev)
        return voice, tts_reg, stt_reg

    def test_manifest_valid_and_does_not_collide_with_root(self):
        from hermes_cli.plugins_discovery import scan_directory
        from hermes_cli.plugins_manifest import parse_manifest_file, requires_hermes_error

        manifest = parse_manifest_file(VOICE_DIR / "plugin.yaml", VOICE_DIR, "user", "")
        self.assertIsNotNone(manifest)
        self.assertEqual(manifest.name, "mistral-acp-voice")
        self.assertEqual(manifest.kind, "standalone")
        self.assertEqual(manifest.version, "1.3.0")
        self.assertIsNone(requires_hermes_error(manifest))

        plugins_root = self.tmp / "plugins"
        nested = plugins_root / "mistral-acp"
        (nested / "voice").mkdir(parents=True)
        shutil.copyfile(ROOT / "plugin.yaml", nested / "plugin.yaml")
        shutil.copyfile(VOICE_DIR / "plugin.yaml", nested / "voice" / "plugin.yaml")
        found = scan_directory(plugins_root, source="user")
        names = [item.name for item in found]
        self.assertLessEqual(names.count("mistral-acp-voice"), 1)
        self.assertNotIn("mistral-acp-voice", names)

    def test_register_populates_tts_and_stt_registries_without_builtin_collision(self):
        voice, tts_reg, stt_reg = self._register_voice()
        tts_provider = tts_reg.get_provider("mistral-acp")
        stt_provider = stt_reg.get_provider("mistral-acp")
        self.assertIsInstance(tts_provider, voice.MistralACPTTSProvider)
        self.assertIsInstance(stt_provider, voice.MistralACPSTTProvider)

    def test_tts_tool_routes_to_mistral_acp_and_delivers_native_opus_voice_bubble(self):
        import tools.tts_tool as tts_tool

        voice, _, _ = self._register_voice()
        out_path = self.tmp / "reply.ogg"
        seen = {}

        def fake_call_tts(text, *, voice=None, model=None, fmt="mp3", timeout=120.0):
            seen.update(text=text, voice=voice, model=model, fmt=fmt)
            return FAKE_OGG_OPUS

        def fail_convert(path):
            raise AssertionError(f"ffmpeg conversion must be skipped for native Ogg/Opus: {path}")

        with patch("hermes_cli.plugins._ensure_plugins_discovered", return_value=None), \
                patch.object(voice._audio, "pool_home", return_value="/home/local"), \
                patch.object(voice._audio, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(voice._audio, "call_tts", side_effect=fake_call_tts), \
                patch.object(tts_tool, "_convert_to_opus", side_effect=fail_convert):
            raw = tts_tool._text_to_speech_single(
                "Hello from Voxtral",
                str(out_path),
                provider="mistral-acp",
                tts_config={"provider": "mistral-acp", "output_format": "mp3"},
                command_provider_config=None,
                want_opus=True,
                instructions=None,
            )

        payload = json.loads(raw)
        self.assertTrue(payload["success"])
        self.assertEqual(payload["provider"], "mistral-acp")
        self.assertTrue(payload["voice_compatible"])
        self.assertTrue(payload["media_tag"].startswith("[[audio_as_voice]]\n"))
        self.assertTrue(payload["file_path"].endswith(".ogg"))
        self.assertEqual(Path(payload["file_path"]).read_bytes(), FAKE_OGG_OPUS)
        self.assertEqual(seen["fmt"], "opus")

    def test_transcribe_audio_routes_to_mistral_acp_and_handles_failures(self):
        import speech.transcription.transcriber as transcriber

        voice, _, _ = self._register_voice()
        audio_path = self.tmp / "voice_note.ogg"
        audio_path.write_bytes(FAKE_OGG_OPUS)
        route = ("mistral-acp", {"provider": "mistral-acp"})

        with patch("hermes_cli.plugins._ensure_plugins_discovered", return_value=None), \
                patch.object(voice._audio, "pool_home", return_value="/home/local"), \
                patch.object(voice._audio, "resolve_launcher", return_value="/usr/bin/true"):
            with patch.object(
                voice._audio,
                "call_stt",
                return_value={"text": "hola mundo", "model": "voxtral-mini-latest", "language": "es"},
            ):
                ok = transcriber.transcribe_audio(str(audio_path), route=route)
            self.assertEqual(
                ok,
                {"success": True, "transcript": "hola mundo", "provider": "mistral-acp"},
            )

            for exc in (
                voice._audio.AudioBackendError("auth failed", 401, {"error": {}}),
                voice._audio.AudioNotStarted("not started"),
            ):
                with self.subTest(exc=type(exc).__name__):
                    with patch.object(voice._audio, "call_stt", side_effect=exc):
                        failed = transcriber.transcribe_audio(str(audio_path), route=route)
                    self.assertFalse(failed["success"])
                    self.assertEqual(failed["transcript"], "")
                    self.assertEqual(failed["provider"], "mistral-acp")
                    self.assertTrue(failed.get("error"))

    def test_foreign_profile_reports_unavailable_in_hermes(self):
        import speech.transcription.transcriber as transcriber

        voice, tts_reg, stt_reg = self._register_voice()
        audio_path = self.tmp / "foreign.ogg"
        audio_path.write_bytes(FAKE_OGG_OPUS)
        route = ("mistral-acp", {"provider": "mistral-acp"})

        with patch("hermes_cli.plugins._ensure_plugins_discovered", return_value=None), \
                patch.object(voice._audio, "pool_home", return_value=None), \
                patch.object(voice._audio, "resolve_launcher", return_value="/usr/bin/true"):
            self.assertFalse(tts_reg.get_provider("mistral-acp").is_available())
            self.assertFalse(stt_reg.get_provider("mistral-acp").is_available())
            res = transcriber.transcribe_audio(str(audio_path), route=route)

        self.assertFalse(res["success"])
        self.assertEqual(res["provider"], "mistral-acp")
        self.assertTrue(res.get("error"))

    def test_register_reads_voice_config_options(self):
        import agent.transcription_registry as stt_reg
        import agent.tts_registry as tts_reg

        tts_prev = tts_reg.snapshot_registration("mistral-acp")
        stt_prev = stt_reg.snapshot_registration("mistral-acp")
        voice = _load_voice_plugin()
        config_values = {
            "enable_pcm_streaming": False,
            "pcm_sample_rate": 16000,
            "enable_realtime_stt": False,
        }
        seen_keys = []

        def get_config(key, default=None):
            seen_keys.append(key)
            return config_values.get(key, default)

        ctx = types.SimpleNamespace(
            get_config=get_config,
            register_tts_provider=tts_reg.register_provider,
            register_transcription_provider=stt_reg.register_provider,
        )
        voice.register(ctx)
        self.addCleanup(tts_reg.restore_registration, "mistral-acp", tts_reg.get_provider("mistral-acp"), tts_prev)
        self.addCleanup(stt_reg.restore_registration, "mistral-acp", stt_reg.get_provider("mistral-acp"), stt_prev)

        tts_provider = tts_reg.get_provider("mistral-acp")
        stt_provider = stt_reg.get_provider("mistral-acp")
        self.assertEqual(seen_keys, ["enable_pcm_streaming", "pcm_sample_rate", "enable_realtime_stt"])
        self.assertFalse(tts_provider.streams_pcm)
        self.assertEqual(tts_provider.stream_sample_rate, 16000)
        self.assertFalse(stt_provider.streaming_capable)

    def test_open_stream_session_returns_real_hermes_transcription_stream_session(self):
        from agent.transcription_provider import TranscriptionStreamSession

        voice, _, stt_reg = self._register_voice()
        stt_provider = stt_reg.get_provider("mistral-acp")
        self.assertTrue(stt_provider.streaming_capable)
        with patch.object(voice._audio, "pool_home", return_value="/home/local"):
            session = stt_provider.open_stream_session(language="en")
        self.assertIsInstance(session, TranscriptionStreamSession)
        res = session.finalize()
        self.assertEqual(res, {"success": True, "transcript": "", "provider": "mistral-acp"})

    def test_tts_provider_satisfies_hermes_pcm_streaming_opt_in(self):
        import speech.synthesis.plugins as synth_plugins

        voice, tts_reg, _ = self._register_voice()
        tts_provider = tts_reg.get_provider("mistral-acp")
        self.assertTrue(tts_provider.streams_pcm)
        self.assertEqual(tts_provider.stream_sample_rate, 24000)

        with patch("hermes_cli.plugins._ensure_plugins_discovered", return_value=None), \
                patch.object(voice._audio, "pool_home", return_value="/home/local"), \
                patch.object(voice._audio, "resolve_launcher", return_value="/usr/bin/true"):
            found = synth_plugins._plugin_pcm_streaming_provider("mistral-acp", {"provider": "mistral-acp"})
        self.assertIsNotNone(found)
        self.assertIs(found[0], tts_provider)
        self.assertEqual(found[1], 24000)


if __name__ == "__main__":
    unittest.main()
