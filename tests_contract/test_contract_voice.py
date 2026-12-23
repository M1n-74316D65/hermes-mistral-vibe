"""End-to-end contract tests: voice/acp_audio.py -> vibe-acp-local --hermes-native -> real Vibe 3.2.8 -> FakeMistral."""
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import fake_mistral
except ImportError:
    from tests_contract import fake_mistral

ROOT = Path(__file__).resolve().parent.parent
KEY = "KEYMARK-not-a-real-provider-key"
SAMPLE_UPLOAD_BYTES = b"OggS\x00\x02sample-upload-audio-bytes-123456"
CONFIG = """enable_update_checks = false
api_timeout = 5.0
api_retry_max_elapsed_time = 2.0
vibe_base_url = "{base}"
vibe_code_sessions_base_url = "{base}"

[[providers]]
name = "mistral"
api_base = "{base}/v1"
api_key_env_var = "MISTRAL_API_KEY"
backend = "mistral"
browser_auth_base_url = "{base}"
browser_auth_api_base_url = "{base}"
"""


def _load_acp_audio():
    name = "mistral_acp_voice_contract_audio"
    spec = importlib.util.spec_from_file_location(name, ROOT / "voice" / "acp_audio.py")
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load voice/acp_audio.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class VibeVoiceContractTest(unittest.TestCase):
    def _setup_env(self, scenario="text", *, error_status=None, error_body=None, audio_bytes=None, transcript_text=None):
        fake = fake_mistral.FakeMistral(
            scenario,
            error_status=error_status,
            error_body=error_body,
            audio_bytes=audio_bytes,
            transcript_text=transcript_text,
        )
        self.addCleanup(fake.stop)
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        vibe_home = tmp / "vibe-home"
        tools = tmp / "tools"
        home = tmp / "home"
        hermes_home = tmp / "hermes-home"
        cwd = tmp / "cwd"
        for folder in (vibe_home, tools, home, hermes_home, cwd):
            folder.mkdir()
        (vibe_home / ".env").write_text(f"MISTRAL_API_KEY={KEY}\n", encoding="utf-8")
        (vibe_home / "config.toml").write_text(CONFIG.format(base=fake.base_url), encoding="utf-8")
        (tools / "mistral-vibe").symlink_to(sys.prefix)

        acp_audio = _load_acp_audio()
        pool = acp_audio.AudioPool(limit=2, idle_seconds=300, max_leases=50)
        self.addCleanup(pool.close)

        env = {
            "HOME": str(home),
            "HERMES_HOME": str(hermes_home),
            "VIBE_HOME": str(vibe_home),
            "MISTRAL_ACP_VIBE_HOME": str(vibe_home),
            "MISTRAL_ACP_VIBE_TOOL_DIR": str(tools),
            "MISTRAL_ACP_LAUNCHER": str(ROOT / "vibe-acp-local"),
            "VIBE_TEST_DISABLE_KEYRING": "1",
        }
        return fake, acp_audio, pool, env, str(hermes_home)

    def test_tts_end_to_end_opus_and_mp3(self):
        expected = b"OggS\x00\x02real-contract-audio-payload"
        fake, acp_audio, pool, env, hhome = self._setup_env(audio_bytes=expected)
        with patch.dict(os.environ, env, clear=False), \
                patch.object(acp_audio, "POOL", pool), \
                patch.object(acp_audio, "pool_home", return_value=hhome):
            opus_out = acp_audio.call_tts("Hello opus", fmt="opus", timeout=30.0)
            mp3_out = acp_audio.call_tts("Hello mp3", fmt="mp3", timeout=30.0)

        self.assertEqual(opus_out, expected)
        self.assertEqual(mp3_out, expected)
        posts = fake.speech_posts()
        self.assertEqual(len(posts), 2)
        self.assertEqual(posts[0]["json"]["response_format"], "opus")
        self.assertEqual(posts[1]["json"]["response_format"], "mp3")
        for post in posts:
            self.assertEqual(post["headers"]["authorization"], f"Bearer {KEY}")
            self.assertIn("Mistral-Vibe/", post["headers"]["user-agent"])

    def test_stt_end_to_end_multipart_upload_and_language(self):
        fake, acp_audio, pool, env, hhome = self._setup_env(transcript_text="Hello from voice")
        with patch.dict(os.environ, env, clear=False), \
                patch.object(acp_audio, "POOL", pool), \
                patch.object(acp_audio, "pool_home", return_value=hhome):
            res = acp_audio.call_stt(
                SAMPLE_UPLOAD_BYTES,
                file_name="note.ogg",
                language="es",
                timeout=30.0,
            )

        self.assertEqual(res["text"], "Hello from voice")
        self.assertEqual(res["model"], "voxtral-mini-latest")
        self.assertEqual(res["language"], "es")
        posts = fake.transcription_posts()
        self.assertEqual(len(posts), 1)
        mp = posts[0]["multipart"]
        self.assertEqual(mp["file_name"], "note.ogg")
        self.assertEqual(mp["file_size"], len(SAMPLE_UPLOAD_BYTES))
        self.assertEqual(mp["file_bytes"], SAMPLE_UPLOAD_BYTES)
        self.assertEqual(mp["fields"]["language"], "es")
        self.assertEqual(mp["fields"]["model"], "voxtral-mini-latest")
        self.assertEqual(posts[0]["headers"]["authorization"], f"Bearer {KEY}")
        self.assertIn("Mistral-Vibe/", posts[0]["headers"]["user-agent"])

    def test_audio_pool_reuses_one_vibe_process_across_tts_and_stt(self):
        fake, acp_audio, pool, env, hhome = self._setup_env()
        with patch.dict(os.environ, env, clear=False), \
                patch.object(acp_audio, "POOL", pool), \
                patch.object(acp_audio, "pool_home", return_value=hhome):
            acp_audio.call_tts("Warm start", fmt="mp3", timeout=30.0)
            self.assertEqual(len(pool.idle), 1)
            worker = next(iter(pool.idle.values()))
            pid_after_tts = worker.proc.pid

            acp_audio.call_stt(SAMPLE_UPLOAD_BYTES, file_name="warm.ogg", timeout=30.0)
            self.assertEqual(len(pool.idle), 1)
            pid_after_stt = next(iter(pool.idle.values())).proc.pid

        self.assertEqual(pid_after_tts, pid_after_stt)
        pool.close()
        self.assertEqual(len(pool.idle), 0)
        self.assertIsNotNone(worker.proc.poll())

    def test_audio_http_errors_and_network_drop_never_leak_key(self):
        cases = (
            ("http_error", 401, {"detail": "Unauthorized"}, 401),
            ("http_error", 402, {"message": "API budget exhausted", "type": "billing", "code": "2303"}, 402),
            ("429_always", None, None, 429),
            ("drop", None, None, None),
        )
        for scenario, status, body, expected_status in cases:
            with self.subTest(scenario=scenario, status=status):
                fake, acp_audio, pool, env, hhome = self._setup_env(
                    scenario=scenario,
                    error_status=status,
                    error_body=body,
                )
                with patch.dict(os.environ, env, clear=False), \
                        patch.object(acp_audio, "POOL", pool), \
                        patch.object(acp_audio, "pool_home", return_value=hhome):
                    if expected_status is not None:
                        with self.assertRaises(acp_audio.AudioBackendError) as ctx:
                            acp_audio.call_tts("Trigger error", fmt="mp3", timeout=30.0)
                        self.assertEqual(ctx.exception.status_code, expected_status)
                    else:
                        with self.assertRaises(acp_audio.AudioConnectionError) as ctx:
                            acp_audio.call_tts("Trigger drop", fmt="mp3", timeout=30.0)
                self.assertNotIn(KEY, str(ctx.exception))
                self.assertNotIn("Trigger error", str(ctx.exception))
                self.assertNotIn(SAMPLE_UPLOAD_BYTES.decode("latin-1"), str(ctx.exception))
                pool.close()
                fake.stop()


if __name__ == "__main__":
    unittest.main()
