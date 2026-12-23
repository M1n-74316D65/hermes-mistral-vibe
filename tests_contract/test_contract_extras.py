"""End-to-end contract tests: extras/acp_extras.py -> vibe-acp-local --hermes-native -> real Vibe 3.2.8 -> FakeMistral."""
import base64
import importlib.util
import json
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
FAKE_KEY = "KEYMARK-not-a-real-provider-key"
SAMPLE_PDF_BYTES = b"%PDF-1.4\n1 0 obj<<>>endobj\n%%EOF\n"
SAMPLE_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde"
)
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


def _load_acp_extras():
    name = "mistral_acp_extras_contract"
    spec = importlib.util.spec_from_file_location(name, ROOT / "extras" / "acp_extras.py")
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load extras/acp_extras.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class VibeExtrasContractTest(unittest.TestCase):
    def _setup_env(
        self,
        scenario="text",
        *,
        error_status=None,
        error_body=None,
        web_search_response=None,
        ocr_response=None,
        subscription_response=None,
        budget_response=None,
        budget_status=None,
    ):
        fake = fake_mistral.FakeMistral(
            scenario,
            error_status=error_status,
            error_body=error_body,
            web_search_response=web_search_response,
            ocr_response=ocr_response,
            subscription_response=subscription_response,
            budget_response=budget_response,
            budget_status=budget_status,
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
        (vibe_home / ".env").write_text(f"MISTRAL_API_KEY={FAKE_KEY}\n", encoding="utf-8")
        (vibe_home / "config.toml").write_text(CONFIG.format(base=fake.base_url), encoding="utf-8")
        (tools / "mistral-vibe").symlink_to(sys.prefix)

        acp_extras = _load_acp_extras()
        pool = acp_extras.ExtrasPool(limit=2, idle_seconds=300, max_leases=50)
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
        return fake, acp_extras, pool, env, str(hermes_home)

    def test_e2e_web_search_and_memory_only_rejection(self):
        query = "sentinel-query-alpha-99"
        fake, acp_extras, pool, env, hhome = self._setup_env()
        with patch.dict(os.environ, env, clear=False), \
                patch.object(acp_extras, "POOL", pool), \
                patch.object(acp_extras, "pool_home", return_value=hhome):
            result = acp_extras.call_web_search(query, limit=3, timeout=30.0)

        self.assertEqual(result["query"], query)
        self.assertEqual(result["answer"], "Synthesized answer")
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["url"], "https://example.test/article")
        self.assertNotIn("\u202e", result["sources"][0]["title"])
        self.assertEqual(result["sources"][0]["title"], "Example Title")

        posts = fake.conversations_posts()
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0]["json"]["tools"], [{"type": "web_search"}])
        self.assertIs(posts[0]["json"]["store"], False)
        self.assertEqual(posts[0]["headers"]["authorization"], f"Bearer {FAKE_KEY}")
        self.assertIn("Mistral-Vibe/", posts[0]["headers"]["user-agent"])

        mem_fake, mem_extras, mem_pool, mem_env, mem_hhome = self._setup_env(
            web_search_response={"outputs": [{"type": "message.output", "content": "From memory"}]},
        )
        with patch.dict(os.environ, mem_env, clear=False), \
                patch.object(mem_extras, "POOL", mem_pool), \
                patch.object(mem_extras, "pool_home", return_value=mem_hhome):
            with self.assertRaises(RuntimeError) as ctx:
                mem_extras.call_web_search(query, timeout=30.0)

        self.assertNotIsInstance(ctx.exception, mem_extras.ExtrasBackendError)
        self.assertNotIsInstance(ctx.exception, mem_extras.ExtrasConnectionError)
        self.assertEqual(len(mem_fake.conversations_posts()), 1)
        err_text = str(ctx.exception)
        self.assertNotIn(query, err_text)
        self.assertNotIn("From memory", err_text)
        self.assertNotIn(FAKE_KEY, err_text)

    def test_e2e_ocr_pdf_and_image_with_options(self):
        fake, acp_extras, pool, env, hhome = self._setup_env()
        with patch.dict(os.environ, env, clear=False), \
                patch.object(acp_extras, "POOL", pool), \
                patch.object(acp_extras, "pool_home", return_value=hhome):
            pdf_result = acp_extras.call_ocr(
                document_bytes=SAMPLE_PDF_BYTES,
                mime_type="application/pdf",
                file_name="sample.pdf",
                pages="0",
                table_format="markdown",
                extract_header=True,
                extract_footer=True,
                timeout=30.0,
            )
            png_result = acp_extras.call_ocr(
                document_bytes=SAMPLE_PNG_BYTES,
                mime_type="image/png",
                timeout=30.0,
            )

        pdf_b64 = base64.b64encode(SAMPLE_PDF_BYTES).decode("ascii")
        png_b64 = base64.b64encode(SAMPLE_PNG_BYTES).decode("ascii")

        for result in (pdf_result, png_result):
            self.assertEqual(result["model"], "mistral-ocr-latest")
            self.assertEqual(result["pageCount"], 1)
            self.assertEqual(result["pagesProcessed"], 1)
            self.assertEqual(result["markdown"], "# Sample PDF\n\nExtracted text.")
            self.assertEqual(result["pages"][0]["header"], "Header 1")
            self.assertEqual(result["pages"][0]["footer"], "Footer 1")

        posts = fake.ocr_posts()
        self.assertEqual(len(posts), 2)

        pdf_body = posts[0]["json"]
        self.assertEqual(pdf_body["document"]["type"], "document_url")
        self.assertEqual(pdf_body["document"]["document_url"], f"data:application/pdf;base64,{pdf_b64}")
        self.assertEqual(pdf_body["document"]["document_name"], "sample.pdf")
        self.assertEqual(pdf_body["pages"], "0")
        self.assertEqual(pdf_body["table_format"], "markdown")
        self.assertIs(pdf_body["extract_header"], True)
        self.assertIs(pdf_body["extract_footer"], True)
        self.assertIs(pdf_body["include_image_base64"], False)

        png_body = posts[1]["json"]
        self.assertEqual(png_body["document"]["type"], "image_url")
        self.assertEqual(png_body["document"]["image_url"], f"data:image/png;base64,{png_b64}")
        self.assertIs(png_body["include_image_base64"], False)

        for post in posts:
            self.assertEqual(post["headers"]["authorization"], f"Bearer {FAKE_KEY}")
            self.assertIn("Mistral-Vibe/", post["headers"]["user-agent"])

    def test_e2e_status_billing_partial_403_and_no_secret_leak(self):
        fake, acp_extras, pool, env, hhome = self._setup_env()
        with patch.dict(os.environ, env, clear=False), \
                patch.object(acp_extras, "POOL", pool), \
                patch.object(acp_extras, "pool_home", return_value=hhome):
            status = acp_extras.call_status(include_billing=True, timeout=15.0)

        self.assertIs(status["signedIn"], True)
        self.assertIs(status["billingAvailable"], True)
        self.assertEqual(status["subscription"]["planName"], "Pro")
        self.assertIs(status["subscription"]["vibePaygEnabled"], False)
        self.assertEqual(status["budget"]["usagePercentage"], 42.5)
        self.assertEqual(len(status["budget"]["windows"]), 1)
        self.assertEqual(status["budget"]["windows"][0]["name"], "week")
        self.assertEqual(status["budget"]["windows"][0]["usagePercentage"], 18.0)

        serialized = json.dumps(status)
        for forbidden in (FAKE_KEY, "api_key", "preview", "token"):
            self.assertNotIn(forbidden, serialized.lower())
        self.assertNotIn(FAKE_KEY, serialized)

        gets = fake.billing_gets()
        paths = {entry["path"].split("?", 1)[0] for entry in gets}
        self.assertEqual(
            paths,
            {fake_mistral.BILLING_SUBSCRIPTION_PATH, fake_mistral.BILLING_BUDGET_PATH},
        )
        for entry in gets:
            self.assertEqual(entry["headers"]["authorization"], f"Bearer {FAKE_KEY}")
            self.assertIn("Mistral-Vibe/", entry["headers"]["user-agent"])

        partial_fake, partial_extras, partial_pool, partial_env, partial_hhome = self._setup_env(
            budget_status=403,
        )
        with patch.dict(os.environ, partial_env, clear=False), \
                patch.object(partial_extras, "POOL", partial_pool), \
                patch.object(partial_extras, "pool_home", return_value=partial_hhome):
            partial_status = partial_extras.call_status(include_billing=True, timeout=15.0)

        self.assertIs(partial_status["signedIn"], True)
        self.assertIs(partial_status["billingAvailable"], True)
        self.assertEqual(partial_status["subscription"]["planName"], "Pro")
        self.assertIsNone(partial_status["budget"])
        partial_serialized = json.dumps(partial_status)
        for forbidden in (FAKE_KEY, "api_key", "preview", "token"):
            self.assertNotIn(forbidden, partial_serialized.lower())
        self.assertNotIn(FAKE_KEY, partial_serialized)
        self.assertEqual(len(partial_fake.billing_gets()), 2)

    def test_e2e_warm_pool_pid_reuse_and_backend_errors(self):
        _, acp_extras, pool, env, hhome = self._setup_env()
        orig_request = acp_extras.ExtrasWorker.request
        rpc_methods = []

        def spy_request(worker, method, params, *, deadline):
            rpc_methods.append(method)
            return orig_request(worker, method, params, deadline=deadline)

        with patch.dict(os.environ, env, clear=False), \
                patch.object(acp_extras, "POOL", pool), \
                patch.object(acp_extras, "pool_home", return_value=hhome), \
                patch.object(acp_extras.ExtrasWorker, "request", spy_request):
            acp_extras.call_web_search("warm query", timeout=30.0)
            self.assertEqual(len(pool.idle), 1)
            pid_after_search = next(iter(pool.idle.values())).proc.pid

            acp_extras.call_ocr(document_bytes=SAMPLE_PDF_BYTES, mime_type="application/pdf", timeout=30.0)
            self.assertEqual(len(pool.idle), 1)
            pid_after_ocr = next(iter(pool.idle.values())).proc.pid

            acp_extras.call_status(include_billing=True, timeout=15.0)
            self.assertEqual(len(pool.idle), 1)
            pid_after_status = next(iter(pool.idle.values())).proc.pid

        self.assertEqual(pid_after_search, pid_after_ocr)
        self.assertEqual(pid_after_ocr, pid_after_status)
        self.assertEqual(rpc_methods.count("initialize"), 1)

        secret_query = "secret-query-sentinel-42"
        pdf_b64 = base64.b64encode(SAMPLE_PDF_BYTES).decode("ascii")
        cases = (
            ("http_error", 401, {"detail": f"Unauthorized {FAKE_KEY} {secret_query}"}, 401),
            ("http_error", 402, {"message": f"API budget exhausted Bearer {FAKE_KEY}", "type": "billing", "code": "2303"}, 402),
            ("429_always", None, None, 429),
            ("drop", None, None, None),
        )
        for scenario, status_code, body, expected_status in cases:
            with self.subTest(scenario=scenario, status=status_code):
                _, err_extras, err_pool, err_env, err_hhome = self._setup_env(
                    scenario=scenario,
                    error_status=status_code,
                    error_body=body,
                )
                with patch.dict(os.environ, err_env, clear=False), \
                        patch.object(err_extras, "POOL", err_pool), \
                        patch.object(err_extras, "pool_home", return_value=err_hhome):
                    if expected_status == 401:
                        unauth_status = err_extras.call_status(include_billing=True, timeout=15.0)
                        self.assertIs(unauth_status["signedIn"], False)
                        self.assertEqual(unauth_status["authReason"], "http_unauthorized")
                        self.assertNotIn(FAKE_KEY, json.dumps(unauth_status))

                    if expected_status is not None:
                        with self.assertRaises(err_extras.ExtrasBackendError) as ws_ctx:
                            err_extras.call_web_search(secret_query, timeout=30.0)
                        self.assertEqual(ws_ctx.exception.status_code, expected_status)
                        with self.assertRaises(err_extras.ExtrasBackendError) as ocr_ctx:
                            err_extras.call_ocr(
                                document_bytes=SAMPLE_PDF_BYTES,
                                mime_type="application/pdf",
                                file_name="secret.pdf",
                                timeout=30.0,
                            )
                        self.assertEqual(ocr_ctx.exception.status_code, expected_status)
                    else:
                        with self.assertRaises(err_extras.ExtrasConnectionError) as ws_ctx:
                            err_extras.call_web_search(secret_query, timeout=30.0)
                        with self.assertRaises(err_extras.ExtrasConnectionError) as ocr_ctx:
                            err_extras.call_ocr(
                                document_bytes=SAMPLE_PDF_BYTES,
                                mime_type="application/pdf",
                                file_name="secret.pdf",
                                timeout=30.0,
                            )

                for exc_text in (str(ws_ctx.exception), str(ocr_ctx.exception)):
                    self.assertNotIn(FAKE_KEY, exc_text)
                    self.assertNotIn(secret_query, exc_text)
                    self.assertNotIn(SAMPLE_PDF_BYTES.decode("ascii"), exc_text)
                    self.assertNotIn(pdf_b64, exc_text)


if __name__ == "__main__":
    unittest.main()
