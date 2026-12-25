"""README: the section that says this repository is a fork, and the install line that installs this fork."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ABOUT = (
    "## About this fork\n"
    "\n"
    "This is an unofficial community fork of [Thorballer/hermes-mistral-acp](https://github.com/Thorballer/hermes-mistral-acp). It is not affiliated with or endorsed by Mistral AI or Nous Research. The upstream history, its MIT license and its copyright notice are kept; the commits on top of upstream `9afaa3e` are this fork's changes. The plugin's internal name is still `mistral-acp`, so it installs into the same folder as the upstream plugin.\n"
    "\n"
    "To install this fork, follow Install below. `hermes plugins install Thorballer/hermes-mistral-acp` installs the upstream plugin instead, which needs Mistral Vibe 2.24.5.\n"
    "\n"
    "What the fork changes:\n"
    "\n"
    "- Runs on Mistral Vibe 3.2.8 and 3.2.9 through Vibe's unified runtime. Vibe 2.24.5, which upstream pins, is no longer supported.\n"
    "- Lists the models the signed-in Vibe offers and refuses any other model before calling Mistral. Queries live context windows via `_hermes/v1/models` and falls back to the context window of seven known models.\n"
    "- Streams reasoning tokens live from `AgentThoughtChunk` deltas while filtering synthetic keepalives marked with `_meta.hermes_keepalive`.\n"
    "- Accepts base64 data-URI images (`png`, `jpeg`, `webp`, `gif`, up to 20 MiB base64 each) in `user` and `tool` messages through `RustImageContentBlock`, and rejects remote, file, SVG, corrupt, oversized, and wrong-role images without echoing payloads.\n"
    "- Passes the HTTP status of a Mistral failure to Hermes, so that Hermes can classify it (`auth`, `billing`, `rate_limit`, `server_error` and others) and choose how to recover, also when Mistral reports the failure inside a reply that had already started streaming.\n"
    "- Applies a temperature Hermes sends, from 0 to 1.5, except to models that pick their own sampling, such as `mistral-large-4-0`, `mistral-5-0-flash` and `mistral-5-0-nano`. Hermes Agent 1.0.8 sends one for some of its auxiliary tasks, not for the conversation itself.\n"
    "- Applies the reasoning effort set in Hermes (`/reasoning`, or `agent.reasoning_effort`), on the levels each model offers (thinking off gives the lowest level of a model that cannot turn reasoning off); without one, Vibe's default (`high`) applies.\n"
    "- Bounds each call by the time windows listed under Timeouts, and reports a timeout to Hermes when one of these windows expired, not when one of Vibe's own stall limits ends a reply.\n"
    "- Makes `--hermes-native` a real switch between native and stock modes, based on Thorballer/hermes-mistral-acp#2 by kyoto-aircon, and adds the Hermes-side `MISTRAL_ACP_MODE` (`native` or `stock`) runtime toggle without forwarding it to Vibe.\n"
    "- Starts Vibe with an allowlist of environment variables, validates `VIBE_CLI_OIDC_FLOW` (`auto`, `browser`, or `device`) without echoing invalid values, so that other providers' keys and Hermes' own variables do not reach it, and adds `./vibe-acp-local --doctor`, `./vibe-acp-local --sign-in` (which can use a device code on a machine without a screen) and `./vibe-acp-local --sign-out`.\n"
    "- Looks for the plugin's Vibe in a folder of the plugin's own, `~/.local/share/hermes-mistral-acp/tools`, never among uv tools, and gives that Vibe a sign-in folder of the plugin's own, `~/.local/share/hermes-mistral-acp/vibe-home`, as its `VIBE_HOME`, which the launcher sets for that Vibe alone; `MISTRAL_ACP_VIBE_TOOL_DIR` and `MISTRAL_ACP_VIBE_HOME` name other folders, and an install that set `VIBE_HOME` keeps it. When that Vibe is missing or cannot start, Hermes shows one message that names `vibe-acp-local --doctor` and does not retry. `--sign-in` uses Vibe's device code unless `VIBE_CLI_OIDC_FLOW` says otherwise. When Vibe is not signed in, Hermes' message names `vibe-acp-local --sign-in`.\n"
    "- Initializes each warm worker process once, recovers once with a cold worker when a reused worker dies on `session/new`, keeps one cache affinity per Hermes conversation, closes each Vibe session at the end of its turn, replaces a warm process after 500 turns, and logs one usage line per successful model call.\n"
    "- Adds contract tests that run the real Vibe 3.2.8 wheel against a local fake Mistral server, and a GitHub Actions workflow.\n"
    "- Adds `_hermes/v1/tts` and `_hermes/v1/stt` audio extensions on the local Vibe session and ships the standalone `mistral-acp-voice` companion plugin under `voice/` for Voxtral TTS and STT (see Voice (TTS and STT) below).\n"
    "- Adds `_hermes/v1/web_search`, `_hermes/v1/ocr`, and `_hermes/v1/status` extensions on the local Vibe session and ships the standalone `mistral-acp-extras` companion plugin under `extras/` for web search, OCR, and Vibe status and quota reporting (see Extras (Web Search, OCR and Vibe Status) below).\n"
    "- Splits the Vibe runtime shim into modular packages under `vibe_ext/` with `http_transport_pool` keep-alive connection reuse, and shares a warm worker pool (`MistralACPProfile.lease_shared_worker`) across `mistral-acp`, `voice/`, and `extras/` (falling back to standalone workers under `plugins.isolation: host` or `MISTRAL_ACP_LAUNCHER`).\n"
    "- Supports forced `tool_choice` (`required`, `any`, named function), structured `response_format` (`json_object`, `json_schema`), `top_p` (on models that accept sampling), `stop`, `parallel_tool_calls`, `forwards_max_tokens=True`, `model_aliases`, and automatic lower-tier auxiliary routing (`resolve_aux_model`).\n"
    "- Adds native `/usage` (`ProviderProfile.fetch_account_usage`), in-app Device-Code sign-in and disconnect in the `Accounts` tab, and `hermes auth add|status|logout mistral-acp`.\n"
    "- Extends `voice/` with dynamic `list_voices()`, streaming TTS (`stream()` and `streams_pcm` at 24 kHz PCM or Opus), live 16 kHz mono `s16le` PCM realtime STT (`open_stream_session()`), and `config_schema` (`enable_pcm_streaming`, `pcm_sample_rate`, `enable_realtime_stt`).\n"
    "- Extends `extras/` with `WebSearchProvider.extract()` (`enable_web_extract`, `web.extract_backend: mistral-acp`) via Vibe's SSRF-pinned `run_web_fetch`, and `agent.file_safety` read-blocklist enforcement in `mistral_ocr`.\n"
    "- Adds `scripts/render_pack.py` to generate a SHA-pinned `hermes-pack.yaml` for installing all three plugins together with `hermes plugins pack install hermes-pack.yaml`.\n"
    "\n"
    "Status and known limits:\n"
    "\n"
    "- Tested on macOS and Ubuntu 24.04 Linux with Hermes Agent 1.0.8 (compatible with 1.1.1 plugin surfaces) and Mistral Vibe 3.2.8 and 3.2.9. Not tested on Windows, and the GitHub Actions workflow has not run yet.\n"
    "- Stock mode (without `--hermes-native`) is not validated on Vibe 3.2.8 or 3.2.9.\n"
    "- Remote (`http://`, `https://`), `file://`, and SVG images are rejected; base64 data-URI images are supported in `user` and `tool` messages.\n"
    "- Billing on a Mistral Vibe subscription is not guaranteed: see Billing below.\n"
    "- A network failure that lasts a whole turn can lead to 18 calls, measured with Hermes Agent 1.0.8 (see Errors below).\n"
    "\n"
    "How it was made: Hermes Agent ran the work and wrote the briefs and the prompts. Mistral Vibe (model Mistral 5 Flash) wrote the code and the tests into the repository; most prompts gave it the exact text to write. Every change was checked by the tests and reviewed adversarially by OpenAI Codex before it was committed: the 13 reviews that made the changes above took 19 Codex passes and found 7 issues, all fixed. After them the plugin had 354 tests; upstream had 28. The plugin was also tried for real through Hermes Agent 1.0.8 on a Mistral Vibe subscription. Docstrings and comments refer to review rounds (such as r11) and to criteria of review briefs (such as N7) that are not published.\n"
)
TAGLINE_START = "A community model provider that uses the local Mistral Vibe CLI over Agent Client Protocol (ACP)."
REQUIRES = ("Requires Hermes Agent (tested with **1.0.8**, compatible with **1.1.1** plugin surfaces) and "
            "**Mistral Vibe 3.2.8 and 3.2.9** (Vibe 2.24.5 is no longer supported). The release was tested on "
            "macOS and Ubuntu 24.04 Linux. Install a validated version and sign in to Vibe first:")
INSTALL_LINE = "hermes plugins install M1n-74316D65/hermes-mistral-vibe --enable"
UPSTREAM_SENTENCE = ("`hermes plugins install Thorballer/hermes-mistral-acp` installs the upstream plugin instead, "
                     "which needs Mistral Vibe 2.24.5.")
HEADINGS = [
    "## About this fork",
    "## Install",
    "## Diagnose",
    "## Machine without a screen",
    "## Sign out",
    "## Security, privacy and compatibility",
    "## Billing and the `--hermes-native` fallback",
    "## Timeouts",
    "## Errors",
    "## Voice (TTS and STT)",
    "## Extras (Web Search, OCR and Vibe Status)",
    "## Development",
]


class ReadmeForkTest(unittest.TestCase):
    def setUp(self):
        self.text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.lines = self.text.split("\n")

    def section(self, heading):
        start = self.lines.index(heading)
        end = next(i for i in range(start + 1, len(self.lines)) if self.lines[i].startswith("## "))
        return "\n".join(self.lines[start:end])

    def test_about_section_text(self):
        self.assertEqual(self.section("## About this fork"), ABOUT)
        self.assertEqual(self.text.count(ABOUT), 1)

    def test_about_section_place(self):
        self.assertEqual(self.lines[0], "# Mistral Vibe ACP for Hermes Agent")
        self.assertEqual(self.lines[1], "")
        self.assertTrue(self.lines[2].startswith(TAGLINE_START))
        self.assertEqual(self.lines[3], "")
        self.assertEqual(self.lines[4], "## About this fork")
        self.assertEqual([line for line in self.lines if line.startswith("## ")], HEADINGS)
        self.assertEqual(self.lines.index("## Install"), 4 + len(ABOUT.split("\n")))

    def test_install_names_this_fork(self):
        install = self.section("## Install").split("\n")
        self.assertEqual(install[2], REQUIRES)
        self.assertEqual(self.lines.count(REQUIRES), 1)
        self.assertEqual(install[4:6], ["```sh", INSTALL_LINE])
        self.assertEqual(self.lines.count(INSTALL_LINE), 1)
        for gone in ("0.23.4", "or newer", "hermes plugins install Thorballer/hermes-mistral-acp --enable",
                     "<commit>", " --ref "):
            with self.subTest(gone=gone):
                self.assertEqual(self.text.count(gone), 0)
        self.assertEqual(self.text.count("hermes plugins install Thorballer/hermes-mistral-acp"), 1)
        self.assertEqual(self.text.count(UPSTREAM_SENTENCE), 1)
        self.assertIn(UPSTREAM_SENTENCE, self.section("## About this fork"))

    def test_about_section_words(self):
        about = self.section("## About this fork")
        words = about.lower().replace("-", " ").split()
        self.assertGreater(len(words), 0)
        for word in ("only", "first", "cost", "costs", "cheap", "cheaper", "save", "saves", "savings"):
            with self.subTest(word=word):
                self.assertNotIn(word, words)
        for text in ("\u2014", "\u2013", "/Users/", "<", "TODO"):
            with self.subTest(text=text):
                self.assertNotIn(text, about)
        self.assertTrue(about.isascii())


if __name__ == "__main__":
    unittest.main()
