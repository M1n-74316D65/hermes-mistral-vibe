# Mistral Vibe ACP for Hermes Agent

A community model provider that uses the local Mistral Vibe CLI over Agent Client Protocol (ACP). Hermes owns the conversation, structured tool calls, approvals, execution and streaming display. This is an independent integration, not endorsed by Mistral or Nous Research. It does not use the separate `mistral-vibe` HTTP plugin.

## About this fork

This is an unofficial community fork of [Thorballer/hermes-mistral-acp](https://github.com/Thorballer/hermes-mistral-acp). It is not affiliated with or endorsed by Mistral AI or Nous Research. The upstream history, its MIT license and its copyright notice are kept; the commits on top of upstream `9afaa3e` are this fork's changes. The plugin's internal name is still `mistral-acp`, so it installs into the same folder as the upstream plugin.

To install this fork, follow Install below. `hermes plugins install Thorballer/hermes-mistral-acp` installs the upstream plugin instead, which needs Mistral Vibe 2.24.5.

What the fork changes:

- Runs on Mistral Vibe 3.2.8 and 3.2.9 through Vibe's unified runtime. Vibe 2.24.5, which upstream pins, is no longer supported.
- Lists the models the signed-in Vibe offers and refuses any other model before calling Mistral. Queries live context windows via `_hermes/v1/models` and falls back to the context window of seven known models.
- Streams reasoning tokens live from `AgentThoughtChunk` deltas while filtering synthetic keepalives marked with `_meta.hermes_keepalive`.
- Accepts base64 data-URI images (`png`, `jpeg`, `webp`, `gif`, up to 20 MiB base64 each) in `user` and `tool` messages through `RustImageContentBlock`, and rejects remote, file, SVG, corrupt, oversized, and wrong-role images without echoing payloads.
- Passes the HTTP status of a Mistral failure to Hermes, so that Hermes can classify it (`auth`, `billing`, `rate_limit`, `server_error` and others) and choose how to recover, also when Mistral reports the failure inside a reply that had already started streaming.
- Applies a temperature Hermes sends, from 0 to 1.5, except to models that pick their own sampling, such as `mistral-large-4-0`, `mistral-5-0-flash` and `mistral-5-0-nano`. Hermes Agent 1.0.8 sends one for some of its auxiliary tasks, not for the conversation itself.
- Applies the reasoning effort set in Hermes (`/reasoning`, or `agent.reasoning_effort`), on the levels each model offers (thinking off gives the lowest level of a model that cannot turn reasoning off); without one, Vibe's default (`high`) applies.
- Bounds each call by the time windows listed under Timeouts, and reports a timeout to Hermes when one of these windows expired, not when one of Vibe's own stall limits ends a reply.
- Makes `--hermes-native` a real switch between native and stock modes, based on Thorballer/hermes-mistral-acp#2 by kyoto-aircon, and adds the Hermes-side `MISTRAL_ACP_MODE` (`native` or `stock`) runtime toggle without forwarding it to Vibe.
- Starts Vibe with an allowlist of environment variables, validates `VIBE_CLI_OIDC_FLOW` (`auto`, `browser`, or `device`) without echoing invalid values, so that other providers' keys and Hermes' own variables do not reach it, and adds `./vibe-acp-local --doctor`, `./vibe-acp-local --sign-in` (which can use a device code on a machine without a screen) and `./vibe-acp-local --sign-out`.
- Looks for the plugin's Vibe in a folder of the plugin's own, `~/.local/share/hermes-mistral-acp/tools`, never among uv tools, and gives that Vibe a sign-in folder of the plugin's own, `~/.local/share/hermes-mistral-acp/vibe-home`, as its `VIBE_HOME`, which the launcher sets for that Vibe alone; `MISTRAL_ACP_VIBE_TOOL_DIR` and `MISTRAL_ACP_VIBE_HOME` name other folders, and an install that set `VIBE_HOME` keeps it. When that Vibe is missing or cannot start, Hermes shows one message that names `vibe-acp-local --doctor` and does not retry. `--sign-in` uses Vibe's device code unless `VIBE_CLI_OIDC_FLOW` says otherwise. When Vibe is not signed in, Hermes' message names `vibe-acp-local --sign-in`.
- Initializes each warm worker process once, recovers once with a cold worker when a reused worker dies on `session/new`, keeps one cache affinity per Hermes conversation, closes each Vibe session at the end of its turn, replaces a warm process after 500 turns, and logs one usage line per successful model call.
- Adds contract tests that run the real Vibe 3.2.8 wheel against a local fake Mistral server, and a GitHub Actions workflow.
- Adds `_hermes/v1/tts` and `_hermes/v1/stt` audio extensions on the local Vibe session and ships the standalone `mistral-acp-voice` companion plugin under `voice/` for Voxtral TTS and STT (see Voice (TTS and STT) below).
- Adds `_hermes/v1/web_search`, `_hermes/v1/ocr`, and `_hermes/v1/status` extensions on the local Vibe session and ships the standalone `mistral-acp-extras` companion plugin under `extras/` for web search, OCR, and Vibe status and quota reporting (see Extras (Web Search, OCR and Vibe Status) below).
- Splits the Vibe runtime shim into modular packages under `vibe_ext/` with `http_transport_pool` keep-alive connection reuse, and shares a warm worker pool (`MistralACPProfile.lease_shared_worker`) across `mistral-acp`, `voice/`, and `extras/` (falling back to standalone workers under `plugins.isolation: host` or `MISTRAL_ACP_LAUNCHER`).
- Supports forced `tool_choice` (`required`, `any`, named function), structured `response_format` (`json_object`, `json_schema`), `top_p` (on models that accept sampling), `stop`, `parallel_tool_calls`, `forwards_max_tokens=True`, `model_aliases`, and automatic lower-tier auxiliary routing (`resolve_aux_model`).
- Adds native `/usage` (`ProviderProfile.fetch_account_usage`), in-app Device-Code sign-in and disconnect in the `Accounts` tab, and `hermes auth add|status|logout mistral-acp`.
- Extends `voice/` with dynamic `list_voices()`, streaming TTS (`stream()` and `streams_pcm` at 24 kHz PCM or Opus), live 16 kHz mono `s16le` PCM realtime STT (`open_stream_session()`), and `config_schema` (`enable_pcm_streaming`, `pcm_sample_rate`, `enable_realtime_stt`).
- Extends `extras/` with `WebSearchProvider.extract()` (`enable_web_extract`, `web.extract_backend: mistral-acp`) via Vibe's SSRF-pinned `run_web_fetch`, and `agent.file_safety` read-blocklist enforcement in `mistral_ocr`.
- Adds `scripts/render_pack.py` to generate a SHA-pinned `hermes-pack.yaml` for installing all three plugins together with `hermes plugins pack install hermes-pack.yaml`.

Status and known limits:

- Tested on macOS and Ubuntu 24.04 Linux with Hermes Agent 1.0.8 (compatible with 1.1.1 plugin surfaces) and Mistral Vibe 3.2.8 and 3.2.9. Not tested on Windows, and the GitHub Actions workflow has not run yet.
- Stock mode (without `--hermes-native`) is not validated on Vibe 3.2.8 or 3.2.9.
- Remote (`http://`, `https://`), `file://`, and SVG images are rejected; base64 data-URI images are supported in `user` and `tool` messages.
- Billing on a Mistral Vibe subscription is not guaranteed: see Billing below.
- A network failure that lasts a whole turn can lead to 18 calls, measured with Hermes Agent 1.0.8 (see Errors below).

How it was made: Hermes Agent ran the work and wrote the briefs and the prompts. Mistral Vibe (model Mistral 5 Flash) wrote the code and the tests into the repository; most prompts gave it the exact text to write. Every change was checked by the tests and reviewed adversarially by OpenAI Codex before it was committed: the 13 reviews that made the changes above took 19 Codex passes and found 7 issues, all fixed. After them the plugin had 354 tests; upstream had 28. The plugin was also tried for real through Hermes Agent 1.0.8 on a Mistral Vibe subscription. Docstrings and comments refer to review rounds (such as r11) and to criteria of review briefs (such as N7) that are not published.

## Install

Requires Hermes Agent (tested with **1.0.8**, compatible with **1.1.1** plugin surfaces) and **Mistral Vibe 3.2.8 and 3.2.9** (Vibe 2.24.5 is no longer supported). The release was tested on macOS and Ubuntu 24.04 Linux. Install a validated version and sign in to Vibe first:

```sh
hermes plugins install M1n-74316D65/hermes-mistral-vibe --enable
VIBE_TOOLS="$HOME/.local/share/hermes-mistral-acp/tools"
python3.12 -m venv "$VIBE_TOOLS/mistral-vibe"
"$VIBE_TOOLS/mistral-vibe/bin/python" -m pip install --require-hashes \
  -r "$HOME/.hermes/plugins/mistral-acp/ci/requirements-vibe.txt"
```

The block installs the plugin first: `ci/requirements-vibe.txt` is a file of the installed plugin's folder (`~/.hermes/plugins/mistral-acp/` for the default Hermes home). It then installs Vibe 3.2.8 in a virtual environment of its own, which leaves any `mistral-vibe` uv tool alone, in the folder where the launcher looks for Vibe, so that no variable is needed. When `XDG_DATA_HOME` is set to an absolute path, the launcher looks in `$XDG_DATA_HOME/hermes-mistral-acp/tools` instead: set `VIBE_TOOLS` to that folder in the block. To keep Vibe in another folder, set `MISTRAL_ACP_VIBE_TOOL_DIR` to it (the absolute path, the folder that contains `mistral-vibe/bin/python`) in the environment Hermes runs in and in the shell you sign in from: the launcher reads it before Vibe starts, and Vibe itself does not receive it. Sign in with `./vibe-acp-local --sign-in` from the plugin's folder (see `## Machine without a screen`), rather than `vibe --setup`. Vibe keeps its sign-in, settings and caches in `~/.local/share/hermes-mistral-acp/vibe-home` (`$XDG_DATA_HOME/hermes-mistral-acp/vibe-home` when `XDG_DATA_HOME` is set to an absolute path), which the launcher gives to this Vibe as `VIBE_HOME`, and to no other program started by Hermes. To keep it in another folder, set `MISTRAL_ACP_VIBE_HOME` to it (an absolute path), in both places. An install that set `VIBE_HOME` for this plugin keeps its sign-in: without `MISTRAL_ACP_VIBE_HOME` the launcher still uses `VIBE_HOME`. To stop other Vibe processes started from Hermes from receiving that folder, rename `VIBE_HOME` to `MISTRAL_ACP_VIBE_HOME`, or remove it when it names the default folder above, and restart Hermes. An install that set `MISTRAL_ACP_VIBE_TOOL_DIR` without `VIBE_HOME` kept its sign-in in `~/.vibe`; it now uses the default folder above: sign in again, or set `MISTRAL_ACP_VIBE_HOME` to the absolute path of that `~/.vibe`. The launcher looks for Vibe in `MISTRAL_ACP_VIBE_TOOL_DIR` when it is set, else in `~/.local/share/hermes-mistral-acp/tools` (or its `XDG_DATA_HOME` form above), and nowhere else, uv tools included: when Vibe is not there, or cannot start, the turn stops at once and Hermes shows a message that names `vibe-acp-local --doctor` (see `## Errors`).

A Vibe installed as a uv tool is used only when `MISTRAL_ACP_VIBE_TOOL_DIR` names uv's tool folder, the one `uv tool dir` prints. `uv tool install mistral-vibe==3.2.8` replaces any `mistral-vibe` uv tool already installed, and an update of that tool replaces 3.2.8. The launcher gives that Vibe the sign-in folder described above, not `~/.vibe`: to keep the sign-in it already has in `~/.vibe`, which any other Vibe of the account also uses, also set `MISTRAL_ACP_VIBE_HOME` to the absolute path of that `~/.vibe`. Sign in with `./vibe-acp-local --sign-in` rather than `vibe --setup`: `vibe --setup` may keep the sign-in in the system keychain, which the plugin's Vibe does not read.

Vibe offers to update itself, and an update replaces 3.2.8: the plugin then refuses to start. Turn that prompt off with `enable_update_checks = false` in Vibe's config (`config.toml` in `VIBE_HOME`). To try an unvalidated Vibe version anyway, set `MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1` in the environment Hermes runs in: the launcher still checks that every Vibe internal it patches or calls is present, refuses to start otherwise, and prints a warning line when it runs. An unvalidated version may behave differently even when every internal is present.

Select **Mistral Vibe (subscription)** in `/model`, or use `hermes -z 'Reply with OK.' --provider mistral-acp -m mistral-5-0-flash`. For this provider Hermes lists the models the signed-in Vibe 3.2.8 offers, under the ids Vibe gives them: on the account we tested, seven models, among them `mistral-large-4-0` (Vibe's default model) and `mistral-5-0-flash` (Mistral 5 Flash). `hermes model` also shows the name Vibe gives each model, such as `Mistral 5 Flash (Preview)`; `/model` and the app show the ids. Without `-m`, Vibe's own default model answers. Give `-m` one of the listed ids exactly: an alias that Vibe itself accepts, such as `mistral-5-flash`, is refused like any model Vibe does not list. A model Vibe does not offer is refused before any call to Mistral, with Hermes' `model_not_found` verdict, rather than silently switched; the refusal message lists the ids Vibe offers.

To build that list, the plugin starts the same launcher as for a turn, in the local launch profile only, opens one ACP session, reads the model list of Vibe's answer and stops the process: no prompt is sent and no model is called. It keeps a model id only when it has 1 to 80 characters among letters, digits and `._:/-`, keeps at most 32 models, and keeps Vibe's name for a model only when it is printable ASCII of at most 80 characters. The plugin writes none of it to disk; Hermes keeps the ids in its model cache (`provider_models_cache.json` in its home) for an hour, and `/model --refresh` asks Vibe again. When Vibe is not signed in, does not start, or offers only its built-in default (offline before Vibe has kept Mistral's catalog), Hermes lists `mistral-large-4-0` alone. Vibe keeps Mistral's catalog in `VIBE_HOME` and refreshes it in the background, so a model Mistral adds or removes can take a second refresh to show, and Hermes' cache does not notice a sign-in to another account before the hour ends or a refresh.

The plugin queries live context windows via `_hermes/v1/models` during model discovery and falls back to the seven known models of that account when Vibe does not report metadata: 262,144 tokens for `mistral-medium-latest` and 400,000 for the six others. Each fallback is the smaller of the model's `max_context_length` in Mistral's catalog and the 400,000-token compaction threshold Vibe 3.2.8 reported for its own conversations on that account. Vibe enforces neither number on this transport; Mistral's servers enforce the real limit. For any other undeclared model Hermes keeps its default window and logs a warning.

To install `mistral-acp`, `mistral-acp-voice`, and `mistral-acp-extras` together from a pinned commit using a Hermes plugin pack (`hermes-pack.yaml`), generate the pack with `scripts/render_pack.py` (passing the full 40-character commit SHA) and install it:

```sh
python3 scripts/render_pack.py --commit SHA -o hermes-pack.yaml
hermes plugins pack install hermes-pack.yaml
```

In V2 (`2.0.0`), the core `mistral-acp` provider uses the modular `vibe_ext/` shim with `http_transport_pool` keep-alive connection reuse, shares a warm worker pool (`MistralACPProfile.lease_shared_worker`) with `voice/` and `extras/` (falling back to standalone workers under `plugins.isolation: host` or `MISTRAL_ACP_LAUNCHER`), and supports forced `tool_choice` (`required`, `any`, named function), structured `response_format` (`json_object`, `json_schema`), `top_p` (on models that accept sampling), `stop`, `parallel_tool_calls`, `forwards_max_tokens=True`, `model_aliases`, and automatic lower-tier auxiliary routing (`resolve_aux_model`). Account management and usage reporting support native `/usage` (`ProviderProfile.fetch_account_usage`), in-app Device-Code sign-in and disconnect in the `Accounts` tab, and `hermes auth add|status|logout mistral-acp`.

## Diagnose

From the plugin's folder, run `./vibe-acp-local --doctor`. It prints one line per check and exits 0 only when no line says `FAIL`:

```text
check uv-tool-dir: /Users/you/.local/share/hermes-mistral-acp/tools (plugin default)
check vibe-home: /Users/you/.local/share/hermes-mistral-acp/vibe-home (MISTRAL_ACP_VIBE_HOME)
OK   vibe-python: /Users/you/.local/share/hermes-mistral-acp/tools/mistral-vibe/bin/python
OK   vibe-version: 3.2.8 (validated)
OK   internals: 42 of 42 present
OK   sign-in: authenticated (os_keyring)
```

- `check uv-tool-dir`: the folder where the launcher looks for Vibe, and how it found it (`MISTRAL_ACP_VIBE_TOOL_DIR` or `plugin default`). Without `MISTRAL_ACP_VIBE_TOOL_DIR`, when neither `XDG_DATA_HOME` nor `HOME` is an absolute path, there is no default folder: the report is then the one line `FAIL vibe-tool-dir`.
- `check vibe-home`: the folder this Vibe keeps its sign-in, settings and caches in, and how the launcher found it (`MISTRAL_ACP_VIBE_HOME`, `VIBE_HOME`, `plugin default`, or `Vibe default` for `~/.vibe`).
- `vibe-python`: Vibe's own Python, which runs the plugin's launcher. `FAIL` means Vibe is not installed in that folder, as a uv tool or as a `mistral-vibe` virtual environment.
- `vibe-version`: the installed Vibe version, and whether this plugin validated it.
- `internals`: every Vibe internal the plugin patches or calls. `FAIL` lists the missing ones.
- `sign-in`: the answer of Vibe's own `_auth/status`, asked from a Vibe process started the way Hermes starts it. `FAIL` means Vibe has no usable sign-in (run `./vibe-acp-local --sign-in`) or did not answer within 30 seconds. `SKIP` means the version or the internals check failed, so Vibe was not started.

The doctor reads no credential file and no keychain itself, and prints no secret: only fixed words, version strings, paths, symbol names and Vibe's sign-in kind.

## Machine without a screen

To sign Vibe in on a Mac without a screen, run `./vibe-acp-local --sign-in` from the plugin's folder as the user Hermes runs as, for example over SSH. It runs the checks of `--doctor`, then prints a sign-in URL, the code to type there when Vibe signs in with a device code, and the expiry:

`--sign-in` uses Vibe's device-code sign-in (`VIBE_CLI_OIDC_FLOW=device`) unless `VIBE_CLI_OIDC_FLOW` is set in that shell (the launcher lets that variable through to Vibe). With `VIBE_CLI_OIDC_FLOW=browser`, Vibe 3.2.8 signs in with its browser flow: the URL sends the browser back to `http://127.0.0.1:8766` on the Mac that runs Vibe, so it only works with a browser on that same Mac, and Vibe cannot tell that you came in over SSH (the launcher passes no `SSH_*` variable to Vibe). With `device`, Vibe gives a URL and a code that any browser, on any device, can use.

```text
check uv-tool-dir: /Users/you/.local/share/hermes-mistral-acp/tools (plugin default)
check vibe-home: /Users/you/.local/share/hermes-mistral-acp/vibe-home (MISTRAL_ACP_VIBE_HOME)
OK   vibe-python: /Users/you/.local/share/hermes-mistral-acp/tools/mistral-vibe/bin/python
OK   vibe-version: 3.2.8 (validated)
OK   internals: 42 of 42 present
INFO sign-in-url: https://…
INFO sign-in-code: ABCD-EFGH
INFO sign-in-expires: 2026-12-19T14:25:47Z
```

Open that URL in a browser on any device, signed in to Mistral, and type the code if the page asks for it (the `sign-in-code` line appears only when Vibe gives one). The command waits up to 15 minutes for the sign-in and ends with the doctor's `sign-in` line, for example `OK   sign-in: authenticated (os_keyring)`; it exits 0 only when that line says `OK`. A URL that is not printable ASCII without spaces is not shown (`FAIL sign-in: unreadable answer`). Anyone who sees the URL or the code before you use them could complete the sign-in into their own account.

The launcher sets `VIBE_TOKEN_STORE=file` and `VIBE_TEST_DISABLE_KEYRING=1` for Vibe, whatever the environment says: Vibe 3.2.8 then keeps its sign-in in files of `VIBE_HOME` with mode 0600 (`oidc_tokens.json` after a Mistral account sign-in, `.env` for an API key) and does not use the system keychain. Anyone who can read that folder can use the Mistral account it is signed in to. Run `./vibe-acp-local --doctor` in the same context as Hermes to see which sign-in Vibe uses: `vibe_home_env_file` for an API key, `os_keyring` for a Mistral account sign-in (Vibe 3.2.8 gives that older name to a client that does not ask for the newer one, `cli_oidc`, even when the sign-in is kept in a file).

## Sign out

To remove Vibe's sign-in, run `./vibe-acp-local --sign-out` from the plugin's folder, as the user Hermes runs as and with the same `MISTRAL_ACP_VIBE_TOOL_DIR`, `MISTRAL_ACP_VIBE_HOME` and `VIBE_HOME` as Hermes. It finds Vibe and its folder the way `--doctor` does, refuses in the same cases with the same `FAIL` line and exit 1, and prints the same check lines before it changes anything. Read the `check vibe-home` line: it names the folder whose sign-in the command removes and where the launcher found it, and an inherited `VIBE_HOME` or a `MISTRAL_ACP_VIBE_HOME` can name the sign-in of another use of the account. The command then starts the plugin's Vibe as `--doctor` does, asks it whether it is signed in (`_auth/status`), has it sign out (`_auth/signOut`) only when it reports a sign-in that it can remove, asks again, and ends with one `sign-out` line:

```text
check uv-tool-dir: /Users/you/.local/share/hermes-mistral-acp/tools (plugin default)
check vibe-home: /Users/you/.local/share/hermes-mistral-acp/vibe-home (plugin default)
OK   vibe-python: /Users/you/.local/share/hermes-mistral-acp/tools/mistral-vibe/bin/python
OK   vibe-version: 3.2.8 (validated)
OK   internals: 42 of 42 present
OK   sign-out: signed out
```

- `OK   sign-out: signed out`, exit 0: Vibe 3.2.8 removed its sign-in from that folder (`oidc_tokens.json` after a Mistral account sign-in, the `MISTRAL_API_KEY` line of `.env` for an API key, and `auth_mechanism.json`) and then reports no sign-in.
- `SKIP sign-out: not signed in`, exit 3: Vibe has no sign-in in that folder, so nothing is signed out (as at any start, Vibe may still create the folder and write its logs there). A second `--sign-out` ends this way.
- `FAIL sign-out: …`, exit 1: `not available for this sign-in` (Vibe reports a sign-in that its own sign-out does not remove, and nothing is signed out), `not completed` (Vibe refused the sign-out), `still signed in` (Vibe still reports a sign-in afterwards), `no answer` (no answer within 30 seconds) or `unreadable answer`. `SKIP sign-out: Vibe is not usable` follows a failed version or internals check, also with exit 1.

The plugin itself removes no file and prints none of Vibe's answers. What the command removes is the sign-in kept in that folder on this machine, and it promises nothing more. After a Mistral account sign-in, Vibe 3.2.8 also tries to have Mistral revoke it, within 5 seconds, and signs out locally whether or not that works (offline, for instance); the plugin does not check that attempt, so whether Mistral ended the session on its side is not known. The command does not stop a Vibe process that Hermes already runs: such a process may keep using the sign-in it had loaded until it ends.

## Security, privacy and compatibility

- Each request is sent over stdio to an installed Vibe subprocess. Vibe itself reads its own configuration and sign-in, and its backend makes the inference calls to Mistral. This plugin does not open Vibe's credential files or the system keychain directly; nothing is copied into Hermes's credential pool. Before Vibe starts, the launcher keeps only an allowlist of environment variables, `HOME`, `PATH`, `USER`, `LOGNAME`, `LANG`, `TMPDIR`, `TZ`, `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`, `http_proxy`, `https_proxy`, `all_proxy`, `no_proxy`, `SSL_CERT_FILE`, `SSL_CERT_DIR`, `VIBE_HOME`, `VIBE_TEST_DISABLE_KEYRING`, `VIBE_CLI_OIDC_FLOW`, `MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE` and every name that starts with `LC_`, so other providers' keys, Hermes' own variables (a Hermes `MISTRAL_API_KEY` included) and any other `VIBE_*` override in Hermes' environment do not reach Vibe (configure Vibe in its own `config.toml` or `$VIBE_HOME/.env`, which still apply); proxy and certificate settings do. A separately configured Vibe account or API key is controlled by Vibe.
- A version-checked Python launcher changes behavior only inside the launched Vibe process. It disables Vibe prompt execution on this transport, keeps Vibe from starting the MCP servers of its own configuration in native mode, and sets Vibe's telemetry and connectors off in the child. Vibe 3.2.8 keeps a model choice to its ACP session: it never writes it to your Vibe config. Neither installed Vibe code nor its saved config is edited. If the required version or one of the Vibe internals the launcher needs is missing, the plugin fails closed.
- Warm workers are reused only in the local launch profile and separated by model and workspace. Hosted, foreign-profile, and unbound multiplex requests fail closed rather than using the launch user's account. The pool is bounded; idle workers expire after one hour. Each turn gets a fresh ACP session on a warm process, and the session is closed at the end of the turn, so no conversation state carries between turns and the prompt prefix stays byte-identical for server-side caching. A warm process is replaced after 500 turns. Hermes sends a SHA-256 hash of its conversation scope, which Vibe uses as its `x-affinity` header, so the affinity stays the same for a whole conversation; without a conversation scope Vibe keeps its own session id. Calls that follow a tool result are labelled `secondary_call`, as Vibe does itself. No silent fallback to HTTP or the stock Vibe coding loop. Text, function calls, and base64 data-URI image inputs (user and tool roles) are supported; remote and file image URLs are rejected.
- **Billing is not guaranteed.** Vibe handles authentication and inference. Hermes token counts do not establish the credit bucket charged; confirm usage with Mistral before relying on a subscription allowance.

## Billing and the `--hermes-native` fallback

Mistral's billing documentation says that Pro and Team plans include "both Vibe usage and API usage, as two separate monthly allowances", and that "Usage made through non-Mistral products, such as third-party coding tools and harnesses, counts toward the API monthly usage." (https://docs.mistral.ai/admin/billing-usage/subscriptions, read on 2026-12-22). Hermes is not a Mistral product, so that sentence may apply to this plugin. Mistral's Vibe documentation, for its part, describes running Vibe in ACP-compatible clients (https://docs.mistral.ai/vibe/code/use-vibe-in-other-ides). Neither page says which allowance is charged when a non-Mistral ACP client drives `vibe-acp`, as Hermes does here (Vibe signs in and sends each request itself): this is not established, so measure it on your own account with the protocol below.

The one place this plugin is **not** stock Vibe is `--hermes-native`, which bypasses Vibe's coding prompt and agent loop so Hermes owns the tool loop. Vibe still authenticates, still builds the request with its own backend and request builders, and still sends it — but its agent loop does not run.

If Mistral counts usage differently when its agent loop did not run, that bypass could make a difference; no Mistral page we read says how it counts this case. To fall back to unambiguously stock Vibe at runtime without editing code, set `MISTRAL_ACP_MODE=stock` in the environment Hermes runs in (removing `--hermes-native` from `VibeTransport.default_args` in `__init__.py` changes the default in code: that tuple is the one place that picks the default mode). Vibe's agent loop then answers each turn through Hermes' generic ACP client. Hermes' tools are described in the prompt text instead, so you lose structured tool calls and live text streaming, and pay the harness's prompt overhead. With Vibe 3.2.8 that mode is not validated: Vibe still offers its own tools to the model there, Hermes refuses each permission request so none of them runs, and the model may spend requests on them. Model selection stays session-only: it is never written to your Vibe config.

To see which figure native mode moves on your own account, follow this protocol:

1. After a billing-period reset, note the Vibe Code budget percentage and the API usage figure.
2. Run N turns in native mode (with `--hermes-native`, the default), and nothing else on that Mistral account during the window.
3. Sum the `Vibe ACP usage:` lines of `~/.hermes/logs/agent.log` for that window: one INFO line per successful model call (a failed call writes none), with its model, mode, call type and token counts; `cached_tokens` are the provider's cache hits. Hermes rotates that file, so include `agent.log.1` and older files that cover the window.
4. Re-check both figures and write down which one moved: the Vibe Code budget, the API usage, or both.
5. Repeat in stock mode (without `--hermes-native`, where no usage line is written: count turns instead).

In V2, the core `mistral-acp` provider implements `ProviderProfile.fetch_account_usage` for native `/usage` (alongside in-app Device-Code sign-in and disconnect in the `Accounts` tab, and `hermes auth add|status|logout mistral-acp`); the optional `mistral-acp-extras` companion plugin also provides `/vibe-status` and `hermes vibe-status` to query Vibe's billing endpoints directly (see Extras (Web Search, OCR and Vibe Status) below).

## Timeouts

- `MISTRAL_ACP_FIRST_TOKEN_TIMEOUT` (default 120 seconds): how long a streamed reply may wait for its first token.
- `MISTRAL_ACP_IDLE_TIMEOUT` (default 35 seconds): the longest silence between two streamed chunks.
- Both accept a number of seconds from 1 to 3600; any other value is ignored with a warning in the Hermes log and the default is used.
- Hermes reads both variables in the Hermes process environment and sends them, with the remaining request time, to Vibe in each request. Hermes itself waits 5 seconds longer than each window so that Vibe reports its own timeout first.
- A non-streamed call has no stall window: it is bounded by Hermes' own request timeout (minus 2 seconds on the Vibe side).
- Vibe has stall limits of its own, `api_timeout` (720 seconds by default) and `api_stream_idle_timeout` (300 seconds by default) in Vibe's `config.toml`, and the plugin leaves them as they are. With both sets of defaults, the windows above end a silent streamed reply first. When one of Vibe's limits is shorter than the matching window (`api_timeout` against the first-token window, `api_stream_idle_timeout` against the idle window), Vibe ends the reply first (after one retry of its own when no chunk has arrived yet), and Hermes receives the plugin's generic error, not a timeout (see Errors).

## Errors

Hermes now receives the HTTP status of a Mistral failure, also when Mistral reports it inside a reply that had already started streaming (Vibe gives such an error 502 when Mistral names no status). Vibe answers it with the status and the provider's message, type and code (each cut to 200 characters), and the plugin raises an exception that carries `status_code` and `body`, so Hermes' own error classifier picks the recovery. Verdicts of Hermes v1.0.8:

- 401 or 403 (key refused or access forbidden): `auth`.
- 402 (payment required, for example an exhausted budget): `billing`.
- 429 (rate limit): `rate_limit`. Vibe has already retried the request before it gives up, within a budget the plugin bounds, unless the reply had already started streaming (see below).
- 5xx: `server_error` for 500, 502 and 504, `overloaded` for 503. Vibe has already retried them too, within the same budget, unless the reply had already started streaming.
- Network failure (connection dropped or refused, no HTTP status): `timeout`.
- Vibe cannot start (no Vibe where the launcher looks for it, a Vibe version not validated with this plugin, missing Vibe internals, `MISTRAL_ACP_VIBE_TOOL_DIR` or `MISTRAL_ACP_VIBE_HOME` not an absolute path, or no default folder): `format_error`, which the plugin gives Hermes itself with a fixed message that names `vibe-acp-local --doctor`; the launcher runs once and Hermes does not retry it.
- Timeout (the plugin's first-token, idle or total window expired): `timeout`.
- Model not offered by this Vibe (an id missing from the session's model list): `model_not_found`, before any call to Mistral; Hermes does not retry it.

Other errors that are not Mistral HTTP or network failures reach Hermes as a generic error that names only the exception's class, which Hermes classifies as `unknown`: for example `Hermes native completion failed (StreamStalledError)` when one of Vibe's own stall limits ended the reply (see Timeouts). The model refusal keeps `model_not_found` whatever words the ids hold, such as `overloaded`, `rate_limit` or `quota`: the plugin gives Hermes that verdict itself. The body Mistral sends when a Vibe or API budget is exhausted was not measured: the 402 verdict rests on the status alone.

Vibe 3.2.8 retries a 429, a 5xx and a network failure by itself. For each call the plugin lowers that retry budget to 10 seconds less than the first-token window (streamed) or than the remaining request time (not streamed), never above Vibe's own `api_retry_max_elapsed_time` (300 seconds by default), so that the last failure reaches Hermes with its status before that window ends. In a streamed reply, once a first chunk (text, reasoning or a tool call) has arrived, Vibe retries nothing: the failure ends the call and reaches Hermes as listed above. A refused key or an expired sign-in (401) is asked of Vibe again once, and the request is sent again only when Vibe then gives a different credential; the retries of the request sent again end 10 seconds before the same window. With an API key in Vibe's `.env` rather than a sign-in, Vibe has no other credential to give, so the request is not sent again: Hermes gets `auth`, and its next call, in a new Vibe session, uses that key again.

Hermes then applies its own policy to what reaches it, as for any provider. It retries a retryable verdict (`rate_limit`, `server_error`, `overloaded`, `timeout`, `unknown`), three attempts by default (`agent.api_max_retries`). After a 5xx it may send the request again without streaming, at most once a minute. For `timeout`, `server_error` and `overloaded` it may then start up to five more rounds after a wait while nothing has been shown yet (`agent.auto_recovery_cycles`). Every call Hermes makes is a new call to Vibe, with Vibe's own retries inside it, so a failure that lasts a whole turn can cost many calls: 18 were measured for a network failure on Hermes Agent 1.0.8. The plugin reports a network failure with an exception that is not a Python `ConnectionError`, so Hermes does not also reconnect it within an attempt (`HERMES_STREAM_RETRIES`). Hermes does not retry `auth`, `billing`, `format_error` or `model_not_found`. When the failure ends a reply that had already shown text, Hermes 1.0.8 does not retry it: it keeps the text and asks the model to continue, up to three more calls (a context overflow ends the turn instead).

## Voice (TTS and STT)

Hermes Agent 1.0.8 (compatible with 1.1.1 plugin surfaces) does not call `register(ctx)` on `kind: model-provider` plugins, so voice support ships as a separate standalone companion plugin in `voice/` (`mistral-acp-voice`). It reuses the local authenticated Mistral Vibe session via `_hermes/v1/tts` and `_hermes/v1/stt`, shares the warm worker pool via `MistralACPProfile.lease_shared_worker` (falling back to standalone workers under `plugins.isolation: host` or `MISTRAL_ACP_LAUNCHER`), and keeps the same fail-closed local launch profile guard (`pool_home()`).

Install the companion plugin alongside `mistral-acp`:

```sh
hermes plugins install M1n-74316D65/hermes-mistral-vibe#voice --enable
```

Configure `config.yaml` to select `mistral-acp` for speech output and transcription:

```yaml
tts:
  provider: mistral-acp
stt:
  provider: mistral-acp
```

Supported formats, streaming features, and limits:

- **TTS**: outputs `opus` (Ogg/Opus voice bubbles without `ffmpeg` when writing `.ogg`/`.opus`), `mp3`, `wav`, `flac`, or `pcm`, up to 10,000 characters per call. Supports dynamic `list_voices()` and streaming playback via `stream()` and `streams_pcm` (24 kHz PCM by default, or Opus). Default model: `voxtral-mini-tts-latest`; default voice: `gb_jane_neutral`.
- **STT**: transcribes batch audio files up to 25 MiB (`34 MiB` base64 cap on the Vibe side) and supports live 16 kHz mono `s16le` PCM realtime streaming via `open_stream_session()`. Default model: `voxtral-mini-latest` (falls back from Vibe's realtime default). Any Hermes `prompt` hint is safely ignored.
- **Config options (`voice/plugin.yaml` `config_schema`)**: `enable_pcm_streaming` (default `true`), `pcm_sample_rate` (default `24000`), and `enable_realtime_stt` (default `true`).
- **Profile isolation**: hosted, foreign-profile, and unbound multiplex requests report `is_available() == False` and fail closed rather than touching the launch user's Vibe session.

**Billing caveat:** Mistral does not guarantee whether Voxtral TTS/STT requests sent through the local Vibe session draw from the Vibe allowance or the API allowance. Verify empirically on your account before relying on a subscription allowance.

## Extras (Web Search, OCR and Vibe Status)

Like voice support, web search and extraction, OCR, and Vibe status/quota reporting ship as a separate `kind: standalone` companion plugin in `extras/` (`mistral-acp-extras`), keeping `voice/` independent. It reuses the local authenticated Mistral Vibe session via `_hermes/v1/web_search`, `_hermes/v1/web_fetch`, `_hermes/v1/ocr`, and `_hermes/v1/status`, shares the warm worker pool via `MistralACPProfile.lease_shared_worker` (falling back to standalone workers under `plugins.isolation: host` or `MISTRAL_ACP_LAUNCHER`), and enforces the same fail-closed local launch profile guard (`pool_home()`).

Install the companion plugin alongside `mistral-acp`:

```sh
hermes plugins install M1n-74316D65/hermes-mistral-vibe#extras --enable
```

Configure `config.yaml` to select `mistral-acp` for web search and extraction:

```yaml
web:
  search_backend: mistral-acp
  extract_backend: mistral-acp
  keyless_rescue: false  # recommended for strict fail-closed behavior
```

Features, limits, and configuration:

- **Web Search (`web.search_backend: mistral-acp`)**: calls `POST /v1/conversations` via Vibe's sign-in with a verified `tool.execution` requirement and bidi/control sanitization on results. Hermes 1.0.8 defaults `web.keyless_rescue: true`, so operators wanting strict fail-closed behavior without anonymous keyless-ring fallback should set `web.keyless_rescue: false`.
- **Web Extract (`web.extract_backend: mistral-acp`)**: implements `WebSearchProvider.extract()` via Vibe's SSRF-pinned `run_web_fetch` (`_hermes/v1/web_fetch`), controlled by `enable_web_extract`.
- **OCR (`mistral_ocr` tool)**: extracts Markdown, tables, headers, and footers from local PDFs and images (up to 25 MiB, magic-byte MIME detection with safe file-extension fallback) or public `https://` URLs via `mistral-ocr-latest`. Enforces `agent.file_safety` read-blocklist checks on local files and rejects `http://`, `file://`, `data:`, userinfo, `localhost`, and private, link-local, or CGNAT IP addresses.
- **Vibe Status and Quota (`/vibe-status [quota|models|doctor]` and `hermes vibe-status [--json] [--no-billing] [--models] [--doctor]`)**: reads `/v1/billing/subscription` and `/v1/billing/budget` directly without mutating Vibe config or exposing `api_key.preview`, and degrades gracefully on HTTP 403/404 and signed-out state. Under `plugins.isolation: host`, Hermes skips `ctx.register_cli_command()` (`hermes vibe-status`), while `/vibe-status`, web search, web extract, and `mistral_ocr` remain available.
- **Config toggles (`extras/plugin.yaml` `config_schema`)**: `enable_web_search`, `enable_web_extract`, `enable_ocr`, and `enable_status` (all default to `true`).
- **Profile isolation**: hosted, foreign-profile, and unbound multiplex requests fail closed rather than touching the launch user's Vibe session.

**Billing caveat:** As with LLM and voice, Mistral does not guarantee whether web search and OCR requests sent through the local Vibe session draw from the Vibe allowance or the API allowance. Measure empirically on your account before relying on a subscription allowance.

## Development

This provider builds on Hermes's shared `ACPClient`. The tests need a checkout of Hermes Agent v1.0.8 with its own venv (`uv sync --frozen --no-dev --python 3.14` in that checkout; Hermes' lock covers Python 3.14 only) and a Python 3.12 venv holding Mistral Vibe 3.2.8 from the hashed `ci/requirements-vibe.txt` (`python -m pip install --require-hashes -r ci/requirements-vibe.txt`), plus `ruff==0.17.1`. Run them from the plugin's folder with a fresh temporary `HERMES_HOME` and `VIBE_HOME`, so that no test touches your own Hermes or Vibe files or the keychain:

```sh
HERMES=/path/to/hermes-agent
VIBE_VENV=/path/to/vibe-venv
T="$(mktemp -d)"
export HERMES_HOME="$T/hermes-home" VIBE_HOME="$T/vibe-home" VIBE_TEST_DISABLE_KEYRING=1
mkdir "$HERMES_HOME" "$VIBE_HOME"
PYTHONPATH="$HERMES" "$VIBE_VENV/bin/python" -B -m unittest discover -s . -p 'test_*.py' -v
PYTHONPATH="$HERMES" "$HERMES/.venv/bin/python" -B -m unittest discover -s . -p 'test_*.py' -v
PYTHONPATH=".:$HERMES" "$VIBE_VENV/bin/python" -B -m unittest discover -s tests_vibe -p 'test_*.py' -v
PYTHONPATH=".:$HERMES" "$HERMES/.venv/bin/python" -B -m unittest discover -s tests_hermes -p 'test_*.py' -v
PYTHONPATH=".:$HERMES" "$VIBE_VENV/bin/python" -B -m unittest discover -s tests_contract -p 'test_*.py' -v
"$VIBE_VENV/bin/ruff" check --isolated --no-cache --select E4,E7,E9,F --target-version py311 .
/bin/sh -n vibe-acp-local
```

`tests_contract/` starts the real launcher on Vibe 3.2.8 against a local fake Mistral server on 127.0.0.1, with a test key: it needs no Mistral account and no network. Also validate all three plugin manifests with `hermes plugins validate "$PWD"`, `hermes plugins validate "$PWD/voice"`, and `hermes plugins validate "$PWD/extras"`. Compatibility with Vibe is pinned because the subprocess shim uses its Python runtime internals.

The GitHub Actions workflow `.github/workflows/ci.yml` runs these commands on Ubuntu and macOS for every push and pull request, with the hashed Vibe 3.2.8 wheel and Hermes v1.0.8 at a pinned commit; it shards `tests_contract` across 2 parallel jobs and validates all three plugin manifests alongside the other gates. It needs no secret and no Mistral account, and it runs with read-only repository permissions. A nightly job, allowed to fail, installs the newest Vibe from PyPI and runs `./vibe-acp-local --doctor` on it, to show early whether a new Vibe release still has what this plugin needs.
