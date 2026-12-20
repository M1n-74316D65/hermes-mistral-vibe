# Mistral Vibe ACP for Hermes Agent

A community model provider that uses the local Mistral Vibe CLI over Agent Client Protocol (ACP). Hermes owns the conversation, structured tool calls, approvals, execution and streaming display. This is an independent integration, not endorsed by Mistral or Nous Research. It does not use the separate `mistral-vibe` HTTP plugin.

## Install

Requires Hermes Agent **0.23.4 or newer**, `uv`, and **Mistral Vibe 2.24.5**, the only Vibe version validated with this plugin. The release was tested on macOS. Install that exact version and sign in to Vibe first:

```sh
hermes plugins install Thorballer/hermes-mistral-acp --enable
VIBE_TOOLS="$HOME/.local/share/hermes-mistral-acp/tools"
python3.12 -m venv "$VIBE_TOOLS/mistral-vibe"
"$VIBE_TOOLS/mistral-vibe/bin/python" -m pip install --require-hashes \
  -r "$HOME/.hermes/plugins/mistral-acp/ci/requirements-vibe.txt"
```

The block installs the plugin first: `ci/requirements-vibe.txt` is a file of the installed plugin's folder (`~/.hermes/plugins/mistral-acp/` for the default Hermes home). It then installs Vibe 2.24.5 in a virtual environment of its own, which leaves any `mistral-vibe` uv tool alone. Set `MISTRAL_ACP_VIBE_TOOL_DIR` to that folder (the absolute path, the folder that contains `mistral-vibe/bin/python`) in the environment Hermes runs in: the launcher reads it before Vibe starts, and Vibe itself does not receive it. Sign in with `./vibe-acp-local --sign-in` from the plugin's folder, with `MISTRAL_ACP_VIBE_TOOL_DIR` set in that shell too (see `## Machine without a screen`), rather than `vibe --setup`. Both Vibe versions read `~/.vibe` unless `VIBE_HOME` is set in the environment Hermes runs in (`VIBE_HOME` reaches Vibe).

On a machine with no other Vibe, `uv tool install mistral-vibe==2.24.5` then `vibe --setup` also work, but that command replaces any `mistral-vibe` uv tool already installed, and an update of that tool replaces 2.24.5.

Vibe offers to update itself, and an update replaces 2.24.5: the plugin then refuses to start. Turn that prompt off with `enable_update_checks = false` in Vibe's config (`~/.vibe/config.toml`). To try an unvalidated Vibe version anyway, set `MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1` in the environment Hermes runs in: the launcher still checks that every Vibe internal it patches or calls is present, refuses to start otherwise, and prints a warning line when it runs. An unvalidated version may behave differently even when every internal is present.

Select **Mistral Vibe (subscription)** in `/model`, or use `hermes -z 'Reply with OK.' --provider mistral-acp -m mistral-medium-3.5`. Vibe 2.24.5 offers Mistral Medium 3.5 (`mistral-medium-3.5`, its default) and Devstral Small (`devstral-small`) by default. A model Vibe does not offer is refused before any call to Mistral, with Hermes' `model_not_found` verdict, rather than silently switched. Aliases: `medium` and `devstral`.

## Diagnose

From the plugin's folder, run `./vibe-acp-local --doctor`. It prints one line per check and exits 0 only when no line says `FAIL`:

```text
check uv-tool-dir: /Users/you/.local/share/uv/tools (uv tool dir)
OK   vibe-python: /Users/you/.local/share/uv/tools/mistral-vibe/bin/python
OK   vibe-version: 2.24.5 (validated)
OK   internals: 24 of 24 present
OK   sign-in: authenticated (vibe_home_env_file)
```

- `check uv-tool-dir`: the folder where the launcher looks for Vibe, and how it found it (`MISTRAL_ACP_VIBE_TOOL_DIR`, `UV_TOOL_DIR`, `uv tool dir` or `default`).
- `vibe-python`: Vibe's own Python, which runs the plugin's launcher. `FAIL` means Vibe is not installed in that folder, as a uv tool or as a `mistral-vibe` virtual environment.
- `vibe-version`: the installed Vibe version, and whether this plugin validated it.
- `internals`: every Vibe internal the plugin patches or calls. `FAIL` lists the missing ones.
- `sign-in`: the answer of Vibe's own `_auth/status`, asked from a Vibe process started the way Hermes starts it. `FAIL` means Vibe has no usable sign-in (run `vibe --setup`) or did not answer within 30 seconds. `SKIP` means the version or the internals check failed, so Vibe was not started.

The doctor reads no credential file and no keychain itself, and prints no secret: only fixed words, version strings, paths, symbol names and Vibe's sign-in kind.

## Machine without a screen

To sign Vibe in on a Mac without a screen, run `./vibe-acp-local --sign-in` from the plugin's folder as the user Hermes runs as, for example over SSH. It runs the checks of `--doctor`, then prints a sign-in URL and its expiry:

```text
check uv-tool-dir: /Users/you/.local/share/uv/tools (uv tool dir)
OK   vibe-python: /Users/you/.local/share/uv/tools/mistral-vibe/bin/python
OK   vibe-version: 2.24.5 (validated)
OK   internals: 24 of 24 present
INFO sign-in-url: https://…
INFO sign-in-expires: 2026-12-19T14:25:47Z
```

Open that URL in a browser on any device, signed in to Mistral. The command waits up to 15 minutes for the sign-in and ends with the doctor's `sign-in` line, for example `OK   sign-in: authenticated (vibe_home_env_file)`; it exits 0 only when that line says `OK`. A URL that is not printable ASCII without spaces is not shown (`FAIL sign-in: unreadable answer`). Anyone who sees the URL before you use it could complete the sign-in into their own account.

Without `VIBE_TEST_DISABLE_KEYRING=1` in the environment Hermes runs in, Vibe 2.24.5 first tries the system keychain: on macOS it runs `security add-generic-password ... -A`, which makes the item readable by any application without a prompt, and on an account without a graphical session that call may fail or wait for a window nobody sees (not verified). With `VIBE_TEST_DISABLE_KEYRING=1` (it reaches Vibe), the key goes to `$VIBE_HOME/.env` with mode 0600. Keychain access from an SSH session or a LaunchDaemon is not verified: run `./vibe-acp-local --doctor` in the same context as Hermes to see which store Vibe reads (`os_keyring` or `vibe_home_env_file`).

## Security, privacy and compatibility

- Each request is sent over stdio to an installed Vibe subprocess. Vibe itself reads its own configuration and sign-in, and its backend makes the inference calls to Mistral. This plugin does not open Vibe's credential files or the system keychain directly; nothing is copied into Hermes's credential pool. Before Vibe starts, the launcher keeps only an allowlist of environment variables, `HOME`, `PATH`, `USER`, `LOGNAME`, `LANG`, `TMPDIR`, `TZ`, `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`, `http_proxy`, `https_proxy`, `all_proxy`, `no_proxy`, `SSL_CERT_FILE`, `SSL_CERT_DIR`, `VIBE_HOME`, `VIBE_TEST_DISABLE_KEYRING`, `MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE` and every name that starts with `LC_`, so other providers' keys, Hermes' own variables (a Hermes `MISTRAL_API_KEY` included) and any `VIBE_*` override in Hermes' environment do not reach Vibe (configure Vibe in its own `config.toml` or `$VIBE_HOME/.env`, which still apply); proxy and certificate settings do. A separately configured Vibe account or API key is controlled by Vibe.
- A version-checked Python shim changes behavior only inside the launched Vibe process. It uses Vibe's session override layer for model selection, disables Vibe prompt execution on this transport, and disables Vibe tools, connectors and optional telemetry in the child. Neither installed Vibe code nor its saved config is edited. If the required version is missing, the plugin fails closed.
- Warm workers are reused only in the local launch profile and separated by model and workspace. Hosted, foreign-profile, and unbound multiplex requests fail closed rather than using the launch user's account. The pool is bounded; idle workers expire after one hour. Each turn gets a fresh ACP session on a warm process, and the session is closed at the end of the turn, so no conversation state carries between turns and the prompt prefix stays byte-identical for server-side caching. A warm process is replaced after 500 turns. Hermes sends a SHA-256 hash of its conversation scope, which Vibe uses as its `x-affinity` header, so the affinity stays the same for a whole conversation; without a conversation scope Vibe keeps its own session id. Calls that follow a tool result are labelled `secondary_call`, as Vibe does itself. No silent fallback to HTTP or the stock Vibe coding loop. Text and function calls are supported; image inputs are not.
- **Billing is not guaranteed.** Vibe handles authentication and inference. Hermes token counts do not establish the credit bucket charged; confirm usage with Mistral before relying on a subscription allowance.

## Billing and the `--hermes-native` fallback

Mistral's 2026-11-23 allowance change moves usage from third-party tools onto the monthly API allowance, while keeping "the use of Mistral harnesses via ACP with third-party tools" accepted. This plugin is that shape: the agent is Mistral's own `vibe-acp`, and the ACP client is Hermes.

The one place this plugin is **not** stock Vibe is `--hermes-native`, which bypasses Vibe's coding prompt and agent loop so Hermes owns the tool loop. Vibe still authenticates, still builds the request with its own backend and request builders, and still sends it — but its agent loop does not run.

If Mistral's classifier requires the Vibe agent loop to have run, that bypass is what would move usage to the API allowance. To fall back to unambiguously stock Vibe, remove `--hermes-native` from `VibeTransport.default_args` in `__init__.py`: that tuple is the one place that picks the mode. Vibe's agent loop then answers each turn through Hermes' generic ACP client. Vibe's own tools stay disabled and Hermes' tools are described in the prompt text instead, so you lose structured tool calls and live text streaming, and pay the harness's prompt overhead. Model selection stays session-only: it is never written to your Vibe config.

To see which figure native mode moves on your own account, follow this protocol:

1. After a billing-period reset, note the Vibe Code budget percentage and the API usage figure.
2. Run N turns in native mode (with `--hermes-native`, the default), and nothing else on that Mistral account during the window.
3. Sum the `Vibe ACP usage:` lines of `~/.hermes/logs/agent.log` for that window: one INFO line per successful model call (a failed call writes none), with its model, mode, call type and token counts; `cached_tokens` are the provider's cache hits. Hermes rotates that file, so include `agent.log.1` and older files that cover the window.
4. Re-check both figures and write down which one moved: the Vibe Code budget, the API usage, or both.
5. Repeat in stock mode (without `--hermes-native`, where no usage line is written: count turns instead).

With Vibe 2.24.5 the plugin cannot read the budget itself, so note both figures yourself.

## Timeouts

- `MISTRAL_ACP_FIRST_TOKEN_TIMEOUT` (default 120 seconds): how long a streamed reply may wait for its first token.
- `MISTRAL_ACP_IDLE_TIMEOUT` (default 35 seconds): the longest silence between two streamed chunks.
- Both accept a number of seconds from 1 to 3600; any other value is ignored with a warning in the Hermes log and the default is used.
- Hermes reads both variables in the Hermes process environment and sends them, with the remaining request time, to Vibe in each request. Hermes itself waits 5 seconds longer than each window so that Vibe reports its own timeout first.
- A non-streamed call has no stall window: it is bounded by Hermes' own request timeout (minus 2 seconds on the Vibe side).

## Errors

Hermes now receives the HTTP status of a Mistral failure. Vibe answers it with the status and the provider's message, type and code (each cut to 200 characters), and the plugin raises an exception that carries `status_code` and `body`, so Hermes' own error classifier picks the recovery. Verdicts of Hermes v1.0.7:

- 401 or 403 (key refused or access forbidden): `auth`.
- 402 (payment required, for example an exhausted budget): `billing`.
- 429 (rate limit): `rate_limit`. Vibe has already retried the request before it gives up.
- 5xx: `server_error` for 500, 502 and 504, `overloaded` for 503. Vibe has already retried them too.
- Network failure (connection dropped or refused, no HTTP status): `timeout`.
- Timeout (Vibe's first-token, idle or total window expired): `timeout`.
- Model not offered by this Vibe (for example `mistral-large-4` on Vibe 2.24.5): `model_not_found`, before any call to Mistral; Hermes does not retry it.

Other errors that are not Mistral HTTP or network failures keep the previous generic error. The body Mistral sends when a Vibe or API budget is exhausted was not measured: the 402 verdict rests on the status alone.

## Development

This provider builds on Hermes's shared `ACPClient`. The tests need a checkout of Hermes Agent v1.0.7 with its own venv (`uv sync --frozen --no-dev --python 3.14` in that checkout; Hermes' lock covers Python 3.14 only) and a Python 3.12 venv holding Mistral Vibe 2.24.5 from the hashed `ci/requirements-vibe.txt` (`python -m pip install --require-hashes -r ci/requirements-vibe.txt`), plus `ruff==0.17.1`. Run them from the plugin's folder with a fresh temporary `HERMES_HOME` and `VIBE_HOME`, so that no test touches your own Hermes or Vibe files or the keychain:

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

`tests_contract/` starts the real launcher on Vibe 2.24.5 against a local fake Mistral server on 127.0.0.1, with a test key: it needs no Mistral account and no network. Also run `hermes plugins validate "$PWD" --install-deps`. Compatibility with Vibe is pinned because the subprocess shim uses its Python runtime internals.

The GitHub Actions workflow `.github/workflows/ci.yml` runs these commands on Ubuntu and macOS for every push and pull request, with the hashed Vibe 2.24.5 wheel and Hermes v1.0.7 at a pinned commit. It needs no secret and no Mistral account, and it runs with read-only repository permissions. A nightly job, allowed to fail, installs the newest Vibe from PyPI and runs `./vibe-acp-local --doctor` on it, to show early whether a new Vibe release still has what this plugin needs.
