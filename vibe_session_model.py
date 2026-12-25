"""Version-scoped Vibe launcher: capability probe, environment allowlist and opt-in Hermes inference."""
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import runpy
import sys


SUPPORTED_VERSION = "3.2.8"
VALIDATED_VERSIONS = (SUPPORTED_VERSION, "3.2.9")
# Every Vibe internal this launcher and vibe_native_completion.py patch or call, as "<module>:<attribute path>".
# doctor.py reads this list too.
REQUIRED_SYMBOLS = (
    "acp:RequestError",
    "acp.schema:AgentMessageChunk",
    "acp.schema:AgentThoughtChunk",
    "acp.schema:TextContentBlock",
    "vibe.acp.entrypoint:main",
    "vibe.acp.agent:VibeAcpAgent.ext_method",
    "vibe.acp.agent:VibeAcpAgent.prompt",
    "vibe.acp.agent:VibeAcpAgent._get_session",
    "vibe.acp.exceptions:InvalidRequestError",
    "vibe.app_server._unified_harness_backend_adapter:UnifiedHarnessBackendAdapter.__init__",
    "vibe.app_server._unified_harness_backend_adapter:UnifiedHarnessBackendAdapter._start_mcp_discovery",
    "mistralai_vibe_local_harness.vibe:ProviderAuthRequired",
    "mistralai_vibe_local_harness.vibe.adapters.mistral:execute_mistral_completion",
    "mistralai_vibe_local_harness.vibe.adapters.mistral:ProviderStreamError",
    "mistralai_vibe_local_harness.protocol:RustMessage",
    "mistralai_vibe_local_harness.protocol:RustToolDefinition",
    "mistralai_vibe_local_harness.protocol:RustTextContentBlock",
    "mistralai_vibe_local_harness.protocol:RustImageContentBlock",
    "mistralai_vibe_local_harness.protocol:RustReasoningPart",
    "mistralai_vibe_local_harness.protocol:RustReasoningTextContent",
    "mistralai_vibe_local_harness.protocol:RustCompletionResultToolCallPart",
    "mistralai.client.errors:MistralError",
    "httpx2:TransportError",
    "mistralai.client:Mistral",
    "mistralai.client.utils.retries:BackoffStrategy",
    "mistralai.client.utils.retries:RetryConfig",
    "vibe.utils.http:VibeAsyncHTTPClient",
    "vibe.utils.http:build_ssl_context",
    "vibe.utils.http:get_user_agent",
    "vibe.app_server.web_tools._web_search:WEB_SEARCH_INSTRUCTIONS",
    "vibe.app_server.web_tools._web_search:WebSearchError",
    "vibe.app_server.web_tools._web_search:parse_web_search_response",
    "vibe.app_server._billing:SubscriptionResult",
    "vibe.app_server._billing:BudgetResult",
    "mistralai.client.chat:Chat.complete_async",
    "mistralai.client.chat:Chat.stream_async",
    "vibe.core.config._model_aliases:build_alias_index",
    "vibe.app_server.web_tools._web_fetch:WebFetchArgs",
    "vibe.app_server.web_tools._web_fetch:WebFetchError",
    "vibe.app_server.web_tools._web_fetch:resolved_web_fetch_config",
    "vibe.app_server.web_tools._web_fetch:run_web_fetch",
    "mistralai.extra.realtime:UnknownRealtimeEvent",
)
INFO_FLAGS = ("--setup", "--help", "-h", "--version", "-v")
# The exit status of this file run as a script when main() refuses to start Vibe: the plugin reports it to Hermes
# as "Vibe could not start".
LAUNCH_REFUSED = 78
# The only inherited variables the Vibe process keeps: main() drops every other one before Vibe starts, so other
# providers' keys, Hermes' own variables and VIBE_* overrides never reach Vibe; proxy and certificate settings do.
# VIBE_CLI_OIDC_FLOW passes unchanged: it picks Vibe's sign-in flow (`device` shows a code), and Vibe refuses any value
# other than auto, browser and device.
ENV_ALLOWLIST = frozenset({
    "HOME", "PATH", "USER", "LOGNAME", "LANG", "TMPDIR", "TZ",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
    "VIBE_HOME", "VIBE_TEST_DISABLE_KEYRING", "VIBE_CLI_OIDC_FLOW", "MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE",
})
ENV_ALLOWED_PREFIXES = ("LC_",)
VALID_OIDC_FLOWS = frozenset({"auto", "browser", "device"})
_NOT_IMPORTED = object()


class LaunchRefused(SystemExit):
    """main() refuses to start Vibe; the text is the reason. Run as a script, the reason goes to stderr and the exit
    status is LAUNCH_REFUSED."""


def probe_symbols():
    """Return the REQUIRED_SYMBOLS entries this Vibe lacks, in order. Never raises.

    An entry is missing when importing its module raises any Exception, or when looking up one attribute of its
    path fails (absent, or the lookup itself raises).
    """
    modules = {}
    missing = []
    for entry in REQUIRED_SYMBOLS:
        module_name, _, path = entry.partition(":")
        if module_name not in modules:
            try:
                modules[module_name] = import_module(module_name)
            except Exception:
                modules[module_name] = _NOT_IMPORTED
        target = modules[module_name]
        if target is _NOT_IMPORTED:
            missing.append(entry)
            continue
        try:
            for part in path.split("."):
                target = getattr(target, part)
        except Exception:
            missing.append(entry)
    return missing


def _validated():
    return ", ".join(VALIDATED_VERSIONS)


def main():
    try:
        installed = version("mistral-vibe")
    except PackageNotFoundError:
        raise LaunchRefused(
            f"Mistral Vibe is not installed for this Python ({sys.executable}). Validated: {_validated()}."
        ) from None
    validated = installed in VALIDATED_VERSIONS
    if not validated and os.environ.get("MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE") != "1":
        raise LaunchRefused(
            f"Mistral Vibe {installed} is not validated with this plugin (validated: {_validated()}). "
            f"Install {SUPPORTED_VERSION}, or set MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1 to try it."
        )
    # Probe only when a patch will be installed; the info flags run stock Vibe code only.
    if not any(flag in sys.argv[1:] for flag in INFO_FLAGS):
        missing = probe_symbols()
        if missing:
            raise LaunchRefused(
                f"Mistral Vibe {installed} lacks internals this plugin needs: {', '.join(missing)} "
                f"(validated: {_validated()})."
            )
    if not validated:
        print(
            f"Warning: Mistral Vibe {installed} is not validated with this plugin (validated: {_validated()}); "
            "running because MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1.",
            file=sys.stderr,
        )
    # Mode gate based on PR #2 by kyoto-aircon.
    hermes_native = "--hermes-native" in sys.argv[1:]
    sys.argv[1:] = [arg for arg in sys.argv[1:] if arg != "--hermes-native"]
    # Child-only overrides, in both modes. The vendor CLI remains the owner of its sign-in;
    # do not inherit a metered key supplied by the Hermes process. Without --hermes-native,
    # Vibe's agent loop runs, but its tools and connectors stay off and its agent profile
    # stays `ask`: the stock default agent (accept-edits) would edit files in Hermes'
    # workspace without asking.
    # Allowlist first (exact names, or a prefix at the start of the name), values unchanged; the removals and
    # settings below run after it and win.
    kept = {name: value for name, value in os.environ.items()
            if name in ENV_ALLOWLIST or name.startswith(ENV_ALLOWED_PREFIXES)}
    os.environ.clear()
    os.environ.update(kept)
    oidc_flow = os.environ.get("VIBE_CLI_OIDC_FLOW")
    if oidc_flow is not None and oidc_flow not in VALID_OIDC_FLOWS:
        os.environ.pop("VIBE_CLI_OIDC_FLOW", None)
        print("Warning: ignoring invalid VIBE_CLI_OIDC_FLOW; expected auto, browser, or device.", file=sys.stderr)
    os.environ.pop("MISTRAL_API_KEY", None)
    os.environ.pop("DEBUG_MODE", None)
    os.environ["VIBE_ENABLE_TELEMETRY"] = "false"
    os.environ["VIBE_ENABLE_CONNECTORS"] = "false"
    os.environ["VIBE_DEFAULT_AGENT"] = "ask"
    os.environ["VIBE_DISABLED_TOOLS"] = '["*"]'
    # Vibe keeps its sign-in tokens in files of VIBE_HOME (0600), never in the system keychain.
    os.environ["VIBE_TOKEN_STORE"] = "file"
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    from vibe.acp.entrypoint import main as vibe_main

    # Vibe 3.2.8 keeps a model choice to the session: no setter is patched in either mode.
    if hermes_native and not any(flag in sys.argv[1:] for flag in INFO_FLAGS):
        from vibe.acp.agent import VibeAcpAgent

        install = runpy.run_path(str(Path(__file__).with_name("vibe_native_completion.py")))["install"]
        install(VibeAcpAgent)
    vibe_main()


if __name__ == "__main__":
    try:
        main()
    except LaunchRefused as refusal:
        print(refusal, file=sys.stderr)
        raise SystemExit(LAUNCH_REFUSED) from None
