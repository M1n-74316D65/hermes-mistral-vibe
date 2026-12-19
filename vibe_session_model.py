"""Version-scoped Vibe launcher: capability probe, temporary model selection and opt-in Hermes inference."""
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import runpy
import sys


SUPPORTED_VERSION = "2.24.5"
VALIDATED_VERSIONS = (SUPPORTED_VERSION,)
# Every Vibe internal this launcher and vibe_native_completion.py patch or call, as "<module>:<attribute path>".
# doctor.py reads this list too.
REQUIRED_SYMBOLS = (
    "acp:RequestError",
    "acp.schema:AgentMessageChunk",
    "acp.schema:AgentThoughtChunk",
    "acp.schema:TextContentBlock",
    "acp.schema:SetSessionConfigOptionResponse",
    "vibe.acp.entrypoint:main",
    "vibe.acp.agent:VibeAcpAgent.ext_method",
    "vibe.acp.agent:VibeAcpAgent.prompt",
    "vibe.acp.agent:VibeAcpAgent.set_config_option",
    "vibe.acp.agent:VibeAcpAgent._get_session",
    "vibe.acp.agent:VibeAcpAgent._config_options",
    "vibe.acp.exceptions:InvalidRequestError",
    "vibe.app_server._legacy_session_runtime:LegacySessionRuntimeController._open_runtime",
    "vibe.app_server.protocol:ConfigWriteOpWire",
    "vibe.core.config:DEFAULT_MISTRAL_API_ENV_KEY",
    "vibe.core.config.layers.overrides:OverridesLayer.NAME",
    "vibe.core.tools.mcp.registry:MCPRegistry.get_tools_async",
    "vibe.core.types:AvailableTool",
    "vibe.core.types:LLMMessage",
    "vibe.core.agent_loop._loop:AgentLoop._build_backend_metadata",
    "vibe.core.agent_loop._loop:AgentLoop._get_extra_headers",
    "vibe.core.agent_loop._loop:AgentLoop._update_stats",
    "vibe.core.llm.backend.mistral:MistralBackend.complete",
    "vibe.core.llm.backend.mistral:MistralBackend.complete_streaming",
)
INFO_FLAGS = ("--setup", "--help", "-h", "--version", "-v")
# The only inherited variables the Vibe process keeps: main() drops every other one before Vibe starts, so other
# providers' keys, Hermes' own variables and VIBE_* overrides never reach Vibe; proxy and certificate settings do.
ENV_ALLOWLIST = frozenset({
    "HOME", "PATH", "USER", "LOGNAME", "LANG", "TMPDIR", "TZ",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
    "VIBE_HOME", "VIBE_TEST_DISABLE_KEYRING", "MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE",
})
ENV_ALLOWED_PREFIXES = ("LC_",)
_NOT_IMPORTED = object()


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


def session_model_setter(original, operation, response, invalid_request, layer):
    async def set_config_option(self, config_id, session_id, value, **kwargs):
        if config_id != "model":
            return await original(self, config_id, session_id, value, **kwargs)
        session = self._get_session(session_id)
        config = session.app_server.resources.config
        if not isinstance(value, str) or not any(m.alias == value for m in config.current.models):
            raise invalid_request(f"Unsupported model {value!r}")
        if config.current.active_model.alias != value:
            result = await config.write(
                [operation(op="set", path="/active_model", value=value, target_layer=layer)],
                reason="ACP session model selection",
                reload_runtime=True,
            )
            if result.rejected or result.failures or config.current.active_model.alias != value:
                raise invalid_request(f"Could not select session model {value!r}")
        return response(config_options=self._config_options(session))

    return set_config_option


def main():
    try:
        installed = version("mistral-vibe")
    except PackageNotFoundError:
        raise SystemExit(
            f"Mistral Vibe is not installed for this Python ({sys.executable}). Validated: {_validated()}."
        ) from None
    validated = installed in VALIDATED_VERSIONS
    if not validated and os.environ.get("MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE") != "1":
        raise SystemExit(
            f"Mistral Vibe {installed} is not validated with this plugin (validated: {_validated()}). "
            f"Install {SUPPORTED_VERSION}, or set MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1 to try it."
        )
    # Probe only when a patch will be installed; the info flags run stock Vibe code only.
    if not any(flag in sys.argv[1:] for flag in INFO_FLAGS):
        missing = probe_symbols()
        if missing:
            raise SystemExit(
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
    os.environ.pop("MISTRAL_API_KEY", None)
    os.environ.pop("DEBUG_MODE", None)
    os.environ["VIBE_ENABLE_TELEMETRY"] = "false"
    os.environ["VIBE_ENABLE_CONNECTORS"] = "false"
    os.environ["VIBE_DEFAULT_AGENT"] = "ask"
    os.environ["VIBE_DISABLED_TOOLS"] = '["*"]'
    from vibe.acp.entrypoint import main as vibe_main

    if not any(flag in sys.argv[1:] for flag in ("--setup", "--help", "-h", "--version", "-v")):
        from acp.schema import SetSessionConfigOptionResponse
        from vibe.acp.agent import VibeAcpAgent
        from vibe.acp.exceptions import InvalidRequestError
        from vibe.app_server.protocol import ConfigWriteOpWire
        from vibe.core.config.layers.overrides import OverridesLayer

        # Both modes: Vibe's own setter would write the chosen model into the
        # user's Vibe config file; this one keeps the choice to the session.
        VibeAcpAgent.set_config_option = session_model_setter(
            VibeAcpAgent.set_config_option, ConfigWriteOpWire,
            SetSessionConfigOptionResponse, InvalidRequestError, OverridesLayer.NAME,
        )
        if hermes_native:
            install = runpy.run_path(str(Path(__file__).with_name("vibe_native_completion.py")))["install"]
            install(VibeAcpAgent)
    vibe_main()


if __name__ == "__main__":
    main()
