"""A structured Hermes model provider over Mistral Vibe's local ACP process."""
from contextlib import contextmanager
from contextvars import ContextVar
import importlib.util
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

from agent.acp_client import ACPClient
from providers import register_provider
from providers.base import ProviderProfile

MODE_ENV = "MISTRAL_ACP_MODE"
_LISTED_MODEL = re.compile(r'[A-Za-z0-9._:/-]{1,80}')

# Context windows Hermes may use, for the seven models of the real account's catalog of 2026-12-21. Each
# value is the smaller of the model's max_context_length in that catalog and 400,000, the compaction
# threshold Vibe 3.2.8 reported for its own conversations on that account (the built-in default's
# auto_compact_threshold, vibe/core/config/vibe_schema.py:272). The native mode does not run Vibe's loop
# and Vibe bounds neither number on this transport, so the smaller is declared. Any other model stays
# undeclared: get_model_context_length answers None and Hermes keeps its own fallback and warning.
CONTEXT_LENGTHS = {'mistral-large-4-0': 400_000, 'mistral-5-0-flash': 400_000, 'mistral-5-0-nano': 400_000,
                   'mistral-medium-latest': 262_144, 'zai-glm-5-3': 400_000, 'zai-glm-5-3-flash': 400_000,
                   'deepseek-v4-1-flash-1017': 400_000}

# Vibe 3.2.8's built-in default model (vibe/core/config/vibe_schema.py:259-273), the one model it offers
# without a catalog. A discovery that offers only it says nothing about the account's catalog, so it gives
# None and Hermes keeps its own list or falls back to this model.
VIBE_DEFAULT_MODEL = 'mistral-large-4-0'

# The efforts of Hermes' reasoning setting the profile passes on (r13b B8); Hermes clamps its own `ultra` to
# `max` before the profile sees it, and thinking off is passed as `none`.
REASONING_EFFORTS = ('minimal', 'low', 'medium', 'high', 'xhigh', 'max')

# One discovery at a time, memoized per launch home: a result with rows is reused for DISCOVERY_TTL
# seconds, a None result for DISCOVERY_RETRY seconds, and one discovery budgets DISCOVERY_TIMEOUT seconds
# from spawn to the session/new answer.
DISCOVERY_TIMEOUT = 10.0
DISCOVERY_TTL = 600.0
DISCOVERY_RETRY = 60.0
DEFAULT_MODEL_ALIASES = {
    'mistral-5-flash': 'mistral-5-0-flash',
    'mistral-5-nano': 'mistral-5-0-nano',
    'mistral-large': 'mistral-large-4-0',
}

_DISCOVERY_LOCK = threading.Lock()
_DISCOVERED = {}
_DISCOVERED_CONTEXTS = {}
_DISCOVERED_METADATA = {}
_LAST_CONTEXTS = threading.local()
_LAST_METADATA = threading.local()
_LAST_ALIASES = threading.local()


def _load_sibling(name):
    spec = importlib.util.spec_from_file_location(f'{__name__}.{name}', Path(__file__).with_name(f'{name}.py'))
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load Mistral ACP component: {name}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # This plugin's own namespace only.
    spec.loader.exec_module(module)
    return module


# What Hermes shows when the plugin refused to start Vibe: a fixed text, no path, no value read from the
# environment, true for every refusal that exits with LAUNCH_REFUSED.
NOT_STARTED_MESSAGE = (
    "Mistral Vibe could not start. The plugin did not start it, for one of these reasons: no Vibe where the "
    "plugin looks for it, a Vibe version not validated with the plugin, Vibe internals the plugin needs are "
    "missing, MISTRAL_ACP_VIBE_TOOL_DIR or MISTRAL_ACP_VIBE_HOME is not an absolute path, or there is no default "
    "folder because neither XDG_DATA_HOME nor HOME is an absolute path. Run vibe-acp-local --doctor from the "
    "plugin's folder, with the environment Hermes runs in, to see which, and see the Install section of the "
    "plugin's README.")


class VibeModelNotOffered(RuntimeError):
    """The requested model is not one this Vibe session offers."""


def classify_vibe_error(error, **context):
    """Hermes' provider-profile hook: model_not_found for this plugin's model refusal, a fixed message without
    retry or fallback when the plugin refused to start Vibe, else None.

    Only the class of `error` is read (never its text, which holds untrusted model ids); the other arguments are
    ignored. It never raises and logs nothing, and every call returns a new dict.
    """
    try:
        refused = isinstance(error, VibeModelNotOffered)
        not_started = isinstance(error, _warm.VibeNotStarted)
    except Exception:
        return None
    if refused:
        return {'reason': 'model_not_found', 'retryable': False, 'should_fallback': True}
    if not_started:
        return {'reason': 'format_error', 'retryable': False, 'should_fallback': False,
                'error_context': {'display_message': NOT_STARTED_MESSAGE}}
    return None


class VibeTransport(ACPClient):
    default_command = str(Path(__file__).with_name('vibe-acp-local').resolve())
    default_args = ('--hermes-native',)
    marker_base_url = 'process://mistral-vibe-native'
    placeholder_model = 'mistral-acp'
    label = 'Mistral Vibe ACP'
    missing_command_hint = "The plugin's launcher vibe-acp-local is missing: reinstall the plugin."
    auth_required_hint = ("Sign in with the plugin's launcher: vibe-acp-local --sign-in, from the plugin's "
                          "folder (see its README).")

    def _spawn(self):
        process = super()._spawn()
        if (stream := _STREAM.get()) is not None:
            stream.attach(process.terminate)
        return process

    def _create_chat_completion(self, **kwargs):
        # Same rule as the native client: hosted, foreign-profile and unbound
        # multiplex requests never reach the launch user's Vibe sign-in.
        if _native._pool_home() is None:
            raise RuntimeError('Mistral Vibe ACP is available only in the local launch profile')
        return super()._create_chat_completion(**kwargs)

    @staticmethod
    def _model_option(result):
        return next((item for item in (result or {}).get('configOptions', [])
                     if isinstance(item, dict) and 'model' in (item.get('id'), item.get('category'))), {})

    def _select_requested_model(self, session, request, requested):
        if not requested:
            return
        option = self._model_option(session)
        offered = {item.get('value') for item in option.get('options', [])
                   if isinstance(item, dict) and not self.model_entry_disabled(item)}
        if requested not in offered:
            kept = []
            for item in option.get('options', []):
                if not isinstance(item, dict) or self.model_entry_disabled(item):
                    continue
                value = item.get('value')
                if isinstance(value, str) and _LISTED_MODEL.fullmatch(value):
                    kept.append(value)
                    if len(kept) == 10:
                        break
            listed = ', '.join(kept) if kept else 'none'
            raise VibeModelNotOffered(
                f'Unknown model {requested!r} for Mistral Vibe: this Vibe session offers {listed}.')
        if option.get('currentValue') != requested:
            selection = request('session/set_config_option', {
                'sessionId': session['sessionId'], 'configId': option.get('id') or 'model', 'value': requested,
            })
            if self._model_option(selection).get('currentValue') != requested:
                raise RuntimeError(f'Vibe did not confirm model {requested!r}')


_STREAM = ContextVar('mistral_acp_stream', default=None)
_native = _load_sibling('native_provider')
_warm = _load_sibling('warm_session')
_account = _load_sibling('account_integration')
_client = _native.client_class(VibeTransport, _STREAM, _load_sibling('live_stream'), _warm)


def _discover():
    """The models one short Vibe session offers, as a tuple of `offered_models` rows, or None.

    Builds the plugin's own transport, opens one ACP session within DISCOVERY_TIMEOUT (initialize then
    session/new only; this sends no request of its own except best-effort model metadata) and reads the
    model list of the session/new answer. The process is ended before this returns, on success, error and
    timeout. _STREAM is None while it runs, so a discovery never attaches its process to a live stream,
    and the caller's value is back afterwards. Any exception, an empty result, or the one built-in default
    model Vibe offers without a catalog give None. Nothing holding an id, a label, an error text or stderr
    is logged: at most one DEBUG line names the exception's class.
    """
    _LAST_CONTEXTS.value = {}
    _LAST_METADATA.value = {}
    _LAST_ALIASES.value = {}
    token = _STREAM.set(None)
    contexts = {}
    metadata = {}
    aliases = {}
    try:
        transport = VibeTransport()
        with transport._session(DISCOVERY_TIMEOUT, allow_file_requests=False) as (session, request):
            rows = _native.offered_models(session, transport.model_entry_disabled)
            if rows and not (len(rows) == 1 and rows[0]['id'] == VIBE_DEFAULT_MODEL):
                try:
                    raw_meta = request(_native.MODELS_METHOD, {'sessionId': session['sessionId']})
                    parsed_meta = _native.parse_model_metadata(raw_meta)
                    metadata = parsed_meta
                    contexts = {mid: meta['contextLength'] for mid, meta in parsed_meta.items()
                                if meta['contextLength'] is not None}
                    offered_ids = {row['id'] for row in rows}
                    aliases = _native.parse_model_aliases(raw_meta, offered_ids=offered_ids)
                except Exception as exc:
                    _native.log.debug('Vibe model metadata failed (%s)', type(exc).__name__)
    except Exception as exc:
        _native.log.debug('Vibe model discovery failed (%s)', type(exc).__name__)
        return None
    finally:
        _STREAM.reset(token)
    if not rows or (len(rows) == 1 and rows[0]['id'] == VIBE_DEFAULT_MODEL):
        return None
    _LAST_CONTEXTS.value = contexts
    _LAST_METADATA.value = metadata
    _LAST_ALIASES.value = aliases
    try:
        _account.set_auth_cached(_native._pool_home(), True)
    except Exception:
        pass
    return tuple(rows)


class MistralACPProfile(ProviderProfile):
    @staticmethod
    def _native_mode_enabled():
        raw = os.environ.get(MODE_ENV)
        default = '--hermes-native' in VibeTransport.default_args
        if raw is None:
            return default
        value = raw.strip().lower()
        if not value:
            return default
        if value == 'native':
            return True
        if value == 'stock':
            return False
        _native.log.warning('Ignoring invalid %s; using default mode', MODE_ENV)
        return default

    def create_client(self, **kwargs):
        # Always use this package's scoped launcher, not an inherited launcher
        # path or argv from a prior plugin revision or CLI installation.
        for key in ('command', 'args', 'acp_command', 'acp_args', 'cwd'):
            kwargs.pop(key, None)
        # VibeTransport.default_args is the default; MISTRAL_ACP_MODE overrides per client
        # without mutating class state.
        base_args = tuple(VibeTransport.default_args)
        if self._native_mode_enabled():
            args = base_args if '--hermes-native' in base_args else (*base_args, '--hermes-native')
            return _client(acp_args=args, **kwargs)
        args = tuple(arg for arg in base_args if arg != '--hermes-native')
        client = VibeTransport(acp_args=args, **kwargs)
        client._acp_args = list(args)
        return client

    @contextmanager
    def lease_shared_worker(self, *, deadline, requested_model=None, stream=None, cwd=None):
        """Lease a warm native-mode worker from the shared pool (local launch profile only)."""
        home = _native._pool_home()
        if home is None:
            raise RuntimeError('Mistral Vibe ACP is available only in the local launch profile')
        cmd = VibeTransport.default_command
        args = ('--hermes-native',)  # Always native mode for _hermes/v1/* RPCs, even if MISTRAL_ACP_MODE=stock.
        raw_cwd = (cwd if isinstance(cwd, str) and os.path.isdir(cwd)
                   else (home if os.path.isdir(home) else tempfile.gettempdir()))
        resolved_cwd = str(Path(raw_cwd).resolve())
        key = (home, _native.stable_command_key(cmd), args, resolved_cwd, requested_model)

        def create():
            owner = _client(acp_command=cmd, acp_args=args, acp_cwd=resolved_cwd)
            return _warm.Worker(owner)

        with _warm.POOL.lease(key, create, deadline, stream) as worker:
            yield worker

    def build_api_kwargs_extras(self, *, reasoning_config=None, **context):
        """Hermes' reasoning setting as the client's `reasoning_effort` keyword (r13b B8), else nothing.

        Thinking off (`enabled` is False) gives `none`; an `effort` among REASONING_EFFORTS gives that word;
        anything else, or no dict, gives ({}, {}), so Vibe's own default applies. The other arguments are
        ignored.
        """
        if not isinstance(reasoning_config, dict):
            return {}, {}
        if reasoning_config.get('enabled') is False:
            return {}, {'reasoning_effort': 'none'}
        effort = reasoning_config.get('effort')
        if isinstance(effort, str) and effort in REASONING_EFFORTS:
            return {}, {'reasoning_effort': effort}
        return {}, {}

    def get_model_context_length(self, model):
        if isinstance(model, str):
            try:
                home = _native._pool_home()
            except Exception:
                home = None
            if home is not None:
                with _DISCOVERY_LOCK:
                    ctx = _DISCOVERED_CONTEXTS.get(home, {}).get(model)
                if ctx is not None:
                    return ctx
            return CONTEXT_LENGTHS.get(model)
        return None

    def resolve_aux_model(self, *, vision: bool = False) -> str:
        """Pure cache lookup for a fast auxiliary model; never spawns, hits network, or raises."""
        try:
            home = _native._pool_home()
        except Exception:
            return ''
        if home is None:
            return ''
        with _DISCOVERY_LOCK:
            entry = _DISCOVERED.get(home)
            meta = dict(_DISCOVERED_METADATA.get(home) or {})
        if entry is None or not entry[1]:
            return ''
        offered = {row['id'] for row in entry[1]}
        for candidate in ('mistral-5-0-nano', 'mistral-5-0-flash', 'zai-glm-5-3-flash',
                          'deepseek-v4-1-flash-1017', 'mistral-medium-latest'):
            if candidate not in offered:
                continue
            if vision and meta.get(candidate, {}).get('supportsImages') is not True:
                continue
            return candidate
        return ''

    def discover_models(self, **kwargs):
        """The models a short Vibe session offers, as new {"id", "label", "note"} dicts, or None.

        None without starting anything when the launch home is None or unreadable (hosted,
        foreign-profile and unbound multiplex scopes: the same rule as a turn). Otherwise the memo per
        home, under the lock for the whole check and discovery so at most one runs at a time and a caller
        that waited reuses the entry it finds: a result with rows is reused for DISCOVERY_TTL seconds, a
        None result for DISCOVERY_RETRY seconds. The returned list and dicts are new on every call; the
        note is the label, or empty when the label is the id.
        """
        try:
            home = _native._pool_home()
        except Exception:
            return None
        if home is None:
            return None
        with _DISCOVERY_LOCK:
            entry = _DISCOVERED.get(home)
            if entry is None or time.monotonic() - entry[0] >= (
                    DISCOVERY_RETRY if entry[1] is None else DISCOVERY_TTL):
                _LAST_CONTEXTS.value = {}
                _LAST_METADATA.value = {}
                _LAST_ALIASES.value = {}
                result = _discover()
                _DISCOVERED[home] = (time.monotonic(), result)
                if result is None:
                    _DISCOVERED_CONTEXTS.pop(home, None)
                    _DISCOVERED_METADATA.pop(home, None)
                else:
                    _DISCOVERED_CONTEXTS[home] = dict(getattr(_LAST_CONTEXTS, 'value', None) or {})
                    _DISCOVERED_METADATA[home] = dict(getattr(_LAST_METADATA, 'value', None) or {})
                    discovered_aliases = dict(getattr(_LAST_ALIASES, 'value', None) or {})
                    if discovered_aliases:
                        offered_ids = {row['id'] for row in result}
                        merged = {k: v for k, v in DEFAULT_MODEL_ALIASES.items() if k not in offered_ids}
                        merged.update(discovered_aliases)
                        self.model_aliases = merged
            else:
                result = entry[1]
        if result is None:
            return None
        return [{'id': row['id'], 'label': row['label'],
                 'note': row['label'] if row['label'] != row['id'] else ''} for row in result]

    def fetch_models(self, *, api_key=None, base_url=None, timeout=8.0):
        """The discovered model ids as a new list, or None; the arguments are ignored."""
        rows = self.discover_models()
        if rows is None:
            return None
        return [row['id'] for row in rows]

    def invalidate_catalog_cache(self):
        """Empty the memo under the lock, so the next picker asks Vibe again."""
        with _DISCOVERY_LOCK:
            _DISCOVERED.clear()
            _DISCOVERED_CONTEXTS.clear()
            _DISCOVERED_METADATA.clear()

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        """Return subscription usage/billing snapshot from the warm native worker's `_hermes/v1/status` RPC."""
        return _account.fetch_account_usage(self, _native, base_url=base_url, api_key=api_key)


_registered_profile = MistralACPProfile(
    name='mistral-acp',
    aliases=('vibe-acp', 'mistral-vibe-acp', 'mistral-acp-native'),
    api_mode='chat_completions',
    display_name='Mistral Vibe (subscription)',
    description='Local Vibe ACP with structured Hermes-owned tools and live streaming',
    signup_url='https://console.mistral.ai/',
    env_vars=(),
    base_url=_client.marker_base_url,
    auth_type='external_process',
    process_command=_client.default_command,
    process_args=_client.default_args,
    login_args=('--sign-in',),
    supports_health_check=False,
    supports_vision=True,
    supports_streaming=True,
    forwards_max_tokens=True,
    fallback_models=('mistral-large-4-0',),
    model_aliases=dict(DEFAULT_MODEL_ALIASES),
    classify_api_error=classify_vibe_error,
    account_card=_account.build_account_card(_client.default_command),
    account_status=lambda: _account.account_status(_native),
    start_device_login=lambda: _account.start_device_login(VibeTransport.default_command, _native),
    poll_device_login=lambda state: _account.poll_device_login(state, _native),
    save_device_login=lambda credential: _account.save_device_login(_registered_profile, credential, _native, _warm),
    disconnect_account=lambda mode='disconnect', sub=None: _account.disconnect_account(
        _registered_profile, VibeTransport.default_command, _native, _warm, mode=mode, sub=sub),
    auth_handler=lambda action, args: _account.auth_handler(
        _registered_profile, VibeTransport.default_command, _native, _warm, action, args),
)
register_provider(_registered_profile)
