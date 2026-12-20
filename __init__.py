"""A structured Hermes model provider over Mistral Vibe's local ACP process."""
from contextvars import ContextVar
import importlib.util
from pathlib import Path
import re
import sys

from agent.acp_client import ACPClient
from providers import register_provider
from providers.base import ProviderProfile

_LISTED_MODEL = re.compile(r'[A-Za-z0-9._:/-]{1,80}')

# Context windows Hermes may use for the models Vibe 2.24.5 offers. Vibe 2.24.5 names its default model
# `mistral-vibe-cli-latest` "Mistral Medium 3.5" (vibe/core/config/vibe_schema.py:116-127), and Mistral's model
# card gives "Context window 256K" (read 2026-12-20): 256_000 is the smaller reading of "256K" and equals Hermes'
# current fallback, so only the fallback warning changes. `devstral-small` is not declared: its alias belongs to
# Devstral Small 2, retired 2026-03-31 per Mistral's table, and the model it serves now is unknown. `local` is
# llama.cpp on 127.0.0.1:8080, not a Mistral model, and is not declared either.
CONTEXT_LENGTHS = {'mistral-medium-3.5': 256_000}


def _load_sibling(name):
    spec = importlib.util.spec_from_file_location(f'{__name__}.{name}', Path(__file__).with_name(f'{name}.py'))
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load Mistral ACP component: {name}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # This plugin's own namespace only.
    spec.loader.exec_module(module)
    return module


class VibeTransport(ACPClient):
    default_command = str(Path(__file__).with_name('vibe-acp-local').resolve())
    default_args = ('--hermes-native',)
    marker_base_url = 'process://mistral-vibe-native'
    placeholder_model = 'mistral-acp'
    label = 'Mistral Vibe ACP'
    missing_command_hint = 'Install the supported Vibe version: uv tool install mistral-vibe==2.24.5.'
    auth_required_hint = 'Sign in using the Mistral Vibe CLI: vibe --setup.'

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
            raise RuntimeError(f'Unknown model {requested!r} for Mistral Vibe: this Vibe session offers {listed}.')
        if option.get('currentValue') != requested:
            selection = request('session/set_config_option', {
                'sessionId': session['sessionId'], 'configId': option.get('id') or 'model', 'value': requested,
            })
            if self._model_option(selection).get('currentValue') != requested:
                raise RuntimeError(f'Vibe did not confirm model {requested!r}')


_STREAM = ContextVar('mistral_acp_stream', default=None)
_native = _load_sibling('native_provider')
_client = _native.client_class(VibeTransport, _STREAM, _load_sibling('live_stream'), _load_sibling('warm_session'))


class MistralACPProfile(ProviderProfile):
    def create_client(self, **kwargs):
        # Always use this package's scoped launcher, not an inherited launcher
        # path or argv from a prior plugin revision or CLI installation.
        for key in ('command', 'args', 'acp_command', 'acp_args', 'cwd'):
            kwargs.pop(key, None)
        # VibeTransport.default_args is the one place that picks the mode. Without
        # --hermes-native, Hermes' generic ACP path drives Vibe's own agent loop.
        if '--hermes-native' in VibeTransport.default_args:
            return _client(**kwargs)
        return VibeTransport(**kwargs)

    def get_model_context_length(self, model):
        if isinstance(model, str):
            return CONTEXT_LENGTHS.get(model)
        return None


register_provider(MistralACPProfile(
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
    login_args=('--setup',),
    supports_health_check=False,
    supports_vision=False,
    supports_streaming=True,
    fallback_models=('mistral-medium-3.5', 'devstral-small'),
    model_aliases={'medium': 'mistral-medium-3.5', 'devstral': 'devstral-small'},
))
