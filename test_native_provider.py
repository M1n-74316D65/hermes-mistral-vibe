from contextlib import contextmanager
import json
from contextvars import ContextVar
from typing import Any
from types import SimpleNamespace as NS
import unittest

import live_stream
from pathlib import Path
from tempfile import TemporaryDirectory
from native_provider import client_class, METHOD, repair_launcher, response_from_wire
from vibe_native_completion import prepare_messages, prepare_tools

MESSAGES = [dict(role="system", content="Hermes system"), dict(role="user", content="Please read it.")]
TOOL: dict[str, Any] = dict(type="function", function=dict(name="read_file", description="Read a file", parameters={}))
RESULT: dict[str, Any] = dict(model="fixture", message=dict(tool_calls=[dict(
    id="tool-call", function=dict(name="read_file", arguments='{"path":"fixture"}'),
)]), usage=dict(prompt_tokens=12, completion_tokens=4, cached_tokens=3))


class PoolScopeTest(unittest.TestCase):
    def setUp(self):
        from agent.secret_scope import reset_multiplex_context, set_multiplex_context
        from hermes_constants import get_routing_process_hermes_home
        from hermes_scope import BoundSecrets, LOCAL_OWNER, LOCAL_TENANT, Scope, push_state
        self.addCleanup(reset_multiplex_context, set_multiplex_context(True))
        self.launch = str(get_routing_process_hermes_home())
        self.foreign = str(Path(self.launch) / 'profiles' / 'foreign')
        self.local = Scope(LOCAL_TENANT, self.launch, LOCAL_OWNER)
        self.hosted = Scope('test-tenant', self.launch, LOCAL_OWNER, owner=LOCAL_OWNER, can_administer=True)
        self.secrets = BoundSecrets({}, None)
        self.foreign_secrets = BoundSecrets({}, self.foreign)
        self.push_state = push_state

    def test_explicit_unstamped_launch_scope_can_reuse_workers(self):
        from hermes_constants import hermes_home_key
        from native_provider import _pool_home
        with self.push_state(scope=self.local, home=self.launch, secrets=self.secrets):
            self.assertEqual(_pool_home(), hermes_home_key(self.launch))

    def test_absent_foreign_conflicting_and_hosted_scopes_cannot_reuse(self):
        from native_provider import _pool_home
        for scope, home, secrets in (
            (None, self.launch, None),
            (None, self.launch, self.secrets),
            (self.local, self.launch, None),
            (self.local, self.foreign, self.secrets),
            (self.local, self.launch, self.foreign_secrets),
            (self.hosted, self.launch, self.secrets),
        ):
            with self.subTest(scope=scope, home=home, secrets=secrets):
                with self.push_state(scope=scope, home=home, secrets=secrets):
                    self.assertIsNone(_pool_home())


class NativeProviderTest(unittest.TestCase):
    def test_structured_request_does_not_run_vibe_tools_or_prompt(self):
        calls = []

        class ACPBase:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                if allow_file_requests:
                    raise AssertionError("Native mode must deny ACP filesystem requests")
                def send(method, params, *, text_parts=None, reasoning_parts=None):
                    calls.append((method, params))
                    return RESULT
                yield {"sessionId": "session"}, send

            def _select_requested_model(self, session, request, requested):
                self.selected = requested

        cls = client_class(ACPBase, ContextVar("test", default=None), live_stream)
        c = cls()
        response = c._create_chat_completion(model="fixture", messages=MESSAGES, tools=[TOOL])
        self.assertEqual(c.selected, "fixture")
        method, payload = calls[0]
        self.assertEqual(method, METHOD)
        self.assertEqual(payload["messages"], MESSAGES)
        self.assertEqual(payload["tools"], [TOOL])
        self.assertIsInstance(response, NS)
        assert isinstance(response, NS)
        self.assertEqual(response.choices[0].message.tool_calls[0].function.name, "read_file")

    def test_forwards_response_format_and_sampling_options_only_when_set(self):
        calls = []

        class ACPBase:
            @contextmanager
            def _session(self, seconds, *, allow_file_requests):
                def send(method, params, *, text_parts=None, reasoning_parts=None):
                    calls.append((method, params))
                    return RESULT
                yield {"sessionId": "session"}, send

            def _select_requested_model(self, session, request, requested):
                pass

        c = client_class(ACPBase, ContextVar("test", default=None), live_stream)()
        c._create_chat_completion(
            model="fixture",
            messages=MESSAGES,
            tools=[TOOL],
            response_format=None,
            top_p=None,
            stop=None,
            parallel_tool_calls=None,
        )
        _, payload = calls[-1]
        for key in ("responseFormat", "topP", "stop", "parallelToolCalls"):
            self.assertNotIn(key, payload)

        rf = {"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object"}}}
        c._create_chat_completion(
            model="fixture",
            messages=MESSAGES,
            tools=[TOOL],
            response_format=rf,
            top_p=0.0,
            stop=["END"],
            parallel_tool_calls=False,
        )
        _, payload = calls[-1]
        self.assertEqual(payload["responseFormat"], rf)
        self.assertEqual(payload["topP"], 0.0)
        self.assertEqual(payload["stop"], ["END"])
        self.assertIs(payload["parallelToolCalls"], False)

    def test_preserves_call_ids_and_usage(self):
        response = response_from_wire(RESULT, stream=True)
        assert isinstance(response, list)
        final, usage = response
        self.assertEqual(final.choices[0].finish_reason, "tool_calls")
        self.assertEqual(final.choices[0].delta.tool_calls[0].id, "tool-call")
        self.assertEqual(usage.usage.prompt_tokens_details.cached_tokens, 3)
        self.assertEqual(usage.usage.total_tokens, 16)

    def test_tool_only_completion_has_no_text_and_keeps_tool_finish(self):
        response = response_from_wire(RESULT, stream=False)
        assert isinstance(response, NS)
        choice = response.choices[0]
        self.assertIsNone(choice.message.content)
        self.assertEqual(choice.finish_reason, "tool_calls")

    def test_does_not_flatten_tool_results_or_replace_system_message(self):
        assistant = dict(role="assistant", tool_calls=RESULT["message"]["tool_calls"])
        tool = dict(role="tool", tool_call_id="tool-call", content="test result")
        out = prepare_messages(MESSAGES + [assistant, tool], NS)
        self.assertEqual([m.role for m in out], ["system", "user", "assistant", "tool"])
        self.assertEqual(out[0].content, "Hermes system")
        self.assertEqual(out[-2].tool_calls, assistant["tool_calls"])
        self.assertEqual(out[-1].tool_call_id, "tool-call")

    def test_expired_snapshot_does_not_break_client_creation(self):
        with TemporaryDirectory() as root:
            snapshot = Path(root) / 'runtime/provider-plugins/owned-old/_hermes_user_provider_test/mistral-acp/vibe-acp-local'
            self.assertEqual(repair_launcher(str(snapshot), '/fresh/vibe-acp-local'), '/fresh/vibe-acp-local')
            self.assertEqual(repair_launcher('/custom/vibe-acp-local', '/fresh/vibe-acp-local'), '/custom/vibe-acp-local')
            snapshot.parent.mkdir(parents=True)
            snapshot.touch()
            self.assertEqual(repair_launcher(str(snapshot), '/fresh/vibe-acp-local'), str(snapshot))

    def test_file_tool_explains_display_prefix_without_mutating_schema(self):
        class Tool:
            model_validate = staticmethod(dict)

        result = prepare_tools([TOOL], Tool)[0]
        self.assertIn('not part of the file', result['function']['description'])
        self.assertEqual(result['function']['parameters'], TOOL['function']['parameters'])
        self.assertEqual(TOOL['function']['description'], 'Read a file')

    def test_file_gutter_moves_to_metadata_without_changing_literal_file_text(self):
        numbered = json.dumps(dict(content='3|1|literal\n4|\n5|alpha', total_lines=10, next_offset=6))
        call = dict(role='assistant', tool_calls=RESULT['message']['tool_calls'])
        result = dict(role='tool', tool_call_id='tool-call', content=numbered)
        error_payload = json.dumps({'error': 'not found', 'content': '1|not a file', 'total_lines': 1})
        error = dict(role='tool', tool_call_id='tool-call', content=error_payload)
        other = dict(role='tool', tool_call_id='other', content=numbered)
        projected = prepare_messages([call, result, error, other], NS)
        page = json.loads(projected[1].content)
        self.assertEqual(page, dict(content='1|literal\n\nalpha', total_lines=10, next_offset=6, first_content_line=3))
        self.assertEqual(result['content'], numbered)
        self.assertEqual(projected[2].content, error_payload)
        self.assertEqual(projected[3].content, numbered)

    def test_unsupported_multimodal_content_does_not_silently_disappear(self):
        with self.assertRaises(ValueError):
            prepare_messages([dict(role="user", content=[dict(type="input_audio")])], NS)

    def test_parse_image_url_valid_and_normalized(self):
        from vibe_native_completion import parse_image_url
        sample = "iVBORw0KGgo="
        for raw_mime, expected_mime in (
            ("image/png", "image/png"),
            ("image/jpg", "image/jpeg"),
            ("IMAGE/JPEG", "image/jpeg"),
            ("image/webp", "image/webp"),
            ("image/gif", "image/gif"),
        ):
            with self.subTest(mime=raw_mime):
                url = f"data:{raw_mime};base64,iVBO\r\n Rw0K\tGgo="
                parsed = parse_image_url({"type": "image_url", "image_url": {"url": url}})
                self.assertEqual(parsed, {"type": "image", "mime_type": expected_mime, "data": sample})

    def test_prepare_messages_preserves_images_for_user_and_tool(self):
        sample = "iVBORw0KGgo="
        url = f"data:image/png;base64,{sample}"
        rows = [
            {"role": "user", "content": [{"type": "text", "text": "describe"},
                                         {"type": "image_url", "image_url": {"url": url}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [
                {"type": "image_url", "image_url": {"url": url}}]},
            {"role": "user", "content": [{"type": "text", "text": "line1"},
                                         {"type": "text", "text": "line2"}]},
        ]
        out = prepare_messages(rows, NS)
        self.assertEqual(out[0].content, [
            {"type": "text", "text": "describe"},
            {"type": "image", "mime_type": "image/png", "data": sample},
        ])
        self.assertEqual(out[1].content, [
            {"type": "image", "mime_type": "image/png", "data": sample},
        ])
        self.assertEqual(out[2].content, "line1\nline2")

    def test_rejects_unsafe_or_invalid_images_without_echoing_payload(self):
        from vibe_native_completion import MAX_IMAGE_B64_BYTES
        secret_b64 = "U0VDUkVUUEFZTE9BRA=="
        oversized = "A" * (MAX_IMAGE_B64_BYTES + 4)
        bad_urls = [
            ("https", f"https://example.com/{secret_b64}.png"),
            ("http", f"http://example.com/{secret_b64}.png"),
            ("file", f"file:///etc/passwd/{secret_b64}"),
            ("svg", f"data:image/svg+xml;base64,{secret_b64}"),
            ("non_base64", f"data:image/png,{secret_b64}"),
            ("corrupt_base64", "data:image/png;base64,!!!NOTBASE64!!!"),
            ("empty_base64", "data:image/png;base64,   \n"),
            ("oversized", f"data:image/png;base64,{oversized}"),
        ]
        for label, url in bad_urls:
            with self.subTest(case=label):
                with self.assertRaises(ValueError) as ctx:
                    prepare_messages([{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": url}}]}], NS)
                self.assertNotIn(secret_b64, str(ctx.exception))
                self.assertNotIn("!!!NOTBASE64!!!", str(ctx.exception))
                self.assertNotIn("AAAA", str(ctx.exception))
        valid_url = f"data:image/png;base64,{secret_b64}"
        for role in ("system", "developer", "assistant"):
            with self.subTest(role=role):
                with self.assertRaises(ValueError) as ctx:
                    prepare_messages([{"role": role, "content": [
                        {"type": "image_url", "image_url": {"url": valid_url}}]}], NS)
                self.assertNotIn(secret_b64, str(ctx.exception))
        for bad_part in (
            {"type": "input_audio", "input_audio": {"data": secret_b64}},
            {"type": "text", "text": 123},
            "not-a-dict",
        ):
            with self.subTest(bad_part=bad_part):
                with self.assertRaises(ValueError) as ctx:
                    prepare_messages([{"role": "user", "content": [bad_part]}], NS)
                self.assertNotIn(secret_b64, str(ctx.exception))


class StableCommandKeyTest(unittest.TestCase):
    """The warm pool must key on a path that survives Hermes's per-process staging."""

    def test_staging_paths_collapse_to_one_key(self):
        from native_provider import stable_command_key
        a = ('/Users/x/.hermes/runtime/provider-plugins/owned-z8moyig9/'
             '_hermes_user_provider_0c54ae421f_mistral_acp_4697a96db061/mistral-acp/vibe-acp-local')
        b = ('/Users/x/.hermes/runtime/provider-plugins/owned-pb2vj75w/'
             '_hermes_user_provider_0c54ae421f_mistral_acp_4697a96db061/mistral-acp/vibe-acp-local')
        self.assertEqual(stable_command_key(a), stable_command_key(b))

    def test_custom_launcher_keeps_its_path(self):
        from native_provider import stable_command_key
        custom = '/opt/mine/vibe-acp-local'
        self.assertEqual(stable_command_key(custom), custom)

    def test_empty_is_passthrough(self):
        from native_provider import stable_command_key
        self.assertIsNone(stable_command_key(None))


class ParseModelAliasesTest(unittest.TestCase):
    def test_valid_and_filtering_rules(self):
        from native_provider import parse_model_aliases
        offered = {'mistral-5-0-flash', 'mistral-5-0-nano', 'mistral-large-4-0'}
        payload = {
            'aliases': {
                'mistral-5-flash': 'mistral-5-0-flash',
                'mistral-5-nano': 'mistral-5-0-nano',
                'mistral-5-0-flash': 'mistral-5-0-nano',  # collides with offered id
                'self-alias': 'self-alias',  # key == value
                'missing-target': 'not-offered-model',  # target not in offered
                'bad alias!': 'mistral-5-0-flash',  # invalid key regex
                'good-key': 'bad target!',  # invalid value regex
                'x' * 81: 'mistral-5-0-flash',  # key > 80 chars
                'trail\n': 'mistral-5-0-flash',  # trailing newline rejected
                'non-str-val': 123,
                123: 'mistral-5-0-flash',
            }
        }
        parsed = parse_model_aliases(payload, offered_ids=offered)
        self.assertEqual(parsed, {
            'mistral-5-flash': 'mistral-5-0-flash',
            'mistral-5-nano': 'mistral-5-0-nano',
        })
        # Without offered_ids, missing-target is allowed, self/invalid still dropped.
        unfiltered = parse_model_aliases(payload)
        self.assertEqual(unfiltered['missing-target'], 'not-offered-model')
        self.assertNotIn('self-alias', unfiltered)
        self.assertNotIn('bad alias!', unfiltered)
        self.assertNotIn('trail\n', unfiltered)

    def test_caps_at_64_and_handles_non_dict_inputs(self):
        from native_provider import parse_model_aliases
        many = {f'alias-{i:03d}': f'target-{i:03d}' for i in range(80)}
        parsed = parse_model_aliases({'aliases': many})
        self.assertEqual(len(parsed), 64)
        self.assertIsNot(parsed, many)
        for bad in (None, [], 'str', 42, {'aliases': None}, {'aliases': ['a']}, {'aliases': 'x'}):
            with self.subTest(bad=bad):
                self.assertEqual(parse_model_aliases(bad), {})
        self.assertEqual(parse_model_aliases({'aliases': {'a': 'b'}}, offered_ids=set()), {})

