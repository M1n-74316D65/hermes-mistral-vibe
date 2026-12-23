"""r12 tests R1 to R5: offered_models (brief K1), its limit, and the README paragraphs (K8)."""
import copy
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
native = None


def setUpModule():
    global native
    spec = importlib.util.spec_from_file_location("mistral_acp_catalog_native", ROOT / "native_provider.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    native = module


REAL7_OPTIONS = [
    {"value": "mistral-large-4-0", "name": "Mistral Large 4", "description": "mistral-large-4-0", "_meta": {"thinking_levels": ["low", "medium", "high"]}},
    {"value": "mistral-5-0-flash", "name": "Mistral 5 Flash (Preview)", "description": "mistral-5-0-flash", "_meta": {"thinking_levels": ["low", "high", "max"]}},
    {"value": "mistral-5-0-nano", "name": "Mistral 5 Nano (Preview)", "description": "mistral-5-0-nano", "_meta": {"thinking_levels": ["low", "high", "max"]}},
    {"value": "mistral-medium-latest", "name": "Mistral Medium 3.5", "description": "mistral-medium-latest", "_meta": {"thinking_levels": ["off", "high"]}},
    {"value": "zai-glm-5-3", "name": "GLM 5.3 (Mistral Hosted)", "description": "zai-glm-5-3", "_meta": {"thinking_levels": ["low", "high", "max"]}},
    {"value": "zai-glm-5-3-flash", "name": "GLM 5.3 Flash (Mistral Hosted)", "description": "zai-glm-5-3-flash", "_meta": {"thinking_levels": ["low", "high", "max"]}},
    {"value": "deepseek-v4-1-flash-1017", "name": "DeepSeek V4.1 Flash (Mistral Hosted)", "description": "deepseek-v4-1-flash-1017", "_meta": {"thinking_levels": ["off", "low", "high", "max"]}},
]
REAL7_ROWS = [
    {"id": "mistral-large-4-0", "label": "Mistral Large 4"},
    {"id": "mistral-5-0-flash", "label": "Mistral 5 Flash (Preview)"},
    {"id": "mistral-5-0-nano", "label": "Mistral 5 Nano (Preview)"},
    {"id": "mistral-medium-latest", "label": "Mistral Medium 3.5"},
    {"id": "zai-glm-5-3", "label": "GLM 5.3 (Mistral Hosted)"},
    {"id": "zai-glm-5-3-flash", "label": "GLM 5.3 Flash (Mistral Hosted)"},
    {"id": "deepseek-v4-1-flash-1017", "label": "DeepSeek V4.1 Flash (Mistral Hosted)"},
]
AGENT_OPTION = {"id": "agent", "name": "Agent", "currentValue": "default", "type": "select",
                "options": [{"value": "default", "name": "Default", "description": "Default agent"}]}
THINKING_OPTION = {"id": "thinking", "name": "Thinking", "currentValue": "high", "category": "thought_level",
                   "type": "select", "options": [{"value": "low", "name": "Low"}, {"value": "high", "name": "High"}]}
FILTERS = REAL7_OPTIONS + [
    {"value": "bad id", "name": "Space in id"},
    {"value": "x" * 81, "name": "Eighty-one"},
    {"value": "escape-label", "name": "Bad\u001b[31mlabel"},
]
ID_CASES = [
    ("none", None),
    ("int", 1),
    ("bool", True),
    ("float", 1.5),
    ("list", ["a"]),
    ("dict", {"a": 1}),
    ("empty", ""),
    ("eighty-one chars", "a" * 81),
    ("inner space", "a b"),
    ("e acute", "é"),
    ("trailing newline", "a\n"),
    ("inner newline", "a\nb"),
    ("escape sequence", "\u001b[31m"),
    ("nul byte", "a\x00"),
    ("tab", "a\t"),
    ("fullwidth a", "ａ"),
    ("semicolon", "a;b"),
    ("at sign", "a@b"),
    ("backslash", "a\\b"),
    ("leading space", " a"),
    ("trailing space", "a "),
]
LABEL_CASES = [
    None,
    "",
    " x",
    "x ",
    "x\ty",
    "Ünï",
    "x" * 81,
    "x\ny",
    "x\n",
    "Bad\u001b[31mlabel",
    "x\x7f",
    "x\r",
    "\u00a0x",
    "x\u200by",
    1,
    ["x"],
    {"x": 1},
    True,
    " ",
]
LINE_23 = ("Select **Mistral Vibe (subscription)** in `/model`, or use `hermes -z 'Reply with OK.' --provider mi"
           "stral-acp -m mistral-5-0-flash`. For this provider Hermes lists the models the signed-in Vibe 3.2.8 "
           "offers, under the ids Vibe gives them: on the account we tested, seven models, among them `mistral-l"
           "arge-4-0` (Vibe's default model) and `mistral-5-0-flash` (Mistral 5 Flash). `hermes model` also show"
           "s the name Vibe gives each model, such as `Mistral 5 Flash (Preview)`; `/model` and the app show the"
           " ids. Without `-m`, Vibe's own default model answers. Give `-m` one of the listed ids exactly: an al"
           "ias that Vibe itself accepts, such as `mistral-5-flash`, is refused like any model Vibe does not lis"
           "t. A model Vibe does not offer is refused before any call to Mistral, with Hermes' `model_not_found`"
           " verdict, rather than silently switched; the refusal message lists the ids Vibe offers.")
PARAGRAPH_25 = ("To build that list, the plugin starts the same launcher as for a turn, in the local launch profile o"
                "nly, opens one ACP session, reads the model list of Vibe's answer and stops the process: no prompt i"
                "s sent and no model is called. It keeps a model id only when it has 1 to 80 characters among letters"
                ", digits and `._:/-`, keeps at most 32 models, and keeps Vibe's name for a model only when it is pri"
                "ntable ASCII of at most 80 characters. The plugin writes none of it to disk; Hermes keeps the ids in"
                " its model cache (`provider_models_cache.json` in its home) for an hour, and `/model --refresh` asks"
                " Vibe again. When Vibe is not signed in, does not start, or offers only its built-in default (offlin"
                "e before Vibe has kept Mistral's catalog), Hermes lists `mistral-large-4-0` alone. Vibe keeps Mistra"
                "l's catalog in `VIBE_HOME` and refreshes it in the background, so a model Mistral adds or removes ca"
                "n take a second refresh to show, and Hermes' cache does not notice a sign-in to another account befo"
                "re the hour ends or a refresh.")
PARAGRAPH_27 = ("The plugin queries live context windows via `_hermes/v1/models` during model discovery and falls ba"
                "ck to the seven known models of that account when Vibe does not report metadata: 262,144 tokens for"
                " `mistral-medium-latest` and 400,000 for the six others. Each fallback is the smaller of the model'"
                "s `max_context_length` in Mistral's catalog and the 400,000-token compaction threshold Vibe 3.2.8 r"
                "eported for its own conversations on that account. Vibe enforces neither number on this transport; "
                "Mistral's servers enforce the real limit. For any other undeclared model Hermes keeps its default w"
                "indow and logs a warning.")


def session_with(options, **option_fields):
    return {"sessionId": "s-1",
            "configOptions": [copy.deepcopy(AGENT_OPTION),
                              {"id": "model", "name": "Model", "currentValue": "mistral-large-4-0",
                               "category": "model", "type": "select",
                               "options": copy.deepcopy(options), **copy.deepcopy(option_fields)},
                              copy.deepcopy(THINKING_OPTION)]}


def entry(value, name):
    return {"value": value, "name": name, "description": "d"}


class Trap(dict):
    """An option entry that raises when read: offered_models must not read past the limit."""

    def get(self, *args, **kwargs):
        raise AssertionError("read after the limit")

    def __getitem__(self, *args, **kwargs):
        raise AssertionError("read after the limit")

    def __contains__(self, *args, **kwargs):
        raise AssertionError("read after the limit")

    def keys(self, *args, **kwargs):
        raise AssertionError("read after the limit")

    def items(self, *args, **kwargs):
        raise AssertionError("read after the limit")

    def values(self, *args, **kwargs):
        raise AssertionError("read after the limit")


class OfferedModelsTest(unittest.TestCase):
    def test_offered_models_real_answer(self):
        session = session_with(REAL7_OPTIONS)
        before = copy.deepcopy(session)

        def disabled_false(option):
            return False

        rows = native.offered_models(session)
        self.assertEqual(rows, REAL7_ROWS)
        self.assertIs(type(rows), list)
        for index, row in enumerate(rows):
            with self.subTest(index=index):
                self.assertIs(type(row), dict)
                self.assertEqual(sorted(row), ["id", "label"])
        self.assertEqual(native.offered_models(session, disabled=disabled_false), REAL7_ROWS)
        self.assertEqual(session, before)

        first = native.offered_models(session)
        second = native.offered_models(session)
        self.assertIsNot(first, second)
        self.assertEqual(first, REAL7_ROWS)
        self.assertEqual(second, REAL7_ROWS)
        first.append({"id": "extra", "label": "extra"})
        first[0]["label"] = "changed"
        self.assertEqual(second, REAL7_ROWS)
        self.assertEqual(native.offered_models(session), REAL7_ROWS)
        self.assertEqual(session, before)

        for index, option in enumerate(REAL7_OPTIONS):
            with self.subTest(option=index):
                self.assertEqual(sorted(option), ["_meta", "description", "name", "value"])

    def test_offered_models_filters(self):
        self.assertEqual(native.offered_models(session_with(FILTERS)),
                         REAL7_ROWS + [{"id": "escape-label", "label": "escape-label"}])

        self.assertEqual(len(ID_CASES), 21)
        for label, value in ID_CASES:
            with self.subTest(label=label):
                options = [entry(value, "Dropped"), entry("ok", "OK")]
                self.assertEqual(native.offered_models(session_with(options)),
                                 [{"id": "ok", "label": "OK"}])

        options = [{"name": "No value"}, entry("ok", "OK")]
        self.assertEqual(native.offered_models(session_with(options)),
                         [{"id": "ok", "label": "OK"}])

        options = ["m1", 1, None, ["m1"], ("m1",), entry("m2", "Two")]
        self.assertEqual(native.offered_models(session_with(options)),
                         [{"id": "m2", "label": "Two"}])

        kept_ids = ["a" * 80, "a", "Az09._:/-", "mistral-5-0-flash"]
        self.assertEqual(len(kept_ids), 4)
        for value in kept_ids:
            with self.subTest(value=value):
                self.assertEqual(native.offered_models(session_with([entry(value, "N")])),
                                 [{"id": value, "label": "N"}])

        options = [entry("m1", "First"), entry("m2", "Two"), entry("m1", "Second")]
        self.assertEqual(native.offered_models(session_with(options)),
                         [{"id": "m1", "label": "First"}, {"id": "m2", "label": "Two"}])

        self.assertEqual(len(LABEL_CASES), 19)
        for index, name in enumerate(LABEL_CASES):
            with self.subTest(index=index):
                self.assertEqual(native.offered_models(session_with([entry("m1", name)])),
                                 [{"id": "m1", "label": "m1"}])
        self.assertEqual(native.offered_models(session_with([{"value": "m1"}])),
                         [{"id": "m1", "label": "m1"}])

        kept_names = [
            "L" * 80,
            "~",
            "A b",
            "Mistral 5 Flash (Preview)",
            "".join(chr(c) for c in range(33, 80)),
            "".join(chr(c) for c in range(80, 127)),
        ]
        self.assertEqual(len(kept_names), 6)
        for name in kept_names:
            with self.subTest(name=name):
                self.assertEqual(native.offered_models(session_with([entry("m1", name)])),
                                 [{"id": "m1", "label": name}])

        seen = []

        def disabled_m2(option):
            seen.append(option)
            return option.get("value") == "m2"

        options = [entry("m1", "One"), entry("m2", "Two"), entry("m3", "Three")]
        session = session_with(options)
        result = native.offered_models(session, disabled=disabled_m2)
        self.assertEqual(result, [{"id": "m1", "label": "One"}, {"id": "m3", "label": "Three"}])
        self.assertEqual(len(seen), 3)
        for index, option in enumerate(session["configOptions"][1]["options"]):
            with self.subTest(index=index):
                self.assertIs(seen[index], option)

        many = [entry(f"m{i:02d}", f"Model {i:02d}") for i in range(40)]
        expected = [{"id": f"m{i:02d}", "label": f"Model {i:02d}"} for i in range(32)]
        self.assertEqual(native.offered_models(session_with(many)), expected)

        by_category = {"sessionId": "s-1",
                       "configOptions": [AGENT_OPTION,
                                         {"id": "x-models", "category": "model",
                                          "options": [entry("m1", "One")]}]}
        self.assertEqual(native.offered_models(by_category), [{"id": "m1", "label": "One"}])

        self.assertEqual(native.offered_models(
            {"configOptions": [{"id": "model", "options": "x"},
                               {"id": "model", "options": [entry("m1", "One")]}]}), [])
        self.assertEqual(native.offered_models(
            {"configOptions": [{"category": "model", "options": None},
                               {"id": "model", "options": [entry("m1", "One")]}]}), [])
        self.assertEqual(native.offered_models(
            {"configOptions": [1, "model", None, ["model"],
                               {"id": "model", "options": [entry("m1", "One")]}]}),
            [{"id": "m1", "label": "One"}])

    def test_offered_models_never_raises(self):
        def disabled_false(option):
            return False

        nested = []
        for _ in range(50):
            nested = [nested]
        cases = [
            None,
            [],
            "x",
            1,
            True,
            1.5,
            {},
            {"configOptions": None},
            {"configOptions": "x"},
            {"configOptions": {"id": "model"}},
            {"configOptions": [1, None, "model"]},
            {"configOptions": [{"id": "mode"}]},
            {"configOptions": [{"id": "model", "options": "x"}]},
            {"configOptions": [{"id": "model"}]},
            {"configOptions": [{"id": ["model"], "category": {"a": 1},
                               "options": [entry("m1", "One")]}]},
            {"configOptions": [{"id": "model",
                                "options": [[], [[]], {"value": {"a": [1, {"b": None}]},
                                                      "name": [[[]]]}]}]},
            {"configOptions": [{"id": "model", "options": nested}]},
        ]
        self.assertEqual(len(cases), 17)
        for index, case in enumerate(cases):
            with self.subTest(index=index):
                self.assertEqual(native.offered_models(case), [])
                self.assertEqual(native.offered_models(case, disabled=disabled_false), [])

    def test_offered_limit(self):
        self.assertEqual(native.OFFERED_LIMIT, 32)
        self.assertIs(type(native.OFFERED_LIMIT), int)
        options = ([entry("a b", "x"), 1, entry("", "x")]
                   + [entry(f"m{i:02d}", "N") for i in range(32)]
                   + [Trap() for _ in range(5)])
        expected = [{"id": f"m{i:02d}", "label": "N"} for i in range(32)]
        session = {"sessionId": "s-1",
                   "configOptions": [{"id": "model", "name": "Model", "currentValue": "mistral-large-4-0",
                                      "category": "model", "type": "select", "options": options}]}
        self.assertEqual(native.offered_models(session), expected)

        def disabled_trap(option):
            if isinstance(option, Trap):
                raise AssertionError("disabled after the limit")
            return False

        self.assertEqual(native.offered_models(session, disabled=disabled_trap), expected)
        self.assertEqual(native._MODEL_NAME.pattern, "[A-Za-z0-9._:/-]{1,80}")

    def test_readme_lists_discovered_models(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        lines = text.split("\n")
        # Positions count from "## Install": the section "## About this fork" comes before it.
        lines = lines[lines.index("## Install") - 4:]
        self.assertEqual(lines[22], LINE_23)
        self.assertEqual(lines[23], "")
        self.assertEqual(lines[24], PARAGRAPH_25)
        self.assertEqual(lines[25], "")
        self.assertEqual(lines[26], PARAGRAPH_27)
        self.assertEqual(lines[27], "")
        headings_before = [line for line in lines[:22] if line.startswith("## ")]
        self.assertEqual(headings_before[-1:], ["## Install"])
        headings_after = [line for line in lines[27:] if line.startswith("## ")]
        self.assertEqual(headings_after[:1], ["## Diagnose"])
        self.assertEqual(text.count(PARAGRAPH_25), 1)
        self.assertEqual(text.count(PARAGRAPH_27), 1)

    def test_parse_model_metadata_validates_bounds_and_limit(self):
        self.assertEqual(native.MODELS_METHOD, "_hermes/v1/models")
        for bad in (None, [], "str", 123, {}, {"models": "not-a-list"}, {"models": None}):
            with self.subTest(bad=bad):
                self.assertEqual(native.parse_model_metadata(bad), {})
        payload = {
            "models": [
                "not-a-dict",
                {"id": "", "contextLength": 100_000, "supportsImages": True},
                {"id": "bad id", "contextLength": 100_000, "supportsImages": True},
                {"id": "m-valid", "contextLength": 512_000, "supportsImages": True},
                {"id": "m-valid", "contextLength": 999_999, "supportsImages": False},
                {"id": "m-min", "contextLength": 1024, "supportsImages": False},
                {"id": "m-max", "contextLength": 10_000_000, "supportsImages": "yes"},
                {"id": "m-too-low", "contextLength": 1023, "supportsImages": True},
                {"id": "m-too-high", "contextLength": 10_000_001},
                {"id": "m-bool", "contextLength": True},
                {"id": "m-str", "contextLength": "200000"},
                {"id": "m-neg", "contextLength": -5000},
                {"id": "m-zero", "contextLength": 0},
                {"id": "m-none", "contextLength": None},
            ]
        }
        parsed = native.parse_model_metadata(payload)
        self.assertEqual(parsed, {
            "m-valid": {"contextLength": 512_000, "supportsImages": True},
            "m-min": {"contextLength": 1024, "supportsImages": False},
            "m-max": {"contextLength": 10_000_000, "supportsImages": False},
            "m-too-low": {"contextLength": None, "supportsImages": True},
            "m-too-high": {"contextLength": None, "supportsImages": False},
            "m-bool": {"contextLength": None, "supportsImages": False},
            "m-str": {"contextLength": None, "supportsImages": False},
            "m-neg": {"contextLength": None, "supportsImages": False},
            "m-zero": {"contextLength": None, "supportsImages": False},
            "m-none": {"contextLength": None, "supportsImages": False},
        })
        many = [{"id": f"model-{i}", "contextLength": 8192, "supportsImages": False}
                for i in range(native.OFFERED_LIMIT + 5)]
        many.append(Trap())
        capped = native.parse_model_metadata({"models": many})
        self.assertEqual(len(capped), native.OFFERED_LIMIT)
        self.assertIn("model-0", capped)
        self.assertIn(f"model-{native.OFFERED_LIMIT - 1}", capped)
        self.assertNotIn(f"model-{native.OFFERED_LIMIT}", capped)


if __name__ == "__main__":
    unittest.main()
