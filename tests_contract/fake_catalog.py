"""A fake Mistral with a model catalog for the r12 contract tests: fake_mistral.FakeMistral (unchanged) plus
GET /v1/model-catalog answering 200 {"models": <catalog>}. Standard library only; 127.0.0.1 only."""
import fake_mistral

CATALOG_PATH_PREFIX = "/v1/model-catalog"

REAL7 = [
    {'id': 'mistral-large-4-0', 'label': 'Mistral Large 4', 'max_context_length': 1048576, 'parameters': {'reasoning': ['low', 'medium', 'high']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}},
    {'id': 'mistral-5-0-flash', 'label': 'Mistral 5 Flash (Preview)', 'max_context_length': 1048576, 'parameters': {'reasoning': ['low', 'high', 'max']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}, 'aliases': ['mistral-5-flash']},
    {'id': 'mistral-5-0-nano', 'label': 'Mistral 5 Nano (Preview)', 'max_context_length': 1048576, 'parameters': {'reasoning': ['low', 'high', 'max']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}},
    {'id': 'mistral-medium-latest', 'label': 'Mistral Medium 3.5', 'max_context_length': 262144, 'parameters': {'reasoning': ['none', 'high']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}},
    {'id': 'zai-glm-5-3', 'label': 'GLM 5.3 (Mistral Hosted)', 'max_context_length': 1048576, 'parameters': {'reasoning': ['low', 'high', 'max']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}},
    {'id': 'zai-glm-5-3-flash', 'label': 'GLM 5.3 Flash (Mistral Hosted)', 'max_context_length': 1048576, 'parameters': {'reasoning': ['low', 'high', 'max']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}},
    {'id': 'deepseek-v4-1-flash-1017', 'label': 'DeepSeek V4.1 Flash (Mistral Hosted)', 'max_context_length': 1048576, 'parameters': {'reasoning': ['none', 'low', 'high', 'max']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}},
]
FILTERS = REAL7 + [
    {'id': 'no-tools-model', 'label': 'No tools', 'max_context_length': 32768, 'parameters': {'reasoning': ['high']}, 'capabilities': {'completion_chat': True, 'function_calling': False}},
    {'id': 'locked-unknown', 'label': 'Locked (unknown requirement)', 'max_context_length': 131072, 'parameters': {'reasoning': ['high']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}, 'requires': {'kind': 'KEYMARK-unknown'}},
    {'id': 'other-provider', 'label': 'Other provider', 'max_context_length': 131072, 'parameters': {'reasoning': ['high']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}, 'provider': 'KEYMARK-other'},
    {'id': 'bad id', 'label': 'Space in id', 'max_context_length': 131072, 'parameters': {'reasoning': ['high']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}},
    {'id': 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx', 'label': 'Eighty-one', 'max_context_length': 131072, 'parameters': {'reasoning': ['high']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}},
    {'id': 'escape-label', 'label': 'Bad\x1b[31mlabel', 'max_context_length': 131072, 'parameters': {'reasoning': ['high']}, 'capabilities': {'completion_chat': True, 'function_calling': True, 'vision': False}},
]


class CatalogFake(fake_mistral.FakeMistral):
    """FakeMistral whose GET /v1/model-catalog... answers 200 {"models": catalog}; every other request is the parent's."""

    def __init__(self, scenario, catalog, **kwargs):
        super().__init__(scenario, **kwargs)
        self.catalog = catalog
        fake = self
        parent = self.server.RequestHandlerClass

        class CatalogHandler(parent):
            def do_GET(self):
                if self.path.startswith(CATALOG_PATH_PREFIX):
                    fake.record("GET", self.path, self.headers, b"")
                    self.send_json(200, {"models": fake.catalog})
                    return
                super().do_GET()

        self.server.RequestHandlerClass = CatalogHandler
