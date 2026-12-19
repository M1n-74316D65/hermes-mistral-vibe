"""r6: the affinity header and the call type on the wire (real launcher, Vibe 2.24.5, the fake; criteria 3 to 5)."""
import json
import unittest

from test_contract_wire import VibeContractCase

CONV_1 = "f3f3c3b210c1a3e18787d9afa5b9ec7d11030debfd046f95b1c2a9ef10a29cac"
KEY = "KEYMARK-not-a-real-provider-key"
USER_AGENT = "mistral-client-python/Mistral-Vibe/2.24.5"
USER_LAST = [{"role": "user", "content": "Reply with OK."}]
TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}
TOOL_LAST = [{"role": "user", "content": "Read a.txt."},
             {"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]},
             {"role": "tool", "tool_call_id": "call_1", "content": "hello"}]
INVALID = ["A" * 64, "a" * 63, 42, CONV_1 + "\n", "x\ny", CONV_1 + "\r\nx-injected: 1", "\u00e9" * 64, "conv-1",
           None, [CONV_1]]


class ContractAffinityTest(VibeContractCase):
    """The x-affinity header and metadata.call_type on the wire (criteria 3 to 5, tests A9 to A12)."""

    def new_session(self):
        answer, _ = self.call("session/new", {"cwd": str(self.cwd), "mcpServers": []})
        session_id = answer["result"]["sessionId"]
        self.assertIsInstance(session_id, str)
        return session_id

    def ask(self, session_id, stream, messages=USER_LAST, **extra):
        params = {"sessionId": session_id, "model": None, "messages": messages, "tools": [], "toolChoice": None,
                  "stream": stream, **extra}
        answer, _ = self.call("_hermes/v1/complete", params)
        self.assertNotIn("error", answer)
        self.assertEqual(answer["result"]["message"]["content"], "OK")
        return answer

    def posts(self):
        posts = self.fake.completion_posts()
        self.assertGreater(len(posts), 0)
        return posts

    def test_affinity_is_stable_across_sessions(self):
        s1 = self.open_session("text")
        s2 = self.new_session()
        self.assertNotEqual(s1, s2)
        for stream in (False, True):
            self.ask(s1, stream, affinity=CONV_1)
            self.ask(s2, stream, affinity=CONV_1)
        posts = self.posts()
        self.assertEqual(len(posts), 4)
        for post in posts:
            self.assertEqual(post["headers"]["x-affinity"], CONV_1)
            self.assertEqual(post["headers"]["user-agent"], USER_AGENT)
            self.assertEqual(post["headers"]["authorization"], "Bearer " + KEY)
        self.assertEqual([post["json"]["metadata"]["session_id"] for post in posts], [s1, s2, s1, s2])
        self.assertEqual([post["json"]["stream"] for post in posts], [False, False, True, True])

    def test_without_affinity_header_is_the_session_id(self):
        s1 = self.open_session("text")
        for stream in (False, True):
            self.ask(s1, stream)
        posts = self.posts()
        self.assertEqual(len(posts), 2)
        for post in posts:
            self.assertEqual(post["headers"]["x-affinity"], s1)
            self.assertEqual(post["json"]["metadata"]["session_id"], s1)

    def test_invalid_affinity_is_ignored(self):
        s1 = self.open_session("text")
        for value in INVALID:
            for stream in (False, True):
                with self.subTest(value=value, stream=stream):
                    self.ask(s1, stream, affinity=value)
                    post = self.posts()[-1]
                    self.assertEqual(post["headers"]["x-affinity"], s1)
                    self.assertEqual(post["json"]["metadata"]["session_id"], s1)
        posts = self.posts()
        self.assertEqual(len(posts), 2 * len(INVALID))
        for post in posts:
            self.assertNotIn("x-injected", post["headers"])
            for header_value in post["headers"].values():
                self.assertNotIn("conv-1", header_value)
            self.assertNotIn("conv-1", json.dumps(post["json"]))

    def test_call_type_follows_the_last_message(self):
        s1 = self.open_session("text")
        for stream in (False, True):
            self.ask(s1, stream)
            post = self.posts()[-1]
            self.assertEqual(post["json"]["metadata"]["call_type"], "main_call")
            self.ask(s1, stream, messages=TOOL_LAST)
            post = self.posts()[-1]
            self.assertEqual(post["json"]["metadata"]["call_type"], "secondary_call")
            self.assertEqual(post["json"]["messages"][-1]["role"], "tool")
            self.ask(s1, stream, messages=TOOL_LAST, affinity=CONV_1)
            post = self.posts()[-1]
            self.assertEqual(post["json"]["metadata"]["call_type"], "secondary_call")
            self.assertEqual(post["headers"]["x-affinity"], CONV_1)
        self.assertEqual(len(self.posts()), 6)


if __name__ == "__main__":
    unittest.main()
