import unittest
from threading import Event
from types import SimpleNamespace as NS

from live_stream import LiveStream


def chunks(final, tools=None):
    return [NS(choices=[NS(delta=NS(content=final, tool_calls=tools))]), NS(usage=14, choices=[])]


class LiveStreamTest(unittest.TestCase):
    def test_text_arrives_before_final_usage(self):
        saw_delta = Event()

        def produce(stream):
            stream.text(" Hello ")
            self.assertTrue(saw_delta.wait(5), "consumer never received live text")
            stream.text("world ")
            return chunks("Hello world")

        stream = LiveStream(produce, "model")
        self.addCleanup(stream.close)
        first = next(stream)
        self.assertEqual(first.choices[0].delta.content, "Hello")
        self.assertIsNone(first.usage)
        saw_delta.set()
        rest = list(stream)
        self.assertEqual(rest[0].choices[0].delta.content, " world")
        self.assertIsNone(rest[1].choices[0].delta.content)
        self.assertEqual(rest[2].usage, 14)

    def test_tool_markup_never_becomes_live_text(self):
        for parts in [("Hello <tool_", "call>{}</tool_call>"), ("Hello ", '{"id":"tool"}')]:
            with self.subTest(parts=parts):
                def produce(stream):
                    for part in parts:
                        stream.text(part)
                    return chunks("Hello", ["tool"])

                stream = LiveStream(produce, "model")
                self.addCleanup(stream.close)
                early, final, usage = list(stream)
                self.assertEqual(early.choices[0].delta.content, "Hello")
                self.assertIsNone(final.choices[0].delta.content)
                self.assertEqual(final.choices[0].delta.tool_calls, ["tool"])
                self.assertEqual(usage.usage, 14)

    def test_close_cancels_only_its_own_request_even_if_attach_is_late(self):
        ready, cancelled, sibling_cancelled, sibling_finish = Event(), Event(), Event(), Event()

        def producer(stream):
            self.assertTrue(ready.wait(5))
            stream.attach(cancelled.set)
            return chunks("")

        def sibling(stream):
            stream.attach(sibling_cancelled.set)
            self.assertTrue(sibling_finish.wait(5))
            return chunks("")

        stream, other = LiveStream(producer, "one"), LiveStream(sibling, "two")
        self.addCleanup(other.close)
        self.addCleanup(stream.close)
        stream.close()
        ready.set()
        self.assertTrue(cancelled.wait(5))
        self.assertFalse(sibling_cancelled.is_set())
        self.assertEqual(list(stream), [])
        sibling_finish.set()
        self.assertEqual(list(other)[-1].usage, 14)

    def test_worker_failure_is_not_a_successful_end(self):
        def produce(stream):
            raise TimeoutError("ACP timeout")

        stream = LiveStream(produce, "model")
        self.addCleanup(stream.close)
        with self.assertRaisesRegex(TimeoutError, "ACP timeout"):
            next(stream)

    def test_reasoning_streams_live_and_deduplicates_final_chunk(self):
        saw_reasoning = Event()

        def produce(stream):
            stream.thought("Think ")
            self.assertTrue(saw_reasoning.wait(5), "consumer never received live reasoning")
            stream.text("Ans")
            return [
                NS(model="model", usage=None, choices=[NS(index=0, delta=NS(
                    content="Answer", reasoning_content="Think more", reasoning="Think more",
                    tool_calls=None), finish_reason="stop")]),
                NS(model="model", usage=14, choices=[]),
            ]

        stream = LiveStream(produce, "model", structured=True)
        self.addCleanup(stream.close)
        first = next(stream)
        self.assertIsNone(first.usage)
        self.assertIsNone(first.choices[0].delta.content)
        self.assertEqual(first.choices[0].delta.reasoning_content, "Think ")
        self.assertEqual(first.choices[0].delta.reasoning, "Think ")
        saw_reasoning.set()
        live_text, final, usage = list(stream)
        self.assertEqual(live_text.choices[0].delta.content, "Ans")
        self.assertEqual(final.choices[0].delta.content, "wer")
        self.assertEqual(final.choices[0].delta.reasoning_content, "more")
        self.assertEqual(final.choices[0].delta.reasoning, "more")
        self.assertEqual(usage.usage, 14)

    def test_reasoning_only_with_tool_call_does_not_duplicate(self):
        def produce(stream):
            stream.thought("Plan")
            return [
                NS(model="model", usage=None, choices=[NS(index=0, delta=NS(
                    content=None, reasoning_content="Plan", reasoning="Plan",
                    tool_calls=["tool"]), finish_reason="tool_calls")]),
                NS(model="model", usage=14, choices=[]),
            ]

        stream = LiveStream(produce, "model", structured=True)
        self.addCleanup(stream.close)
        early, final, usage = list(stream)
        self.assertEqual(early.choices[0].delta.reasoning_content, "Plan")
        self.assertEqual(early.choices[0].delta.reasoning, "Plan")
        self.assertIsNone(early.choices[0].delta.content)
        self.assertIsNone(final.choices[0].delta.reasoning_content)
        self.assertIsNone(final.choices[0].delta.reasoning)
        self.assertIsNone(final.choices[0].delta.content)
        self.assertEqual(final.choices[0].delta.tool_calls, ["tool"])
        self.assertEqual(usage.usage, 14)

    def test_reasoning_mismatch_raises(self):
        def produce(stream):
            stream.thought("A")
            return [
                NS(model="model", usage=None, choices=[NS(index=0, delta=NS(
                    content=None, reasoning_content="B", reasoning="B",
                    tool_calls=None), finish_reason="stop")]),
                NS(model="model", usage=14, choices=[]),
            ]

        stream = LiveStream(produce, "model", structured=True)
        self.addCleanup(stream.close)
        first = next(stream)
        self.assertEqual(first.choices[0].delta.reasoning_content, "A")
        with self.assertRaisesRegex(RuntimeError, "Vibe ACP final reasoning did not match streamed reasoning"):
            next(stream)
