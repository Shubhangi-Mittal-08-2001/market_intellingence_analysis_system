from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from app.observability import llm_usage


class LlmUsageTests(TestCase):
    def setUp(self):
        self.span = Mock()
        self.enterContext(patch.object(llm_usage, "observation", return_value=nullcontext(self.span)))

    def attempt(self, prompt, provider="azure"):
        return llm_usage.observe_llm_attempt(prompt, provider, "requested", trace_input={})

    def test_primary_usage_prefers_successful_answer_over_later_evaluation(self):
        with llm_usage.collect_llm_usage():
            with self.attempt("query.answer.generate", "ollama") as result:
                result.record_response("query.answer.generate", SimpleNamespace(
                    model=" actual ", choices=[SimpleNamespace(finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7),
                ), "Demand increased.")
            self.assertEqual(self.span.update.call_args.kwargs["output"]["response"]["usage"], {
                "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7,
            })
            with self.attempt("query.answer.evaluate"):
                pass
            usage = llm_usage.current_llm_usage()
            self.assertEqual((usage.llm_provider, usage.llm_model), ("ollama", "actual"))
            self.assertEqual([entry.status for entry in usage.llm_attempts], ["succeeded", "succeeded"])
        self.assertEqual(llm_usage.current_llm_usage().llm_attempts, [])

    def test_nested_collection_and_failed_attempts_preserve_outer_attempts(self):
        with llm_usage.collect_llm_usage():
            with self.attempt("empty") as result:
                result.empty = True
            with llm_usage.collect_llm_usage():
                with self.assertRaises(TimeoutError), self.attempt("timeout"):
                    raise TimeoutError
                with self.assertRaises(KeyboardInterrupt), self.attempt("cancelled"):
                    raise KeyboardInterrupt
                attempts = llm_usage.current_llm_usage().llm_attempts
                self.assertEqual([(entry.status, entry.error_type) for entry in attempts], [
                    ("failed", "TimeoutError"), ("cancelled", "KeyboardInterrupt"),
                ])
            attempt, = llm_usage.current_llm_usage().llm_attempts
            self.assertEqual((attempt.status, attempt.error_type), ("failed", "EmptyModelResponse"))

    def test_trace_input_hides_reasoning_and_binary_payloads(self):
        output = llm_usage.model_trace_input([
            {"role": "user", "content": [{"type": "image", "data": "private image"},
                                         {"type": "text", "text": "Contact analyst@example.com"}]},
            SimpleNamespace(role="assistant", content="Thought: hidden\nAction: lookup\nThought: hidden again"),
            {"role": "assistant", "content": "Thought: hidden only"},
        ], prompt_name="react.supervisor", timeout=4)
        user, action, reasoning = output["messages"]
        self.assertEqual(user["blocks"][0], {"type": "image", "payload_omitted": True})
        self.assertEqual(user["blocks"][1]["text"], "Contact [redacted]")
        self.assertEqual(action["text"].strip(), "Action: lookup")
        self.assertTrue(reasoning["reasoning_omitted"])
        self.assertEqual(output["timeout_seconds"], 4)

    def test_trace_preview_preserves_first_and_latest_messages_and_truncates_long_text(self):
        messages = [{"role": "user", "content": str(index)} for index in range(15)]
        output = llm_usage.model_trace_input(messages, prompt_name="answer")
        self.assertEqual(output["message_count"], 15)
        self.assertEqual([item["text"] for item in output["messages"]], ["0", *map(str, range(4, 15))])
        self.assertEqual(llm_usage._text_preview("abcdef", limit=4), {
            "text": "ab\n[truncated]\nef", "characters": 6, "truncated": True,
        })
