from contextlib import nullcontext
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

from app.config.llm import provider_factory as providers
from app.observability.llm_usage import collect_llm_usage, current_llm_usage
from app.service.query_budget import query_budget


class ProviderRoutingTests(TestCase):
    def setUp(self):
        self.span = Mock()
        self.enterContext(patch.object(providers, "observation", return_value=nullcontext(self.span)))
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))
        self.enterContext(patch.multiple(
            providers, env="DEV", gemini_api_key="fixture", gemini_base_url="https://gemini.example.test",
            gemini_model_name="gemini-fixture", ollama_model_name="text-fixture",
            ollama_vision_model_name="vision-fixture", _gemini_streak=0, _gemini_resume_at=0.,
        ))

    def response(self, content):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def test_vision_routes_to_ollama_then_falls_back_on_blank_output(self):
        ollama, azure = Mock(), Mock()
        ollama.chat.completions.create.return_value = self.response(" ")
        azure.chat.completions.create.return_value = self.response("Generated")
        messages = [{"role": "user", "content": "Describe the chart"}]
        with (
            patch.object(providers, "_sdk_client", side_effect={"ollama": ollama, "azure": azure}.__getitem__),
            collect_llm_usage(), query_budget(5),
        ):
            result = providers.chat_completion("image.caption", prefer_ollama=True, vision=True, messages=messages)
            attempts = current_llm_usage().llm_attempts
        self.assertEqual(result.choices[0].message.content, "Generated")
        self.assertEqual([(entry.provider, entry.status) for entry in attempts], [
            ("ollama", "failed"), ("azure", "succeeded"),
        ])
        self.assertEqual(ollama.chat.completions.create.call_args.kwargs["model"], "vision-fixture")
        self.assertEqual(azure.chat.completions.create.call_args.kwargs["messages"], messages)
        self.assertLessEqual(azure.chat.completions.create.call_args.kwargs["timeout"], 5)
        self.assertEqual(self.span.update.call_args.kwargs["output"]["selected_provider"], "azure")

    def test_azure_empty_response_is_reported_as_failed_without_hiding_reply(self):
        sdk = Mock()
        empty = sdk.chat.completions.create.return_value = SimpleNamespace(choices=[])
        with patch.object(providers, "_sdk_client", return_value=sdk), collect_llm_usage():
            self.assertIs(providers.chat_completion("scope", messages=[]), empty)
            self.assertEqual(current_llm_usage().llm_attempts[0].error_type, "EmptyModelResponse")

    def test_prod_vision_uses_gemini_and_falls_back_to_azure_on_blank_output(self):
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.test/chart.png"}},
        ]}]
        reply = self.response("caption")
        with (
            patch.object(providers, "env", "PROD"),
            patch.object(providers, "_chat_completion", side_effect=[
                reply, providers.EmptyModelResponse(), reply,
            ]) as complete,
        ):
            for _ in range(2):
                self.assertIs(providers.chat_completion(
                    "image.caption", prefer_ollama=True, vision=True, messages=messages,
                ), reply)
        self.assertEqual([call.args[0] for call in complete.call_args_list], ["gemini", "gemini", "azure"])
        self.assertEqual(complete.call_args_list[0].args[1], "gemini-fixture")
        self.assertEqual(complete.call_args.kwargs["messages"], messages)

    def test_gemini_consecutive_limit_routes_one_call_to_azure_then_resumes(self):
        backup = Mock()
        backup.complete.return_value.text = "azure"
        with (
            patch.object(providers, "_chat_completion", return_value=self.response("gemini")) as primary,
            patch.object(providers, "get_llama_index_llm", return_value=backup),
        ):
            self.assertEqual([providers.complete_specialist("specialist.plan", "Plan") for _ in range(4)], [
                "gemini", "gemini", "azure", "gemini",
            ])
        self.assertEqual(primary.call_count, 3)
        backup.complete.assert_called_once_with("Plan")

    def test_gemini_503_starts_cooldown_and_does_not_retry_during_it(self):
        unavailable = providers.EmptyModelResponse()
        unavailable.status_code = 503
        backup = Mock()
        backup.complete.return_value.text = "fallback"
        with (
            patch.object(providers, "monotonic", return_value=100) as clock,
            patch.object(providers, "_chat_completion", side_effect=[unavailable, self.response("recovered")]) as primary,
            patch.object(providers, "get_llama_index_llm", return_value=backup),
        ):
            self.assertEqual(providers.complete_specialist("specialist.review", "Review"), "fallback")
            self.assertEqual(providers.complete_specialist("specialist.review", "Review"), "fallback")
            primary.assert_called_once()
            clock.return_value = 161
            self.assertEqual(providers.complete_specialist("specialist.review", "Review"), "recovered")

    def test_sdk_clients_are_cached_by_provider_and_disable_implicit_retries(self):
        providers._sdk_client.cache_clear()
        self.addCleanup(providers._sdk_client.cache_clear)
        with patch.object(providers, "AzureOpenAI") as azure, patch.object(providers, "OpenAI") as compatible:
            for provider in ("azure", "gemini", "ollama"):
                self.assertIs(providers._sdk_client(provider), providers._sdk_client(provider))
        azure.assert_called_once()
        self.assertEqual(compatible.call_count, 2)
        self.assertTrue(all(call.kwargs["max_retries"] == 0 for call in compatible.call_args_list))


class RoutedAdapterTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch("app.observability.tracing.tracing_enabled", return_value=False))
        self.enterContext(patch.multiple(
            providers, env="DEV", azure_llm_deployment="gpt-4o", api_key="fixture", api_version="2025-01-01",
            endpoint="https://azure.example.test",
        ))
        self.llm = providers.get_llama_index_llm(cache=False, prompt_name="adapter", prefer_ollama=True)

    async def test_async_tool_call_can_succeed_without_text_after_ollama_failure(self):
        response = SimpleNamespace(raw=None, message=SimpleNamespace(content="", additional_kwargs={"tool_calls": [1]}))
        local = SimpleNamespace(model="local", timeout=4, achat=AsyncMock(side_effect=IndexError))
        with (
            patch.object(providers._RoutedAzureLLM, "_ollama", return_value=local),
            patch.object(providers.LlamaIndexAzureOpenAI, "_achat", new_callable=AsyncMock, return_value=response),
            collect_llm_usage(),
        ):
            self.assertIs(await self.llm._achat([]), response)
            self.assertEqual([attempt.status for attempt in current_llm_usage().llm_attempts], ["failed", "succeeded"])

    def test_sync_ollama_adapter_preserves_successful_reply(self):
        response = SimpleNamespace(raw=None, message=SimpleNamespace(content="answer", additional_kwargs={}))
        local = SimpleNamespace(model="local", timeout=4, chat=Mock(return_value=response))
        with patch.object(providers._RoutedAzureLLM, "_ollama", return_value=local), collect_llm_usage():
            self.assertIs(self.llm._chat([]), response)
            self.assertEqual(current_llm_usage().llm_provider, "ollama")

    def test_sync_adapter_falls_back_and_tracks_empty_azure_response(self):
        blank = SimpleNamespace(raw=None, message=SimpleNamespace(content=" ", additional_kwargs={}))
        local = SimpleNamespace(model="local", timeout=3, chat=Mock(return_value=blank))
        with (
            patch.object(providers._RoutedAzureLLM, "_ollama", return_value=local),
            patch.object(providers.LlamaIndexAzureOpenAI, "_chat", return_value=blank),
            collect_llm_usage(),
        ):
            self.assertIs(self.llm._chat([]), blank)
            self.assertEqual([attempt.error_type for attempt in current_llm_usage().llm_attempts], [
                "EmptyModelResponse", "EmptyModelResponse",
            ])

    async def test_async_ollama_returns_its_response_without_fallback(self):
        reply = SimpleNamespace(raw=None, message=SimpleNamespace(content="answer", additional_kwargs={}))
        local = SimpleNamespace(model="local", timeout=3, achat=AsyncMock(return_value=reply))
        with patch.object(providers._RoutedAzureLLM, "_ollama", return_value=local), collect_llm_usage():
            self.assertIs(await self.llm._achat([]), reply)
            self.assertEqual(current_llm_usage().llm_provider, "ollama")
        local.achat.assert_awaited_once_with([])

    async def test_prod_adapter_uses_gemini_and_falls_back_to_azure_on_failure(self):
        reply = SimpleNamespace(raw=None, message=SimpleNamespace(content="answer", additional_kwargs={}))
        with (
            patch.multiple(
                providers, env="PROD", gemini_api_key="fixture", gemini_model_name="gemini-fixture",
                gemini_base_url="https://gemini.example.test", _gemini_resume_at=0.0,
            ),
            patch.object(providers._CompatibleChat, "chat", return_value=reply),
            patch.object(providers._CompatibleChat, "achat", new_callable=AsyncMock, side_effect=IndexError),
            patch.object(providers.LlamaIndexAzureOpenAI, "_achat", new_callable=AsyncMock, return_value=reply),
            collect_llm_usage(),
        ):
            self.assertIs(self.llm._chat([]), reply)
            self.assertIs(await self.llm._achat([]), reply)
            self.assertEqual([attempt.provider for attempt in current_llm_usage().llm_attempts], [
                "gemini", "gemini", "azure",
            ])

    async def test_completion_tracks_timeout_and_empty_responses_for_both_adapters(self):
        sync_reply = SimpleNamespace(raw=None, text="result")
        async_reply = SimpleNamespace(raw=None, text="")
        with (
            patch.object(providers.LlamaIndexAzureOpenAI, "_complete", return_value=sync_reply) as sync,
            patch.object(providers.LlamaIndexAzureOpenAI, "_acomplete", new_callable=AsyncMock, return_value=async_reply) as asynchronous,
            collect_llm_usage(), query_budget(3),
        ):
            self.assertIs(self.llm._complete("fixture"), sync_reply)
            self.assertIs(await self.llm._acomplete("fixture"), async_reply)
            self.assertLessEqual(sync.call_args.kwargs["timeout"], 3)
            self.assertLessEqual(asynchronous.call_args.kwargs["timeout"], 3)
            self.assertEqual([attempt.status for attempt in current_llm_usage().llm_attempts], ["succeeded", "failed"])
