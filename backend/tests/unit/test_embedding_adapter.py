from contextlib import nullcontext
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from app.config import embeddings


class EmbeddingAdapterTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.span = Mock()
        self.observe = self.enterContext(patch.object(embeddings, "observation", return_value=nullcontext(self.span)))
        embedding_type = embeddings._TracedAzureEmbedding
        self.model = embedding_type.model_construct()
        self.methods = (
            ("_get_query_embedding", "query", "query", [0.1, 0.2], 1),
            ("_get_text_embedding", "text", "report", [0.3, 0.4], 1),
            ("_get_text_embeddings", "batch", ["one", "two"], [[0.1], [0.2]], 2),
        )

    def test_sync_embeddings_pass_inputs_to_provider_and_trace_only_dimensions(self):
        for method, operation, value, result, count in self.methods:
            with self.subTest(operation=operation), patch.object(
                embeddings.AzureOpenAIEmbedding, method, return_value=result
            ) as provider:
                self.assertIs(getattr(self.model, method)(value), result)
                provider.assert_called_once_with(value)
                self.assertEqual(self.observe.call_args.args, (f"embedding.{operation}",))
                self.assertEqual(self.observe.call_args.kwargs["input"]["text_count"], count)
                self.assertEqual(self.span.update.call_args.kwargs["output"]["embedding_count"], count)

    async def test_async_embeddings_await_provider_and_handle_empty_batch(self):
        for method, operation, value, result, count in self.methods:
            async_method = method.replace("_get", "_aget", 1)
            expected = [] if operation == "batch" else result
            with self.subTest(operation=operation), patch.object(
                embeddings.AzureOpenAIEmbedding, async_method, new_callable=AsyncMock, return_value=expected
            ) as provider:
                self.assertIs(await getattr(self.model, async_method)(value), expected)
                provider.assert_awaited_once_with(value)
                if operation == "batch":
                    self.span.update.assert_called_with(output={"embedding_count": 0, "dimensions": 0})

    def test_factory_requires_config_and_caches_provider_with_explicit_timeouts(self):
        embeddings.get_embedding_model.cache_clear()
        self.addCleanup(embeddings.get_embedding_model.cache_clear)
        with patch.object(embeddings, "embedding_deployment", ""), self.assertRaisesRegex(OSError, "EMBEDDING_DEPLOYMENT"):
            embeddings.get_embedding_model()
        with (
            patch.object(embeddings, "embedding_deployment", "fixture"),
            patch.object(embeddings, "_TracedAzureEmbedding") as factory,
            patch.object(embeddings.httpx, "Client") as sync,
            patch.object(embeddings.httpx, "AsyncClient") as asynchronous,
        ):
            self.assertIs(embeddings.get_embedding_model(), embeddings.get_embedding_model())
            factory.assert_called_once()
            self.assertEqual(factory.call_args.kwargs["deployment_name"], "fixture")
            self.assertEqual(factory.call_args.kwargs["max_retries"], 0)
            sync.assert_called_once_with(timeout=embeddings.EMBEDDING_TIMEOUT_SECONDS)
            asynchronous.assert_called_once_with(timeout=embeddings.EMBEDDING_TIMEOUT_SECONDS)
