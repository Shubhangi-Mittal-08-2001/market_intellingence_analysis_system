from unittest import TestCase
from unittest.mock import Mock, patch

from llama_index.core.llms import MockLLM
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.response_synthesizers.no_text import NoText
from llama_index.core.vector_stores import FilterCondition

from app.service.retrieval import vector_retriever


class VectorRetrievalTests(TestCase):
    def test_index_reuses_configured_store_and_embedding_model(self):
        store, model = Mock(), Mock()
        with (
            patch.object(vector_retriever, "get_retrieval_vector_store", return_value=store),
            patch.object(vector_retriever, "get_embedding_model", return_value=model),
            patch.object(vector_retriever.VectorStoreIndex, "from_vector_store") as construct,
        ):
            self.assertIs(vector_retriever.create_vector_index(), construct.return_value)
        construct.assert_called_once_with(vector_store=store, embed_model=model)

    def test_vector_retriever_combines_owner_with_deduplicated_document_scope(self):
        index = Mock()
        result = vector_retriever.create_user_vector_retriever(
            index, "owner", 4, document_id="previous", document_ids=["one", "one", "two"],
        )
        self.assertIs(result, index.as_retriever.return_value)
        options = index.as_retriever.call_args.kwargs
        self.assertEqual(options["similarity_top_k"], 4)
        self.assertEqual(options["filters"].condition, FilterCondition.AND)
        owner, selected = options["filters"].filters
        self.assertEqual((owner.key, owner.value), ("user_id", "owner"))
        self.assertEqual(selected.condition, FilterCondition.OR)
        self.assertEqual([(entry.key, entry.value) for entry in selected.filters], [
            ("document_id", "one"), ("document_id", "two"),
        ])

    def test_query_engine_returns_nodes_without_synthesis(self):
        index, llm = Mock(), MockLLM()
        result = vector_retriever.create_vector_query_engine(index, "owner", 2, llm, document_id="one")
        self.assertIs(result, index.as_query_engine.return_value)
        options = index.as_query_engine.call_args.kwargs
        self.assertIs(options["llm"], llm)
        self.assertEqual(options["response_mode"], ResponseMode.NO_TEXT)
        self.assertIsInstance(options["response_synthesizer"], NoText)
        self.assertEqual([(entry.key, entry.value) for entry in options["filters"].filters], [
            ("user_id", "owner"), ("document_id", "one"),
        ])
