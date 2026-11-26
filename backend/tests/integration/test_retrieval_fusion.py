from contextlib import nullcontext
from unittest import TestCase
from unittest.mock import Mock, patch

from llama_index.core.llms import MockLLM
from llama_index.core.schema import NodeWithScore, TextNode

from app.schema.retrieval import RetrievedEvidence
from app.service.retrieval import llamaindex_retrieval as retrieval


class RetrievalFusionTests(TestCase):
    def setUp(self):
        self.span = Mock()
        self.enterContext(patch.object(retrieval, "observation", return_value=nullcontext(self.span)))
        self.first = RetrievedEvidence(
            text="Cedar charging £50.", source="Market report",
            metadata={"document_id": "report-1", "page_number": 3, "content_type": "text"},
            document_id="report-1", document_scope_ids=("report-1",), source_references=["Market report"],
        )

    def test_rrf_merges_matching_nodes_and_preserves_multiple_methods(self):
        semantic = retrieval.EvidenceRetriever(lambda query: [self.first], top_k=5)
        keyword = retrieval.EvidenceRetriever(lambda query: [self.first], top_k=5)
        engine, methods = retrieval.create_retriever_query_engine(
            [("semantic", semantic), ("bm25", keyword)], MockLLM(), top_k=1,
        )
        response = engine.query("Cedar pricing")
        rows = retrieval.nodes_to_evidence(
            response.source_nodes, retrieval.method_map(methods), semantic.evidence_by_node_id, [],
        )
        result, = rows
        self.assertEqual(result.text, self.first.text)
        self.assertEqual(result.source_references, ["Market report"])
        self.assertEqual(result.document_scope_ids, ("report-1",))
        self.assertEqual(result.retrieval_methods, ["semantic", "bm25"])
        self.assertGreater(result.rrf_score, 0)
        summary, = retrieval.evidence_trace_details(rows)
        self.assertEqual(summary["page_number"], 3)
        self.assertNotIn("text", summary)

    def test_one_method_failure_keeps_other_method_and_redacts_diagnostics(self):
        def fail(query):
            raise RuntimeError("database unavailable password=fixture-secret")

        broken = retrieval.EvidenceRetriever(fail, top_k=5)
        fallback = retrieval.EvidenceRetriever(lambda query: [self.first], top_k=5)
        engine, methods = retrieval.create_retriever_query_engine(
            [("sql", broken), ("bm25", fallback)], MockLLM(), top_k=1,
        )
        with self.assertLogs(retrieval.logger, level="ERROR") as logs:
            response = engine.query("Cedar pricing")
        node, = response.source_nodes
        self.assertEqual(node.node.text, self.first.text)
        self.assertEqual(retrieval.method_map(methods), {node.node.hash: ["bm25"]})
        self.assertEqual(methods[0].last_error, "RuntimeError")
        self.assertIsNone(methods[1].last_error)
        self.assertIn("password=<redacted>", logs.output[0])
        self.assertNotIn("fixture-secret", logs.output[0])

    def test_unpreserved_node_metadata_is_normalized_and_private_text_is_not_traced(self):
        node = TextNode(text="Private excerpt", id_="node-1", metadata={
            "ref_doc_id": 81, "filename": "Market.pdf", "content_type": "table", "tables": ("market",),
        })
        result, = retrieval.nodes_to_evidence([NodeWithScore(node=node)], {}, {}, ["semantic"])
        self.assertEqual(result.document_id, "81")
        self.assertEqual(result.node_id, "node-1")
        self.assertEqual(result.source_references, ["81", "Market.pdf"])
        self.assertEqual(result.retrieval_methods, ["semantic"])
        trace, = retrieval.node_trace_details([NodeWithScore(node=node, score=0.125)])
        self.assertEqual(trace, {
            "node_id": "node-1", "score": 0.125, "document_id": "81",
            "content_type": "table", "tables": ["market"],
        })
        summary, = retrieval.evidence_trace_details([result])
        self.assertEqual(summary["source_type"], "market_data")
        self.assertEqual(summary["tables"], ["market"])
