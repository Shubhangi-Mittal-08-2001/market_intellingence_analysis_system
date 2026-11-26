"""LlamaIndex query-engine and retriever composition for RAG."""

import asyncio
from collections.abc import Sequence
import logging
import re
from time import perf_counter
from typing import Any
from typing import Callable

from pydantic import PrivateAttr

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.response_synthesizers.no_text import NoText
from llama_index.core.schema import (
    MetadataMode,
    NodeWithScore,
    QueryBundle,
    TextNode,
)

from app.observability.tracing import observation
from app.schema.retrieval import RetrievalMethod, RetrievedEvidence

logger = logging.getLogger(__name__)
EvidenceOperation = Callable[[str], list[RetrievedEvidence]]


def _retrieval_error_details(error: Exception) -> tuple[str, str, str]:
    cause = error
    while cause.__cause__ is not None:
        cause = cause.__cause__
    driver_error = getattr(cause, "orig", cause)
    diagnostic = getattr(driver_error, "diag", None)
    sqlstate = (
        getattr(driver_error, "sqlstate", None)
        or getattr(driver_error, "pgcode", None)
        or "unavailable"
    )
    message = getattr(diagnostic, "message_primary", None)
    if not message:
        message = str(driver_error).splitlines()[0]
    if not message:
        message = "unavailable"
    message = re.sub(
        r"(?i)(postgres(?:ql)?(?:\+\w+)?://)[^@\s]+@",
        r"\1<redacted>@",
        message,
    )
    message = re.sub(r"(?i)(password|pwd)=\S+", r"\1=<redacted>", message)
    return type(cause).__name__, str(sqlstate), message[:240]


class EvidenceRetriever(BaseRetriever):
    """Run an evidence operation and expose its results as LlamaIndex nodes."""

    _operation: EvidenceOperation = PrivateAttr()
    _top_k: int = PrivateAttr()
    _evidence_by_node_id: dict[str, RetrievedEvidence] = PrivateAttr(
        default_factory=dict
    )

    def __init__(self, operation: EvidenceOperation, top_k: int) -> None:
        super().__init__(callback_manager=None)
        self._operation = operation
        self._top_k = max(1, top_k)
        self._evidence_by_node_id = {}

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        evidence = self._operation(query_bundle.query_str)[: self._top_k]
        nodes: list[NodeWithScore] = []
        self._evidence_by_node_id.clear()
        for index, item in enumerate(evidence):
            node_id = f"retrieved-evidence-{index}"
            node = TextNode(
                id_=node_id,
                text=item.text,
                metadata=item.metadata,
            )
            self._evidence_by_node_id[node_id] = item
            nodes.append(NodeWithScore(node=node))
        return nodes

    @property
    def evidence_by_node_id(self) -> dict[str, RetrievedEvidence]:
        return self._evidence_by_node_id


class MethodTrackingRetriever(BaseRetriever):
    """Record which methods returned each node without changing its hash."""

    _delegate: BaseRetriever = PrivateAttr()
    _method: RetrievalMethod = PrivateAttr()
    _node_hashes: set[str] = PrivateAttr(default_factory=set)
    _last_error: str | None = PrivateAttr(default=None)

    def __init__(
        self,
        delegate: BaseRetriever,
        method: RetrievalMethod,
    ) -> None:
        super().__init__(callback_manager=delegate.callback_manager)
        self._delegate = delegate
        self._method = method
        self._node_hashes = set()
        self._last_error = None

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        started_at = perf_counter()
        logger.debug(
            "LlamaIndex retriever started method=%s query_length=%d.",
            self._method,
            len(query_bundle.query_str),
        )
        with observation(
            f"retrieval.method.{self._method}",
            as_type="retriever",
            input={"query": query_bundle.query_str},
            metadata={"method": self._method},
        ) as span:
            try:
                nodes = self._delegate.retrieve(query_bundle)
            except Exception as error:
                self._last_error = type(error).__name__
                cause_type, sqlstate, cause_message = (
                    _retrieval_error_details(error)
                )
                if span is not None:
                    span.update(
                        level="ERROR",
                        status_message=type(error).__name__,
                        output={
                            "result_count": 0,
                            "fallback": "continue_with_other_retrieval_methods",
                        },
                    )
                logger.error(
                    "LlamaIndex retriever failed method=%s error_type=%s "
                    "cause_type=%s sqlstate=%s cause_message=%s "
                    "elapsed_ms=%.1f.",
                    self._method,
                    type(error).__name__,
                    cause_type,
                    sqlstate,
                    cause_message,
                    (perf_counter() - started_at) * 1000,
                )
                # Retrieval methods are independent sources. Keep successful
                # candidates from the other methods when one source fails.
                return []
            self._last_error = None
            self._record_nodes(nodes)
            if span is not None:
                span.update(
                    output={
                        "result_count": len(nodes),
                        "candidates": node_trace_details(nodes),
                    }
                )
            logger.info(
                "LlamaIndex retriever completed method=%s result_count=%d "
                "elapsed_ms=%.1f.",
                self._method,
                len(nodes),
                (perf_counter() - started_at) * 1000,
            )
            return nodes

    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return await asyncio.to_thread(self._retrieve, query_bundle)

    def _record_nodes(self, nodes: list[NodeWithScore]) -> None:
        self._node_hashes = {node.node.hash for node in nodes}

    @property
    def method(self) -> RetrievalMethod:
        return self._method

    @property
    def node_hashes(self) -> set[str]:
        return self._node_hashes

    @property
    def last_error(self) -> str | None:
        return self._last_error


def create_retriever_query_engine(
    retrievers: Sequence[tuple[RetrievalMethod, BaseRetriever]],
    llm: Any,
    *,
    top_k: int,
) -> tuple[RetrieverQueryEngine, list[MethodTrackingRetriever]]:
    """Build a no-synthesis RQE, using LlamaIndex RRF for multiple methods."""
    tracked_retrievers = [
        MethodTrackingRetriever(retriever, method)
        for method, retriever in retrievers
    ]
    if len(tracked_retrievers) == 1:
        retriever = tracked_retrievers[0]
    else:
        retriever = QueryFusionRetriever(
            retrievers=tracked_retrievers,
            llm=llm,
            # Keep the fused document set within the requested result budget.
            similarity_top_k=max(1, top_k),
            num_queries=1,
            mode="reciprocal_rerank",
            use_async=True,
        )
    query_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        llm=llm,
        response_synthesizer=NoText(llm=llm),
        response_mode=ResponseMode.NO_TEXT,
    )
    return query_engine, tracked_retrievers


def nodes_to_evidence(
    source_nodes: Sequence[NodeWithScore],
    retrieval_methods_by_hash: dict[str, list[RetrievalMethod]],
    preserved_evidence_by_node_id: dict[str, RetrievedEvidence],
    default_methods: list[RetrievalMethod],
) -> list[RetrievedEvidence]:
    """Restore evidence objects while preserving fusion order and provenance."""
    evidence = []
    for source_node in source_nodes:
        node = source_node.node
        existing = preserved_evidence_by_node_id.get(node.node_id)
        if existing is not None:
            item = RetrievedEvidence(
                text=existing.text,
                source=existing.source,
                metadata=dict(existing.metadata),
                document_id=existing.document_id,
                node_id=existing.node_id,
                source_references=list(existing.source_references),
                retrieval_methods=list(existing.retrieval_methods),
                rrf_score=source_node.score or 0.0,
                document_scope_ids=existing.document_scope_ids,
                is_shared_market_data=existing.is_shared_market_data,
            )
        else:
            metadata = dict(node.metadata)
            document_id = _string_or_none(
                metadata.get("document_id") or metadata.get("ref_doc_id")
            )
            source = (
                _string_or_none(metadata.get("source"))
                or _string_or_none(metadata.get("filename"))
                or "Uploaded document"
            )
            source_references = list(
                dict.fromkeys(
                    reference
                    for reference in (
                        document_id,
                        source,
                        _string_or_none(metadata.get("ref_doc_id")),
                    )
                    if reference
                )
            )
            item = RetrievedEvidence(
                text=node.get_content(metadata_mode=MetadataMode.NONE),
                source=source,
                metadata=metadata,
                document_id=document_id,
                node_id=node.node_id,
                source_references=source_references,
                rrf_score=source_node.score or 0.0,
            )

        item.retrieval_methods = retrieval_methods_by_hash.get(
            node.hash,
            default_methods,
        )
        evidence.append(item)
    return evidence


def evidence_trace_details(
    evidence: Sequence[RetrievedEvidence],
) -> list[dict[str, Any]]:
    """Summarize retrieved evidence without sending its text to Langfuse."""
    details = []
    for item in evidence:
        item_metadata = item.metadata
        tables = item_metadata.get("tables")
        entry: dict[str, Any] = {
            "source_type": "market_data" if tables else "document",
            "document_id": item.document_id,
            "node_id": item.node_id,
            "retrieval_methods": item.retrieval_methods,
            "rrf_score": round(item.rrf_score, 6),
        }
        for key in ("page_number", "content_type"):
            value = item_metadata.get(key)
            if isinstance(value, (str, int, float, bool)):
                entry[key] = value
        if isinstance(tables, (list, tuple)):
            entry["tables"] = [str(table) for table in tables]
        details.append(entry)
    return details


def node_trace_details(nodes: Sequence[NodeWithScore]) -> list[dict[str, Any]]:
    """Summarize per-method candidates without including node text."""
    details = []
    for item in nodes:
        metadata = item.node.metadata
        entry: dict[str, Any] = {
            "node_id": item.node.node_id,
            "score": round(float(item.score), 6) if item.score is not None else None,
        }
        document_id = metadata.get("document_id") or metadata.get("ref_doc_id")
        if document_id is not None:
            entry["document_id"] = str(document_id)
        for key in ("page_number", "content_type"):
            value = metadata.get(key)
            if isinstance(value, (str, int, float, bool)):
                entry[key] = value
        tables = metadata.get("tables")
        if isinstance(tables, (list, tuple)):
            entry["tables"] = [str(table) for table in tables]
        details.append(entry)
    return details


def method_map(
    retrievers: Sequence[MethodTrackingRetriever],
) -> dict[str, list[RetrievalMethod]]:
    """Map fused node hashes to the methods that retrieved each node."""
    methods_by_hash: dict[str, list[RetrievalMethod]] = {}
    for retriever in retrievers:
        for node_hash in retriever.node_hashes:
            methods = methods_by_hash.setdefault(node_hash, [])
            if retriever.method not in methods:
                methods.append(retriever.method)
    return methods_by_hash


def _string_or_none(value: Any) -> str | None:
    return str(value) if value is not None else None
