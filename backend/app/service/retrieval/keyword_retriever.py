"""Build a user-scoped LlamaIndex BM25 retriever from lexical candidates."""

import asyncio
import json
import logging
import re
from typing import Any

from pydantic import PrivateAttr
from sqlalchemy import text
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from app.service.retrieval.errors import RetrievalMethodError
from app.service.query_budget import set_local_statement_timeout
from app.service.retrieval.vector_table import get_vector_table

logger = logging.getLogger(__name__)
_CANDIDATE_LIMIT = 2000
_TOKEN_PATTERN = re.compile(r"[\w]+", re.UNICODE)
_QUOTED_TEXT = re.compile(r'"([^"]+)"|\'([^\']+)\'')


def create_keyword_retriever(
    user_id: str,
    top_k: int,
    exact_match: bool = False,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
) -> BaseRetriever:
    """Create a lazy BM25 retriever over user-scoped lexical candidates."""
    return UserScopedBM25Retriever(user_id, top_k, exact_match, document_id, document_ids)


class UserScopedBM25Retriever(BaseRetriever):
    """Build and run LlamaIndex BM25 when the retrieval request executes."""

    _user_id: str = PrivateAttr()
    _top_k: int = PrivateAttr()
    _exact_match: bool = PrivateAttr()
    _document_id: str | None = PrivateAttr(default=None)
    _document_ids: list[str] = PrivateAttr(default_factory=list)

    def __init__(
        self,
        user_id: str,
        top_k: int,
        exact_match: bool,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> None:
        super().__init__(callback_manager=None)
        self._user_id = user_id
        self._top_k = top_k
        self._exact_match = exact_match
        self._document_id = document_id
        self._document_ids = list(document_ids or [])

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        retriever = _build_bm25_retriever(
            query_bundle.query_str,
            self._user_id,
            self._top_k,
            self._exact_match,
            self._document_id,
            self._document_ids,
        )
        return (
            retriever.retrieve(query_bundle)
            if retriever is not None
            else []
        )

    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return await asyncio.to_thread(self._retrieve, query_bundle)


def _build_bm25_retriever(
    query: str,
    user_id: str,
    top_k: int,
    exact_match: bool,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
) -> BM25Retriever | None:
    phrase_match = _QUOTED_TEXT.search(query)
    phrase = (
        (phrase_match.group(1) or phrase_match.group(2)).casefold()
        if exact_match and phrase_match
        else _unquoted_exact_phrase(query)
        if exact_match
        else None
    )
    search_text = phrase if phrase is not None else query
    terms = list(dict.fromkeys(_TOKEN_PATTERN.findall(search_text.casefold())))
    if not terms:
        return None

    try:
        engine, table_name = get_vector_table()
        parameters: dict[str, Any] = {
            "user_id": user_id,
            "candidate_limit": _CANDIDATE_LIMIT,
        }
        scope_condition = ""
        if document_ids:
            selected_conditions = []
            for index, selected_id in enumerate(document_ids):
                parameter = f"document_id_{index}"
                selected_conditions.append(f"metadata_ ->> 'document_id' = :{parameter}")
                parameters[parameter] = selected_id
            scope_condition = f" AND ({' OR '.join(selected_conditions)})"
        elif document_id:
            scope_condition = " AND metadata_ ->> 'document_id' = :document_id"
            parameters["document_id"] = document_id
        match_conditions: list[str] = []
        if phrase:
            match_conditions.append(
                "POSITION(LOWER(:exact_phrase) IN LOWER(text)) > 0"
            )
            parameters["exact_phrase"] = phrase
        else:
            for index, term in enumerate(terms):
                parameter = f"term_{index}"
                match_conditions.append(
                    f"POSITION(LOWER(:{parameter}) IN LOWER(text)) > 0"
                )
                parameters[parameter] = term

        statement = text(
            f"""
            SELECT node_id, text, metadata_
            FROM {table_name}
            WHERE active_status IS TRUE
              AND metadata_ ->> 'user_id' = :user_id
              {scope_condition}
              AND ({" OR ".join(match_conditions)})
            ORDER BY node_id
            LIMIT :candidate_limit
            """
        )
        with engine.connect() as connection:
            with connection.begin():
                set_local_statement_timeout(connection)
                rows = [
                    dict(row)
                    for row in connection.execute(
                        statement, parameters
                    ).mappings()
                ]
        nodes = [
            TextNode(
                id_=str(row["node_id"]),
                text=str(row.get("text") or ""),
                metadata=_decode_metadata(row.get("metadata_")),
            )
            for row in rows
            if row.get("node_id") is not None
        ]
        if not nodes:
            return None
        return BM25Retriever.from_defaults(
            nodes=nodes,
            similarity_top_k=min(top_k, len(nodes)),
            token_pattern=r"(?u)\b\w+\b",
        )
    except Exception as error:
        logger.error(
            "BM25 retriever creation failed (error_type=%s).",
            type(error).__name__,
        )
        raise RetrievalMethodError("bm25") from error


def _decode_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Vector metadata is not a JSON object.")
    return value


def _unquoted_exact_phrase(query: str) -> str:
    phrase = re.sub(
        r"^(?:find|search for)\s+(?:the\s+)?exact(?:\s+(?:match|phrase))?\s+",
        "",
        query,
    )
    return phrase.strip(" \t\"'")
