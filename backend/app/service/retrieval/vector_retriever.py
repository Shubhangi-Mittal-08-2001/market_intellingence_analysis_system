"""Create vector-index retrievers over the configured PGVector store."""

from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.core.llms import LLM
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.response_synthesizers.no_text import NoText
from llama_index.core.vector_stores import FilterCondition, MetadataFilter, MetadataFilters

from app.config.embeddings import get_embedding_model
from app.config.vector_store import get_retrieval_vector_store


def create_vector_index() -> VectorStoreIndex:
    """Create an index view over the existing vector table without ingestion."""
    return VectorStoreIndex.from_vector_store(
        vector_store=get_retrieval_vector_store(),
        embed_model=get_embedding_model(),
    )


def create_user_vector_retriever(
    index: VectorStoreIndex,
    user_id: str,
    top_k: int,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
) -> BaseRetriever:
    """Create a dense retriever restricted to the requesting user's nodes."""
    filters = _user_document_filters(user_id, document_id, document_ids)
    return index.as_retriever(
        similarity_top_k=top_k,
        filters=filters,
    )


def create_vector_query_engine(
    index: VectorStoreIndex,
    user_id: str,
    top_k: int,
    llm: LLM,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
) -> BaseQueryEngine:
    """Create the semantic query engine without per-method synthesis."""
    filters = _user_document_filters(user_id, document_id, document_ids)
    return index.as_query_engine(
        llm=llm,
        similarity_top_k=top_k,
        filters=filters,
        response_synthesizer=NoText(llm=llm),#do not return text, just nodes
        response_mode=ResponseMode.NO_TEXT,
    )


def _user_document_filters(
    user_id: str,
    document_id: str | None,
    document_ids: list[str] | None = None,
) -> MetadataFilters:
    filters = [MetadataFilter(key="user_id", value=user_id)]
    selected_ids = list(dict.fromkeys(document_ids or []))
    if selected_ids:
        filters.append(
            MetadataFilters(
                filters=[
                    MetadataFilter(key="document_id", value=value)
                    for value in selected_ids
                ],
                condition=FilterCondition.OR,
            )
        )
    elif document_id:
        filters.append(MetadataFilter(key="document_id", value=document_id))
    return MetadataFilters(filters=filters, condition=FilterCondition.AND)
