"""Centralized embedding model and vector-generation configuration."""

import os
from functools import lru_cache
from typing import TypeAlias

import httpx
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding

from app.config.settings import (
    api_key,
    api_version,
    embedding_deployment,
    endpoint,
)
from app.observability.tracing import observation
from app.service.query_budget import EMBEDDING_TIMEOUT_SECONDS

EmbeddingModel: TypeAlias = AzureOpenAIEmbedding

embedding_dimension = int(os.environ.get("EMBEDDING_DIMENSION", 1536))
embedding_batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", 16))

if embedding_dimension <= 0:
    raise ValueError("EMBEDDING_DIMENSION must be a positive integer.")
if embedding_batch_size <= 0:
    raise ValueError("EMBEDDING_BATCH_SIZE must be a positive integer.")


class _TracedAzureEmbedding(AzureOpenAIEmbedding):
    def _observe(self, operation: str, texts: list[str]):
        return observation(
            f"embedding.{operation}",
            as_type="embedding",
            model=embedding_deployment,
            metadata={"provider": "azure"},
            input={"text_count": len(texts), "characters": sum(map(len, texts))},
        )

    @staticmethod
    def _record(span, vectors: list[list[float]]) -> None:
        if span is not None:
            span.update(output={
                "embedding_count": len(vectors),
                "dimensions": len(vectors[0]) if vectors else 0,
            })

    def _get_query_embedding(self, query: str) -> list[float]:
        with self._observe("query", [query]) as span:
            vector = super()._get_query_embedding(query)
            self._record(span, [vector])
            return vector

    async def _aget_query_embedding(self, query: str) -> list[float]:
        with self._observe("query", [query]) as span:
            vector = await super()._aget_query_embedding(query)
            self._record(span, [vector])
            return vector

    def _get_text_embedding(self, text: str) -> list[float]:
        with self._observe("text", [text]) as span:
            vector = super()._get_text_embedding(text)
            self._record(span, [vector])
            return vector

    async def _aget_text_embedding(self, text: str) -> list[float]:
        with self._observe("text", [text]) as span:
            vector = await super()._aget_text_embedding(text)
            self._record(span, [vector])
            return vector

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        with self._observe("batch", texts) as span:
            vectors = super()._get_text_embeddings(texts)
            self._record(span, vectors)
            return vectors

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        with self._observe("batch", texts) as span:
            vectors = await super()._aget_text_embeddings(texts)
            self._record(span, vectors)
            return vectors


@lru_cache(maxsize=1)
def get_embedding_model() -> EmbeddingModel:
    """Return the process-wide Azure embedding model from application settings."""
    if not embedding_deployment:
        raise EnvironmentError(
            "Missing AZURE_OPENAI_EMBEDDING_DEPLOYMENT for document embeddings."
        )
    return _TracedAzureEmbedding(
        model=embedding_deployment,
        deployment_name=embedding_deployment,
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
        max_retries=0,
        http_client=httpx.Client(timeout=EMBEDDING_TIMEOUT_SECONDS),
        async_http_client=httpx.AsyncClient(timeout=EMBEDDING_TIMEOUT_SECONDS),
    )
