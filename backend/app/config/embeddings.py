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
from app.service.query_budget import EMBEDDING_TIMEOUT_SECONDS

EmbeddingModel: TypeAlias = AzureOpenAIEmbedding

embedding_dimension = int(os.environ.get("EMBEDDING_DIMENSION", 1536))
embedding_batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", 16))

if embedding_dimension <= 0:
    raise ValueError("EMBEDDING_DIMENSION must be a positive integer.")
if embedding_batch_size <= 0:
    raise ValueError("EMBEDDING_BATCH_SIZE must be a positive integer.")


@lru_cache(maxsize=1)
def get_embedding_model() -> EmbeddingModel:
    """Return the process-wide Azure embedding model from application settings."""
    if not embedding_deployment:
        raise EnvironmentError(
            "Missing AZURE_OPENAI_EMBEDDING_DEPLOYMENT for document embeddings."
        )
    return AzureOpenAIEmbedding(
        model=embedding_deployment,
        deployment_name=embedding_deployment,
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
        max_retries=0,
        http_client=httpx.Client(timeout=EMBEDDING_TIMEOUT_SECONDS),
        async_http_client=httpx.AsyncClient(timeout=EMBEDDING_TIMEOUT_SECONDS),
    )
