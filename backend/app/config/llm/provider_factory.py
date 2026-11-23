"""Build OpenAI SDK and LlamaIndex clients for the configured LLM provider."""

from functools import lru_cache
import logging
import math
from typing import Any

from app.config.settings import (
    api_key,
    api_version,
    endpoint,
    gemini_api_key,
    gemini_base_url,
    llm_deployment,
    primary_llm_provider,
)
from app.service.query_budget import (
    LLM_TIMEOUT_SECONDS,
    remaining_seconds,
    request_timeout,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def initialize_azure_openai_client() -> Any:
    """Return the OpenAI SDK client configured for the selected LLM provider.

    The function name is retained to keep existing project call sites stable.
    """
    if primary_llm_provider == "gemini":
        from openai import OpenAI

        logger.info(
            "Selected LLM provider=%s model=%s",
            primary_llm_provider,
            llm_deployment,
        )
        return OpenAI(
            api_key=gemini_api_key,
            base_url=gemini_base_url,
            max_retries=0,
            timeout=LLM_TIMEOUT_SECONDS,
        )

    from openai import AzureOpenAI

    logger.info(
        "Selected LLM provider=%s model=%s",
        primary_llm_provider,
        llm_deployment,
    )
    return AzureOpenAI(
        api_key=api_key,
        api_version=api_version,
        azure_endpoint=endpoint,
        max_retries=0,
        timeout=LLM_TIMEOUT_SECONDS,
    )


def get_llama_index_llm(
    json_output: bool = True,
    *,
    cache: bool = True,
) -> Any:
    """Return the LlamaIndex LLM adapter for the configured provider."""
    timeout_seconds = math.floor(
        request_timeout(
            LLM_TIMEOUT_SECONDS,
            stage="llama_index_llm_configuration",
        ) * 4
    ) / 4
    if timeout_seconds <= 0:
        timeout_seconds = 0.25
    logger.debug(
        "Configured LlamaIndex request timeout_seconds=%.2f "
        "remaining_query_seconds=%s.",
        timeout_seconds,
        remaining_seconds(),
    )
    if cache:
        return _get_llama_index_llm(json_output, timeout_seconds)
    return _build_llama_index_llm(json_output, timeout_seconds)


@lru_cache(maxsize=64)
def _get_llama_index_llm(
    json_output: bool,
    timeout_seconds: float,
) -> Any:
    return _build_llama_index_llm(json_output, timeout_seconds)


def _build_llama_index_llm(
    json_output: bool,
    timeout_seconds: float,
) -> Any:
    if primary_llm_provider == "gemini":
        from google.genai import types
        from llama_index.llms.google_genai import GoogleGenAI

        kwargs: dict[str, Any] = {
            "model": llm_deployment,
            "api_key": gemini_api_key,
            "max_retries": 0,
            "http_options": types.HttpOptions(
                timeout=int(timeout_seconds * 1000)
            ),
        }
        if json_output:
            kwargs["generation_config"] = types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        logger.info(
            "Selected LlamaIndex LLM provider=%s model=%s",
            primary_llm_provider,
            llm_deployment,
        )
        return GoogleGenAI(**kwargs)

    from llama_index.llms.azure_openai import AzureOpenAI as LlamaIndexAzureOpenAI

    kwargs = {
        "model": llm_deployment,
        "deployment_name": llm_deployment,
        "api_key": api_key,
        "azure_endpoint": endpoint,
        "api_version": api_version,
        "timeout": timeout_seconds,
        "max_retries": 0,
    }
    if json_output:
        kwargs["additional_kwargs"] = {
            "response_format": {"type": "json_object"}
        }
    logger.info(
        "Selected LlamaIndex LLM provider=%s model=%s",
        primary_llm_provider,
        llm_deployment,
    )
    return LlamaIndexAzureOpenAI(**kwargs)
