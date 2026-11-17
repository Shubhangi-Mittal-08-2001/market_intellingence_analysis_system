""" Initialize the Azure OpenAI client """
import logging
from functools import lru_cache
from typing import Any

from llama_index.llms.azure_openai import AzureOpenAI as LlamaIndexAzureOpenAI
from openai import AzureOpenAI

from app.config.settings import api_key, api_version, endpoint, llm_deployment

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def initialize_azure_openai_client() -> AzureOpenAI:
    """Initialize and return the Azure OpenAI client."""
    logger.debug(f"Initializing Azure OpenAI client: endpoint={endpoint}, deployment={llm_deployment}")
    return AzureOpenAI(
        api_key=api_key,
        api_version=api_version,
        azure_endpoint=endpoint,
    )


@lru_cache(maxsize=2)
def get_llama_index_llm(json_output: bool = True) -> LlamaIndexAzureOpenAI:
    """Return the shared Azure LLM, optionally constrained to JSON output."""
    llm_kwargs: dict[str, Any] = {
        "model": llm_deployment,
        "deployment_name": llm_deployment,
        "api_key": api_key,
        "azure_endpoint": endpoint,
        "api_version": api_version,
    }
    if json_output:
        llm_kwargs["additional_kwargs"] = {
            "response_format": {"type": "json_object"}
        }
    return LlamaIndexAzureOpenAI(**llm_kwargs)

