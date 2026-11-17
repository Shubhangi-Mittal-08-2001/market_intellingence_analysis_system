""" Initialize the Azure OpenAI client """
import logging
from functools import lru_cache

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


@lru_cache(maxsize=1)
def get_llama_index_llm() -> LlamaIndexAzureOpenAI:
    """Return the shared LlamaIndex Azure LLM using application settings."""
    return LlamaIndexAzureOpenAI(
        model=llm_deployment,
        deployment_name=llm_deployment,
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
        additional_kwargs={"response_format": {"type": "json_object"}},
    )

