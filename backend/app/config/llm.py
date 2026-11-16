""" Initialize the Azure OpenAI client """
import logging
from app.config.settings import api_key, api_version, endpoint, llm_deployment
from openai import AzureOpenAI

logger = logging.getLogger(__name__)

def initialize_azure_openai_client() -> AzureOpenAI:
    """Initialize and return the Azure OpenAI client."""
    logger.debug(f"Initializing Azure OpenAI client: endpoint={endpoint}, deployment={llm_deployment}")
    return AzureOpenAI(
        api_key=api_key,
        api_version=api_version,
        azure_endpoint=endpoint,
    )

