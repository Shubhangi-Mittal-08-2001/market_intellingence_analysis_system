""" get the configuration from the environment variables """

import math
import os
import re
from datetime import timedelta, timezone
from dotenv import load_dotenv
import logging 

logger = logging.getLogger(__name__)

load_dotenv()
env = os.environ.get("ENV", "DEV").strip().upper()

# Azure remains the embedding provider; retain these aliases for embeddings.py.
api_key = os.environ.get("AZURE_OPENAI_API_KEY")
endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
azure_llm_deployment = os.environ.get("AZURE_OPENAI_LLM_DEPLOYMENT")
embedding_deployment = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
gemini_api_key = os.environ.get("GEMINI_API_KEY")
gemini_base_url = os.environ.get(
    "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
).strip()
gemini_model_name = os.environ.get("GEMINI_MODEL_NAME")

ollama_base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
ollama_api_key = os.environ.get("OLLAMA_API_KEY", "ollama")
ollama_model_name = os.environ.get("OLLAMA_MODEL_NAME", "llama3.2")
ollama_vision_model_name = os.environ.get("OLLAMA_VISION_MODEL_NAME", "llama3.2-vision")

if not all((api_key, endpoint, api_version, embedding_deployment, azure_llm_deployment)):
    raise EnvironmentError("Azure OpenAI generation and embedding configuration is required.")

default_top_k = int(os.environ.get("DEFAULT_TOP_K", 5))

if not 1 <= default_top_k <= 20:
    raise ValueError("DEFAULT_TOP_K must be between 1 and 20.")

# Query processing limits. These are centralized here so services never read
# request-control environment variables directly.
query_deadline_seconds = float(os.environ.get("QUERY_DEADLINE_SECONDS", "300"))
azure_llm_timeout_seconds = float(
    os.environ.get("AZURE_LLM_TIMEOUT_SECONDS", os.environ.get("LLM_TIMEOUT_SECONDS", "90"))
)
gemini_llm_timeout_seconds = float(os.environ.get("GEMINI_LLM_TIMEOUT_SECONDS", "60"))
ollama_llm_timeout_seconds = float(os.environ.get("OLLAMA_LLM_TIMEOUT_SECONDS", "30"))
embedding_timeout_seconds = float(
    os.environ.get("EMBEDDING_TIMEOUT_SECONDS", "30")
)
max_react_iterations = int(os.environ.get("MAX_REACT_ITERATIONS", "1"))
if not all(
    math.isfinite(timeout) and timeout > 0
    for timeout in (
        query_deadline_seconds,
        azure_llm_timeout_seconds,
        gemini_llm_timeout_seconds,
        ollama_llm_timeout_seconds,
        embedding_timeout_seconds,
    )
):
    raise ValueError("Query, LLM, and embedding timeouts must be positive.")
if max_react_iterations < 1:
    raise ValueError("MAX_REACT_ITERATIONS must be one or greater.")

#extract langfuse configuration from the environment variables
langfuse_secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
langfuse_public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
langfuse_host = os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
langfuse_enabled = os.environ.get("LANGFUSE_ENABLED", "false").strip().lower() in {
    "1", "true", "yes", "on"
}

if not all([langfuse_secret_key, langfuse_public_key]):
    logger.warning("Missing Langfuse keys. Langfuse tracing will be disabled.")


def _load_threshold(name: str, default: float | str) -> float:
    value = float(os.environ.get(name, default))
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0.0 and 1.0.")
    return round(value, 2)


faithfulness_threshold = _load_threshold("FAITHFULNESS_THRESHOLD", 0.80)
agent_refine_thresholds = {
    "answer_faithful": _load_threshold("AGENT_REFINE_FAITHFULNESS_THRESHOLD", 0.80),
    "answer_complete": _load_threshold("AGENT_REFINE_COMPLETENESS_THRESHOLD", 0.75),
    "answer_relevant": _load_threshold("AGENT_REFINE_RELEVANCE_THRESHOLD", 0.75),
}
_legacy_faithfulness_tolerance = os.environ.get(
    "FAITHFULNESS_THRESHOLD_TOLERANCE"
)
evaluation_threshold_tolerance = _load_threshold(
    "EVALUATION_THRESHOLD_TOLERANCE",
    _legacy_faithfulness_tolerance if _legacy_faithfulness_tolerance is not None else 0.01,
)
relevance_threshold = _load_threshold("RELEVANCE_THRESHOLD", 0.75)
confidence_threshold = _load_threshold("CONFIDENCE_THRESHOLD", 0.80)
context_precision_threshold = _load_threshold("CONTEXT_PRECISION_THRESHOLD", 0.70)
if (
    _legacy_faithfulness_tolerance is not None
    and "EVALUATION_THRESHOLD_TOLERANCE" not in os.environ
):
    logger.warning(
        "FAITHFULNESS_THRESHOLD_TOLERANCE is deprecated; use "
        "EVALUATION_THRESHOLD_TOLERANCE."
    )

# Number of additional specialist refinement attempts after the first pass.
_legacy_review_attempts = os.environ.get("MAX_REVIEW_ITERATIONS")
max_refinement_attempts = int(
    os.environ.get(
        "MAX_REFINEMENT_ATTEMPTS",
        _legacy_review_attempts if _legacy_review_attempts is not None else 1,
    )
)
if (
    _legacy_review_attempts is not None
    and "MAX_REFINEMENT_ATTEMPTS" not in os.environ
):
    logger.warning(
        "MAX_REVIEW_ITERATIONS is deprecated; use MAX_REFINEMENT_ATTEMPTS."
    )
if not 0 <= max_refinement_attempts <= 1:
    raise ValueError("MAX_REFINEMENT_ATTEMPTS must be zero or one.")

#extract the SMTP configuration for human handoff from the environment variables
smtp_host = os.environ.get("SMTP_HOST")
smtp_port = int(os.environ.get("SMTP_PORT", 587)) 
smtp_username = os.environ.get("SMTP_USERNAME")
smtp_password = os.environ.get("SMTP_PASSWORD")
email_from = os.environ.get("APPLICATION_EMAIL")
email_to = os.environ.get("SUPPORT_EMAIL")

#extract the auth0 configuration from the environment variables
auth0_domain = os.environ.get("AUTH0_DOMAIN")
auth0_audience = os.environ.get("AUTH0_AUDIENCE")
auth0_client_id = os.environ.get("AUTH0_CLIENT_ID")
auth_enabled = os.environ.get(
    "AUTH_ENABLED",
    os.environ.get("AUTH0_ENABLED", "false"),
).strip().lower() in {"true", "1", "yes", "on"}
auth0_enabled = auth_enabled
auth0_algorithms = os.environ.get("AUTH0_ALGORITHMS", "RS256").split(",")

if not all([auth0_domain, auth0_audience, auth0_client_id]):
    logger.warning("Missing Auth0 configuration. Authentication will be disabled.")


#extract the max file size for document upload from the environment variables
max_file_size_kb = int(os.environ.get("MAX_UPLOAD_SIZE_KB", 204800))
max_file_size = max_file_size_kb * 1024
if max_file_size_kb <= 0:
    raise ValueError("MAX_UPLOAD_SIZE_KB must be a positive integer.")

allowed_file_types = [
    f".{extension.strip().lstrip('.').lower()}"
    for extension in os.environ.get(
        "ALLOWED_FILE_TYPES", ".pdf,.docx,.txt,.xlsx"
    ).split(",")
    if extension.strip()
]
if not allowed_file_types:
    raise ValueError("ALLOWED_FILE_TYPES must contain at least one file extension.")

database_url = os.environ.get("DATABASE_URL")
database_timezone = os.environ.get("DATABASE_TIMEZONE", "Asia/Kolkata").strip()
india_standard_timezone = timezone(timedelta(minutes=330), name="IST")
document_table_name = os.environ.get("DOCUMENT_TABLE_NAME", "document_uploads")
query_table_name = os.environ.get("QUERY_TABLE_NAME", "market_query_logs")
query_execution_table_name = os.environ.get(
    "QUERY_EXECUTION_TABLE_NAME",
    "market_query_execution_details",
)
query_session_table_name = os.environ.get(
    "QUERY_SESSION_TABLE_NAME", "market_query_sessions"
)
query_session_memory_limit = int(os.environ.get("QUERY_SESSION_MEMORY_LIMIT", "5"))
if query_session_memory_limit < 1:
    raise ValueError("QUERY_SESSION_MEMORY_LIMIT must be a positive integer.")

tavily_api_key = os.environ.get("TAVILY_API_KEY")
tavily_mcp_url = os.environ.get(
    "TAVILY_MCP_URL", "https://mcp.tavily.com/mcp/"
).strip()

if (
    len(document_table_name) > 63
    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", document_table_name)
):
    raise ValueError("DOCUMENT_TABLE_NAME must be a valid PostgreSQL table identifier.")

if (
    len(query_table_name) > 63
    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", query_table_name)
):
    raise ValueError("QUERY_TABLE_NAME must be a valid PostgreSQL table identifier.")

if (
    len(query_execution_table_name) > 63
    or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*",
        query_execution_table_name,
    )
):
    raise ValueError(
        "QUERY_EXECUTION_TABLE_NAME must be a valid PostgreSQL table identifier."
    )

if (
    len(query_session_table_name) > 63
    or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", query_session_table_name)
):
    raise ValueError(
        "QUERY_SESSION_TABLE_NAME must be a valid PostgreSQL table identifier."
    )
if query_session_table_name in {query_table_name, document_table_name}:
    raise ValueError("Query session table must differ from other configured tables.")
if query_execution_table_name in {
    query_table_name,
    query_session_table_name,
    document_table_name,
}:
    raise ValueError(
        "Query execution table must differ from other configured tables."
    )

