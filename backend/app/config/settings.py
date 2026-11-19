""" get the configuration from the environment variables """

import os
import re
from dotenv import load_dotenv
import logging 

logger = logging.getLogger(__name__)

load_dotenv()

# Get Azure OpenAI configuration
api_key = os.environ.get("AZURE_OPENAI_API_KEY")
endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
llm_deployment = os.environ.get("AZURE_OPENAI_LLM_DEPLOYMENT")
    
if not all([api_key, endpoint, llm_deployment, api_version]):
    logger.error("Missing required environment variables for Azure OpenAI")
    raise EnvironmentError(
        "Missing required environment variables for Azure OpenAI"
    )


#extract the overlap_size and chunk_size from the environment variables
chunk_size = int(os.environ.get("CHUNK_SIZE_CHARACTERS", 1200))
chunk_overlap = int(os.environ.get("CHUNK_OVERLAP_CHARACTERS", 150))
default_top_k = int(os.environ.get("DEFAULT_TOP_K", 5))
# CHUNK_SEPARATORS is a comma-delimited list and may encode whitespace escapes.
chunk_separators = [
    separator.replace(r"\n", "\n").replace(r"\r", "\r").replace(r"\t", "\t")
    for separator in os.environ.get("CHUNK_SEPARATORS", "\n\n").split(",")
    if separator
]

if chunk_size <= 0 or chunk_overlap < 0:
    logger.error("Invalid chunk size or overlap size. They must be positive integers.")
    raise ValueError("Invalid chunk size or overlap size. They must be positive integers.")

if not 1 <= default_top_k <= 20:
    raise ValueError("DEFAULT_TOP_K must be between 1 and 20.")

#extract langfuse configuration from the environment variables
langfuse_secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
langfuse_public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
langfuse_host = os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
langfuse_enabled = os.environ.get("LANGFUSE_ENABLED", "false").strip().lower() in {
    "1", "true", "yes", "on"
}

if not all([langfuse_secret_key, langfuse_public_key]):
    logger.warning("Missing Langfuse keys. Langfuse tracing will be disabled.")


#extract the thresholds for human handoff from the environment variables
faithfulness_threshold = float(os.environ.get("FAITHFULNESS_THRESHOLD", 0.8))
relevance_threshold = float(os.environ.get("RELEVANCE_THRESHOLD", 0.7))
confidence_threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", 0.7))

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

embedding_deployment = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
database_url = os.environ.get("DATABASE_URL")
document_table_name = os.environ.get("DOCUMENT_TABLE_NAME", "document_uploads")
query_table_name = os.environ.get("QUERY_TABLE_NAME", "market_query_logs")
query_execution_table_name = os.environ.get(
    "QUERY_EXECUTION_TABLE_NAME",
    "market_query_execution_details",
)
query_session_table_name = os.environ.get(
    "QUERY_SESSION_TABLE_NAME", "market_query_sessions"
)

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

