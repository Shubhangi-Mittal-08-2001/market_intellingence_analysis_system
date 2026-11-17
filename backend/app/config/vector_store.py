"""Vector-store settings and the shared PostgreSQL vector-store factory."""

import os
import re
from functools import lru_cache

from sqlalchemy import text
from sqlalchemy.engine import make_url
from llama_index.vector_stores.postgres import PGVectorStore

from app.config.settings import database_url

vector_store_table_name = os.environ.get(
    "DB_TABLE_NAME", "medical_documents_embeddings"
)
embedding_dimension = int(os.environ.get("EMBEDDING_DIMENSION", 1536))
embedding_batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", 16))

if embedding_dimension <= 0:
    raise ValueError("EMBEDDING_DIMENSION must be a positive integer.")
if embedding_batch_size <= 0:
    raise ValueError("EMBEDDING_BATCH_SIZE must be a positive integer.")

if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", vector_store_table_name):
    raise ValueError("DB_TABLE_NAME must be a valid PostgreSQL table identifier.")


def _filter_active_embeddings(statement, table_class, **kwargs):
    """Keep archived vectors out of dense, sparse, and hybrid search results."""
    del kwargs
    table_name = table_class.__tablename__
    return statement.where(text(f'"{table_name}".active_status IS TRUE'))


def _ensure_embedding_audit_columns(vector_store: PGVectorStore) -> None:
    """Initialize the PGVector table and add audit columns outside its ORM model."""
    vector_store._initialize()
    table = vector_store._table_class.__table__
    preparer = vector_store.client.dialect.identifier_preparer
    table_name = ".".join(
        preparer.quote(identifier)
        for identifier in (table.schema or "public", table.name)
    )
    with vector_store.client.begin() as connection:
        connection.exec_driver_sql(
            f"ALTER TABLE {table_name} "
            "ADD COLUMN IF NOT EXISTS active_status BOOLEAN NOT NULL DEFAULT TRUE"
        )
        connection.exec_driver_sql(
            f"ALTER TABLE {table_name} "
            "ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE "
            "NOT NULL DEFAULT CURRENT_TIMESTAMP"
        )
        connection.exec_driver_sql(
            f"ALTER TABLE {table_name} "
            "ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP WITH TIME ZONE "
            "NOT NULL DEFAULT CURRENT_TIMESTAMP"
        )


@lru_cache(maxsize=1)
def create_vector_store() -> PGVectorStore:
    """Create the LlamaIndex PGVectorStore using the configured database URL."""
    if not database_url:
        raise EnvironmentError("Missing DATABASE_URL for vector-store persistence.")

    database_url_parts = make_url(database_url)
    sync_url = database_url_parts.set(drivername="postgresql+psycopg2")

    async_query = dict(database_url_parts.query)
    ssl_mode = async_query.pop("sslmode", None)
    async_query.pop("channel_binding", None)
    if ssl_mode:
        async_query["ssl"] = ssl_mode
    async_query["prepared_statement_cache_size"] = "0"
    async_url = database_url_parts.set(
        drivername="postgresql+asyncpg",
        query=async_query,
    )

    vector_store = PGVectorStore.from_params(
        connection_string=sync_url.render_as_string(hide_password=False),
        async_connection_string=async_url.render_as_string(hide_password=False),
        table_name=vector_store_table_name,
        embed_dim=embedding_dimension,
        customize_query_fn=_filter_active_embeddings,
    )
    _ensure_embedding_audit_columns(vector_store)
    return vector_store
