"""Vector-store settings and the shared PostgreSQL vector-store factory."""

import os
import re
from functools import lru_cache
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.engine import make_url
from llama_index.core.vector_stores.types import FilterOperator, MetadataFilter
from llama_index.vector_stores.postgres import PGVectorStore

from app.config.embeddings import embedding_dimension
from app.config.settings import database_timezone, database_url
from app.service.query_budget import set_local_statement_timeout

vector_store_table_name = os.environ.get(
    "DB_TABLE_NAME", "market_documents_embeddings"
)


class ParameterizedMetadataPGVectorStore(PGVectorStore):
    """PGVector store whose user metadata equality filters stay parameterized."""

    def _build_filter_clause(self, filter_: MetadataFilter):
        if (
            filter_.key not in {"user_id", "document_id"}
            or filter_.operator != FilterOperator.EQ
            or not isinstance(filter_.value, str)
        ):
            raise ValueError(
                "Only parameterized user_id and document_id equality filters are allowed."
            )
        return self._table_class.metadata_[filter_.key].astext == filter_.value


if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", vector_store_table_name):
    raise ValueError("DB_TABLE_NAME must be a valid PostgreSQL table identifier.")


def _filter_active_embeddings(statement, table_class, **kwargs):
    """Keep archived vectors out of dense, sparse, and hybrid search results."""
    del kwargs
    table_name = table_class.__tablename__
    return statement.where(text(f'"{table_name}".active_status IS TRUE'))


def _set_retrieval_statement_timeout(connection: Any) -> None:
    set_local_statement_timeout(connection, maximum_seconds=20.0)


def _set_asyncpg_connection_defaults(dialect, connection_record, cargs, cparams):
    """Set connection startup defaults before asyncpg opens a DB session."""
    del dialect, connection_record, cargs
    settings = dict(cparams.get("server_settings") or {})
    settings["timezone"] = database_timezone
    cparams["server_settings"] = settings
    cparams.setdefault("timeout", 5)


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


def _create_vector_store(*, perform_setup: bool) -> PGVectorStore:
    """Create a configured vector store, optionally initializing its schema."""
    if not database_url:
        raise EnvironmentError("Missing DATABASE_URL for vector-store persistence.")

    database_url_parts = make_url(database_url)
    sync_url = database_url_parts.set(drivername="postgresql+psycopg2")
    sync_query = dict(sync_url.query)
    options = sync_query.get("options", "")
    timezone_option = f"-c timezone={database_timezone}"
    if timezone_option not in options:
        sync_query["options"] = f"{options} {timezone_option}".strip()
    sync_query.setdefault("connect_timeout", "5")
    sync_url = sync_url.set(query=sync_query)

    async_query = dict(database_url_parts.query)
    ssl_mode = async_query.pop("sslmode", None)
    async_query.pop("channel_binding", None)
    async_query.pop("options", None)
    async_query.pop("connect_timeout", None)
    if ssl_mode:
        async_query["ssl"] = ssl_mode
    async_query["prepared_statement_cache_size"] = "0"
    async_url = database_url_parts.set(
        drivername="postgresql+asyncpg",
        query=async_query,
    )
    engine_kwargs = {"pool_timeout": 5} if not perform_setup else None

    vector_store = ParameterizedMetadataPGVectorStore.from_params(
        connection_string=sync_url.render_as_string(hide_password=False),
        async_connection_string=async_url.render_as_string(hide_password=False),
        table_name=vector_store_table_name,
        embed_dim=embedding_dimension,
        perform_setup=perform_setup,
        create_engine_kwargs=engine_kwargs,
        customize_query_fn=_filter_active_embeddings,
    )
    # PGVectorStore.from_params() constructs a lazy store. Its engines are
    # created by _initialize(), so initialize before installing engine hooks.
    vector_store._initialize()
    if not perform_setup:
        event.listen(
            vector_store.client,
            "begin",
            _set_retrieval_statement_timeout,
        )
    async_engine = vector_store._async_engine
    if async_engine is None:
        raise RuntimeError("PGVectorStore did not initialize its async engine.")
    event.listen(
        async_engine.sync_engine,
        "do_connect",
        _set_asyncpg_connection_defaults,
    )
    return vector_store


@lru_cache(maxsize=1)
def create_vector_store() -> PGVectorStore:
    """Create and initialize the PGVectorStore used by document ingestion."""
    vector_store = _create_vector_store(perform_setup=True)
    _ensure_embedding_audit_columns(vector_store)
    return vector_store


@lru_cache(maxsize=1)
def get_retrieval_vector_store() -> PGVectorStore:
    """Access the existing PGVector table without running schema setup."""
    return _create_vector_store(perform_setup=False)
