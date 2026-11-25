"""Migrate persisted LLM metadata to query and document attempt arrays."""

from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import Connection, make_url

from app.config.settings import (
    database_url,
    document_table_name,
    query_execution_table_name,
    query_table_name,
)


def migrate_llm_storage(connection: Connection) -> None:
    tables = (query_table_name, query_execution_table_name, document_table_name)
    inspector = inspect(connection)
    columns = {
        table: {column["name"] for column in inspector.get_columns(table)}
        for table in tables
    }
    quote = connection.dialect.identifier_preparer.quote
    history, execution, uploads = map(quote, tables)

    for table in (history, uploads):
        connection.exec_driver_sql(
            f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS "
            "llm_attempts JSONB NOT NULL DEFAULT '[]'::JSONB"
        )

    if any({"llm_provider", "llm_model"} & columns[table] for table in tables[:2]):
        def legacy(alias: str, table: str, name: str) -> str:
            return f"{alias}.{name}" if name in columns[table] else "NULL"

        provider = f"""COALESCE(
            NULLIF({legacy("q", query_table_name, "llm_provider")}, 'routed'),
            NULLIF({legacy("x", query_execution_table_name, "llm_provider")}, 'routed'),
            NULLIF(x.orchestration ->> 'llm_provider', 'routed')
        )"""
        model = f"""COALESCE(
            {legacy("q", query_table_name, "llm_model")},
            {legacy("x", query_execution_table_name, "llm_model")},
            x.orchestration ->> 'llm_model'
        )"""
        connection.exec_driver_sql(f"""
            WITH existing AS (
                SELECT q.query_id, {provider} AS provider, {model} AS model,
                       x.orchestration -> 'llm_attempts' AS attempts
                FROM {history} AS q
                LEFT JOIN {execution} AS x USING (query_id)
                WHERE q.llm_attempts = '[]'::JSONB
            )
            UPDATE {history} AS history
            SET llm_attempts = CASE
                WHEN jsonb_typeof(existing.attempts) = 'array'
                     AND existing.attempts <> '[]'::JSONB THEN existing.attempts
                ELSE jsonb_build_array(jsonb_build_object(
                    'prompt', 'legacy_query',
                    'provider', COALESCE(existing.provider, 'unknown'),
                    'model', COALESCE(existing.model, 'unknown'),
                    'requested_model', COALESCE(existing.model, 'unknown'),
                    'status', 'unknown'
                ))
            END
            FROM existing
            WHERE history.query_id = existing.query_id
              AND history.llm_attempts = '[]'::JSONB
              AND (
                  existing.provider IS NOT NULL OR existing.model IS NOT NULL
                  OR (jsonb_typeof(existing.attempts) = 'array'
                      AND existing.attempts <> '[]'::JSONB)
              )
        """)

    for table in (history, execution):
        connection.exec_driver_sql(
            f"ALTER TABLE {table} DROP COLUMN IF EXISTS llm_provider, "
            "DROP COLUMN IF EXISTS llm_model"
        )


def main() -> None:
    if not database_url:
        raise RuntimeError("DATABASE_URL is required.")
    url = make_url(database_url)
    direct_url = url.set(
        drivername="postgresql+psycopg2",
        host=(url.host or "").replace("-pooler.", "."),
    )
    engine = create_engine(direct_url, connect_args={"connect_timeout": 8})
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql("SET LOCAL lock_timeout = '5s'")
            connection.exec_driver_sql("SET LOCAL statement_timeout = '60s'")
            migrate_llm_storage(connection)
            inspector = inspect(connection)
            for table in (query_table_name, query_execution_table_name, document_table_name):
                columns = {column["name"] for column in inspector.get_columns(table)}
                if table != document_table_name and {"llm_provider", "llm_model"} & columns:
                    raise RuntimeError(f"Legacy LLM columns remain in {table}.")
                if table != query_execution_table_name and "llm_attempts" not in columns:
                    raise RuntimeError(f"Missing llm_attempts on {table}.")
        print("Committed and verified the LLM storage migration.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
