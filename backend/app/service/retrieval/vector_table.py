"""Read-only access details for the existing LlamaIndex PGVector table."""

from sqlalchemy.engine import Engine

from app.config.vector_store import vector_store_table_name
from app.service.document_management.repository import get_document_engine


def get_vector_table() -> tuple[Engine, str]:
    """Return the shared database engine and quoted PGVector table identifier."""
    engine = get_document_engine()
    preparer = engine.dialect.identifier_preparer
    table_name = f"data_{vector_store_table_name.lower()}"
    quoted_table = ".".join(
        preparer.quote(identifier)
        for identifier in ("public", table_name)
    )
    return engine, quoted_table
