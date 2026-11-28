"""Store the email associated with an authenticated Auth0 subject."""

from functools import lru_cache

from sqlalchemy import text
from sqlalchemy.engine import Engine

from app.service.document_management.repository import get_document_engine
from app.service.query_budget import set_local_statement_timeout


@lru_cache(maxsize=1)
def initialize_user_identity_storage(engine: Engine) -> None:
    """Create the email mapping alongside the query history tables."""
    with engine.begin() as connection:
        set_local_statement_timeout(connection)
        connection.exec_driver_sql(
            "SELECT pg_advisory_xact_lock(hashtext('market_user_identities'))"
        )
        connection.exec_driver_sql("""
            CREATE TABLE IF NOT EXISTS market_user_identities (
                user_id TEXT PRIMARY KEY,
                email TEXT NOT NULL
            )
        """)


def save_user_email(*, user_id: str, email: str) -> None:
    """Insert or refresh an email without changing the user's historical owner key."""
    engine = get_document_engine()
    initialize_user_identity_storage(engine)
    with engine.begin() as connection:
        set_local_statement_timeout(connection)
        connection.execute(
            text("""
                INSERT INTO market_user_identities (user_id, email)
                VALUES (:user_id, :email)
                ON CONFLICT (user_id) DO UPDATE SET email = EXCLUDED.email
                WHERE market_user_identities.email IS DISTINCT FROM EXCLUDED.email
            """),
            {"user_id": user_id, "email": email},
        )
