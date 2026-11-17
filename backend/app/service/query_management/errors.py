"""Safe errors raised while creating or accessing query-management data."""


class QueryManagementPersistenceError(RuntimeError):
    """Base error for safe database failures in query management."""

    stage: str
    public_message: str


class QueryLogPersistenceError(QueryManagementPersistenceError):
    """Raised when query history cannot be stored or retrieved."""

    stage = "query_logging"
    public_message = "The query history could not be accessed."


class QuerySessionPersistenceError(QueryManagementPersistenceError):
    """Raised when a query session cannot be created or checked."""

    stage = "query_session"
    public_message = "The query session could not be accessed."


class QuerySessionNotFoundError(RuntimeError):
    """Raised when a session does not belong to the requesting user."""

    stage = "query_session"
    public_message = "Query session not found."
