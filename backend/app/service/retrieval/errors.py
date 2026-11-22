"""Custom exceptions let routes map stages to safe HTTP messages.

They prevent provider and database details from leaking in API errors.
"""


class RetrievalPipelineError(RuntimeError):
    """Base error with a safe message suitable for an API response."""

    def __init__(self, stage: str, public_message: str) -> None:
        super().__init__(public_message)
        self.stage = stage
        self.public_message = public_message


class QueryPlanningError(RetrievalPipelineError):
    """Raised when an ambiguous query cannot be classified."""

    def __init__(self) -> None:
        super().__init__(
            stage="planning",
            public_message="The query could not be classified.",
        )


class InvalidQueryError(RetrievalPipelineError):
    """Raised when a structured query contains an invalid date range."""

    def __init__(self) -> None:
        super().__init__(
            stage="query_validation",
            public_message=(
                "Structured date filters must be valid dd-mm-yyyy dates "
                "in ascending order."
            ),
        )


class InvalidDocumentSelectionError(RetrievalPipelineError):
    """Raised when a selected upload cannot be searched by this user."""

    def __init__(self) -> None:
        super().__init__(
            stage="document_selection",
            public_message=(
                "Selected documents must be active, processed uploads owned "
                "by your account."
            ),
        )


class RetrievalMethodError(RetrievalPipelineError):
    """Raised when a selected retrieval method fails."""

    def __init__(self, method: str) -> None:
        super().__init__(
            stage=method,
            public_message=f"The {method} retrieval method failed.",
        )


class AnswerGenerationError(RetrievalPipelineError):
    """Raised when grounded answer generation fails validation or execution."""

    def __init__(self) -> None:
        super().__init__(
            stage="answer_generation",
            public_message="The answer could not be generated.",
        )


