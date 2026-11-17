"""Build validated execution plans and safe structured-query specifications."""

from datetime import datetime
import mimetypes
import re

from app.schema.retrieval import RetrievalPlan, StructuredQuerySpec
from app.service.retrieval.errors import InvalidQueryError
from app.service.retrieval.query_processor import (
    classify_query,
    is_market_data_query,
    normalize_query,
)

_STATUS_VALUES = ("processing", "processed", "failed")
_DATE_PATTERN = re.compile(r"\b\d{2}-\d{2}-\d{4}\b")
_METHOD_DESCRIPTIONS = {
    "semantic": "Search active user-owned document nodes by embedding similarity.",
    "bm25": "Search active user-owned document nodes using BM25 keyword ranking.",
    "sql": (
        "Run read-only structured retrieval over user-owned document metadata "
        "or the allowlisted market-intelligence tables."
    ),
}


def build_retrieval_plan(query: str) -> RetrievalPlan:
    """Normalize a user query and construct its validated retrieval plan."""
    normalized_query = normalize_query(query)
    classification = classify_query(normalized_query)
    structured_query = (
        _build_structured_query(normalized_query)
        if "sql" in classification.retrieval_methods
        else None
    )
    methods = sorted(
        classification.retrieval_methods,
        key=("semantic", "bm25", "sql").index,
    )
    return RetrievalPlan(
        query=query,
        normalized_query=normalized_query,
        query_type=classification.query_type,
        retrieval_methods=methods,
        sql_required="sql" in methods,
        semantic_search_required="semantic" in methods,
        keyword_search_required="bm25" in methods,
        reason=classification.reason,
        execution_plan=[
            _METHOD_DESCRIPTIONS[method] for method in methods
        ],
        structured_query=structured_query,
        exact_match=classification.exact_match,
    )


def _build_structured_query(query: str) -> StructuredQuerySpec:
    operation = "count" if re.search(
        r"\b(?:how many|count|number of)\b", query
    ) else "list"
    sort_direction = (
        "asc"
        if re.search(r"\b(?:oldest|earliest|first uploaded)\b", query)
        else "desc"
    )
    status = next(
        (
            candidate
            for candidate in _STATUS_VALUES
            if re.search(rf"\b{candidate}\b", query)
            and not re.search(rf"\b(?:not|exclude|excluding)\s+{candidate}\b", query)
        ),
        None,
    )
    exclude_status = next(
        (
            candidate
            for candidate in _STATUS_VALUES
            if re.search(rf"\b(?:not|exclude|excluding)\s+{candidate}\b", query)
        ),
        None,
    )
    extension_match = re.search(r"\b(pdf|docx|xlsx|txt)\b", query)
    content_type = (
        mimetypes.guess_type(f"document.{extension_match.group(1)}")[0]
        if extension_match
        else None
    )
    filename_match = re.search(
        r"\b(?:named|called|filename(?: is)?)\s+['\"]?"
        r"([^,?'\"]+?)(?:\s+(?:with|status|uploaded|created|and|having)\b|$)",
        query,
    )
    filename_contains = (
        filename_match.group(1).strip().rstrip(".")
        if filename_match
        else None
    )

    created_at_from = None
    created_at_to = None
    for match in _DATE_PATTERN.finditer(query):
        try:
            parsed_date = datetime.strptime(match.group(), "%d-%m-%Y").date()
        except ValueError as error:
            raise InvalidQueryError() from error
        prefix = query[max(0, match.start() - 24):match.start()]
        if re.search(r"\bbetween\s*$", prefix):
            created_at_from = parsed_date
        elif (
            created_at_from is not None
            and re.search(r"\band\s*$", prefix)
        ):
            created_at_to = parsed_date
        elif re.search(r"\b(?:after|since|from)\s*$", prefix):
            created_at_from = parsed_date
        elif re.search(r"\b(?:before|until|through|to)\s*$", prefix):
            created_at_to = parsed_date
        else:
            created_at_from = parsed_date
            created_at_to = parsed_date

    if (
        created_at_from is not None
        and created_at_to is not None
        and created_at_from > created_at_to
    ):
        raise InvalidQueryError()

    return StructuredQuerySpec(
        target=(
            "market_data"
            if is_market_data_query(query)
            else "document_metadata"
        ),
        operation=operation,
        sort_direction=sort_direction,
        status=status,
        exclude_status=exclude_status,
        content_type=content_type,
        filename_contains=filename_contains,
        created_at_from=created_at_from,
        created_at_to=created_at_to,
    )
