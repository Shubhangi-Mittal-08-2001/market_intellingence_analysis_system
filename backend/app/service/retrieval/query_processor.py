"""Query normalization and deterministic/LLM-assisted intent classification."""

import logging
import re
import unicodedata

from app.config.llm import initialize_azure_openai_client
from app.config.settings import llm_deployment
from app.observability.tracing import observation
from app.schema.retrieval import QueryClassification, QueryType, RetrievalMethod
from app.service.retrieval.errors import QueryPlanningError

logger = logging.getLogger(__name__)

_STRUCTURED_CUES = re.compile(
    r"\b(?:how many|count|number of|latest|oldest|status|filename|named|called|"
    r"file type|content type|upload date|"
    r"uploaded (?:on|after|before|since|between)|file size|size of|"
    r"created on|created after|created before)\b"
)
_DOCUMENT_LIST_CUES = re.compile(
    r"\b(?:list|show|display)\b.{0,30}\b(?:documents?|files?|uploads?)\b"
)
_MARKET_DATA_CUES = re.compile(
    r"\b(?:competitors?|companies|competitor products?|products?|features?|"
    r"pricing|prices|market share|market segments?|segments?|funding|"
    r"headquarters|founded|launch year|product categor(?:y|ies)|"
    r"product status|pricing model|pricing tier|monthly price|"
    r"customer segment|pricing strategy|feature categor(?:y|ies)|"
    r"differentiation|feature availability)\b"
)
_DOCUMENT_CONTEXT_CUES = re.compile(
    r"\b(?:documents?|reports?|pdf|docx|spreadsheets?|attachments?)\b|"
    r"\b(?:my|uploaded)\s+files?\b"
)
_KEYWORD_CUES = re.compile(
    r"\b(?:exact(?: match| phrase)?|keyword|literal match|contains)\b"
)
_SEMANTIC_CUES = re.compile(
    r"\b(?:explain|summari[sz]e|describe|compare|why|what does|how does|"
    r"according to|content of|contents of|tell me about|information about)\b"
)
_QUOTED_TEXT = re.compile(r'"([^"]+)"|\'([^\']+)\'')


def normalize_query(query: str) -> str:
    """Apply Unicode normalization, whitespace collapsing, and case folding."""
    normalized = unicodedata.normalize("NFKC", query)
    normalized = " ".join(normalized.split()).casefold()
    if not any(character.isalnum() for character in normalized):
        raise ValueError("Query must contain at least one letter or number.")
    return normalized


def is_market_data_query(normalized_query: str) -> bool:
    """Identify questions about the shared competitor and product datasets."""
    return bool(
        _MARKET_DATA_CUES.search(normalized_query)
        and not _DOCUMENT_CONTEXT_CUES.search(normalized_query)
    )


def classify_query(normalized_query: str) -> QueryClassification:
    """Classify clear intents with rules and delegate only ambiguous intents."""
    market_data_requested = is_market_data_query(normalized_query)
    structured_requested = bool(
        _STRUCTURED_CUES.search(normalized_query)
        or _DOCUMENT_LIST_CUES.search(normalized_query)
        or market_data_requested
    )
    quoted_text = bool(_QUOTED_TEXT.search(normalized_query))
    keyword_requested = quoted_text or bool(_KEYWORD_CUES.search(normalized_query))
    semantic_requested = bool(_SEMANTIC_CUES.search(normalized_query))

    methods: list[RetrievalMethod] = []
    if semantic_requested:
        methods.append("semantic")
    if keyword_requested:
        methods.append("bm25")
    if structured_requested:
        methods.append("sql")

    if methods:
        return _classification_from_methods(
            methods=methods,
            reason="Selected using deterministic query-intent rules.",
            exact_match=quoted_text
            or bool(re.search(r"\bexact(?: match| phrase)?\b", normalized_query)),
        )

    if len(normalized_query.split()) <= 2:
        return _classify_ambiguous_query(normalized_query)

    return _classification_from_methods(
        methods=["semantic"],
        reason="A natural-language content question defaults to semantic search.",
    )


def _classify_ambiguous_query(normalized_query: str) -> QueryClassification:
    logger.debug(
        "Using the configured LLM to classify an ambiguous query (length=%d).",
        len(normalized_query),
    )
    prompt = (
        "Classify the user query for document retrieval. Choose only the methods "
        "needed: semantic for conceptual questions about document contents, bm25 "
        "for keywords/exact text, and sql for counts or structured document "
        "metadata such as status, file type, or upload date, or for questions "
        "about competitors, products, feature comparisons, and pricing in the "
        "structured market dataset. Use hybrid when multiple methods are needed. "
        "Do not write SQL. Return only JSON with "
        "query_type (semantic, keyword, structured, or hybrid), "
        "retrieval_methods (an array containing semantic, bm25, and/or sql), "
        "reason (brief), and exact_match (boolean)."
    )
    try:
        with observation(
            "retrieval.intent.classification",
            as_type="generation",
            input={"query": normalized_query},
            metadata={"purpose": "retrieval_intent"},
            model=llm_deployment,
        ) as span:
            response = initialize_azure_openai_client().chat.completions.create(
                model=llm_deployment,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": normalized_query},
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("The classifier returned an empty response.")
            classification = QueryClassification.model_validate_json(content)
            if span is not None:
                span.update(
                    output={
                        "query_type": classification.query_type,
                        "retrieval_methods": classification.retrieval_methods,
                        "reason": classification.reason,
                        "exact_match": classification.exact_match,
                    }
                )
        logger.debug(
            "Ambiguous query classified type=%s methods=%s.",
            classification.query_type,
            ",".join(classification.retrieval_methods),
        )
        return classification
    except Exception as error:
        logger.error(
            "Ambiguous query classification failed (error_type=%s).",
            type(error).__name__,
        )
        raise QueryPlanningError() from error


def _classification_from_methods(
    methods: list[RetrievalMethod],
    reason: str,
    exact_match: bool = False,
) -> QueryClassification:
    method_set = set(methods)
    if len(method_set) > 1:
        query_type: QueryType = "hybrid"
    elif method_set == {"semantic"}:
        query_type = "semantic"
    elif method_set == {"bm25"}:
        query_type = "keyword"
    else:
        query_type = "structured"
    return QueryClassification(
        query_type=query_type,
        retrieval_methods=methods,
        reason=reason,
        exact_match=exact_match,
    )
