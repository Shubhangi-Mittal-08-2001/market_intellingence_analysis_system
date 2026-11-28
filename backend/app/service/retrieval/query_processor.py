"""Query normalization and deterministic/LLM-assisted intent classification."""

import logging
import re
import unicodedata

from langfuse import get_client

from app.config.llm import chat_completion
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
    r"pricing|prices|market shares?|market segments?|segments?|funding|"
    r"headquarters|founded|launch year|product categor(?:y|ies)|"
    r"product status|pricing model|pricing tier|monthly price|"
    r"customer segment|pricing strategy|feature categor(?:y|ies)|"
    r"differentiation|feature availability)\b"
)
_INDUSTRY_SIGNAL_CUES = re.compile(
    r"\b(?:industry(?:[- ]wide)?|sector[- ]wide|market[- ]wide|"
    r"technology|technologies|emerging|disrupt(?:ion|ive|ions)|"
    r"regulat(?:ion|ory)|policy|market trends?|industry trends?|"
    r"competitive threats?|competitive landscape|competitive pressure|"
    r"regulatory risks?|growth opportunities|growth prospects?|"
    r"market risks?|industry risks?|market shifts?|"
    r"adoption trends?|industry developments?|macro trends?|"
    r"affected segments?|monitoring frequency|signals?)\b",
    re.I,
)
_COMPETITOR_STRUCTURED_CUES = re.compile(
    r"\b(?:compare|comparison|rank|list|show)\b.{0,45}\bcompetitors?\b|"
    r"\bcompetitors?\b.{0,45}\b(?:positioning|products?|features?|"
    r"pricing|prices|market share|funding|customer segments?)\b|"
    r"\b(?:products?|features?|pricing|prices|market share|funding|"
    r"customer segments?)\b.{0,45}\bcompetitors?\b|"
    r"\b(?:competitive|competitor) positioning\b|"
    r"\b(?:named companies|specific vendors|competitor products?|"
    r"product feature comparison|competitor pricing|competitor market share)\b",
    re.I,
)
_COMPETITOR_COMPARISON_CUES = re.compile(
    r"\b(?:compare|comparison|contrast|rank(?:ing)?|competitive analysis|"
    r"competitor analysis)\b.{0,100}\b(?:competitors?|vendors?|products?|"
    r"position(?:ing)?|capabilit(?:y|ies)|features?|pricing|prices|"
    r"customer segments?|segments?|go[- ]to[- ]market|gtm|sales|"
    r"distribution|market share|differentiation)\b|"
    r"\b(?:competitors?|vendors?|products?|position(?:ing)?|"
    r"capabilit(?:y|ies)|features?|pricing|prices|customer segments?|"
    r"segments?|go[- ]to[- ]market|gtm|sales|distribution|market share|"
    r"differentiation)\b.{0,100}\b(?:compare|comparison|contrast|"
    r"rank(?:ing)?|competitive analysis|competitor analysis)\b",
    re.I,
)
_DOCUMENT_CONTEXT_CUES = re.compile(
    r"\b(?:docs?|documents?|reports?(?![- ](?:stated|reported|based))|pdf|docx|"
    r"spreadsheets?|attachments?)\b|"
    r"\b(?:my|uploaded)\s+files?\b"
)
_DATABASE_SOURCE_CUES = re.compile(
    r"\b(?:structured\s+)?(?:database|dataset|sql|tables?)\b|"
    r"\b(?:persisted|saved|stored|available|existing|internal|market|"
    r"structured)\s+(?:market\s+)?(?:data|records?|dataset|database|tables?)\b|"
    r"\b(?:from|using|based on|in)\s+(?:the\s+)?"
    r"(?:data|records?|tables?|dataset|database)\b",
    re.I,
)
_EXPLICIT_MARKET_SOURCE_CUES = re.compile(
    r"\bmarket[- ](?:intelligence[- ])?(?:dataset|database|tables?|records?)\b",
    re.I,
)
_SQL_SOURCE_CUE = re.compile(r"\bsql\b", re.I)
_DOCUMENT_SOURCE_CUES = re.compile(
    r"\b(?:uploaded|provided|attached|my)\s+(?:[\w-]+\s+){0,3}"
    r"(?:docs?|documents?|files?|reports?|pdfs?|spreadsheets?)\b|"
    r"\bonly\s+(?:the\s+)?(?:docs?|documents?|files?|reports?|pdfs?|spreadsheets?)\b",
    re.I,
)
_DOCUMENT_SUMMARY_CUES = re.compile(
    r"\b(?:summari[sz](?:e|es|ed|ing)?|summar(?:y|ies)|findings?|"
    r"key points?|main points?|"
    r"takeaways?)\b",
    re.I,
)
_NEGATED_SOURCE_PREFIX = re.compile(
    r"\b(?:do\s+not|don't|never|exclude|without)\s+(?:use\s+)?"
    r"(?:(?:the|any|market|intelligence|structured|internal)\s+)*$"
)
_KEYWORD_CUES = re.compile(
    r"\b(?:exact(?: match| phrase)?|keyword|literal match|contains)\b"
)
_SEMANTIC_CUES = re.compile(
    r"\b(?:explain|summari[sz]e|describe|compare|why|what does|how does|"
    r"according to|content of|contents of|tell me about|information about|"
    r"recommend|recommendation|strateg(?:y|ic|ies)|roadmaps?|"
    r"go[- ]to[- ]market|gtm|"
    r"market size|cagr|growth potential|customer segments?)\b"
    r"|\b(?:technology trends?|disrupt(?:ion|ive)|regulatory developments?|"
    r"competitive threats?|industry developments?|growth opportunities|"
    r"monitoring frequency|affected segments?)\b",
    re.I,
)
_DEFINITION_QUERY_CUES = re.compile(
    r"^(?:what is|define|definition of|meaning of)\s+"
    r"(?:the\s+)?[\w][\w\s-]{1,100}\??$",
    re.I,
)
_QUOTED_TEXT = re.compile(r'"([^"]+)"|\'([^\']+)\'')


def normalize_query(query: str) -> str:
    """Apply Unicode normalization, whitespace collapsing, and case folding."""
    normalized = unicodedata.normalize("NFKC", query)
    normalized = " ".join(normalized.split()).casefold()
    if not any(character.isalnum() for character in normalized):
        raise ValueError("Query must contain at least one letter or number.")
    return normalized


def is_document_summary_query(query: str) -> bool:
    """Identify summary requests that explicitly refer to document content."""
    return bool(
        _DOCUMENT_SUMMARY_CUES.search(query)
        and _DOCUMENT_CONTEXT_CUES.search(query)
    )


def is_document_source_request(query: str) -> bool:
    """Return whether the user explicitly asks to use their documents."""
    return _has_positive_source(query.casefold(), _DOCUMENT_SOURCE_CUES)


def is_database_source_request(query: str) -> bool:
    """Return whether the user explicitly asks to use persisted structured data."""
    return _has_positive_source(query.casefold(), _DATABASE_SOURCE_CUES)


def is_explicit_market_data_request(query: str) -> bool:
    """Identify explicit requests for shared market records."""
    query = query.casefold()
    return _has_positive_source(query, _EXPLICIT_MARKET_SOURCE_CUES) or (
        _has_positive_source(query, _SQL_SOURCE_CUE) and bool(_MARKET_DATA_CUES.search(query))
    )


def is_market_data_query(normalized_query: str) -> bool:
    """Identify questions about the shared competitor and product datasets."""
    return is_explicit_market_data_request(normalized_query) or (
        bool(_MARKET_DATA_CUES.search(normalized_query))
        and (
            is_database_source_request(normalized_query)
            or not _DOCUMENT_CONTEXT_CUES.search(normalized_query)
        )
    )


def classify_query(normalized_query: str) -> QueryClassification:
    """Classify clear intents with rules and delegate only ambiguous intents."""
    database_requested = _has_positive_source(
        normalized_query, _DATABASE_SOURCE_CUES
    )
    documents_requested = _has_positive_source(
        normalized_query, _DOCUMENT_SOURCE_CUES
    )
    if database_requested and documents_requested:
        methods = ["sql", "semantic", "bm25"]
        return _classification_from_methods(
            methods,
            "The query explicitly requests both structured data and uploaded documents.",
            exact_match=bool(_QUOTED_TEXT.search(normalized_query)),
        )
    if is_document_summary_query(normalized_query):
        methods: list[RetrievalMethod] = ["semantic"]
        exact_match = bool(_QUOTED_TEXT.search(normalized_query))
        if exact_match or _KEYWORD_CUES.search(normalized_query):
            methods.append("bm25")
        reason = (
            "Document summaries use semantic retrieval; lexical retrieval is "
            "added only when the query explicitly requests exact or keyword matching."
        )
        return _classification_from_methods(
            methods,
            reason,
            exact_match=exact_match,
        )
    if database_requested:
        return _classification_from_methods(
            ["sql"],
            "The user explicitly requested stored structured data without requesting uploaded documents.",
        )
    industry_signal_requested = bool(
        _INDUSTRY_SIGNAL_CUES.search(normalized_query)
    )
    competitor_data_requested = bool(
        _COMPETITOR_STRUCTURED_CUES.search(normalized_query)
    )
    competitor_comparison_requested = bool(
        _COMPETITOR_COMPARISON_CUES.search(normalized_query)
    )
    if competitor_comparison_requested and not documents_requested:
        return _classification_from_methods(
            ["sql", "semantic", "bm25"],
            (
                "Competitor comparisons combine structured market records "
                "with indexed document evidence for positioning, capabilities, "
                "pricing, segments, and go-to-market context."
            ),
            exact_match=bool(_QUOTED_TEXT.search(normalized_query)),
        )
    if industry_signal_requested:
        methods: list[RetrievalMethod] = ["semantic", "bm25"]
        if competitor_data_requested and not documents_requested:
            methods.append("sql")
        return _classification_from_methods(
            methods,
            (
                "Industry-level trends and disruption require report search; "
                "structured retrieval is added only for requested competitor data."
            ),
            exact_match=bool(_QUOTED_TEXT.search(normalized_query)),
        )
    if documents_requested:
        return _classification_from_methods(
            ["semantic", "bm25"],
            "The query requests evidence from uploaded documents.",
            exact_match=bool(_QUOTED_TEXT.search(normalized_query)),
        )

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

    if _DEFINITION_QUERY_CUES.fullmatch(normalized_query):
        return _classification_from_methods(
            ["bm25"],
            "A direct definition lookup uses BM25 to find passages containing the requested term.",
        )

    if len(normalized_query.split()) <= 2:
        return _classify_ambiguous_query(normalized_query)

    return _classification_from_methods(
        methods=["semantic"],
        reason="A natural-language content question defaults to semantic search.",
    )


def _has_positive_source(query: str, cue: re.Pattern[str]) -> bool:
    """Ignore source names used only in a nearby exclusion instruction."""
    for match in cue.finditer(query):
        prefix = query[max(0, match.start() - 32):match.start()]
        if not _NEGATED_SOURCE_PREFIX.search(prefix):
            return True
    return False


def _classify_ambiguous_query(normalized_query: str) -> QueryClassification:
    """Use the configured LLM only when deterministic retrieval cues are inconclusive."""
    logger.debug(
        "Using the configured LLM to classify an ambiguous query (length=%d).",
        len(normalized_query),
    )
    prompt_name = "CLASSIFY_INTENT"
    failure_stage = "prompt_fetch"
    try:
        with observation(
            "retrieval.intent.classification",
            as_type="generation",
            input={"query": normalized_query},
            metadata={"purpose": "retrieval_intent"},
        ) as span:
            prompt = get_client().get_prompt(
                name=prompt_name,
                type="chat",
                label="production",
            )
            logger.info(
                "Fetched Langfuse retrieval intent prompt name=%s label=production.",
                prompt_name,
            )
            failure_stage = "prompt_compile"
            messages = prompt.compile(query=normalized_query)
            if (
                len(messages) != 2
                or messages[0].get("role") != "system"
                or not isinstance(messages[0].get("content"), str)
                or not messages[0]["content"].strip()
                or messages[1].get("role") != "user"
                or messages[1].get("content") != normalized_query
            ):
                raise ValueError(
                    "Intent prompt must compile to system instructions and the normalized user query."
                )
            failure_stage = "request"
            response = chat_completion(
                "retrieval.intent.classification",
                prefer_ollama=True,
                messages=messages,
                response_format={"type": "json_object"},
            )
            failure_stage = "response_validation"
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
            "Ambiguous query classification failed stage=%s error_type=%s.",
            failure_stage,
            type(error).__name__,
        )
        raise QueryPlanningError() from error


def _classification_from_methods(
    methods: list[RetrievalMethod],
    reason: str,
    exact_match: bool = False,
) -> QueryClassification:
    """Build a validated retrieval classification from selected search methods."""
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
