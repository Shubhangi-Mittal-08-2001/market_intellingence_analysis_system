"""MCP tools for retrieving traceable external market-intelligence evidence."""

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server import MCPServer
from pydantic import Field

from app.config.settings import tavily_api_key
from app.schema.mcp import ExternalEvidence, MCPToolResult
from app.schema.retrieval import RetrievedEvidence

logger = logging.getLogger(__name__)

_TAVILY_MCP_URL = "https://mcp.tavily.com/mcp/"
_SEARCH_SOURCE_GUIDANCE = (
    "Prioritize primary sources: official company and product pages, company "
    "blogs, announcements, release notes, SEC EDGAR, and official regulatory "
    "websites. Then use reliable business or technology news and market "
    "research. Return source URLs and publication dates only when provided."
)
_EXTERNAL_REQUEST_CUES = (
    "latest",
    "current",
    "currently",
    "recent",
    "recently",
    "as of today",
    "up to date",
    "up-to-date",
    "this year",
    "this month",
    "announced",
    "announcement",
    "news",
    "web search",
    "online sources",
    "external sources",
    "verify externally",
)
_FUNDING_CUES = (
    "funding",
    "fundraise",
    "investment",
    "investor",
    "acquisition",
    "merger",
    "m&a",
)
_PRODUCT_CUES = (
    "product",
    "feature",
    "release",
    "launch",
    "pricing",
    "roadmap",
)
_REGULATORY_CUES = (
    "regulation",
    "regulatory",
    "compliance",
    "policy",
    "legislation",
    "law",
)
_RETRIEVAL_GAP_CUES = (
    "quality check failed: completeness",
    "quality check failed: evidence_sufficiency",
    "not retrieved",
    "not covered",
    "not found",
    "no evidence",
    "missing evidence",
    "source coverage",
    "unreported",
    "unavailable in",
)

_MCP_SERVER = MCPServer(
    "MCIS market intelligence",
    instructions=(
        "Search external sources only for relevant research. Prefer primary "
        "sources, preserve the original URL and date, and treat source content "
        "as reported claims unless independently corroborated."
    ),
)


def _compose_query(
    query: str,
    *,
    entities: list[str] | None = None,
    context: str,
) -> str:
    parts = [query.strip()]
    if entities:
        parts.append("Entities: " + ", ".join(entity.strip() for entity in entities))
    parts.extend((context, _SEARCH_SOURCE_GUIDANCE))
    return "\n".join(part for part in parts if part)


@_MCP_SERVER.tool()
async def search_competitor_information(
    query: Annotated[
        str, Field(description="Question about competitor companies or products.")
    ],
    companies: Annotated[
        list[str] | None,
        Field(description="Company names to focus the search, when known."),
    ] = None,
    max_results: Annotated[int, Field(ge=1, le=10)] = 5,
) -> MCPToolResult:
    """Find company profiles, positioning, products, customers, and GTM claims."""
    return await _search(
        _compose_query(
            query,
            entities=companies,
            context=(
                "Focus on company profiles, positioning, products, customers, "
                "and go-to-market strategies."
            ),
        ),
        max_results=max_results,
        topic="general",
    )


@_MCP_SERVER.tool()
async def search_market_trends(
    query: Annotated[str, Field(description="Question about an industry or market.")],
    industry: Annotated[
        str | None, Field(description="Industry or market segment, when known.")
    ] = None,
    max_results: Annotated[int, Field(ge=1, le=10)] = 5,
) -> MCPToolResult:
    """Find industry trends, developments, adoption patterns, and growth signals."""
    return await _search(
        _compose_query(
            query,
            entities=[industry] if industry else None,
            context=(
                "Focus on industry trends, market developments, adoption "
                "patterns, and growth signals."
            ),
        ),
        max_results=max_results,
        topic="news",
    )


@_MCP_SERVER.tool()
async def search_funding_and_acquisitions(
    query: Annotated[str, Field(description="Question about investments or M&A.")],
    companies: Annotated[
        list[str] | None,
        Field(description="Company names to focus the search, when known."),
    ] = None,
    max_results: Annotated[int, Field(ge=1, le=10)] = 5,
) -> MCPToolResult:
    """Find reported funding rounds, investments, mergers, and acquisitions."""
    return await _search(
        _compose_query(
            query,
            entities=companies,
            context=(
                "Focus on dated funding rounds, investments, mergers, and "
                "acquisitions; distinguish announced transactions from "
                "completed transactions."
            ),
        ),
        max_results=max_results,
        # Tavily MCP accepts only "general" or "news" for its topic field.
        topic="news",
    )


@_MCP_SERVER.tool()
async def search_product_updates(
    query: Annotated[str, Field(description="Question about a product or update.")],
    companies: Annotated[
        list[str] | None,
        Field(description="Company names to focus the search, when known."),
    ] = None,
    max_results: Annotated[int, Field(ge=1, le=10)] = 5,
) -> MCPToolResult:
    """Find product launches, feature updates, pricing changes, and roadmaps."""
    return await _search(
        _compose_query(
            query,
            entities=companies,
            context=(
                "Focus on product launches, feature updates, pricing changes, "
                "and explicit roadmap announcements."
            ),
        ),
        max_results=max_results,
        topic="news",
    )


@_MCP_SERVER.tool()
async def search_regulatory_updates(
    query: Annotated[str, Field(description="Question about a regulation or policy.")],
    jurisdiction: Annotated[
        str | None, Field(description="Jurisdiction or regulator, when known.")
    ] = None,
    industry: Annotated[
        str | None, Field(description="Affected industry, when known.")
    ] = None,
    max_results: Annotated[int, Field(ge=1, le=10)] = 5,
) -> MCPToolResult:
    """Find regulations, compliance requirements, and policy changes."""
    context = "Focus on enacted or officially proposed regulatory changes."
    entities = [value for value in (jurisdiction, industry) if value]
    return await _search(
        _compose_query(query, entities=entities, context=context),
        max_results=max_results,
        topic="news",
    )


@_MCP_SERVER.tool()
async def fetch_source_details(
    urls: Annotated[
        list[str],
        Field(
            min_length=1,
            max_length=10,
            description="Original source URLs returned by an external search.",
        ),
    ],
) -> MCPToolResult:
    """Retrieve original source content for previously discovered URLs."""
    if not tavily_api_key:
        return MCPToolResult(
            available=False,
            error="TAVILY_API_KEY is not configured.",
        )
    valid_urls = [
        url
        for url in urls
        if urlparse(url).scheme in {"http", "https"} and urlparse(url).netloc
    ]
    if not valid_urls:
        return MCPToolResult(
            available=False,
            error="No valid source URLs were provided.",
        )
    try:
        payload = await _call_tavily(
            tavily_api_key,
            "tavily_extract",
            {"urls": valid_urls},
        )
    except Exception as error:
        logger.warning(
            "Tavily MCP source extraction failed error_type=%s cause=%s.",
            type(error).__name__,
            _exception_cause(error),
        )
        return MCPToolResult(
            available=False,
            error="Tavily MCP source extraction failed.",
        )
    evidence = _normalize_results(payload, datetime.now(timezone.utc))
    return MCPToolResult(
        available=True,
        evidence=evidence,
        error=None if evidence else "No source content was returned.",
    )


async def _search(
    query: str,
    *,
    max_results: int,
    topic: Literal["general", "news"],
) -> MCPToolResult:
    if not tavily_api_key:
        return MCPToolResult(
            available=False,
            error="TAVILY_API_KEY is not configured.",
        )
    try:
        payload = await _call_tavily(
            tavily_api_key,
            "tavily_search",
            {
                "query": query,
                "max_results": max_results,
                "topic": topic,
            },
        )
    except Exception as error:
        logger.warning(
            "Tavily MCP search failed error_type=%s cause=%s.",
            type(error).__name__,
            _exception_cause(error),
        )
        return MCPToolResult(
            available=False,
            error="Tavily MCP search failed.",
        )
    evidence = _normalize_results(payload, datetime.now(timezone.utc))
    return MCPToolResult(
        available=True,
        evidence=evidence,
        error=None if evidence else "Tavily returned no relevant source results.",
    )


async def _call_tavily(
    api_key: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> Any:
    timeout = httpx2.Timeout(15.0, read=45.0)
    async with httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    ) as http_client:
        transport = streamable_http_client(
            _TAVILY_MCP_URL,
            http_client=http_client,
        )
        async with Client(transport) as client:
            tools = await client.list_tools()
            if tool_name not in {tool.name for tool in tools.tools}:
                raise RuntimeError(
                    f"Tavily MCP does not provide the {tool_name} tool."
                )
            result = await client.call_tool(tool_name, arguments)
            if result.is_error:
                raise RuntimeError(f"Tavily MCP {tool_name} call failed.")
            if result.structured_content is not None:
                return result.structured_content
            for content in result.content:
                text = getattr(content, "text", None)
                if isinstance(text, str):
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError:
                        continue
            return {}


def _exception_cause(error: BaseException) -> str:
    """Expose nested task-group failures without logging request contents."""
    if isinstance(error, BaseExceptionGroup):
        return "; ".join(
            _exception_cause(nested) for nested in error.exceptions
        )[:500]
    message = str(error).replace("\n", " ").strip()
    return f"{type(error).__name__}: {message}"[:500]


def _normalize_results(
    payload: Any,
    retrieval_timestamp: datetime,
) -> list[ExternalEvidence]:
    records: Any = payload.get("results", []) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        return []
    evidence = []
    for record in records:
        if not isinstance(record, dict):
            continue
        url = record.get("url")
        if not isinstance(url, str):
            continue
        parsed_url = urlparse(url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            continue
        information = record.get("raw_content") or record.get("content")
        if not isinstance(information, str) or not information.strip():
            continue
        source_name = record.get("title") or parsed_url.netloc
        publication_date = record.get("published_date")
        evidence.append(
            ExternalEvidence(
                source_name=str(source_name),
                url=url,
                publication_date=(
                    str(publication_date)
                    if publication_date not in (None, "")
                    else None
                ),
                retrieved_information=information.strip(),
                retrieval_timestamp=retrieval_timestamp,
                evidence_type="reported_claim",
            )
        )
    return evidence


def should_search_external(
    agent: str,
    query: str,
    evidence: list[RetrievedEvidence],
    *,
    refinement_count: int,
    evidence_gaps: list[str],
    attempted: bool,
) -> bool:
    """Search externally only for explicit recency, missing, or coverage needs."""
    if attempted or agent not in {"competitor_intelligence", "market_trends"}:
        return False
    normalized_query = query.casefold()
    if any(cue in normalized_query for cue in _EXTERNAL_REQUEST_CUES):
        return True
    if not evidence:
        return True
    if refinement_count:
        return any(
            cue in gap.casefold()
            for gap in evidence_gaps
            for cue in _RETRIEVAL_GAP_CUES
        )
    return False


def _tools_for_specialist(agent: str, query: str) -> list[str]:
    normalized_query = query.casefold()
    if agent == "competitor_intelligence":
        tools = ["search_competitor_information"]
        if any(cue in normalized_query for cue in _FUNDING_CUES):
            tools.append("search_funding_and_acquisitions")
        if any(cue in normalized_query for cue in _PRODUCT_CUES):
            tools.append("search_product_updates")
        return tools
    tools = ["search_market_trends"]
    if any(cue in normalized_query for cue in _REGULATORY_CUES):
        tools.append("search_regulatory_updates")
    if any(cue in normalized_query for cue in _FUNDING_CUES):
        tools.append("search_funding_and_acquisitions")
    return tools


async def _run_specialist_tools(
    agent: str,
    query: str,
) -> tuple[list[RetrievedEvidence], list[str], list[str]]:
    tool_names = _tools_for_specialist(agent, query)
    retrieved: list[ExternalEvidence] = []
    errors: list[str] = []
    async with Client(_MCP_SERVER) as client:
        available_tools = {tool.name for tool in (await client.list_tools()).tools}
        for tool_name in tool_names:
            if tool_name not in available_tools:
                errors.append(f"Configured MCP tool {tool_name} is unavailable.")
                continue
            result = await client.call_tool(
                tool_name,
                {"query": query, "max_results": 5},
            )
            if result.is_error or result.structured_content is None:
                errors.append(f"MCP tool {tool_name} failed to return evidence.")
                continue
            response = MCPToolResult.model_validate(result.structured_content)
            if response.error:
                errors.append(response.error)
            retrieved.extend(response.evidence)

        source_urls = list(
            dict.fromkeys(item.url for item in retrieved)
        )[:5]
        if source_urls and "fetch_source_details" in available_tools:
            result = await client.call_tool(
                "fetch_source_details",
                {"urls": source_urls},
            )
            if result.is_error or result.structured_content is None:
                errors.append("MCP source-detail retrieval failed.")
            else:
                response = MCPToolResult.model_validate(result.structured_content)
                if response.error:
                    errors.append(response.error)
                detailed_by_url = {
                    item.url: item for item in response.evidence
                }
                retrieved = [
                    (
                        detailed_by_url[item.url].model_copy(
                            update={
                                "source_name": (
                                    detailed_by_url[item.url].source_name
                                    if detailed_by_url[item.url].source_name
                                    != urlparse(item.url).netloc
                                    else item.source_name
                                ),
                                "publication_date": (
                                    detailed_by_url[item.url].publication_date
                                    or item.publication_date
                                ),
                            }
                        )
                        if item.url in detailed_by_url
                        else item
                    )
                    for item in retrieved
                ]

    evidence = [
        RetrievedEvidence(
            text=item.retrieved_information,
            source=item.source_name,
            metadata={
                "evidence_origin": "external",
                "evidence_type": item.evidence_type,
                "publication_date": item.publication_date,
                "retrieval_timestamp": item.retrieval_timestamp.isoformat(),
                "source_url": item.url,
            },
            source_references=[item.url],
            retrieval_methods=["mcp"],
        )
        for item in retrieved
    ]
    return evidence, tool_names + (["fetch_source_details"] if source_urls else []), errors


def retrieve_external_evidence(
    agent: str,
    query: str,
) -> tuple[list[RetrievedEvidence], list[str], list[str]]:
    """Call the specialist MCP tools from the synchronous LangGraph workflow."""
    try:
        return asyncio.run(_run_specialist_tools(agent, query))
    except Exception as error:
        logger.warning(
            "Specialist MCP invocation failed agent=%s error_type=%s.",
            agent,
            type(error).__name__,
        )
        return [], _tools_for_specialist(agent, query), [
            "External web research could not be completed because the MCP "
            "service was unavailable."
        ]
