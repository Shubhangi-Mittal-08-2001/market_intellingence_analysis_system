"""Table Processing Service Module
Handles table summarization and node creation from extracted tables.

This module provides:
- Table summarization interface
- Node creation interface for table summaries
"""
import logging
from typing import List, Dict, Any

from llama_index.core.schema import TextNode
from app.config.llm import initialize_azure_openai_client
from app.config.settings import llm_deployment
from app.observability.tracing import observation

logger = logging.getLogger(__name__)

_TRACE_TABLE_PREVIEW_CHARACTERS = 1200
_TRACE_SUMMARY_PREVIEW_CHARACTERS = 700

client = initialize_azure_openai_client()

def summarize_table(table_md: str) -> str:
    """
    Summarize a markdown table into a natural language description.
    
    Args:
        llm: The language model instance
        table_md: Markdown table string
        
    Returns:
        Single-sentence summary of the table
    """
    logger.debug("Requesting summary for Markdown table (%d characters).", len(table_md))
    # Use a more neutral, structured prompt to avoid content filter triggers
    prompt = (
        "Summarize the following Markdown table in one concise sentence for "
        "search indexing. Use only labels and relationships explicit in the "
        "table. Preserve exact figures, units, dates, segment names, and "
        "qualifiers. Do not calculate, rank, infer causation, or add context. "
        "If the table is ambiguous, describe its columns without interpreting "
        "the values. The original table remains the source of truth.\n\n"
        f"Table:\n{table_md}\n\n"
        "Summary:"
    )
    try:
        with observation(
            "llm.table_summary",
            input={
                "table_characters": len(table_md),
                "table_preview": table_md[:_TRACE_TABLE_PREVIEW_CHARACTERS],
            },
            metadata={
                "deployment": llm_deployment,
                "response_format": "single_sentence",
            },
            as_type="generation",
            model=llm_deployment,
        ) as span:
            response = client.chat.completions.create(
                model=llm_deployment,
                messages=[{"role": "user", "content": prompt}],
            )
            summary = response.choices[0].message.content
            if summary:
                summary = summary.strip()
            if span is not None:
                span.update(
                    output={
                        "summary_characters": len(summary or ""),
                        "summary": (summary or "")[:_TRACE_SUMMARY_PREVIEW_CHARACTERS],
                    }
                )
        if not summary:
            raise RuntimeError("The language model returned an empty table summary.")
        logger.debug("Generated table summary (%d characters).", len(summary))
        return summary
    except Exception as e:
        error_msg = str(e)
        if "content_filter" in error_msg or "content management policy" in error_msg:
            logger.warning(
                "Table summary was blocked by content filtering; deriving a summary from its headers."
            )
            lines = table_md.strip().split('\n')
            if len(lines) > 1:
                headers = [
                    cell.strip()
                    for cell in lines[0].strip().strip("|").split("|")
                    if cell.strip()
                ]
                summary = f"Table containing data with columns: {', '.join(headers)}"
            else:
                summary = "Table with structured data"
            return summary
        raise

def build_nodes_from_tables(
    source_name: str, 
    table_markdowns: List[str], 
    additional_metadata: Dict[str, Any] = None
) -> List[TextNode]:
    """
    Build TextNode objects from table markdowns with summaries.
    
    Args:
        source_name: Name of the source document
        table_markdowns: List of markdown table strings
        llm: Language model instance for summarization
        additional_metadata: Optional additional metadata to include
        
    Returns:
        List of TextNode objects with table summaries
    """
    logger.debug("Creating summary nodes for %d extracted table(s).", len(table_markdowns))
    nodes: List[TextNode] = []
    base_metadata = additional_metadata or {}
    
    for idx, tbl in enumerate(table_markdowns, 1):
        logger.debug("Summarizing table %d of %d.", idx, len(table_markdowns))
        summary = summarize_table(tbl)
        node = TextNode(
            text=f"Table Summary:\n{summary}\n\nOriginal Table:\n{tbl}",
            metadata={
                **base_metadata,
                "source": source_name,
                "content_type": "table_summary",
                "table_index": base_metadata.get("table_index", idx - 1),
            },
        )
        nodes.append(node)
    
    logger.debug("Created %d table-summary node(s).", len(nodes))
    return nodes
