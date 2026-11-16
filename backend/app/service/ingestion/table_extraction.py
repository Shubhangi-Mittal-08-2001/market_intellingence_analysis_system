"""Table Extraction Service Module
Handles table extraction operations from markdown text.

This module provides:
- Markdown table extraction interface
"""
import logging
from typing import List, Tuple
import re

logger = logging.getLogger(__name__)


def find_markdown_tables(md_text: str) -> List[Tuple[int, int, str]]:
    """
    Extract markdown table blocks from text.

    Returns a list of tuples: (start_index, end_index, table_string)
    
    Args:
        md_text: Markdown text to search for tables
        
    Returns:
        List of tuples containing (start_char_index, end_char_index, table_markdown)
    """
    logger.debug("Searching parsed document for Markdown tables.")
    logger.debug("Scanning %d characters for Markdown table delimiters.", len(md_text))
    lines = md_text.splitlines()
    tables: List[Tuple[int, int, str]] = []

    i = 0
    while i < len(lines):
        # find a line that looks like a header row starting with |
        if lines[i].strip().startswith("|") and "|" in lines[i].strip()[1:]:
            header_idx = i
            # next line should be a separator like |---|---|
            if i + 1 < len(lines):
                sep = lines[i + 1].strip()
                if sep.startswith("|") and re.fullmatch(r"\|[\-:\s\|]+\|", sep):
                    # collect following rows that also start with |
                    j = i + 2
                    while j < len(lines) and lines[j].strip().startswith("|"):
                        j += 1
                    # capture table block
                    table_block = "\n".join(lines[header_idx:j]).strip()
                    start_char = len("\n".join(lines[:header_idx])) + (1 if header_idx > 0 else 0)
                    end_char = start_char + len(table_block)
                    tables.append((start_char, end_char, table_block))
                    logger.debug(
                        "Found Markdown table on lines %d-%d (%d characters).",
                        header_idx + 1,
                        j,
                        len(table_block),
                    )
                    i = j
                    continue
        i += 1

    logger.debug("Extracted %d Markdown table(s) from parsed document.", len(tables))
    return tables


def remove_markdown_tables(
    md_text: str,
    tables: List[Tuple[int, int, str]],
) -> str:
    """Remove extracted table blocks so they are indexed only as summaries."""
    cleaned_text = md_text
    for _, _, table_markdown in tables:
        table_lines = [line.strip() for line in table_markdown.splitlines()]
        if not table_lines:
            raise ValueError("An extracted Markdown table has no content.")

        pattern = r"[ \t]*" + r"[ \t]*(?:\r\n|\r|\n)[ \t]*".join(
            re.escape(line) for line in table_lines
        ) + r"[ \t]*"
        cleaned_text, replacements = re.subn(
            pattern,
            "\n\n",
            cleaned_text,
            count=1,
        )
        if replacements != 1:
            raise ValueError("Could not remove an extracted Markdown table.")

    return cleaned_text
