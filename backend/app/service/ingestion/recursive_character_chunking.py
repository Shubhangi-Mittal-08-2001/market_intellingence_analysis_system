"""Recursive character chunking utilities for text content."""
import logging
import re
from typing import List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_index.core.schema import TextNode
from app.config.settings import chunk_size, chunk_overlap, chunk_separators

logger = logging.getLogger(__name__)


class RecursiveCharacterChunker:
    """Split text into recursively sized character chunks."""
    
    def __init__(self):
        """
        Initialize the recursive character splitter.
        """
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Try the configured boundary first, then progressively smaller
            # boundaries so oversized paragraphs can still be split safely.
            separators=list(dict.fromkeys([*chunk_separators, "\n", " ", ""]))
        )
        logger.debug("Semantic chunker initialized.")

    @staticmethod
    def _split_markdown_sections(text: str) -> List[tuple[str | None, str]]:
        """Split Markdown at headings and retain each section's heading path."""
        sections: List[tuple[str | None, str]] = []
        heading_stack: List[tuple[int, str]] = []
        current_path: str | None = None
        current_lines: List[str] = []
        fence_character: str | None = None
        fence_length = 0

        for line in text.splitlines(keepends=True):
            fence_match = re.match(r"^[ \t]*(`{3,}|~{3,})", line)
            if fence_match:
                marker = fence_match.group(1)
                if fence_character is None:
                    fence_character = marker[0]
                    fence_length = len(marker)
                elif marker[0] == fence_character and len(marker) >= fence_length:
                    fence_character = None
                current_lines.append(line)
                continue
            if fence_character is not None:
                current_lines.append(line)
                continue

            heading_match = re.match(
                r"^(#{1,6})[ \t]+(.+?)[ \t]*$",
                line.rstrip("\r\n"),
            )
            if not heading_match:
                current_lines.append(line)
                continue

            section_text = "".join(current_lines)
            if section_text.strip():
                sections.append((current_path, section_text))
            current_lines = []

            level = len(heading_match.group(1))
            title = heading_match.group(2).rstrip("#").strip()
            heading_stack = [
                heading for heading in heading_stack if heading[0] < level
            ]
            heading_stack.append((level, title))
            current_path = " > ".join(heading for _, heading in heading_stack)

        section_text = "".join(current_lines)
        if section_text.strip():
            sections.append((current_path, section_text))
        return sections

    @staticmethod
    def _remove_adjacent_duplicate_paragraphs(text: str) -> tuple[str, int]:
        """Remove immediately repeated paragraphs while preserving the first."""
        paragraphs = re.split(r"(?:\r?\n)[ \t]*(?:\r?\n)+", text)
        kept_paragraphs: List[str] = []
        previous_normalized: str | None = None
        removed_count = 0

        for paragraph in paragraphs:
            normalized = " ".join(paragraph.split())
            if not normalized:
                continue
            if normalized == previous_normalized:
                removed_count += 1
                continue
            kept_paragraphs.append(paragraph.strip())
            previous_normalized = normalized

        return "\n\n".join(kept_paragraphs), removed_count
    
    def process(self, text: str, metadata: Dict[str, Any] = None) -> List[TextNode]:
        """
        Process text into recursively split character nodes.
        
        Args:
            text: Raw text content to process
            metadata: Additional metadata to attach to nodes
            
        Returns:
            List of TextNode objects with recursively split text chunks
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for recursive character chunking.")
            return []
        
        logger.debug("Chunking %d characters of document text.", len(text))
        base_metadata = {**(metadata or {}), "content_type": "text"}
        chunks: List[TextNode] = []

        for section_path, section_text in self._split_markdown_sections(text):
            section_text, duplicates_removed = (
                self._remove_adjacent_duplicate_paragraphs(section_text)
            )
            if duplicates_removed:
                logger.debug(
                    "Removed %d adjacent duplicate paragraph(s) from section %s.",
                    duplicates_removed,
                    section_path or "(preamble)",
                )

            text_chunks = self.text_splitter.split_text(section_text)
            for chunk in text_chunks:
                chunk_metadata = base_metadata.copy()
                excluded_embed_metadata_keys = []
                chunk_text = chunk
                if section_path:
                    chunk_metadata["section_path"] = section_path
                    excluded_embed_metadata_keys.append("section_path")
                    chunk_text = f"{section_path}\n\n{chunk}"
                chunks.append(
                    TextNode(
                        text=chunk_text,
                        metadata=chunk_metadata,
                        excluded_embed_metadata_keys=excluded_embed_metadata_keys,
                    )
                )

        logger.debug("Split text into %d chunk(s).", len(chunks))
        
        page_number = (metadata or {}).get("page_number", "unknown")
        logger.info(
            "Created %d recursive-character chunk(s) for page %s.",
            len(chunks),
            page_number,
        )
        return chunks
