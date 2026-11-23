"""Semantic chunking utilities for document text."""

import logging
import re
from typing import Any, Dict, List

from llama_index.core import Document
from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core.schema import TextNode

from app.config.embeddings import EmbeddingModel
logger = logging.getLogger(__name__)


class SemanticChunker:
    """Group related sentences by embedding similarity and retain document context."""

    def __init__(self, embed_model: EmbeddingModel):
        self.parser = SemanticSplitterNodeParser(
            buffer_size=1,
            breakpoint_percentile_threshold=95,
            embed_model=embed_model,
        )

    @staticmethod
    def _split_markdown_sections(text: str) -> List[tuple[str | None, str]]:
        """Split on Markdown headings outside code fences, retaining heading paths."""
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
                    fence_character, fence_length = marker[0], len(marker)
                elif marker[0] == fence_character and len(marker) >= fence_length:
                    fence_character = None
                current_lines.append(line)
                continue
            if fence_character is not None:
                current_lines.append(line)
                continue

            match = re.match(r"^(#{1,6})[ \t]+(.+?)[ \t]*$", line.rstrip("\r\n"))
            if not match:
                current_lines.append(line)
                continue
            section_text = "".join(current_lines)
            if section_text.strip():
                sections.append((current_path, section_text))
            current_lines = []
            level = len(match.group(1))
            heading_stack = [item for item in heading_stack if item[0] < level]
            heading_stack.append((level, match.group(2).rstrip("#").strip()))
            current_path = " > ".join(title for _, title in heading_stack)

        section_text = "".join(current_lines)
        if section_text.strip():
            sections.append((current_path, section_text))
        return sections

    def process(self, text: str, metadata: Dict[str, Any] | None = None) -> List[TextNode]:
        """Return semantically grouped text nodes with source metadata."""
        if not text or not text.strip():
            logger.warning("Empty text provided for semantic chunking.")
            return []

        base_metadata = {**(metadata or {}), "content_type": "text"}

        # Experiment: pass the full input through the semantic parser in one call.
        # This avoids splitting text into heading sections before semantic chunking.
        document = Document(text=text, metadata=metadata or {})
        semantic_nodes = self.parser.get_nodes_from_documents([document])
        chunks = [
            TextNode(
                text=node.get_content().strip(),
                metadata={**base_metadata, **node.metadata},
            )
            for node in semantic_nodes
            if node.get_content().strip()
        ]

        # Previous heading-section behavior, retained here for easy rollback:
        # chunks: List[TextNode] = []
        # for section_path, section_text in self._split_markdown_sections(text):
        #     document = Document(text=section_text, metadata=base_metadata.copy())
        #     semantic_nodes = self.parser.get_nodes_from_documents([document])
        #     for semantic_node in semantic_nodes:
        #         content = semantic_node.get_content().strip()
        #         if not content:
        #             continue
        #         node_metadata = {**base_metadata, **semantic_node.metadata}
        #         excluded_keys: List[str] = []
        #         if section_path:
        #             node_metadata["section_path"] = section_path
        #             excluded_keys.append("section_path")
        #             content = f"{section_path}\n\n{content}"
        #         chunks.append(TextNode(
        #             text=content,
        #             metadata=node_metadata,
        #             excluded_embed_metadata_keys=excluded_keys,
        #         ))

        logger.info(
            "Created %d semantic chunk(s) for page %s.",
            len(chunks),
            base_metadata.get("page_number", "unknown"),
        )
        return chunks
