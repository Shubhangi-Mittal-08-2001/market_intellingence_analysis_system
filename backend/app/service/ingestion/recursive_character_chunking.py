"""Recursive character chunking utilities for text content."""
import logging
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
        
        # RecursiveCharacterTextSplitter returns strings; wrap each chunk in a
        # TextNode so this method honors its return type and downstream metadata
        # handling.
        text_chunks = self.text_splitter.split_text(text)
        logger.debug("Split text into %d chunks", len(text_chunks))
        base_metadata = {**(metadata or {}), "content_type": "text"}
        chunks = [TextNode(text=chunk, metadata=base_metadata.copy()) for chunk in text_chunks]
        
        page_number = (metadata or {}).get("page_number", "unknown")
        logger.info(
            "Created %d recursive-character chunk(s) for page %s.",
            len(chunks),
            page_number,
        )
        return chunks
