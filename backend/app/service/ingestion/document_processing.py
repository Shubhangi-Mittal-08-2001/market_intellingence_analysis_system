"""Document parsing, chunking, multimodal enrichment, and embedding generation."""

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import (
    BaseNode,
    MetadataMode,
    NodeRelationship,
    ObjectType,
    RelatedNodeInfo,
    TextNode,
)
from llama_parse import LlamaParse
from sqlalchemy import bindparam, text

from app.config.embeddings import (
    EmbeddingModel,
    embedding_batch_size,
    embedding_dimension,
    get_embedding_model,
)
from app.config.vector_store import create_vector_store
from app.service.ingestion.captioning import generate_caption
from app.service.ingestion.image_extraction import extract_images_from_document
from app.service.ingestion.semantic_chunking import SemanticChunker
from app.service.ingestion.table_extraction import (
    find_markdown_tables,
    remove_markdown_tables,
)
from app.service.ingestion.table_processing import build_nodes_from_tables
from app.observability.tracing import observation

logger = logging.getLogger(__name__)

_TRACE_PREVIEW_CHARACTERS = 500
_TRACE_PREVIEW_ITEMS = 3


def _trace_preview(text: str, limit: int = _TRACE_PREVIEW_CHARACTERS) -> str:
    """Return a compact preview for traces without recording full documents."""
    normalized = " ".join((text or "").split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit].rstrip()}…"

_embed_model: Optional[EmbeddingModel] = None
_semantic_chunker: Optional[SemanticChunker] = None


def initialize_services() -> None:
    """Initialize the embedding model and text chunker once per process."""
    global _embed_model, _semantic_chunker

    if _embed_model is not None and _semantic_chunker is not None:
        return
    _embed_model = get_embedding_model()
    _semantic_chunker = SemanticChunker(_embed_model)


def load_documents(file_path: str) -> List[Tuple[int, str]]:
    """Parse a supported document and return its Markdown grouped by page."""
    llama_parse_api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not llama_parse_api_key:
        raise EnvironmentError("Missing LLAMA_CLOUD_API_KEY for document parsing.")

    parser = LlamaParse(
        api_key=llama_parse_api_key,
        result_type="markdown",
        split_by_page=True,
        verbose=True,
    )
    documents = parser.load_data(file_path)
    if not documents:
        raise ValueError(f"No content returned while parsing {Path(file_path).name}.")

    pages = [
        (page_number, document.text)
        for page_number, document in enumerate(documents, start=1)
        if getattr(document, "text", "").strip()
    ]
    if not pages:
        raise ValueError(f"Parsed document is empty: {Path(file_path).name}.")
    return pages


def _generate_embeddings(nodes: List[BaseNode]) -> int:
    """Generate embeddings in configured batches and attach them to their nodes."""
    if not nodes:
        return 0

    if _embed_model is None:
        raise RuntimeError("Embedding services have not been initialized.")

    node_texts = [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes]
    for batch_start in range(0, len(nodes), embedding_batch_size):
        batch_end = batch_start + embedding_batch_size
        batch_embeddings = _embed_model.get_text_embedding_batch(
            node_texts[batch_start:batch_end]
        )
        expected_batch_size = len(nodes[batch_start:batch_end])
        if len(batch_embeddings) != expected_batch_size:
            raise RuntimeError(
                "Embedding service returned a different number of vectors than inputs."
            )

        for node, embedding in zip(
            nodes[batch_start:batch_end], batch_embeddings
        ):
            if len(embedding) != embedding_dimension:
                raise ValueError(
                    "Embedding dimension does not match configured "
                    f"EMBEDDING_DIMENSION ({embedding_dimension})."
                )
            node.embedding = embedding

    return len(nodes)


def _link_nodes_to_document(
    nodes: List[BaseNode],
    document_id: str,
    user_id: str,
) -> None:
    """Attach document and owner metadata to every persisted node."""
    for node in nodes:
        node.metadata["document_id"] = document_id
        node.metadata["user_id"] = user_id
        node.excluded_embed_metadata_keys = list(
            dict.fromkeys(
                [
                    *node.excluded_embed_metadata_keys,
                    "document_id",
                    "user_id",
                ]
            )
        )
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
            node_id=document_id,
            node_type=ObjectType.DOCUMENT,
        )


def deactivate_document_nodes(document_ids: List[str]) -> int:
    """Archive indexed nodes linked to historical document IDs without deleting them."""
    document_ids = list(dict.fromkeys(document_ids))
    if not document_ids:
        return 0

    vector_store = create_vector_store()
    table = vector_store._table_class.__table__
    preparer = vector_store.client.dialect.identifier_preparer
    table_name = ".".join(
        preparer.quote(identifier)
        for identifier in (table.schema or "public", table.name)
    )
    statement = text(
        f"""
        UPDATE {table_name}
        SET active_status = FALSE, updated_at = CURRENT_TIMESTAMP
        WHERE active_status IS TRUE
          AND metadata_ ->> 'ref_doc_id' IN :document_ids
        """
    ).bindparams(bindparam("document_ids", expanding=True))
    with vector_store.client.begin() as connection:
        result = connection.execute(
            statement, {"document_ids": document_ids}
        )
    return result.rowcount or 0


def process_document(
    file_path: str,
    original_filename: Optional[str] = None,
    document_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse, chunk, enrich, embed, and persist a document's nodes."""
    initialize_services()
    if _semantic_chunker is None:
        raise RuntimeError("Document processing services were not initialized.")

    source_name = original_filename or Path(file_path).name
    source_document_id = document_id or str(uuid4())
    source_user_id = user_id or "anonymous"
    metadata = {
        "source": source_name,
        "file_type": Path(source_name).suffix.lower(),
    }

    logger.info("Parsing uploaded document: %s", source_name)
    with observation(
        "ingestion.parse",
        input={
            "filename": source_name,
            "document_id": source_document_id,
            "file_type": metadata["file_type"],
        },
        metadata={
            "filename": source_name,
            "document_id": source_document_id,
            "file_type": metadata["file_type"],
        },
    ) as span:
        parsed_pages = load_documents(file_path)
        if span is not None:
            span.update(
                output={
                    "pages": len(parsed_pages),
                    "total_text_characters": sum(
                        len(page_text) for _, page_text in parsed_pages
                    ),
                    "page_previews": [
                        {
                            "page_number": page_number,
                            "characters": len(page_text),
                            "preview": _trace_preview(page_text),
                        }
                        for page_number, page_text in parsed_pages[
                            :_TRACE_PREVIEW_ITEMS
                        ]
                    ],
                }
            )
    all_nodes: List[BaseNode] = []
    table_index = 0

    with observation(
        "ingestion.chunk_and_extract_tables",
        input={
            "filename": source_name,
            "file_type": metadata["file_type"],
            "pages": len(parsed_pages),
            "page_previews": [
                {
                    "page_number": page_number,
                    "preview": _trace_preview(page_text, 250),
                }
                for page_number, page_text in parsed_pages[:_TRACE_PREVIEW_ITEMS]
            ],
        },
    ) as span:
        text_parts: List[str] = []
        for page_number, page_text in parsed_pages:
            page_metadata = {**metadata, "page_number": page_number}
            markdown_tables = find_markdown_tables(page_text)
            text_without_tables = remove_markdown_tables(page_text, markdown_tables)

            if text_without_tables.strip():
                text_parts.append(text_without_tables)

            for _, _, table_markdown in markdown_tables:
                all_nodes.extend(
                    build_nodes_from_tables(
                        source_name=source_name,
                        table_markdowns=[table_markdown],
                        additional_metadata={
                            **page_metadata,
                            "table_index": table_index,
                        },
                    )
                )
                table_index += 1

        # Experiment: semantic chunking receives the text from all pages at once.
        # Text chunks therefore no longer have a reliable single page_number.
        if text_parts:
            all_nodes.extend(
                _semantic_chunker.process(
                    text="\n\n".join(text_parts),
                    metadata=metadata,
                )
            )

        # Previous page-wise text chunking, retained for easy rollback:
        # for page_number, page_text in parsed_pages:
        #     page_metadata = {**metadata, "page_number": page_number}
        #     markdown_tables = find_markdown_tables(page_text)
        #     text_without_tables = remove_markdown_tables(page_text, markdown_tables)
        #     if text_without_tables.strip():
        #         all_nodes.extend(
        #             _semantic_chunker.process(
        #                 text=text_without_tables,
        #                 metadata=page_metadata,
        #             )
        #         )
        if span is not None:
            span.update(
                output={
                    "chunks_and_tables": len(all_nodes),
                    "tables": table_index,
                    "chunk_previews": [
                        {
                            "content_type": node.metadata.get(
                                "content_type", "text"
                            ),
                            "page_number": node.metadata.get("page_number"),
                            "table_index": node.metadata.get("table_index"),
                            "preview": _trace_preview(node.text),
                        }
                        for node in all_nodes[:_TRACE_PREVIEW_ITEMS]
                    ],
                }
            )

    image_captions_generated = 0
    with observation(
        "ingestion.extract_and_caption_images",
        input={"file_type": metadata["file_type"]},
    ) as span:
        with tempfile.TemporaryDirectory() as image_directory:
            images = extract_images_from_document(file_path, image_directory)
            for image in images:
                caption = generate_caption(image["path"])
                caption_metadata = {
                    **metadata,
                    "content_type": "image_caption",
                    "image_index": image.get("image_index"),
                }
                if image.get("page") is not None:
                    caption_metadata["page"] = image["page"]
                    caption_metadata["page_number"] = image["page"] + 1
                all_nodes.append(TextNode(text=caption, metadata=caption_metadata))
                image_captions_generated += 1
        if span is not None:
            span.update(
                output={
                    "images": image_captions_generated,
                    "caption_previews": [
                        {
                            "image_index": node.metadata.get("image_index"),
                            "page_number": node.metadata.get("page_number"),
                            "caption": _trace_preview(node.text),
                        }
                        for node in all_nodes
                        if node.metadata.get("content_type") == "image_caption"
                    ][:_TRACE_PREVIEW_ITEMS],
                }
            )

    if not all_nodes:
        raise ValueError(
            f"No indexable text, tables, or image captions found in {source_name}."
        )

    _link_nodes_to_document(all_nodes, source_document_id, source_user_id)

    content_types: Dict[str, int] = {}
    for node in all_nodes:
        content_type = node.metadata.get("content_type", "unknown")
        content_types[content_type] = content_types.get(content_type, 0) + 1

    with observation(
        "ingestion.generate_embeddings",
        input={"node_count": len(all_nodes)},
        metadata={"node_count": len(all_nodes)},
    ) as span:
        embeddings_generated = _generate_embeddings(all_nodes)
        if span is not None:
            span.update(output={"embeddings_generated": embeddings_generated})

    with observation(
        "ingestion.persist_vectors",
        input={"node_count": len(all_nodes)},
        metadata={"node_count": len(all_nodes)},
    ) as span:
        if all_nodes:
            vector_store = create_vector_store()
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            index = VectorStoreIndex(
                nodes=[],
                storage_context=storage_context,
                embed_model=_embed_model,
            )
            index.insert_nodes(all_nodes)
        if span is not None:
            span.update(output={"nodes_persisted": len(all_nodes)})

    logger.info(
        "Processed and saved %d node(s) for %s",
        len(all_nodes),
        source_name,
    )

    return {
        "filename": source_name,
        "pages_processed": len(parsed_pages),
        "tables_processed": table_index,
        "chunks_created": len(all_nodes),
        "content_types": content_types,
        "image_captions_generated": image_captions_generated,
        "embeddings_generated": embeddings_generated,
        "size_bytes": os.path.getsize(file_path),
        "page_previews": [
            {
                "page_number": page_number,
                "characters": len(page_text),
                "preview": _trace_preview(page_text),
            }
            for page_number, page_text in parsed_pages[:_TRACE_PREVIEW_ITEMS]
        ],
        "chunk_previews": [
            {
                "content_type": node.metadata.get("content_type", "text"),
                "page_number": node.metadata.get("page_number"),
                "table_index": node.metadata.get("table_index"),
                "preview": _trace_preview(node.text),
            }
            for node in all_nodes[:_TRACE_PREVIEW_ITEMS]
        ],
        "image_caption_previews": [
            {
                "image_index": node.metadata.get("image_index"),
                "page_number": node.metadata.get("page_number"),
                "caption": _trace_preview(node.text),
            }
            for node in all_nodes
            if node.metadata.get("content_type") == "image_caption"
        ][:_TRACE_PREVIEW_ITEMS],
    }
