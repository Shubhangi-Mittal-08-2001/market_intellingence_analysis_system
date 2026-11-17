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
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from llama_parse import LlamaParse
from sqlalchemy import bindparam, text

from app.config.settings import (
    api_key,
    api_version,
    embedding_deployment,
    endpoint,
)
from app.config.vector_store import (
    create_vector_store,
    embedding_batch_size,
    embedding_dimension,
)
from app.service.ingestion.captioning import generate_caption
from app.service.ingestion.image_extraction import extract_images_from_document
from app.service.ingestion.recursive_character_chunking import (
    RecursiveCharacterChunker,
)
from app.service.ingestion.table_extraction import (
    find_markdown_tables,
    remove_markdown_tables,
)
from app.service.ingestion.table_processing import build_nodes_from_tables
from app.observability.tracing import observation

logger = logging.getLogger(__name__)

_embed_model: Optional[AzureOpenAIEmbedding] = None
_recursive_character_chunker: Optional[RecursiveCharacterChunker] = None


def initialize_services() -> None:
    """Initialize the embedding model and text chunker once per process."""
    global _embed_model, _recursive_character_chunker

    if _embed_model is not None and _recursive_character_chunker is not None:
        return
    if not embedding_deployment:
        raise EnvironmentError(
            "Missing AZURE_OPENAI_EMBEDDING_DEPLOYMENT for document embeddings."
        )

    _embed_model = AzureOpenAIEmbedding(
        model=embedding_deployment,
        deployment_name=embedding_deployment,
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
    )
    _recursive_character_chunker = RecursiveCharacterChunker()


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
    if _recursive_character_chunker is None:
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
        input={"filename": source_name, "file_type": metadata["file_type"]},
        metadata={"file_type": metadata["file_type"]},
    ) as span:
        parsed_pages = load_documents(file_path)
        if span is not None:
            span.update(output={"pages": len(parsed_pages)})
    all_nodes: List[BaseNode] = []
    table_index = 0

    with observation(
        "ingestion.chunk_and_extract_tables",
        input={"filename": source_name, "pages": len(parsed_pages)},
    ) as span:
        for page_number, page_text in parsed_pages:
            page_metadata = {**metadata, "page_number": page_number}
            markdown_tables = find_markdown_tables(page_text)
            text_without_tables = remove_markdown_tables(page_text, markdown_tables)

            if text_without_tables.strip():
                all_nodes.extend(
                    _recursive_character_chunker.process(
                        text=text_without_tables,
                        metadata=page_metadata,
                    )
                )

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
        if span is not None:
            span.update(output={"chunks_and_tables": len(all_nodes), "tables": table_index})

    image_captions_generated = 0
    with observation(
        "ingestion.extract_and_caption_images",
        input={"filename": source_name, "file_type": metadata["file_type"]},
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
            span.update(output={"images": image_captions_generated})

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
        "chunks_created": len(all_nodes),
        "content_types": content_types,
        "image_captions_generated": image_captions_generated,
        "embeddings_generated": embeddings_generated,
        "size_bytes": os.path.getsize(file_path),
    }
