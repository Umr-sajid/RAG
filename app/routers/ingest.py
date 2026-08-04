"""Router for Document Ingestion pipeline."""

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import verify_api_key
from app.database import get_db, get_redis
from app.models import App, Chunk, Document
from app.schemas import IngestRequest, IngestResponse
from app.services.caching import invalidate_app_cache
from app.services.chunking import structure_aware_chunk
from app.services.embedding import embed_texts
from app.utils import hash_content

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["Ingestion Pipeline"])


@router.post("/{app_id}", response_model=IngestResponse, status_code=status.HTTP_200_OK)
async def ingest_document(
    request: IngestRequest,
    app: App = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Ingest document text into tenant RAG index.

    1. Deduplicate by content hash per app_id.
    2. Execute structure-aware chunking with parent-child relationships.
    3. Generate embeddings via external API.
    4. Store Document and Chunks (with DB trigger filling tsvector for BM25).
    5. Invalidate tenant query cache.
    """
    text_content = request.text or ""
    if not text_content and request.source_uri:
        text_content = f"Source URI reference: {request.source_uri}"

    c_hash = hash_content(text_content)

    # 1. Content Hash Deduplication per app_id
    stmt = select(Document).where(
        Document.app_id == app.id, Document.content_hash == c_hash
    )
    existing_doc = (await db.execute(stmt)).scalar_one_or_none()

    if existing_doc:
        logger.info("Document ingest skipped (dedup hit): app_id=%s, hash=%s", app.id, c_hash)
        return IngestResponse(
            document_id=existing_doc.id,
            chunks_created=0,
            skipped=True,
            message="Content unchanged (deduplication hash match). Skipping re-indexing.",
        )

    # 2. Create Document record
    document = Document(
        app_id=app.id,
        source_uri=request.source_uri,
        content_hash=c_hash,
        metadata_=request.metadata,
    )
    db.add(document)
    await db.flush()  # get document.id

    # 3. Structure-aware chunking
    chunk_dicts = structure_aware_chunk(
        text=text_content,
        chunk_size=app.chunk_size or 400,
        overlap_pct=app.overlap_pct or 0.15,
    )

    if not chunk_dicts:
        await db.commit()
        return IngestResponse(
            document_id=document.id,
            chunks_created=0,
            skipped=False,
            message="Document ingested but contained no chunkable text.",
        )

    # 4. Generate embeddings via external API
    contents_to_embed = [c["content"] for c in chunk_dicts]
    embeddings = await embed_texts(contents_to_embed)

    # 5. Build Chunk ORM models with Parent-Child relationships
    # Group chunks by parent_content to reuse parent chunk UUID
    parent_map: dict[str, Chunk] = {}
    chunk_models: list[Chunk] = []

    for idx, c_dict in enumerate(chunk_dicts):
        parent_text = c_dict["parent_content"]
        parent_chunk_id: UUID | None = None

        # If this chunk's content matches parent_text, it is a primary section chunk
        if parent_text:
            if parent_text in parent_map:
                parent_chunk_id = parent_map[parent_text].id

        chunk_model = Chunk(
            document_id=document.id,
            app_id=app.id,
            parent_chunk_id=parent_chunk_id,
            chunk_index=c_dict["chunk_index"],
            content=c_dict["content"],
            token_count=c_dict["token_count"],
            embedding=embeddings[idx],
        )

        db.add(chunk_model)
        await db.flush()

        if parent_text and parent_text not in parent_map:
            parent_map[parent_text] = chunk_model

        chunk_models.append(chunk_model)

    await db.commit()

    # Invalidate cached queries for tenant
    await invalidate_app_cache(redis, str(app.id))

    return IngestResponse(
        document_id=document.id,
        chunks_created=len(chunk_models),
        skipped=False,
        message=f"Successfully ingested document and created {len(chunk_models)} chunks.",
    )
