"""Shared document indexing pipeline (used by both text ingest and file upload)."""

import asyncio
import logging
from typing import Any, Optional
from uuid import UUID

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import App, Chunk, Document
from app.services.caching import invalidate_app_cache
from app.services.chunking import structure_aware_chunk
from app.services.embedding import embed_texts
from app.utils import hash_content

logger = logging.getLogger(__name__)


async def index_text(
    db: AsyncSession,
    redis: Redis,
    app: App,
    text: str,
    source_uri: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
    progress: Any = None,
    on_document: Any = None,
) -> dict:
    """Index raw text into the given app.

    Steps: hash-dedup per app -> create Document -> structure-aware chunking ->
    embeddings -> Chunk rows -> invalidate that app's query cache.

    `progress` is an optional reporter object with an async `set(**fields)`
    method used to publish chunking/embedding progress for background uploads.

    `on_document` is an optional async callback receiving the new Document's
    id right after it is flushed, so cancellable upload jobs can clean up
    their partial document when the user cancels mid-processing.
    """

    async def report(**fields: Any) -> None:
        if progress is not None:
            try:
                await progress.set(**fields)
            except Exception:  # noqa: BLE001
                pass

    # Capture the running loop HERE (async context). The chunking callback runs
    # inside asyncio.to_thread, where get_running_loop() raises "no running
    # event loop" — which silently dropped every chunking progress update and
    # froze uploads at ~10%.
    main_loop = asyncio.get_running_loop()

    def sync_report(**fields: Any) -> None:
        # Chunking runs in a worker thread (CPU-bound) and its progress callback
        # is synchronous, so bridge to the async reporter on the event loop.
        try:
            main_loop.call_soon_threadsafe(
                lambda: asyncio.create_task(report(**fields))
            )
        except Exception:  # noqa: BLE001
            pass

    metadata = metadata or {}
    c_hash = hash_content(text)

    stmt = select(Document).where(
        Document.app_id == app.id, Document.content_hash == c_hash
    )
    existing_doc = (await db.execute(stmt)).scalar_one_or_none()
    if existing_doc:
        logger.info("Ingest skipped (dedup hit): app_id=%s hash=%s", app.id, c_hash)
        return {
            "document_id": existing_doc.id,
            "chunks_created": 0,
            "skipped": True,
            "message": "Content unchanged (deduplication hash match). Skipping re-indexing.",
        }

    document = Document(
        app_id=app.id,
        source_uri=source_uri,
        content_hash=c_hash,
        metadata_=metadata,
    )
    db.add(document)
    await db.flush()
    if on_document is not None:
        try:
            await on_document(document.id)
        except Exception:  # noqa: BLE001 - bookkeeping must never break indexing
            pass

    await report(status="indexing", stage="chunking", message="Chunking document…", current=0, total=0, progress=10)

    def chunk_progress(done: int, total: int) -> None:
        pct = 10 + int(25 * done / max(total, 1))
        msg = f"Chunking… {done}/{total} sections" if total else "Chunking…"
        sync_report(stage="chunking", message=msg, current=done, total=total, progress=pct)

    # Chunking is CPU-heavy (tiktoken encoding on large texts) -> run off the loop.
    chunk_dicts = await asyncio.to_thread(
        structure_aware_chunk,
        text,
        app.chunk_size or 400,
        app.overlap_pct or 0.15,
        chunk_progress,
    )

    if not chunk_dicts:
        await db.commit()
        return {
            "document_id": document.id,
            "chunks_created": 0,
            "skipped": False,
            "message": "Document ingested but contained no chunkable text.",
        }

    n = len(chunk_dicts)
    await report(
        status="indexing",
        stage="embedding",
        message=f"Chunked into {n} chunks — embedding…",
        current=0,
        total=n,
        progress=35,
    )

    contents_to_embed = [c["content"] for c in chunk_dicts]

    async def embed_progress(done: int, total: int) -> None:
        pct = 35 + int(55 * done / max(total, 1))
        await report(
            status="indexing",
            stage="embedding",
            message=f"Embedding chunk {done}/{total}",
            current=done,
            total=total,
            progress=pct,
        )

    embeddings = await embed_texts(contents_to_embed, progress_cb=embed_progress, app=app, db=db)

    parent_map: dict[str, Chunk] = {}
    chunk_models: list[Chunk] = []
    for idx, c_dict in enumerate(chunk_dicts):
        parent_text = c_dict["parent_content"]
        parent_chunk_id: UUID | None = None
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

        if (idx + 1) % 5 == 0 or idx + 1 == n:
            await report(
                status="indexing",
                stage="saving",
                message=f"Saving chunk {idx + 1}/{n}",
                current=idx + 1,
                total=n,
                progress=90 + int(10 * (idx + 1) / n),
            )

    await db.commit()

    await invalidate_app_cache(redis, str(app.id))

    return {
        "document_id": document.id,
        "chunks_created": len(chunk_models),
        "skipped": False,
        "message": f"Successfully ingested document and created {len(chunk_models)} chunks.",
    }
