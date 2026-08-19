"""Router for per-app file upload (multi-file, async w/ progress), list, content, delete.

File management is a console-level operation (like app create/list/delete) and
does not require the tenant's runtime API key — that key protects the
query/ingest endpoints, not the management UI.
"""

import asyncio
import logging
from typing import List, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import async_session_factory, get_db, get_redis
from app.models import App, Chunk, Document
from app.schemas import (
    FileContentResponse,
    FileResponse,
    FileToggleRequest,
    UploadJob,
    UploadJobsResponse,
)
from app.services.caching import invalidate_app_cache
from app.services.fileparser import (
    MAX_FILE_BYTES,
    extract_text,
    file_extension,
    is_supported,
)
from app.services.indexing import index_text
from app.services.progress import ProgressReporter, get_progress_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/apps", tags=["Files"])

NOT_FOUND = "File not found in this app."


async def _get_app(app_id: UUID, db: AsyncSession) -> App:
    app = (
        await db.execute(select(App).where(App.id == app_id))
    ).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )
    return app


@router.post("/{app_id}/files", response_model=UploadJobsResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_files(
    app_id: UUID,
    files: List[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
):
    """Upload one or more PDF/DOCX/TXT files and index them into THIS app.

    Processing runs in the background; each file gets a job_id you can poll via
    ``GET /apps/{app_id}/files/jobs/{job_id}`` to report chunking/embedding progress.
    """
    await _get_app(app_id, db)  # 404 if the app does not exist
    store = get_progress_store()
    jobs: List[UploadJob] = []

    for upload in files or []:
        filename = upload.filename or "upload"
        job_id = uuid4()
        invalid_reason: Optional[str] = None

        data = await upload.read(MAX_FILE_BYTES + 1)

        if not is_supported(filename):
            invalid_reason = "Unsupported file type. Use PDF, DOCX, or TXT."
        elif len(data) > MAX_FILE_BYTES:
            invalid_reason = (
                f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit."
            )
        elif not data.strip():
            invalid_reason = "Uploaded file is empty."

        await store.start(str(job_id), filename, {"app_id": str(app_id)})

        if invalid_reason:
            await store.update(
                str(job_id),
                status="error",
                stage="validation",
                message=invalid_reason,
                progress=100,
            )
            # Never spawn work for an invalid file.
        else:
            reporter = ProgressReporter(store, str(job_id), filename)
            asyncio.create_task(
                _process_file_upload(job_id, app_id, filename, data, reporter)
            )

        job = await store.get(str(job_id))
        jobs.append(UploadJob(**job))

    return UploadJobsResponse(jobs=jobs)


async def _process_file_upload(
    job_id: UUID,
    app_id: UUID,
    filename: str,
    data: bytes,
    progress: ProgressReporter,
) -> None:
    """Extract -> chunk -> embed -> save, publishing progress along the way."""
    try:
        # Capture the running loop HERE (async context). The extraction/OCR
        # callback below runs in a to_thread worker where get_running_loop()
        # raises "no running event loop" — that would silently drop every
        # progress update and freeze uploads at ~2%.
        loop = asyncio.get_running_loop()

        await progress.set(status="extracting", stage="extracting", message=f"Extracting text from {filename}…", progress=2)

        def extract_progress(done: int, total: int) -> None:
            # Extraction (esp. OCR) runs in a worker thread and its callback is
            # synchronous -> bridge to the async reporter on the event loop.
            pct = 2 + int(8 * done / max(total, 1))
            msg = f"Extracting… page {done}/{total}" if total > 1 else "Extracting…"
            try:
                loop.call_soon_threadsafe(
                    lambda: asyncio.create_task(
                        progress.set(
                            status="extracting",
                            stage="extracting",
                            message=msg,
                            current=done,
                            total=total,
                            progress=pct,
                        )
                    )
                )
            except Exception:  # noqa: BLE001
                pass

        ext = file_extension(filename).lstrip(".")
        # Extraction (PDF/OCR) is CPU/IO heavy -> run off the event loop.
        text = await asyncio.to_thread(extract_text, filename, data, extract_progress)
        if not text or not text.strip():
            await progress.fail("No readable text could be extracted from the file.")
            return

        async with async_session_factory() as db:
            app = (
                await db.execute(select(App).where(App.id == app_id))
            ).scalar_one_or_none()
            if app is None:
                await progress.fail("App no longer exists.")
                return

            redis = await get_redis()
            metadata = {
                "filename": filename,
                "file_type": ext.upper(),
                "size_bytes": len(data),
                "kind": "file",
            }
            result = await index_text(
                db=db,
                redis=redis,
                app=app,
                text=text,
                source_uri=f"{ext.upper()}:{filename}",
                metadata=metadata,
                progress=progress,
            )
            await progress.done(result)

        await invalidate_app_cache(redis, str(app_id))
    except Exception as e:  # noqa: BLE001
        logger.warning("Upload job %s failed for %s: %s", job_id, filename, e)
        await progress.fail(f"Could not index the file: {e}")


@router.get("/{app_id}/files/jobs/{job_id}", response_model=UploadJob)
async def get_upload_job(
    app_id: UUID,
    job_id: UUID,
):
    """Return the current progress of an upload job."""
    job = await get_progress_store().get(str(job_id))
    if not job or job.get("app_id") != str(app_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found (may have expired or never existed for this app).",
        )
    return UploadJob(**job)


@router.get("/{app_id}/files", response_model=List[FileResponse])
async def list_files(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """List files belonging ONLY to this app."""
    app = await _get_app(app_id, db)
    stmt = (
        select(
            Document.id,
            Document.source_uri,
            Document.metadata_,
            Document.enabled,
            Document.created_at,
            func.count(Chunk.id).label("chunk_count"),
        )
        .outerjoin(Chunk, Chunk.document_id == Document.id)
        .where(Document.app_id == app.id)
        .group_by(Document.id)
        .order_by(Document.created_at.desc())
    )
    rows = (await db.execute(stmt)).all()

    files: List[FileResponse] = []
    for row in rows:
        meta = dict(row.metadata_ or {})
        files.append(
            FileResponse(
                id=row.id,
                filename=meta.get("filename") or _uri_name(row.source_uri),
                file_type=meta.get("file_type") or _guess_type(row.source_uri),
                size_bytes=meta.get("size_bytes"),
                chunks=int(row.chunk_count or 0),
                source_uri=row.source_uri,
                enabled=bool(row.enabled),
                created_at=row.created_at,
            )
        )
    return files


@router.get("/{app_id}/files/{doc_id}/content", response_model=FileContentResponse)
async def get_file_content(
    app_id: UUID,
    doc_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Return THIS app's file content reassembled from its chunks (in order)."""
    app = await _get_app(app_id, db)
    stmt = select(Document).where(Document.id == doc_id, Document.app_id == app.id)
    document = (await db.execute(stmt)).scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND)

    chunks_stmt = (
        select(Chunk)
        .where(Chunk.document_id == document.id, Chunk.app_id == app.id)
        .order_by(Chunk.chunk_index)
    )
    chunks = (await db.execute(chunks_stmt)).scalars().all()

    meta = dict(document.metadata_ or {})
    return FileContentResponse(
        id=document.id,
        filename=meta.get("filename") or _uri_name(document.source_uri),
        file_type=meta.get("file_type") or _guess_type(document.source_uri),
        source_uri=document.source_uri,
        chunks=[{"chunk_index": c.chunk_index, "content": c.content} for c in chunks],
    )


@router.delete("/{app_id}/files/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_file(
    app_id: UUID,
    doc_id: UUID,
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Delete a file/document AND its chunks from THIS app only."""
    app = await _get_app(app_id, db)
    stmt = select(Document).where(
        Document.id == doc_id, Document.app_id == app.id
    )
    document = (await db.execute(stmt)).scalar_one_or_none()
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in this app.",
        )
    await db.delete(document)
    await db.commit()
    await invalidate_app_cache(redis, str(app.id))
    return None


@router.put("/{app_id}/files/{doc_id}/enabled", response_model=FileResponse)
async def set_file_enabled(
    app_id: UUID,
    doc_id: UUID,
    payload: FileToggleRequest,
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Enable/disable a file's chunks for answers without deleting them."""
    app = await _get_app(app_id, db)
    stmt = select(Document).where(
        Document.id == doc_id, Document.app_id == app.id
    )
    document = (await db.execute(stmt)).scalar_one_or_none()
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found in this app.",
        )
    document.enabled = payload.enabled
    await db.commit()
    await db.refresh(document)
    await invalidate_app_cache(redis, str(app.id))

    chunk_count = (
        await db.execute(
            select(func.count(Chunk.id)).where(Chunk.document_id == document.id)
        )
    ).scalar_one()

    meta = dict(document.metadata_ or {})
    return FileResponse(
        id=document.id,
        filename=meta.get("filename") or _uri_name(document.source_uri),
        file_type=meta.get("file_type") or _guess_type(document.source_uri),
        size_bytes=meta.get("size_bytes"),
        chunks=int(chunk_count or 0),
        source_uri=document.source_uri,
        enabled=bool(document.enabled),
        created_at=document.created_at,
    )


def _guess_type(source_uri: Optional[str]) -> str:
    if not source_uri:
        return "FILE"
    return source_uri.split(":", 1)[0].upper() if ":" in source_uri else "FILE"


def _uri_name(source_uri: Optional[str]) -> str:
    if not source_uri:
        return "untitled"
    short = source_uri.split(":", 1)[-1]
    return short if short else "untitled"