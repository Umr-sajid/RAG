"""Router for per-app file upload, listing, and deletion (PDF | DOCX | TXT + OCR)."""

import logging
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import verify_api_key
from app.database import get_db, get_redis
from app.models import App, Chunk, Document
from app.schemas import IngestResponse, FileResponse
from app.services.caching import invalidate_app_cache
from app.services.fileparser import (
    MAX_FILE_BYTES,
    extract_text,
    file_extension,
    is_supported,
)
from app.services.indexing import index_text

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/apps", tags=["Files"])


@router.post("/{app_id}/files", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def upload_file(
    app_id: UUID,
    file: UploadFile = File(...),
    app: App = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Upload a PDF/DOCX/TXT file and index it into THIS app (isolated per app)."""
    filename = file.filename or "upload"
    if not is_supported(filename):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported file type. Use PDF, DOCX, or TXT.",
        )

    data = await file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
        )
    if not data.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        text = extract_text(filename, data)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:  # noqa: BLE001
        logger.warning("File parsing failed for %s: %s", filename, e)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Could not read the file as {file_extension(filename).lstrip('.')}.  Uploaded file may be corrupt or encrypted.",
        )

    if not text and not text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No readable text could be extracted from the file.",
        )

    ext = file_extension(filename).lstrip(".")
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
    )
    return IngestResponse(**result)


@router.get("/{app_id}/files", response_model=List[FileResponse])
async def list_files(
    app_id: UUID,
    app: App = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
):
    """List files belonging ONLY to this app."""
    stmt = (
        select(
            Document.id,
            Document.source_uri,
            Document.metadata_,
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
                created_at=row.created_at,
            )
        )
    return files


@router.delete("/{app_id}/files/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_file(
    app_id: UUID,
    doc_id: UUID,
    app: App = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Delete a file/document AND its chunks from THIS app only."""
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


def _guess_type(source_uri: Optional[str]) -> str:
    if not source_uri:
        return "FILE"
    return source_uri.split(":", 1)[0].upper() if ":" in source_uri else "FILE"


def _uri_name(source_uri: Optional[str]) -> str:
    if not source_uri:
        return "untitled"
    short = source_uri.split(":", 1)[-1]
    return short if short else "untitled"