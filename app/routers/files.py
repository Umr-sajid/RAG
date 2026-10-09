"""Router for per-app file upload (multi-file, async w/ progress), list, content, delete.

File management is a console-level operation (like app create/list/delete) and
does not require the tenant's runtime API key — that key protects the
query/ingest endpoints, not the management UI.
"""

import asyncio
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import List, Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File, status
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import async_session_factory, get_db, get_redis
from app.models import App, Chunk, Document, User
from app.schemas import (
    FileContentResponse,
    FileResponse,
    FileToggleRequest,
    ResumableCompleteResponse,
    ResumableInitRequest,
    ResumableInitResponse,
    ResumableStatusResponse,
    UploadJob,
    UploadJobsResponse,
)
from app.security import ensure_app_access, require_console_user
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

# Never process more than this many files per request (abuse guard).
MAX_FILES_PER_UPLOAD = 20

# Heavy stages (OCR, pdftotext, chunking, embedding) run at most 2 at a time
# across the whole service. Extra uploads queue in "queued" state instead of
# stampeding the CPU — on a 2-vCPU box shared with production this keeps the
# server responsive while big batches ingest.
_INGEST_SEMAPHORE = asyncio.Semaphore(2)

# Live background indexing tasks by job_id, so a Cancel request can stop a
# job mid-processing (extract/chunk/embed) instead of only during byte upload.
_JOB_TASKS: dict[str, asyncio.Task] = {}


def _track_job(job_id: UUID, task: asyncio.Task) -> None:
    key = str(job_id)
    _JOB_TASKS[key] = task
    task.add_done_callback(lambda _t: _JOB_TASKS.pop(key, None))


async def _get_app(app_id: UUID, db: AsyncSession, user: User) -> App:
    """Load the app and enforce ownership (admins anywhere, owners otherwise)."""
    app = (
        await db.execute(select(App).where(App.id == app_id))
    ).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )
    ensure_app_access(user, app)
    return app


@router.post("/{app_id}/files", response_model=UploadJobsResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_files(
    app_id: UUID,
    files: List[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Upload one or more PDF/DOCX/TXT files and index them into THIS app.

    Processing runs in the background; each file gets a job_id you can poll via
    ``GET /apps/{app_id}/files/jobs/{job_id}`` to report chunking/embedding progress.
    """
    await _get_app(app_id, db, user)  # 404 if missing / not owned
    if len(files or []) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Too many files at once (max {MAX_FILES_PER_UPLOAD}). Upload in batches.",
        )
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
            _track_job(
                job_id,
                asyncio.create_task(
                    _process_file_upload(job_id, app_id, filename, data, reporter)
                ),
            )

        job = await store.get(str(job_id))
        jobs.append(UploadJob(**job))

    return UploadJobsResponse(jobs=jobs)


# ---------------------------------------------------------------------------
# Resumable chunked uploads (pause/resume across refresh + network loss).
#
# The browser slices each file into ~2 MiB chunks and PUTs them one by one,
# then POSTs complete. Chunks live on server disk (not RAM), so a paused,
# refreshed, or disconnected upload resumes by re-selecting the SAME file:
# init() matches (filename, size, mtime) and returns the existing session
# with its already-received chunks. Byte transfer is the only pausable phase;
# once complete, the bytes flow into the normal extract→chunk→embed job.
# ---------------------------------------------------------------------------

# Default slice size the console uses; clients may request 256 KiB–8 MiB.
RESUMABLE_CHUNK_DEFAULT = 2 * 1024 * 1024
# Hard cap per chunk PUT body (abuse guard, independent of chunk_size).
_RESUMABLE_PUT_CAP = 9 * 1024 * 1024
# Incomplete sessions older than this are garbage-collected on next init.
_RESUMABLE_SESSION_TTL = 24 * 3600
# Abuse guard, mirroring MAX_FILES_PER_UPLOAD.
_RESUMABLE_MAX_SESSIONS_PER_APP = 20


def _resumable_root() -> Path:
    root = Path(tempfile.gettempdir()) / "rag_uploads"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _session_dir(app_id: UUID, upload_id: UUID) -> Path:
    # UUID-typed params already reject ".." traversal; double-check anyway.
    d = _resumable_root() / str(app_id) / upload_id.hex
    if _resumable_root() not in d.parents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Bad upload id.")
    return d


def _read_meta(session: Path) -> Optional[dict]:
    try:
        return json.loads((session / "meta.json").read_text())
    except Exception:  # noqa: BLE001 - missing/corrupt meta = no session
        return None


def _write_meta(session: Path, meta: dict) -> None:
    tmp = session / "meta.json.tmp"
    tmp.write_text(json.dumps(meta))
    tmp.replace(session / "meta.json")


def _received_indexes(session: Path, total_chunks: int) -> List[int]:
    out = []
    for i in range(total_chunks):
        if (session / f"chunk_{i:06d}.bin").exists():
            out.append(i)
    return out


def _cleanup_stale(app_dir: Path) -> None:
    now = time.time()
    try:
        entries = list(app_dir.iterdir())
    except OSError:
        return
    for entry in entries:
        if not entry.is_dir():
            continue
        meta = _read_meta(entry)
        if meta is None or (now - float(meta.get("updated_at", 0))) > _RESUMABLE_SESSION_TTL:
            shutil.rmtree(entry, ignore_errors=True)


def _find_matching_session(
    app_dir: Path, filename: str, size_bytes: int, last_modified: Optional[int]
) -> Optional[tuple[Path, dict]]:
    """Return an incomplete session for the same file identity, if any."""
    try:
        entries = list(app_dir.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.is_dir():
            continue
        meta = _read_meta(entry)
        if not meta:
            continue
        if (
            meta.get("filename") == filename
            and int(meta.get("size_bytes", -1)) == size_bytes
            and meta.get("last_modified") == last_modified
        ):
            return entry, meta
    return None


@router.post("/{app_id}/files/uploads/init", response_model=ResumableInitResponse)
async def init_resumable_upload(
    app_id: UUID,
    payload: ResumableInitRequest,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Start (or resume) a chunked upload session for one file.

    Idempotent on (filename, size, mtime): re-selecting the same file after a
    refresh or a dropped connection returns the SAME upload_id with its
    already-received chunks, so the client continues where it stopped.
    """
    await _get_app(app_id, db, user)  # 404 if missing / not owned
    filename = (payload.filename or "upload").strip() or "upload"
    if not is_supported(filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Use PDF, DOCX, or TXT.",
        )
    if payload.size_bytes > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
        )

    app_dir = _resumable_root() / str(app_id)
    app_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_stale(app_dir)

    existing = _find_matching_session(app_dir, filename, payload.size_bytes, payload.last_modified)
    if existing is not None:
        session, meta = existing
        total = int(meta["total_chunks"])
        meta["updated_at"] = time.time()
        _write_meta(session, meta)
        return ResumableInitResponse(
            upload_id=UUID(meta["upload_id"]),
            filename=filename,
            size_bytes=payload.size_bytes,
            chunk_size=int(meta["chunk_size"]),
            total_chunks=total,
            received_chunks=_received_indexes(session, total),
        )

    live = [e for e in app_dir.iterdir() if e.is_dir() and _read_meta(e) is not None]
    if len(live) >= _RESUMABLE_MAX_SESSIONS_PER_APP:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Too many pending uploads (max {_RESUMABLE_MAX_SESSIONS_PER_APP}). Finish or abort one first.",
        )

    chunk_size = payload.chunk_size or RESUMABLE_CHUNK_DEFAULT
    total_chunks = max(1, -(-payload.size_bytes // chunk_size))
    upload_id = uuid4()
    session = app_dir / upload_id.hex
    session.mkdir(parents=True, exist_ok=True)
    _write_meta(
        session,
        {
            "upload_id": str(upload_id),
            "app_id": str(app_id),
            "filename": filename,
            "size_bytes": payload.size_bytes,
            "last_modified": payload.last_modified,
            "chunk_size": chunk_size,
            "total_chunks": total_chunks,
            "created_at": time.time(),
            "updated_at": time.time(),
        },
    )
    return ResumableInitResponse(
        upload_id=upload_id,
        filename=filename,
        size_bytes=payload.size_bytes,
        chunk_size=chunk_size,
        total_chunks=total_chunks,
        received_chunks=[],
    )


@router.put("/{app_id}/files/uploads/{upload_id}/chunks/{index}")
async def put_upload_chunk(
    app_id: UUID,
    upload_id: UUID,
    index: int,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Store one chunk (raw bytes). Safe to retry the same chunk any time."""
    await _get_app(app_id, db, user)
    session = _session_dir(app_id, upload_id)
    meta = _read_meta(session)
    if meta is None or meta.get("app_id") != str(app_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload session not found.")
    total = int(meta["total_chunks"])
    chunk_size = int(meta["chunk_size"])
    if index < 0 or index >= total:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Chunk index out of range.")

    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        declared = 0
    if declared > _RESUMABLE_PUT_CAP:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="Chunk too large.")
    data = await request.body()
    if len(data) > _RESUMABLE_PUT_CAP or len(data) > chunk_size:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail="Chunk too large.")
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty chunk.")
    if index * chunk_size + len(data) > int(meta["size_bytes"]):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Chunk exceeds declared file size.")

    tmp = session / f"chunk_{index:06d}.bin.tmp"
    tmp.write_bytes(data)
    tmp.replace(session / f"chunk_{index:06d}.bin")
    meta["updated_at"] = time.time()
    _write_meta(session, meta)
    received = _received_indexes(session, total)
    return {"upload_id": str(upload_id), "received_chunks": received, "done": len(received) == total}


@router.get("/{app_id}/files/uploads/{upload_id}/status", response_model=ResumableStatusResponse)
async def resumable_upload_status(
    app_id: UUID,
    upload_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Which chunks the server already has (resume pointer)."""
    await _get_app(app_id, db, user)
    session = _session_dir(app_id, upload_id)
    meta = _read_meta(session)
    if meta is None or meta.get("app_id") != str(app_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload session not found.")
    total = int(meta["total_chunks"])
    received = _received_indexes(session, total)
    return ResumableStatusResponse(
        upload_id=upload_id,
        filename=str(meta["filename"]),
        size_bytes=int(meta["size_bytes"]),
        chunk_size=int(meta["chunk_size"]),
        total_chunks=total,
        received_chunks=received,
        done=len(received) == total,
    )


@router.post("/{app_id}/files/uploads/{upload_id}/complete", response_model=ResumableCompleteResponse)
async def complete_resumable_upload(
    app_id: UUID,
    upload_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Assemble all chunks and feed the bytes into the normal indexing job."""
    await _get_app(app_id, db, user)
    session = _session_dir(app_id, upload_id)
    meta = _read_meta(session)
    if meta is None or meta.get("app_id") != str(app_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload session not found.")
    total = int(meta["total_chunks"])
    received = _received_indexes(session, total)
    if len(received) != total:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Upload incomplete ({len(received)}/{total} chunks). Send the missing chunks first.",
        )

    filename = str(meta["filename"])
    parts = []
    for i in range(total):
        parts.append((session / f"chunk_{i:06d}.bin").read_bytes())
    data = b"".join(parts)
    if len(data) != int(meta["size_bytes"]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Assembled size does not match the declared file size. Re-upload the file.",
        )
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
        )
    if not data.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    store = get_progress_store()
    job_id = uuid4()
    await store.start(str(job_id), filename, {"app_id": str(app_id)})
    reporter = ProgressReporter(store, str(job_id), filename)
    _track_job(
        job_id,
        asyncio.create_task(_process_file_upload(job_id, app_id, filename, data, reporter)),
    )
    shutil.rmtree(session, ignore_errors=True)
    return ResumableCompleteResponse(job_id=job_id, filename=filename)


@router.delete("/{app_id}/files/uploads/{upload_id}", status_code=status.HTTP_204_NO_CONTENT)
async def abort_resumable_upload(
    app_id: UUID,
    upload_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Discard an upload session and its stored chunks."""
    await _get_app(app_id, db, user)
    session = _session_dir(app_id, upload_id)
    meta = _read_meta(session)
    if meta is None or meta.get("app_id") != str(app_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Upload session not found.")
    shutil.rmtree(session, ignore_errors=True)
    return None


async def _process_file_upload(
    job_id: UUID,
    app_id: UUID,
    filename: str,
    data: bytes,
    progress: ProgressReporter,
) -> None:
    """Extract -> chunk -> embed -> save, publishing progress along the way.

    The whole heavy section runs under the global ingestion semaphore, so at
    most MAX_CONCURRENT_INGESTS files extract/embed simultaneously; queued
    uploads simply wait in "queued" state with their cards already visible.
    """
    try:
        async with _INGEST_SEMAPHORE:
            await _process_file_upload_locked(job_id, app_id, filename, data, progress)
    except Exception as e:  # noqa: BLE001
        logger.warning("Upload job %s failed for %s: %s", job_id, filename, e)
        await progress.fail(f"Could not index the file: {e}")


async def _process_file_upload_locked(
    job_id: UUID,
    app_id: UUID,
    filename: str,
    data: bytes,
    progress: ProgressReporter,
) -> None:
    """Extract -> chunk -> embed -> save (semaphore held by caller)."""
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

            async def _remember_document(doc_id) -> None:
                await progress.set(document_id=str(doc_id))

            result = await index_text(
                db=db,
                redis=redis,
                app=app,
                text=text,
                source_uri=f"{ext.upper()}:{filename}",
                metadata=metadata,
                progress=progress,
                on_document=_remember_document,
            )
            await progress.done(result)

        await invalidate_app_cache(redis, str(app_id))
    except asyncio.CancelledError:
        # User cancelled mid-processing: drop the partial document (cascades
        # its chunks) so no half-indexed file is left behind, then re-raise so
        # the task actually ends.
        try:
            async with async_session_factory() as cleanup_db:
                raw_doc_id = (await get_progress_store().get(str(job_id)) or {}).get("document_id")
                try:
                    doc_uuid = UUID(str(raw_doc_id)) if raw_doc_id else None
                except (ValueError, AttributeError):
                    doc_uuid = None
                if doc_uuid is not None:
                    doc = await cleanup_db.get(Document, doc_uuid)
                    if doc is not None and str(doc.app_id) == str(app_id):
                        await cleanup_db.delete(doc)
                        await cleanup_db.commit()
        except Exception:  # noqa: BLE001 - best effort
            pass
        await progress.fail("Cancelled.")
        raise
    except Exception as e:  # noqa: BLE001
        logger.warning("Upload job %s failed for %s: %s", job_id, filename, e)
        await progress.fail(f"Could not index the file: {e}")


@router.get("/{app_id}/files/jobs/{job_id}", response_model=UploadJob)
async def get_upload_job(
    app_id: UUID,
    job_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Return the current progress of an upload job."""
    await _get_app(app_id, db, user)  # ownership scope: never leak other tenants' jobs
    job = await get_progress_store().get(str(job_id))
    if not job or job.get("app_id") != str(app_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found (may have expired or never existed for this app).",
        )
    return UploadJob(**job)


@router.post("/{app_id}/files/jobs/{job_id}/cancel", response_model=UploadJob)
async def cancel_upload_job(
    app_id: UUID,
    job_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Cancel a running upload job (extract/chunk/embed). The partial document
    and its chunks are removed; finished or failed jobs cannot be cancelled."""
    await _get_app(app_id, db, user)  # ownership scope: never leak other tenants' jobs
    store = get_progress_store()
    job = await store.get(str(job_id))
    if not job or job.get("app_id") != str(app_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found (may have expired or never existed for this app).",
        )
    if job.get("status") in ("done", "error"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Job already finished and cannot be cancelled.",
        )
    task = _JOB_TASKS.get(str(job_id))
    if task is not None and not task.done():
        task.cancel()
    await store.update(
        str(job_id),
        status="error",
        stage="cancelled",
        message="Cancelled.",
        progress=100,
    )
    return UploadJob(**(await store.get(str(job_id))))


@router.get("/{app_id}/files", response_model=List[FileResponse])
async def list_files(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """List files belonging ONLY to this app."""
    app = await _get_app(app_id, db, user)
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
    user: User = Depends(require_console_user),
):
    """Return THIS app's file content reassembled from its chunks (in order)."""
    app = await _get_app(app_id, db, user)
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
    user: User = Depends(require_console_user),
):
    """Delete a file/document AND its chunks from THIS app only."""
    app = await _get_app(app_id, db, user)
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
    user: User = Depends(require_console_user),
):
    """Enable/disable a file's chunks for answers without deleting them."""
    app = await _get_app(app_id, db, user)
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