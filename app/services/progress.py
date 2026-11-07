"""In-memory job progress store for async file uploads.

Jobs are created by the upload endpoint and updated by background tasks as
files are extracted, chunked, embedded, and saved. Uvicorn runs a single
process, so a module-level store is sufficient; entries are pruned after a
short TTL to avoid unbounded growth.
"""

import asyncio
import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_TTL_SECONDS = 3600  # prune job entries after 1 hour (long OCR/extraction jobs)
_MAX_JOBS = 500


class ProgressReporter:
    """Handle used by background tasks to publish job updates."""

    def __init__(self, store: "ProgressStore", job_id: str, filename: str):
        self._store = store
        self.job_id = job_id
        self.filename = filename

    async def set(self, **fields: Any) -> None:
        await self._store.update(self.job_id, **fields)

    async def fail(self, message: str) -> None:
        await self._store.update(
            self.job_id,
            status="error",
            message=message,
            progress=100,
            updated_at=time.time(),
        )

    async def done(self, result: Dict[str, Any]) -> None:
        doc_id = result.get("document_id")
        await self._store.update(
            self.job_id,
            status="done",
            message=result.get("message", "Done."),
            chunks_created=result.get("chunks_created", 0),
            document_id=str(doc_id) if doc_id else None,
            skipped=bool(result.get("skipped")),
            progress=100,
            updated_at=time.time(),
        )


class ProgressStore:
    """Thread/async-safe in-memory job registry."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    async def start(self, job_id: str, filename: str, extra: Optional[Dict[str, Any]] = None) -> None:
        async with self._lock:
            self._prune_locked()
            self._jobs[job_id] = {
                "job_id": job_id,
                "filename": filename,
                "status": "queued",
                "stage": "queued",
                "message": "Waiting to process…",
                "current": 0,
                "total": 0,
                "progress": 0,
                "created_at": time.time(),
                "updated_at": time.time(),
                **(extra or {}),
            }

    async def update(self, job_id: str, **fields: Any) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.update(fields)
            job["updated_at"] = time.time()
            self._maybe_prune_locked()

    async def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def _prune_locked(self) -> None:
        now = time.time()
        expired = [
            jid for jid, j in self._jobs.items() if now - j.get("updated_at", 0) > _TTL_SECONDS
        ]
        for jid in expired:
            del self._jobs[jid]
        # Keep memory bounded even under heavy churn.
        while len(self._jobs) > _MAX_JOBS:
            oldest = min(self._jobs, key=lambda k: self._jobs[k].get("created_at", 0))
            del self._jobs[oldest]

    def _maybe_prune_locked(self) -> None:
        if len(self._jobs) > _MAX_JOBS:
            self._prune_locked()


_store: Optional[ProgressStore] = None
_store_lock = asyncio.Lock()


def get_progress_store() -> ProgressStore:
    """Return the shared job store singleton."""
    global _store
    if _store is None:
        _store = ProgressStore()
    return _store
