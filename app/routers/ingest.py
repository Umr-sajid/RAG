"""Router for Document Ingestion pipeline."""

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import verify_api_key
from app.database import get_db, get_redis
from app.models import App
from app.schemas import IngestRequest, IngestResponse
from app.services.indexing import index_text

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["Ingestion Pipeline"])


@router.post("/{app_id}", response_model=IngestResponse, status_code=status.HTTP_200_OK)
async def ingest_document(
    request: IngestRequest,
    app: App = Depends(verify_api_key),
    db: AsyncSession = Depends(get_db),
    redis: Redis = Depends(get_redis),
):
    """Ingest raw document text into the tenant RAG index."""
    text_content = request.text or ""
    if not text_content and request.source_uri:
        text_content = f"Source URI reference: {request.source_uri}"

    result = await index_text(
        db=db,
        redis=redis,
        app=app,
        text=text_content,
        source_uri=request.source_uri,
        metadata=request.metadata,
    )
    return IngestResponse(**result)