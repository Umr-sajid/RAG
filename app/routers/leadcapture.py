"""Router for Data Saving / lead capture management (console-only).

Additive module: no existing router or endpoint is modified here. All routes
live under ``/apps/...`` and are mounted with the console-session dependency
in ``app.main``; per-app ownership is enforced via ``ensure_app_access`` like
every other management router.
"""

import csv
import io
import logging
from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import App, Lead, LeadField, User
from app.schemas import (
    FormQuestionsRequest,
    FormQuestionsResult,
    LeadCaptureConfigResponse,
    LeadCaptureUpdate,
    LeadConnectionResult,
    LeadFieldCreate,
    LeadFieldResponse,
    LeadFieldUpdate,
    LeadMappingUpdate,
    LeadResponse,
    LeadTemplateApply,
    LeadTestRequest,
    SheetColumnsRequest,
    SheetColumnsResult,
)
from app.security import ensure_app_access, require_console_user
from app.services import leadcapture

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/apps", tags=["Lead Capture"])


async def _load_app(db: AsyncSession, user: User, app_id: UUID) -> App:
    app = (await db.execute(select(App).where(App.id == app_id))).scalar_one_or_none()
    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"App with ID '{app_id}' not found.",
        )
    ensure_app_access(user, app)
    return app


async def _ordered_fields(db: AsyncSession, app_id: UUID) -> list:
    return (
        await db.execute(
            select(LeadField)
            .where(LeadField.app_id == app_id)
            .order_by(LeadField.position, LeadField.name)
        )
    ).scalars().all()


@router.get("/{app_id}/lead-niches")
async def list_lead_niches(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Niche field templates the console prefills the builder with."""
    await _load_app(db, user, app_id)  # ownership gate; templates themselves are static
    return {"niches": leadcapture.NICHE_TEMPLATES}


@router.get("/{app_id}/lead-capture", response_model=LeadCaptureConfigResponse)
async def get_lead_capture_config(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Return this app's Data Saving config + ordered fields."""
    app = await _load_app(db, user, app_id)
    fields = await _ordered_fields(db, app.id)
    return LeadCaptureConfigResponse(
        app_id=app.id,
        enabled=bool(getattr(app, "lead_capture_enabled", False)),
        sheet_url=getattr(app, "lead_sheet_url", None),
        form_url=getattr(app, "lead_form_url", None),
        fields=[LeadFieldResponse.model_validate(f) for f in fields],
    )


@router.put("/{app_id}/lead-capture", response_model=LeadCaptureConfigResponse)
async def update_lead_capture_config(
    app_id: UUID,
    payload: LeadCaptureUpdate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Master toggle + Sheet/Form links. Empty strings clear that URL.

    Toggle OFF stops everything (bot stops asking, no writes) — the console
    greys out the address box on top of this server-side gate.
    """
    app = await _load_app(db, user, app_id)
    update_data = payload.model_dump(exclude_unset=True)
    if "enabled" in update_data and update_data["enabled"] is not None:
        app.lead_capture_enabled = bool(update_data["enabled"])
    for key, attr in (("sheet_url", "lead_sheet_url"), ("form_url", "lead_form_url")):
        if key in update_data:
            app.__setattr__(attr, (update_data[key] or None) if isinstance(update_data[key], str) else update_data[key])
    await db.commit()
    await db.refresh(app)
    fields = await _ordered_fields(db, app.id)
    return LeadCaptureConfigResponse(
        app_id=app.id,
        enabled=bool(app.lead_capture_enabled),
        sheet_url=app.lead_sheet_url,
        form_url=app.lead_form_url,
        fields=[LeadFieldResponse.model_validate(f) for f in fields],
    )


@router.post("/{app_id}/lead-fields", response_model=LeadFieldResponse, status_code=status.HTTP_201_CREATED)
async def create_lead_field(
    app_id: UUID,
    payload: LeadFieldCreate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Add one required/optional slot the bot must collect."""
    app = await _load_app(db, user, app_id)
    field = LeadField(
        app_id=app.id,
        name=payload.name.strip(),
        field_type=payload.field_type,
        required=payload.required,
        position=payload.position,
        form_entry_id=(payload.form_entry_id or None),
    )
    db.add(field)
    await db.commit()
    await db.refresh(field)
    return field


@router.put("/{app_id}/lead-fields/{field_id}", response_model=LeadFieldResponse)
async def update_lead_field(
    app_id: UUID,
    field_id: UUID,
    payload: LeadFieldUpdate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Rename / retype / reorder a slot, or (re)map it to a Form question."""
    app = await _load_app(db, user, app_id)
    field = (
        await db.execute(
            select(LeadField).where(LeadField.id == field_id, LeadField.app_id == app.id)
        )
    ).scalar_one_or_none()
    if not field:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Lead field not found.")
    update_data = payload.model_dump(exclude_unset=True)
    if "name" in update_data and update_data["name"] is not None:
        update_data["name"] = update_data["name"].strip()
    if "form_entry_id" in update_data:
        update_data["form_entry_id"] = update_data["form_entry_id"] or None
    for key, value in update_data.items():
        setattr(field, key, value)
    await db.commit()
    await db.refresh(field)
    return field


@router.delete("/{app_id}/lead-fields/{field_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_lead_field(
    app_id: UUID,
    field_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Remove a slot (collected leads keep their already-saved JSON)."""
    app = await _load_app(db, user, app_id)
    field = (
        await db.execute(
            select(LeadField).where(LeadField.id == field_id, LeadField.app_id == app.id)
        )
    ).scalar_one_or_none()
    if not field:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Lead field not found.")
    await db.delete(field)
    await db.commit()
    return None


@router.post("/{app_id}/lead-fields/template", response_model=List[LeadFieldResponse])
async def apply_lead_template(
    app_id: UUID,
    payload: LeadTemplateApply,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """One-click niche template (replaces the app's current fields)."""
    app = await _load_app(db, user, app_id)
    try:
        rows = await leadcapture.apply_niche_template(db, app, payload.niche)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return [LeadFieldResponse.model_validate(r) for r in rows]


@router.get("/{app_id}/leads", response_model=List[LeadResponse])
async def list_leads(
    app_id: UUID,
    limit: int = 100,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Newest collected leads for this app (local audit trail)."""
    app = await _load_app(db, user, app_id)
    rows = (
        await db.execute(
            select(Lead)
            .where(Lead.app_id == app.id)
            .order_by(Lead.created_at.desc())
            .limit(max(1, min(limit, 1000)))
        )
    ).scalars().all()
    return [LeadResponse.model_validate(r) for r in rows]


@router.get("/{app_id}/leads.csv")
async def export_leads_csv(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Download every collected lead as CSV (works even if Google is down)."""
    app = await _load_app(db, user, app_id)
    fields = await _ordered_fields(db, app.id)
    columns = [f.name for f in fields]
    rows = (
        await db.execute(
            select(Lead).where(Lead.app_id == app.id).order_by(Lead.created_at.desc())
        )
    ).scalars().all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["session_id", "status", "sheet_synced", "created_at", *columns])
    for lead in rows:
        data = lead.data or {}
        writer.writerow([
            lead.session_id or "",
            lead.status,
            "yes" if lead.sheet_row_synced else "no",
            lead.created_at.isoformat() if lead.created_at else "",
            *[data.get(c, "") for c in columns],
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=leads-{app.id}.csv"},
    )


@router.post("/{app_id}/lead-test", response_model=LeadConnectionResult)
async def test_lead_connection(
    app_id: UUID,
    payload: LeadTestRequest,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Read-only reachability check for Sheet/Form links (+ optional TEST row).

    Falls back to the app's saved links when the request omits them. With
    ``send_test_row`` and a reachable form + at least one mapped field, one
    row of TEST values is submitted so the company sees it land in the sheet.
    """
    app = await _load_app(db, user, app_id)
    sheet_url = payload.sheet_url or getattr(app, "lead_sheet_url", None)
    form_url = payload.form_url or getattr(app, "lead_form_url", None)
    check = await leadcapture.test_sheet_connection(sheet_url, form_url)
    test_row_sent = False
    if payload.send_test_row and form_url and check.get("form_reachable"):
        fields = await _ordered_fields(db, app.id)
        entry_map = {f.name: (f.form_entry_id or "") for f in fields}
        if any(entry_map.values()):
            test_row_sent = await leadcapture.submit_lead_to_sheet(
                form_url, entry_map, {name: "TEST — connection check" for name in entry_map}
            )
            check["message"] += " TEST row sent." if test_row_sent else " TEST row failed to send."
        else:
            check["message"] += " Map at least one field to a Form question before sending a TEST row."
    return LeadConnectionResult(
        sheet_reachable=bool(check.get("sheet_reachable")),
        form_reachable=bool(check.get("form_reachable")),
        test_row_sent=test_row_sent,
        message=check.get("message", ""),
    )


@router.post("/{app_id}/lead-sheet-columns", response_model=SheetColumnsResult)
async def get_lead_sheet_columns(
    app_id: UUID,
    payload: SheetColumnsRequest,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Read the sheet's top row and return its column headers in order.

    Keyless read of a link-shared sheet; failures return a human-readable
    ``error`` (sharing off, bad link, empty row 1) instead of raising.
    """
    app = await _load_app(db, user, app_id)
    sheet_url = (payload.sheet_url or "").strip() or getattr(app, "lead_sheet_url", None)
    res = await leadcapture.fetch_sheet_headers(sheet_url or "")
    return SheetColumnsResult(
        columns=res.get("columns", []),
        error=res.get("error", ""),
        sheet_url_used=sheet_url,
    )


@router.post("/{app_id}/lead-form-questions", response_model=FormQuestionsResult)
async def get_lead_form_questions(
    app_id: UUID,
    payload: FormQuestionsRequest,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """List the linked Form's questions + auto-matched column → entry ids."""
    app = await _load_app(db, user, app_id)
    form_url = (payload.form_url or "").strip() or getattr(app, "lead_form_url", None)
    res = await leadcapture.fetch_form_questions(form_url or "")
    questions = res.get("questions", [])
    suggested: dict = {}
    if questions:
        fields = await _ordered_fields(db, app.id)
        suggested = leadcapture.suggest_mapping(
            [f.name for f in fields],
            questions,
        )
    return FormQuestionsResult(
        questions=questions,
        suggested=suggested,
        error=res.get("error", ""),
    )


@router.put("/{app_id}/lead-mapping", response_model=LeadCaptureConfigResponse)
async def update_lead_mapping(
    app_id: UUID,
    payload: LeadMappingUpdate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Save the whole sheet→AI-output mapping in one call (n8n-style).

    Replaces every field row: each mapping becomes one slot the bot collects
    (``name`` = exact sheet header, ``field_type`` = AI-output slot).
    Unlisted columns are ignored. Empty URL strings clear that link.
    """
    app = await _load_app(db, user, app_id)
    if payload.sheet_url is not None:
        app.lead_sheet_url = payload.sheet_url.strip() or None
    if payload.form_url is not None:
        app.lead_form_url = payload.form_url.strip() or None
    existing = (
        await db.execute(select(LeadField).where(LeadField.app_id == app.id))
    ).scalars().all()
    for row in existing:
        await db.delete(row)
    seen = set()
    for pos, item in enumerate(payload.mappings[:50]):
        header = item.header.strip()
        if not header or header.lower() in seen:
            continue
        seen.add(header.lower())
        db.add(LeadField(
            app_id=app.id,
            name=header[:100],
            field_type=item.slot,
            required=bool(item.required),
            position=pos,
            form_entry_id=(item.form_entry_id or "").strip() or None,
        ))
    await db.commit()
    await db.refresh(app)
    fields = await _ordered_fields(db, app.id)
    return LeadCaptureConfigResponse(
        app_id=app.id,
        enabled=bool(getattr(app, "lead_capture_enabled", False)),
        sheet_url=getattr(app, "lead_sheet_url", None),
        form_url=getattr(app, "lead_form_url", None),
        fields=[LeadFieldResponse.model_validate(f) for f in fields],
    )
