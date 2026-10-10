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
from app.models import App, Lead, LeadField, SheetConnection, User
from app.schemas import (
    ConnColumnsResult,
    ConnMappingUpdate,
    GoogleKeySave,
    GoogleKeyStatus,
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
    MappedColumn,
    SheetConnectionCreate,
    SheetConnectionResponse,
    SheetConnectionUpdate,
)
from app.security import ensure_app_access, require_console_user
from app.services import leadcapture
from app.services.sheets import SheetsError, check_access, get_headers, get_spreadsheet, parse_sa_key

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


async def _ordered_fields(db: AsyncSession, app_id: UUID, conn_id=None) -> list:
    stmt = select(LeadField).where(LeadField.app_id == app_id)
    if conn_id is not None:
        stmt = stmt.where(LeadField.sheet_connection_id == conn_id)
    return (
        await db.execute(stmt.order_by(LeadField.position, LeadField.name))
    ).scalars().all()


def _conn_response(app: App, conn: SheetConnection, mapped: int) -> SheetConnectionResponse:
    return SheetConnectionResponse(
        id=conn.id,
        app_id=app.id,
        label=conn.label or "Sheet",
        spreadsheet_id=conn.spreadsheet_id,
        spreadsheet_url=conn.spreadsheet_url,
        spreadsheet_title=conn.spreadsheet_title,
        tab_name=conn.tab_name,
        active=bool(getattr(app, "lead_connection_id", None) and str(app.lead_connection_id) == str(conn.id)),
        mapped=mapped,
    )


async def _load_conn(db: AsyncSession, user: User, app: App, conn_id: UUID) -> SheetConnection:
    conn = (await db.execute(
        select(SheetConnection).where(
            SheetConnection.id == conn_id, SheetConnection.app_id == app.id
        )
    )).scalar_one_or_none()
    if not conn:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Saved sheet not found.")
    return conn


def _require_key(app: App) -> str:
    key = getattr(app, "google_sa_key", None)
    if not key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No Google key saved — paste the service-account JSON key first.",
        )
    return key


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
    """Check the active sheet is reachable (+ optional TEST row appended).

    With ``send_test_row``, one row of TEST values is appended to the active
    sheet/tab so the company sees it land.
    """
    app = await _load_app(db, user, app_id)
    conn_id = getattr(app, "lead_connection_id", None)
    if not conn_id:
        return LeadConnectionResult(sheet_ok=False, message="No active sheet — add a sheet and activate it first.")
    conn = await _load_conn(db, user, app, conn_id)
    try:
        key = _require_key(app)
    except HTTPException as exc:
        return LeadConnectionResult(sheet_ok=False, message=exc.detail)
    probe = await check_access(key, conn.spreadsheet_id)
    if not probe.get("ok"):
        return LeadConnectionResult(sheet_ok=False, message=probe.get("error", ""))
    test_row_sent = False
    message = f"Sheet '{probe.get('title') or conn.spreadsheet_id}' reachable."
    if payload.send_test_row:
        fields = await _ordered_fields(db, app.id, conn.id)
        headers = [f.name for f in fields]
        if not headers:
            return LeadConnectionResult(sheet_ok=True, message=message + " Map at least one column before sending a TEST row.")
        try:
            test_row_sent = await leadcapture.append_lead_to_sheet(
                key, conn.spreadsheet_id, conn.tab_name or "",
                headers, {h: "TEST — connection check" for h in headers},
            )
            message += " TEST row appended." if test_row_sent else " TEST row failed to append."
        except Exception as exc:  # noqa: BLE001
            message += f" TEST row failed: {exc}"
    return LeadConnectionResult(sheet_ok=True, test_row_sent=test_row_sent, message=message)


@router.get("/{app_id}/google-key", response_model=GoogleKeyStatus)
async def get_google_key_status(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Whether a service-account key is saved (lifetime, until removed)."""
    app = await _load_app(db, user, app_id)
    key = getattr(app, "google_sa_key", None)
    if not key:
        return GoogleKeyStatus(configured=False)
    try:
        info = parse_sa_key(key)
        return GoogleKeyStatus(configured=True, client_email=info["client_email"], project_id=info["project_id"])
    except ValueError:
        return GoogleKeyStatus(configured=False)


@router.put("/{app_id}/google-key", response_model=GoogleKeyStatus)
async def save_google_key(
    app_id: UUID,
    payload: GoogleKeySave,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Save the service-account JSON key (validated, stored until removed)."""
    app = await _load_app(db, user, app_id)
    try:
        info = parse_sa_key(payload.key_json)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    app.google_sa_key = payload.key_json.strip()
    await db.commit()
    return GoogleKeyStatus(configured=True, client_email=info["client_email"], project_id=info["project_id"])


@router.delete("/{app_id}/google-key", response_model=GoogleKeyStatus)
async def delete_google_key(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Remove the saved key (saved sheets stay, but writes stop)."""
    app = await _load_app(db, user, app_id)
    app.google_sa_key = None
    await db.commit()
    return GoogleKeyStatus(configured=False)


@router.get("/{app_id}/sheets", response_model=List[SheetConnectionResponse])
async def list_sheets(
    app_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """All saved sheet targets for this app (active first)."""
    app = await _load_app(db, user, app_id)
    conns = (
        await db.execute(
            select(SheetConnection)
            .where(SheetConnection.app_id == app.id)
            .order_by(SheetConnection.created_at)
        )
    ).scalars().all()
    out = []
    for conn in conns:
        fields = await _ordered_fields(db, app.id, conn.id)
        out.append(_conn_response(app, conn, len(fields)))
    active_id = str(getattr(app, "lead_connection_id", None) or "")
    out.sort(key=lambda r: (str(r.id) != active_id, r.label))
    return out


@router.post("/{app_id}/sheets", response_model=SheetConnectionResponse, status_code=status.HTTP_201_CREATED)
async def add_sheet(
    app_id: UUID,
    payload: SheetConnectionCreate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Save another sheet: validates access via the client, then stores it.

    The first saved sheet auto-activates; later ones are activated manually.
    """
    app = await _load_app(db, user, app_id)
    key = _require_key(app)
    sheet_id = leadcapture.extract_sheet_id((payload.spreadsheet_url or "").strip())
    if not sheet_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="That doesn't look like a Google Sheet link.")
    try:
        info = await get_spreadsheet(key, sheet_id)
    except SheetsError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    conn = SheetConnection(
        app_id=app.id,
        label=(payload.label or "").strip() or info.get("title") or "Sheet",
        spreadsheet_id=sheet_id,
        spreadsheet_url=(payload.spreadsheet_url or "").strip() or None,
        spreadsheet_title=info.get("title") or "",
        tab_name=(info.get("tabs") or [""])[0],
    )
    db.add(conn)
    await db.flush()
    if not getattr(app, "lead_connection_id", None):
        app.lead_connection_id = conn.id
    await db.commit()
    await db.refresh(conn)
    await db.refresh(app)
    return _conn_response(app, conn, 0)


@router.put("/{app_id}/sheets/{conn_id}", response_model=SheetConnectionResponse)
async def update_sheet(
    app_id: UUID,
    conn_id: UUID,
    payload: SheetConnectionUpdate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Rename a saved sheet or switch its receiving tab."""
    app = await _load_app(db, user, app_id)
    conn = await _load_conn(db, user, app, conn_id)
    update_data = payload.model_dump(exclude_unset=True)
    if "label" in update_data and update_data["label"] is not None:
        conn.label = update_data["label"].strip() or conn.label
    if "tab_name" in update_data and update_data["tab_name"] is not None:
        conn.tab_name = update_data["tab_name"].strip() or None
    await db.commit()
    await db.refresh(conn)
    fields = await _ordered_fields(db, app.id, conn.id)
    return _conn_response(app, conn, len(fields))


@router.delete("/{app_id}/sheets/{conn_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_sheet(
    app_id: UUID,
    conn_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Delete a saved sheet (+ its mapping). Active pointer clears itself."""
    app = await _load_app(db, user, app_id)
    conn = await _load_conn(db, user, app, conn_id)
    await db.delete(conn)
    await db.commit()
    return None


@router.post("/{app_id}/sheets/{conn_id}/activate", response_model=SheetConnectionResponse)
async def activate_sheet(
    app_id: UUID,
    conn_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Make this sheet the active row receiver."""
    app = await _load_app(db, user, app_id)
    conn = await _load_conn(db, user, app, conn_id)
    app.lead_connection_id = conn.id
    await db.commit()
    fields = await _ordered_fields(db, app.id, conn.id)
    return _conn_response(app, conn, len(fields))


def _overlay_mapping(headers: List[str], fields: list) -> List[MappedColumn]:
    saved = {f.name: f for f in fields}
    out = []
    for h in headers:
        f = saved.get(h)
        slot = f.field_type if f and f.field_type in leadcapture.LEAD_SLOTS else "ignore"
        out.append(MappedColumn(header=h, slot=slot, required=bool(f.required) if f else True))
    return out


@router.get("/{app_id}/sheets/{conn_id}/columns", response_model=ConnColumnsResult)
async def get_sheet_columns(
    app_id: UUID,
    conn_id: UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Sheet tabs + top-row headers (via the client), overlaid with the mapping."""
    app = await _load_app(db, user, app_id)
    conn = await _load_conn(db, user, app, conn_id)
    key = _require_key(app)
    try:
        info = await get_spreadsheet(key, conn.spreadsheet_id)
    except SheetsError as exc:
        return ConnColumnsResult(columns=[], tabs=[], active_tab=conn.tab_name, error=str(exc))
    tabs = info.get("tabs", [])
    if conn.tab_name not in tabs:
        conn.tab_name = tabs[0] if tabs else conn.tab_name
        try:
            await db.commit()
        except Exception:  # noqa: BLE001
            await db.rollback()
    if not conn.tab_name:
        return ConnColumnsResult(columns=[], tabs=tabs, active_tab=None, error="The spreadsheet has no tabs.")
    try:
        headers = await get_headers(key, conn.spreadsheet_id, conn.tab_name)
    except SheetsError as exc:
        return ConnColumnsResult(columns=[], tabs=tabs, active_tab=conn.tab_name, error=str(exc))
    fields = await _ordered_fields(db, app.id, conn.id)
    return ConnColumnsResult(
        columns=_overlay_mapping(headers, fields),
        tabs=tabs,
        active_tab=conn.tab_name,
        error="",
    )


@router.put("/{app_id}/sheets/{conn_id}/mapping", response_model=ConnColumnsResult)
async def update_sheet_mapping(
    app_id: UUID,
    conn_id: UUID,
    payload: ConnMappingUpdate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_console_user),
):
    """Save the whole column→AI-output mapping for one sheet in a single call."""
    app = await _load_app(db, user, app_id)
    conn = await _load_conn(db, user, app, conn_id)
    existing = (
        await db.execute(
            select(LeadField).where(
                LeadField.app_id == app.id,
                LeadField.sheet_connection_id == conn.id,
            )
        )
    ).scalars().all()
    for row in existing:
        await db.delete(row)
    seen = set()
    for pos, item in enumerate(payload.mappings[:50]):
        header = (item.header or "").strip()
        if not header or header.lower() in seen:
            continue
        seen.add(header.lower())
        db.add(LeadField(
            app_id=app.id,
            sheet_connection_id=conn.id,
            name=header[:100],
            field_type=item.slot,
            required=bool(item.required),
            position=pos,
        ))
    await db.commit()
    fields = await _ordered_fields(db, app.id, conn.id)
    return ConnColumnsResult(
        columns=_overlay_mapping([f.name for f in fields], fields),
        tabs=[],
        active_tab=conn.tab_name,
        error="",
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
