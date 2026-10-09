"""Lead capture / Data Saving service (fully additive module).

Nothing in here touches retrieval, reranking, generation, caching, or any
existing query logic. The single integration point is
:func:`maybe_append_lead_followup`, which computes an append-only text suffix
for the already-generated answer. It is called from a fail-open wrapper
around the query endpoint: toggle OFF (the default) short-circuits to ``""``
with zero extra LLM calls, and ANY internal error returns ``""`` so the
visitor always gets the normal RAG answer.

How a row reaches Google Sheets with no server-side Google credentials: the
company links a Google Form to their Sheet (Sheet → Tools → "Create a new
form") and pastes the Form link in the console. Completed leads are submitted
to the Form's ``formResponse`` endpoint over plain HTTPS — responses land as
Sheet rows automatically. (Direct Sheets-API writes are impossible with just
a public Sheet URL + API key: Google requires OAuth for writes. Reads of the
public Sheet for the connection check need no key at all.)
"""

import csv
import io
import json
import logging
import re
from typing import Any, Dict, List, Optional

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import App, Lead, LeadField
from app.services.generation import generate_answer

logger = logging.getLogger(__name__)

LEAD_FIELD_TYPES = frozenset(
    {"text", "phone", "email", "product", "appointment_time", "date", "choice", "note"}
)

# AI-output slots a sheet column can be mapped to (n8n-style). The bot
# collects one value per mapped slot conversationally; "Ignore" (handled
# client-side by omitting the column) means the column is skipped.
LEAD_SLOTS = ("name", "phone", "email", "product", "service", "appointment_time", "date", "quantity", "note")

LEAD_SLOT_LABELS = {
    "name": "Name",
    "phone": "Phone",
    "email": "Email",
    "product": "Product",
    "service": "Service",
    "appointment_time": "Appointment time",
    "date": "Date",
    "quantity": "Quantity",
    "note": "Note",
}

# Niche templates: one click in the console prefills the field builder.
# E-commerce style niches collect a *product*; booking style niches collect
# an *appointment_time* instead — plus whatever custom fields the company adds.
NICHE_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "ecommerce": [
        {"name": "Name", "field_type": "text", "required": True},
        {"name": "Phone", "field_type": "phone", "required": True},
        {"name": "Email", "field_type": "email", "required": True},
        {"name": "Product", "field_type": "product", "required": True},
        {"name": "Quantity", "field_type": "text", "required": False},
    ],
    "appointment": [
        {"name": "Name", "field_type": "text", "required": True},
        {"name": "Phone", "field_type": "phone", "required": True},
        {"name": "Email", "field_type": "email", "required": False},
        {"name": "Service", "field_type": "choice", "required": True},
        {"name": "Preferred day & time", "field_type": "appointment_time", "required": True},
    ],
    "real_estate": [
        {"name": "Name", "field_type": "text", "required": True},
        {"name": "Phone", "field_type": "phone", "required": True},
        {"name": "Email", "field_type": "email", "required": False},
        {"name": "Property of interest", "field_type": "text", "required": True},
        {"name": "Budget range", "field_type": "text", "required": False},
        {"name": "Visit date", "field_type": "date", "required": False},
    ],
    "gym": [
        {"name": "Name", "field_type": "text", "required": True},
        {"name": "Phone", "field_type": "phone", "required": True},
        {"name": "Email", "field_type": "email", "required": False},
        {"name": "Fitness goal", "field_type": "choice", "required": False},
        {"name": "Preferred timing", "field_type": "text", "required": False},
    ],
    "restaurant": [
        {"name": "Name", "field_type": "text", "required": True},
        {"name": "Phone", "field_type": "phone", "required": True},
        {"name": "Guests", "field_type": "text", "required": True},
        {"name": "Reservation day & time", "field_type": "appointment_time", "required": True},
    ],
    "generic": [
        {"name": "Name", "field_type": "text", "required": True},
        {"name": "Phone", "field_type": "phone", "required": True},
        {"name": "Email", "field_type": "email", "required": False},
        {"name": "Note", "field_type": "note", "required": False},
    ],
}

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_PHONE_DIGITS_RE = re.compile(r"\d")


def is_valid_email(value: str) -> bool:
    """True for plausibly-shaped emails (format check only, no MX lookup)."""
    return bool(value and _EMAIL_RE.match(value.strip()))


def is_valid_phone(value: str) -> bool:
    """True when the value holds 7–15 digits (allows +, spaces, dashes)."""
    if not value:
        return False
    digits = "".join(_PHONE_DIGITS_RE.findall(value))
    return 7 <= len(digits) <= 15


def extract_sheet_id(url: str) -> Optional[str]:
    """Pull the spreadsheet ID out of a pasted Google Sheet URL (any shape)."""
    if not url:
        return None
    m = re.search(r"/spreadsheets/d/([a-zA-Z0-9\-_]+)", url)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([a-zA-Z0-9\-_]{10,})", url)
    return m.group(1) if m else None


def form_response_url(form_url: str) -> Optional[str]:
    """Normalize a pasted Google Form link to its ``formResponse`` submit URL."""
    if not form_url:
        return None
    url = form_url.strip()
    if "docs.google.com/forms" not in url:
        return None
    url = url.split("?")[0]
    if url.endswith("/formResponse"):
        return url
    if "/viewform" in url:
        return url.replace("/viewform", "/formResponse")
    if url.rstrip("/").endswith("/edit"):
        return None  # Editor link — the company must paste the responder link.
    return url.rstrip("/") + "/formResponse"


def followup_question_for(field_name: str, field_type: str) -> str:
    """One natural question asking the visitor for a single missing slot.

    ``field_type`` is the mapped AI-output slot (name/phone/email/product/
    service/appointment_time/date/quantity/note); legacy field types
    (text/choice) keep working with generic phrasing.
    """
    name = (field_name or "details").strip() or "details"
    slot = (field_type or "").strip()
    if slot == "phone":
        return "What's the best phone number to reach you?"
    if slot == "email":
        return "And your email address?"
    if slot == "name":
        return "May I have your name please?"
    if slot == "product":
        return "Which product would you like to go with?"
    if slot == "service":
        return "Which service would you like?"
    if slot == "quantity":
        return "How many would you like?"
    if slot == "appointment_time":
        return "What day and time would you like to book?"
    if slot == "date":
        return "Which date works best for you?"
    if slot == "note":
        return "Anything else you'd like to add?"
    if slot == "choice":
        return f"Could you please specify: {name}?"
    if "name" in name.lower() and slot == "text":
        return "May I have your name please?"
    return f"Could you please share your {name.lower()}?"


def _regex_fast_path(text: str) -> Dict[str, str]:
    """Cheap stdlib extraction for phone/email before any LLM call."""
    found: Dict[str, str] = {}
    email = re.search(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", text or "")
    if email:
        found["email"] = email.group(0)
    phone = re.search(r"\+?\d[\d\s\-()]{6,}\d", text or "")
    if phone and is_valid_phone(phone.group(0)):
        found["phone"] = phone.group(0).strip()
    return found


async def extract_slots(visitor_text: str, fields: List[Dict[str, Any]]) -> Dict[str, str]:
    """Pull ``{field_name: value}`` pairs out of one visitor message.

    Regex fast-path first (phone/email), then a single small LLM call for the
    rest (names, products, times…). Fail-open: ANY failure returns whatever
    the fast path found (possibly ``{}``) — never raises.
    """
    found = _regex_fast_path(visitor_text)
    remaining = [f for f in fields if f["name"] not in found]
    if not remaining or not (visitor_text or "").strip():
        return found
    spec = "\n".join(
        f"- {f['name']} ({f.get('field_type', 'text')})" for f in remaining
    )
    system = (
        "You extract structured slot values from ONE visitor chat message for "
        "lead capture. Reply with ONLY a JSON object mapping the exact field "
        "names below to the values stated in the message. Omit fields the "
        "message does not mention. Empty string values are forbidden — omit "
        "instead. No explanations, no markdown, JSON only."
    )
    try:
        res = await generate_answer(
            query=visitor_text,
            context=f"FIELDS:\n{spec}",
            max_tokens=200,
            app_name="lead-capture",
            timeout=20.0,
            system_prompt=system,
        )
        raw = (res.get("answer") or "").strip()
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            return found
        parsed = json.loads(raw[start : end + 1])
        if isinstance(parsed, dict):
            for f in remaining:
                val = parsed.get(f["name"])
                if isinstance(val, str) and val.strip():
                    found[f["name"]] = val.strip()[:500]
    except Exception as exc:  # noqa: BLE001 — extraction must never break chat
        logger.warning("Lead slot extraction failed (fast-path kept): %s", exc)
    return found


async def submit_lead_to_sheet(
    form_url: str, entry_map: Dict[str, str], data: Dict[str, str]
) -> bool:
    """POST one lead as a Google Form response (= one Sheet row). No auth.

    ``entry_map`` maps field names to Form ``entry.<digits>`` IDs;
    ``data`` maps field names to collected values. Returns True on HTTP 2xx.
    """
    submit_url = form_response_url(form_url)
    if not submit_url:
        return False
    payload = {
        entry_id: data[name]
        for name, entry_id in entry_map.items()
        if entry_id and data.get(name)
    }
    if not payload:
        return False
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(submit_url, data=payload)
        return 200 <= resp.status_code < 300
    except Exception as exc:  # noqa: BLE001 — sheet outage must not break chat
        logger.warning("Lead sheet submit failed: %s", exc)
        return False


async def test_sheet_connection(
    sheet_url: Optional[str] = None, form_url: Optional[str] = None
) -> Dict[str, Any]:
    """Read-only reachability check for the pasted Sheet/Form links. No writes."""
    result: Dict[str, Any] = {
        "sheet_reachable": False,
        "form_reachable": False,
        "message": "",
    }
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            if sheet_url and extract_sheet_id(sheet_url):
                try:
                    r = await client.get(sheet_url)
                    result["sheet_reachable"] = r.status_code < 500
                except Exception:  # noqa: BLE001
                    result["sheet_reachable"] = False
            elif sheet_url:
                result["message"] = "That doesn't look like a Google Sheet link. "
            if form_url and form_response_url(form_url):
                try:
                    view = form_url if "formResponse" not in form_url else form_url.replace(
                        "/formResponse", "/viewform"
                    )
                    r = await client.get(view)
                    result["form_reachable"] = r.status_code < 500
                except Exception:  # noqa: BLE001
                    result["form_reachable"] = False
            elif form_url:
                result["message"] += "That doesn't look like a Google Form responder link (open the Form → Send → copy the link)."
    except Exception as exc:  # noqa: BLE001
        result["message"] += f"Connection check failed: {exc}"
    if not result["message"]:
        if result["sheet_reachable"] or result["form_reachable"]:
            result["message"] = "Links look reachable."
        else:
            result["message"] = "Neither link could be reached. Paste the Sheet link and the linked Form's responder link."
    return result


def parse_sheet_header_csv(first_chunk: str, max_columns: int = 50) -> List[str]:
    """Parse the first CSV line into cleaned header names (pure, testable)."""
    line = (first_chunk or "").splitlines()
    if not line:
        return []
    try:
        row = next(csv.reader([line[0]]))
    except Exception:  # noqa: BLE001
        return []
    headers = [c.strip() for c in row if c and c.strip()]
    return headers[:max_columns]


async def fetch_sheet_headers(sheet_url: str) -> Dict[str, Any]:
    """Read ONLY the top (header) row of the first tab of a shared Sheet.

    Keyless: uses the CSV export endpoint, which works for any sheet shared
    as "Anyone with the link can view". Streams and keeps just the first
    line — big sheets cost almost nothing. Returns
    ``{"columns": [...], "error": ""}``; error is human-readable for the UI.
    """
    out: Dict[str, Any] = {"columns": [], "error": ""}
    sheet_id = extract_sheet_id(sheet_url or "")
    if not sheet_id:
        out["error"] = "That doesn't look like a Google Sheet link."
        return out
    export_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid=0"
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            async with client.stream("GET", export_url) as resp:
                if resp.status_code in (401, 403):
                    out["error"] = (
                        "Google refused access — open the sheet's Share settings "
                        "and set 'Anyone with the link can view', then retry."
                    )
                    return out
                if resp.status_code == 404:
                    out["error"] = "Sheet not found — check the pasted link."
                    return out
                if resp.status_code >= 400:
                    out["error"] = f"Google returned HTTP {resp.status_code} — check the link and sharing."
                    return out
                first = ""
                async for chunk in resp.aiter_text():
                    first += chunk
                    if "\n" in first or len(first) > 65536:
                        break
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"Could not reach Google Sheets: {exc}"
        return out
    columns = parse_sheet_header_csv(first)
    if not columns:
        out["error"] = "The sheet's top row is empty — put the column names (Name, Phone, …) in row 1."
        return out
    out["columns"] = columns
    return out


def parse_form_questions(form_html: str) -> List[Dict[str, str]]:
    """Best-effort extraction of ``[{entry_id, title}]`` from a Form page (pure).

    Primary signal: ``name="entry.<digits>"`` inputs carrying an aria-label
    (server-rendered for accessibility). Fallback: ``data-params`` blobs that
    embed the numeric id next to the question title. Anything unparsed is
    simply missed — the UI always offers a manual entry-id override.
    """
    found: Dict[str, str] = {}
    html = form_html or ""
    for m in re.finditer(
        r'<(?:input|textarea)[^>]*name="entry\.(\d+)"[^>]*aria-label="([^"]+)"',
        html,
    ):
        found.setdefault(m.group(1), m.group(2).strip())
    for m in re.finditer(
        r'<(?:input|textarea)[^>]*aria-label="([^"]+)"[^>]*name="entry\.(\d+)"',
        html,
    ):
        found.setdefault(m.group(2), m.group(1).strip())
    for m in re.finditer(r'%\.\@\.\[(\d+),\s*\[\["((?:[^"\\]|\\.)+)"', html):
        try:
            title = bytes(m.group(2), "utf-8").decode("unicode_escape")
        except Exception:  # noqa: BLE001
            title = m.group(2)
        found.setdefault(m.group(1), title.strip())
    return [{"entry_id": eid, "title": title} for eid, title in found.items()]


async def fetch_form_questions(form_url: str) -> Dict[str, Any]:
    """Fetch a linked Form's questions for auto-linking (read-only, keyless)."""
    out: Dict[str, Any] = {"questions": [], "error": ""}
    submit_url = form_response_url(form_url or "")
    if not submit_url:
        out["error"] = "That doesn't look like a Google Form responder link (open the Form → Send → copy the link, not the edit link)."
        return out
    view_url = submit_url.replace("/formResponse", "/viewform")
    try:
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(view_url)
        if resp.status_code >= 400:
            out["error"] = f"The form couldn't be opened (HTTP {resp.status_code})."
            return out
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"Could not reach Google Forms: {exc}"
        return out
    out["questions"] = parse_form_questions(resp.text)
    if not out["questions"]:
        out["error"] = "Opened the form but couldn't detect its questions — map the entry ids manually (open the form, inspect a question: entry.<digits>)."
    return out


def _norm_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def suggest_mapping(
    columns: List[str], questions: List[Dict[str, str]]
) -> Dict[str, str]:
    """Auto-link sheet columns → Form entry ids by title (pure, testable).

    Exact normalized match wins; otherwise a contains-match either way.
    Returns ``{column_header: entry_id}`` for confident matches only.
    """
    suggestions: Dict[str, str] = {}
    normed = [(q["entry_id"], _norm_label(q.get("title", ""))) for q in questions]
    for col in columns:
        ncol = _norm_label(col)
        if not ncol:
            continue
        exact = [eid for eid, nq in normed if nq and nq == ncol]
        if len(exact) == 1:
            suggestions[col] = exact[0]
            continue
        if exact:
            continue  # ambiguous — let the human decide
        contains = [eid for eid, nq in normed if nq and (ncol in nq or nq in ncol)]
        if len(contains) == 1:
            suggestions[col] = contains[0]
    return suggestions


async def apply_niche_template(    db: AsyncSession, app: App, niche: str
) -> List[LeadField]:
    """Replace an app's fields with a niche template. Raises ValueError if unknown."""
    if niche not in NICHE_TEMPLATES:
        raise ValueError(f"Unknown niche '{niche}'. Choose from: {', '.join(sorted(NICHE_TEMPLATES))}.")
    existing = (
        await db.execute(select(LeadField).where(LeadField.app_id == app.id))
    ).scalars().all()
    for row in existing:
        await db.delete(row)
    rows: List[LeadField] = []
    for pos, spec in enumerate(NICHE_TEMPLATES[niche]):
        row = LeadField(
            app_id=app.id,
            name=spec["name"],
            field_type=spec["field_type"],
            required=bool(spec.get("required", True)),
            position=pos,
        )
        db.add(row)
        rows.append(row)
    await db.commit()
    for row in rows:
        await db.refresh(row)
    return rows


def _merge_slot(
    field_name: str, field_type: str, value: str, data: Dict[str, str]
) -> None:
    """Store one extracted value after type validation (invalid ⇒ not stored)."""
    value = (value or "").strip()[:500]
    if not value:
        return
    if field_type == "email" and not is_valid_email(value):
        return
    if field_type == "phone" and not is_valid_phone(value):
        return
    data[field_name] = value


async def maybe_append_lead_followup(
    db: AsyncSession,
    app: App,
    session_id: Optional[str],
    visitor_text: str,
) -> str:
    """Compute the lead-capture suffix for an already-generated answer.

    Returns ``""`` (no-op) when: toggle OFF, no session, no fields defined,
    lead already complete, or on ANY internal error. Otherwise returns either
    a one-question follow-up (``"\\n\\n..."``) or a saved-confirmation suffix.
    Persists partial/complete :class:`Lead` rows; submits to the linked Form
    exactly once per session. Never raises.
    """
    try:
        if not getattr(app, "lead_capture_enabled", False):
            return ""
        if not session_id:
            return ""  # Stateless requests can't be tracked per visitor.
        fields = (
            await db.execute(
                select(LeadField)
                .where(LeadField.app_id == app.id)
                .order_by(LeadField.position, LeadField.name)
            )
        ).scalars().all()
        if not fields:
            return ""
        lead = (
            await db.execute(
                select(Lead)
                .where(Lead.app_id == app.id, Lead.session_id == session_id)
                .order_by(Lead.created_at.desc())
            )
        ).scalars().first()
        if lead is not None and lead.status == "complete":
            return ""  # Already saved — never nag again.
        if lead is None:
            lead = Lead(app_id=app.id, session_id=session_id, status="partial", data={})
            db.add(lead)
        data: Dict[str, str] = dict(lead.data or {})

        specs = [
            {"name": f.name, "field_type": f.field_type, "required": f.required}
            for f in fields
        ]
        extracted = await extract_slots(visitor_text or "", specs)
        by_name = {f.name: f for f in fields}
        for name, value in extracted.items():
            field = by_name.get(name)
            if field is not None:
                _merge_slot(name, field.field_type, value, data)

        missing = [
            f for f in fields
            if f.required and not (data.get(f.name) or "").strip()
        ]
        lead.data = data
        if not missing:
            lead.status = "complete"
            suffix_name = next(
                (data[f.name] for f in fields
                 if (f.field_type == "name" or (f.field_type == "text" and "name" in f.name.lower()))
                 and data.get(f.name)),
                "",
            )
            saved_bit = f"Thanks {suffix_name}! " if suffix_name else "Thanks! "
            if not lead.sheet_row_synced and getattr(app, "lead_form_url", None):
                entry_map = {
                    f.name: (f.form_entry_id or "") for f in fields
                }
                ok = await submit_lead_to_sheet(app.lead_form_url, entry_map, data)
                lead.sheet_row_synced = bool(ok)
            await db.commit()
            return f"\n\n{saved_bit}Your details have been saved ✅"
        await db.commit()
        first = missing[0]
        return f"\n\n{followup_question_for(first.name, first.field_type)}"
    except Exception as exc:  # noqa: BLE001 — lead capture must never break answers
        logger.warning("Lead capture hook failed open: %s", exc)
        try:
            await db.rollback()
        except Exception:  # noqa: BLE001
            pass
        return ""
