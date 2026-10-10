"""Lead capture / Data Saving service (fully additive module).

Nothing in here touches retrieval, reranking, generation, caching, or any
existing query logic. The single integration point is
:func:`maybe_append_lead_followup`, which computes an append-only text suffix
for the already-generated answer. It is called from a fail-open wrapper
around the query endpoint: toggle OFF (the default) short-circuits to ``""``
with zero extra LLM calls, and ANY internal error returns ``""`` so the
visitor always gets the normal RAG answer.

How a row reaches Google Sheets: the company pastes a service-account JSON key
once (stored on the app row until removed) and shares their sheet with the
account's email as Editor. Completed leads are appended straight into the
saved sheet + tab via the authenticated Sheets API (:mod:`app.services.sheets`),
in the saved column order. No Form, no scraping, no per-lead credentials.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import App, Lead, LeadField, Message, SheetConnection
from app.services.generation import generate_answer

logger = logging.getLogger(__name__)

LEAD_FIELD_TYPES = frozenset(
    {"text", "phone", "email", "product", "appointment_time", "date", "choice", "note"}
)

# AI-output slots a sheet column can be mapped to (n8n-style). The bot
# collects one value per mapped slot conversationally; "Ignore" (handled
# client-side by omitting the column) means the column is skipped.
LEAD_SLOTS = ("name", "phone", "email", "order_id", "generic_id", "product", "service", "appointment_time", "date", "quantity", "note")

LEAD_SLOT_LABELS = {
    "name": "Name",
    "phone": "Phone",
    "email": "Email",
    "order_id": "Order ID",
    "generic_id": "ID (general)",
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
    if slot == "order_id":
        return "What's your order ID?"
    if slot == "generic_id":
        return "Could you please share your ID?"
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


async def extract_slots(
    visitor_text: str,
    fields: List[Dict[str, Any]],
    known: Optional[Dict[str, str]] = None,
    recent: Optional[List[str]] = None,
) -> Dict[str, str]:
    """Pull ``{field_name: value}`` pairs out of one visitor message.

    Regex fast-path first (phone/email), then a single small LLM call for the
    rest (names, products, times…). ``known`` (already-stored values) is shown
    to the model so it can resolve pronouns ("make it blue" with known
    Product=red → Product=blue bag) and spot corrections. Fail-open: ANY
    failure returns whatever the fast path found (possibly ``{}``).
    Keys are always real field names.
    """
    found: Dict[str, str] = {}
    fast = _regex_fast_path(visitor_text)
    for f in fields:
        slot_hit = fast.get((f.get("field_type") or ""))
        if slot_hit and f["name"] not in found:
            found[f["name"]] = slot_hit
    remaining = [f for f in fields if f["name"] not in found]
    if not remaining or not (visitor_text or "").strip():
        return found
    spec = "\n".join(
        f"- {f['name']} ({f.get('field_type', 'text')})" for f in remaining
    )
    known_lines = "\n".join(
        f"- {k}: {v}" for k, v in (known or {}).items() if (v or "").strip()
    )
    context = f"FIELDS:\n{spec}"
    if known_lines:
        context += f"\nALREADY KNOWN (do not repeat these unless the message changes them):\n{known_lines}"
    recent_lines = [r.strip() for r in (recent or []) if (r or "").strip()][:3]
    if recent_lines:
        context += "\nRECENT VISITOR MESSAGES (to resolve it/that/this):\n" + "\n".join(
            f"- {r[:200]}" for r in recent_lines
        )
    system = (
        "You extract structured slot values from ONE visitor chat message for "
        "lead capture. Reply with ONLY a JSON object mapping the exact field "
        "names below to the values stated in the message. Resolve pronouns "
        "(it/that/this) to the most plausible field; if the message corrects "
        "or replaces a known value, include the NEW value. Omit fields the "
        "message does not mention. Empty string values are forbidden — omit "
        "instead. No explanations, no markdown, JSON only."
    )
    try:
        res = await generate_answer(
            query=visitor_text,
            context=context,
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


async def append_lead_to_sheet(
    key_json: str,
    spreadsheet_id: str,
    tab: str,
    headers: List[str],
    data: Dict[str, str],
) -> bool:
    """Append one collected lead as a row via the authenticated Sheets client.

    Values follow ``headers`` order (the saved column mapping); unmapped
    columns are written empty. Returns True on success, False on ANY failure
    (sharing revoked, quota, network) — a failed write must never break chat.
    """
    try:
        from app.services.sheets import append_row

        values = [(data.get(h) or "") for h in headers]
        if not any(v.strip() for v in values):
            return False
        return await append_row(key_json, spreadsheet_id, tab, values)
    except Exception as exc:  # noqa: BLE001 — sheet outage must not break chat
        logger.warning("Lead sheet append failed: %s", exc)
        return False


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


_CORRECTION_RE = re.compile(
    r"\b(change|update|correction|correct|actually|instead|rather|switch|"
    r"make it|new one|wrong|mistake|sorry|i meant|not that|meant)\b",
    re.IGNORECASE,
)

_SLOT_WORDS = {
    "name": ["name"],
    "phone": ["phone", "mobile", "number", "tel", "contact", "whatsapp"],
    "email": ["email", "e-mail", "mail"],
    "order_id": ["order id", "order number", "order no", "order#", "ord-", "order"],
    "generic_id": ["cnic", "reference", "customer id", "booking id", "account number", " id "],
    "product": ["product", "item", "buy", "purchase"],
    "service": ["service"],
    "appointment_time": ["time", "slot", "appointment", "booking", "reservation", "schedule", "timing"],
    "date": ["date", "day"],
    "quantity": ["quantity", "qty", "many", "much", "guest", "count"],
    "note": ["note", "message", "comment", "remark", "detail"],
}


def _match_correction_slot(text: str, fields: List[Any]) -> Optional[Any]:
    """Free keyword match of a clarification reply onto a mapped field (pure).

    Header substring wins ("product" → the Product column); otherwise slot
    keywords ("my number" → the phone column). Returns the field or None.
    """
    t = (text or "").lower()
    for f in fields:
        header = (f.name or "").strip()
        if len(header) >= 3 and header.lower() in t:
            return f
    for f in fields:
        words = _SLOT_WORDS.get((f.field_type or "").lower(), [])
        if any(w in t for w in words):
            return f
    return None


def _clarification_question(fields: List[Any]) -> str:
    """Deterministic fallback when a correction can't be auto-mapped (free)."""
    names = [f.name for f in fields if f.required][:6] or [f.name for f in fields][:6]
    return "Sure — which detail should I update: " + ", ".join(names) + "?"


def _match_field(by_name: Dict[str, Any], key: str) -> Optional[Any]:
    """Find the mapped field for an extracted key (exact, then case-insensitive).

    Small LLMs often lowercase JSON keys ("product" vs the "Product" header);
    without this the value is silently dropped and change-detection misses.
    """
    if not key:
        return None
    field = by_name.get(key)
    if field is not None:
        return field
    lowered = key.strip().lower()
    for name, field in by_name.items():
        if name.strip().lower() == lowered:
            return field
    return None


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


_GREETING_LIKE_RE = re.compile(
    r"^(hi+|hii+|hello+|hey+|yo|salam|salaam|aoa|thanks?|thank\s*you|thx|"
    r"shukriya|ok|okay|great|good|nice|bye|goodbye|yes|yeah|yep|sure|no|nah)\W*$",
    re.IGNORECASE,
)


def _is_greeting_like(text: str) -> bool:
    """True for pure smalltalk (thanks/ok/hi/bye…) — never a data answer."""
    return bool((text or "").strip()) and bool(_GREETING_LIKE_RE.match((text or "").strip()))


def _mentions_other_slot(
    text: str, pending_slot: str, by_name: Dict[str, Any]
) -> bool:
    """True when the reply explicitly names data for a DIFFERENT slot.

    "Sara, my order id is X" while Name is pending must go to the LLM —
    otherwise the whole sentence lands in Name. Purely local: zero tokens.
    """
    t = (text or "").lower()
    for name, f in by_name.items():
        slot = (f.field_type or "")
        if slot == (pending_slot or ""):
            continue
        header = (name or "").strip().lower()
        if len(header) >= 4 and header in t:
            return True
        if any(w in t for w in _SLOT_WORDS.get(slot.lower(), [])):
            return True
    return False


def _is_simple_answer(
    text: str,
    pending_slot: str,
    fast: Dict[str, str],
    by_name: Optional[Dict[str, Any]] = None,
) -> bool:
    """True when the reply is most likely a direct answer to the asked slot.

    Short, no question marks, no phone/email belonging to a different slot,
    and no labeled data for another slot (that signals a multi-value message,
    which needs the LLM path). Purely local: zero tokens.
    """
    t = (text or "").strip()
    if not t or len(t) > 300 or "?" in t:
        return False
    if len(t.split()) > 30:
        return False
    if _is_greeting_like(t):
        return False
    foreign = [s for s in ("phone", "email") if s in fast and s != (pending_slot or "")]
    if foreign:
        return False
    if by_name and _mentions_other_slot(t, pending_slot, by_name):
        return False
    return True


def _clean_direct_answer(text: str, slot: str) -> str:
    """Strip conversational wrappers so a direct answer is storable as-is.

    "My name is Ahmed" → "Ahmed"; "I want the red handbag" → "red handbag".
    Returns "" when nothing storable remains. Purely local: zero tokens.
    """
    t = re.sub(r"\s+", " ", (text or "").strip().strip("\"'")).strip()
    t = re.sub(r"^(hi|hello|hey|salam)[,!\s]+", "", t, flags=re.IGNORECASE)
    t = re.sub(
        r"^(please\s+)?(my\s+)?(full\s+)?name\s+is\s+", "", t, flags=re.IGNORECASE
    )
    t = re.sub(
        r"^(i am|i'm|\bim\b|this is|it'?s|call me)\s+", "", t, flags=re.IGNORECASE
    )
    if slot == "name":
        t = re.sub(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", "", t)
        t = re.sub(r"\+?\d[\d\s\-()]{6,}\d", "", t)
        t = re.sub(r"\s+", " ", t)
    elif slot in ("product", "service"):
        t = re.sub(
            r"^(i want( to (order|buy|get))?|i need|i'?d like|i would like|"
            r"please (give|send) me|give me|send me|order|buy|"
            r"(my|the)\s+(order|product|service|request)\s+is)\s+",
            "",
            t,
            flags=re.IGNORECASE,
        )
    elif slot in ("order_id", "generic_id"):
        t = re.sub(
            r"^((my\s+)?(order\s*(id|number|no|#)?|id|reference|cnic)\s+"
            r"(is\s+)?|it'?s\s+|this is\s+)",
            "",
            t,
            flags=re.IGNORECASE,
        )
    elif slot in ("appointment_time", "date", "quantity"):
        t = re.sub(
            r"^((my|the|preferred)\s+\w+\s+is|it'?s)\s+", "", t, flags=re.IGNORECASE
        )
    t = t.strip().strip("\"'").strip(" ,.-").strip()
    if not t or _is_greeting_like(t):
        return ""
    return t[:500]


_SEG_SPLIT_RE = re.compile(r"\s*(?:,|;|\band\b)\s*", re.IGNORECASE)
_DAY_WORDS = (
    "monday tuesday wednesday thursday friday saturday sunday today "
    "tomorrow tonight morning evening afternoon weekend"
).split()
_NUMBER_WORDS = (
    "one two three four five six seven eight nine ten eleven twelve"
).split()


def _segment_slot_match(seg: str, by_name: Dict[str, Any]) -> Optional[tuple]:
    """Match ONE comma/and-separated segment to (header, value) or None (pure).

    Label-led segments ("my order id is X", "name: Sara") map deterministically;
    date/time/quantity matches additionally require a digit or day/number word
    so prose ("many thanks") never lands in a slot. Free: zero tokens.
    """
    s = seg.strip().strip("\"'").strip()
    if not s:
        return None
    pm = re.search(r"\+?\d[\d\s\-()]{6,}\d", s)
    em = re.search(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", s)
    for name, f in by_name.items():
        slot = (f.field_type or "").lower()
        if slot == "phone" and pm and is_valid_phone(pm.group(0)):
            return (name, pm.group(0).strip())
        if slot == "email" and em:
            return (name, em.group(0))
    for name, f in by_name.items():
        slot = (f.field_type or "").lower()
        words = sorted(
            set([(name or "").lower()] + _SLOT_WORDS.get(slot, [])),
            key=len,
            reverse=True,
        )
        for w in words:
            if len(w) < 3:
                continue
            m = re.match(
                r"^(?:my\s+|the\s+)?" + re.escape(w) + r"\s*(?:is\s+|:|-)?\s*(.+)$",
                s,
                flags=re.IGNORECASE,
            )
            if not m or not m.group(1).strip():
                continue
            val = _clean_direct_answer(m.group(1), slot) or m.group(1).strip()[:500]
            if slot in ("date", "appointment_time"):
                blob = val.lower()
                if not (re.search(r"\d", blob) or any(d in blob for d in _DAY_WORDS)):
                    continue
            if slot == "quantity":
                blob = val.lower()
                if not (re.search(r"\d", blob) or any(n in blob for n in _NUMBER_WORDS)):
                    continue
            if val:
                return (name, val)
    return None


def _split_assign(
    text: str,
    specs: List[Dict[str, Any]],
    by_name: Dict[str, Any],
    pending_name: Optional[str],
) -> tuple:
    """Deterministic multi-value split (free). Returns (assigned, has_residue).

    "Sara, my order id is ORD-5" → both halves mapped, no LLM. A single
    leftover goes to the pending slot; anything else left means residue and
    the caller falls back to the LLM (merged over these, never losing them).
    """
    segs = [s for s in _SEG_SPLIT_RE.split(text or "") if s.strip()]
    if len(segs) < 2:
        return {}, True
    assigned: Dict[str, str] = {}
    leftovers: List[str] = []
    for seg in segs:
        hit = _segment_slot_match(seg, by_name)
        if hit:
            assigned.setdefault(hit[0], hit[1])
        else:
            leftovers.append(seg)
    residue = True
    if not leftovers:
        residue = False
    elif len(leftovers) == 1 and pending_name and pending_name not in assigned:
        f = by_name.get(pending_name)
        v = _clean_direct_answer(leftovers[0], f.field_type) if f else ""
        if v:
            assigned[pending_name] = v
            residue = False
    return assigned, residue


async def _assign_slots(
    text: str,
    specs: List[Dict[str, Any]],
    by_name: Dict[str, Any],
    pending_header: Optional[str],
    known: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Hybrid slot assignment — free paths first, paid LLM call only if needed.

    1. If the bot just asked for a slot and the reply is a simple answer,
       assign it directly (zero tokens).
    2. Phone/email patterns are always picked up by regex (zero tokens),
       including bonus values mentioned alongside the answer.
    3. Only complex messages (questions, long text, multi-value) go to one
       small LLM extraction call (≤200 output tokens on the cheap default
       model) — and only while the toggle is ON and the lead is incomplete.
    """
    assigned: Dict[str, str] = {}
    fast = _regex_fast_path(text)
    pending = by_name.get(pending_header or "") if pending_header else None
    if pending is not None and _is_simple_answer(text, pending.field_type, fast, by_name):
        slot = pending.field_type
        if slot == "phone":
            value = fast.get("phone") or (text.strip() if is_valid_phone(text.strip()) else "")
        elif slot == "email":
            value = fast.get("email") or (text.strip() if is_valid_email(text.strip()) else "")
        else:
            value = _clean_direct_answer(text, slot)
        if value:
            assigned[pending.name] = value
        return assigned
    # Complex message: deterministic segment split first (free); the LLM only
    # handles residue, merged over the split so nothing found is ever lost.
    split, residue = _split_assign(
        text, specs, by_name, pending.name if pending else None
    )
    if not residue:
        return split
    llm = await extract_slots(text, specs, known=known)
    merged = dict(split)
    merged.update(llm)
    return merged


async def _submit_completed_lead(
    app: App,
    conn: Optional[SheetConnection],
    fields: List[Any],
    data: Dict[str, str],
    lead: Lead,
) -> None:
    """Append a completed lead to the active sheet (at most once per lead).

    No key, no active sheet, or submit cap reached ⇒ silently local-only.
    Mutates ``lead`` (synced flag + counter); the caller commits.
    """
    if lead.sheet_row_synced or (lead.submit_count or 0) >= 2:
        return
    key_json = getattr(app, "google_sa_key", None)
    if not conn or not key_json:
        return
    try:
        ok = await append_lead_to_sheet(
            key_json,
            conn.spreadsheet_id,
            conn.tab_name or "",
            [f.name for f in fields],
            data,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Lead sheet append failed: %s", exc)
        ok = False
    if ok:
        lead.sheet_row_synced = True
        lead.submit_count = (lead.submit_count or 0) + 1


async def maybe_append_lead_followup(
    db: AsyncSession,
    app: App,
    session_id: Optional[str],
    visitor_text: str,
) -> str:
    """Compute the lead-capture suffix for an already-generated answer.

    How the AI outcome reaches the sheet, and what it costs:

    * The bot asks for ONE missing slot per turn and remembers it
      (``Lead.pending_slot``). A short direct reply is assigned to that slot
      with zero LLM calls; phone/email are regex-matched, also free.
    * ONE small LLM call (≤200 output tokens, cheap default model) happens
      only for complex messages (multi-value, questions, long text) — and
      only while the toggle is ON, a session exists, and the lead is
      incomplete. Nothing here runs when the toggle is OFF.
    * Rows are appended once per session to the app's ACTIVE sheet connection
      (``apps.lead_connection_id``) via the authenticated Sheets client, in
      the saved column order (submit cap 2: initial + correction). No key, no
      active sheet, or no mapping ⇒ local-only (CSV still works). After
      completion, chit-chat is ignored; a message carrying genuinely different
      data (another product/name) starts ONE new lead row instead of
      spamming — capped at 3 completed leads per session.

    Returns ``""`` (no-op) on ANY internal error. Never raises.
    """
    try:
        if not getattr(app, "lead_capture_enabled", False):
            return ""
        if not session_id:
            return ""  # Stateless requests can't be tracked per visitor.
        conn = None
        conn_id = getattr(app, "lead_connection_id", None)
        if conn_id:
            try:
                maybe_conn = await db.get(SheetConnection, conn_id)
            except Exception:  # noqa: BLE001
                maybe_conn = None
            if maybe_conn is not None and str(maybe_conn.app_id) == str(app.id):
                conn = maybe_conn
            else:
                return ""  # Active sheet was deleted — pause collection safely.
        if conn is not None:
            fields = (
                await db.execute(
                    select(LeadField)
                    .where(
                        LeadField.app_id == app.id,
                        LeadField.sheet_connection_id == conn.id,
                    )
                    .order_by(LeadField.position, LeadField.name)
                )
            ).scalars().all()
        else:
            # No active sheet: legacy app-level fields, local-only capture.
            fields = (
                await db.execute(
                    select(LeadField)
                    .where(
                        LeadField.app_id == app.id,
                        LeadField.sheet_connection_id.is_(None),
                    )
                    .order_by(LeadField.position, LeadField.name)
                )
            ).scalars().all()
        if not fields:
            return ""
        by_name = {f.name: f for f in fields}
        specs = [
            {"name": f.name, "field_type": f.field_type, "required": f.required}
            for f in fields
        ]
        text = (visitor_text or "").strip()

        rows = (
            await db.execute(
                select(Lead)
                .where(Lead.app_id == app.id, Lead.session_id == session_id)
                .order_by(Lead.created_at.desc())
            )
        ).scalars().all()
        partials = [r for r in rows if r.status != "complete"]
        completes = [r for r in rows if r.status == "complete"]
        lead = partials[0] if partials else None
        pre_merged: Optional[Dict[str, str]] = None

        recent: List[str] = []
        try:
            recent_rows = (
                await db.execute(
                    select(Message.content)
                    .where(
                        Message.app_id == app.id,
                        Message.session_id == session_id,
                        Message.role == "user",
                    )
                    .order_by(Message.id.desc())
                    .limit(4)
                )
            ).scalars().all()
            recent = [c for c in recent_rows if (c or "").strip() != text][:3]
        except Exception:  # noqa: BLE001 — recent context is optional
            recent = []

        if lead is None and completes:
            # Post-completion message: react ONLY to genuinely new data.
            latest = completes[0]
            stored: Dict[str, str] = dict(latest.data or {})
            if not _is_greeting_like(text) and len(completes) < 3:
                extracted = await extract_slots(text, specs, known=stored, recent=recent)
                logger.info("Lead post-completion extraction for session %s: %s", session_id, extracted)
                diff: Dict[str, str] = {}
                for name, value in extracted.items():
                    field = _match_field(by_name, name)
                    if field is None:
                        continue
                    trial = dict(stored)
                    _merge_slot(field.name, field.field_type, value, trial)
                    if (trial.get(field.name) or "") != (stored.get(field.name) or "") and trial.get(field.name):
                        diff[field.name] = trial[field.name]
                if diff:
                    merged = dict(stored)
                    merged.update(diff)
                    lead = Lead(
                        app_id=app.id,
                        session_id=session_id,
                        status="partial",
                        data=merged,
                        pending_slot=None,
                        submit_count=0,
                    )
                    db.add(lead)
                    pre_merged = merged
                elif _CORRECTION_RE.search(text):
                    # Correction framing but nothing extractable (e.g. bare
                    # "make it blue" that the small model can't resolve): ask
                    # WHICH detail to update instead of guessing. Free,
                    # deterministic, zero wrong-field risk.
                    lead = Lead(
                        app_id=app.id,
                        session_id=session_id,
                        status="partial",
                        data=dict(stored),
                        pending_slot="__clarify__",
                        submit_count=0,
                    )
                    db.add(lead)
                    await db.commit()
                    return f"\n\n{_clarification_question(fields)}"
                elif (
                    not latest.sheet_row_synced
                    and (latest.submit_count or 0) == 0
                ):
                    # Late sync: key/sheet was connected after the save.
                    # One attempt only.
                    await _submit_completed_lead(app, conn, fields, stored, latest)
                    if latest.sheet_row_synced:
                        await db.commit()
            if lead is None:
                return ""  # Chit-chat or identical repeat — never resend.
        if lead is None:
            lead = Lead(
                app_id=app.id,
                session_id=session_id,
                status="partial",
                data={},
                pending_slot=None,
                submit_count=0,
            )
            db.add(lead)
            data: Dict[str, str] = {}
        else:
            data = dict(lead.data or {})

        if pre_merged is None:
            # Clarification reply: free keyword match onto the right column.
            if lead.pending_slot == "__clarify__":
                hit = _match_correction_slot(text, fields)
                if hit is not None:
                    lead.pending_slot = hit.name
                    await db.commit()
                    return f"\n\n{followup_question_for(hit.name, hit.field_type)}"
            # Guard a stale pending pointer (columns were remapped meanwhile).
            # NOTE: the pending slot may already hold a value (correction
            # flow overwrites it) — only the field's existence matters.
            pending_ok = lead.pending_slot in by_name
            extracted = await _assign_slots(
                text, specs, by_name, lead.pending_slot if pending_ok else None,
                known=data,
            )
            logger.info("Lead slot assignment for session %s: %s", session_id, extracted)
            for name, value in extracted.items():
                field = _match_field(by_name, name)
                if field is not None:
                    _merge_slot(field.name, field.field_type, value, data)
        else:
            data = dict(pre_merged)

        missing = [
            f for f in fields
            if f.required and not (data.get(f.name) or "").strip()
        ]
        lead.data = data
        if not missing:
            lead.status = "complete"
            lead.pending_slot = None
            if any(dict(c.data or {}) == data for c in completes):
                # Identical to an already-saved row (unparseable clarification
                # reply, repeat, …): drop this redundant copy — never store a
                # duplicate, never resend, never falsely confirm. The RAG
                # answer stands on its own.
                await db.delete(lead)
                await db.commit()
                return ""
            suffix_name = next(
                (data[f.name] for f in fields
                 if (f.field_type == "name" or (f.field_type == "text" and "name" in f.name.lower()))
                 and data.get(f.name)),
                "",
            )
            saved_bit = f"Thanks {suffix_name}! " if suffix_name else "Thanks! "
            await _submit_completed_lead(app, conn, fields, data, lead)
            await db.commit()
            return f"\n\n{saved_bit}Your details have been saved ✅"
        lead.pending_slot = missing[0].name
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
