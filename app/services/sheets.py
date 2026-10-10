"""Google Sheets client over the authenticated Sheets API v4 (service account).

Replaces the old keyless tricks (CSV-export scraping, Form POSTs): every call
here goes through a service-account access token, so reads AND writes work on
any sheet shared with the account's email as Editor. No new runtime deps
beyond ``google-auth`` (token minting); the API itself is plain ``httpx``.

Key handling: the JSON key pastes once in the console and lives in the DB
(``apps.google_sa_key``) until removed — same at-rest practice as the
existing per-app LLM keys. Only ``client_email`` ever leaves the server
(display + sharing instructions); the private key is never returned or logged.
"""

import json
import logging
import time
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import httpx
from google.oauth2 import service_account

logger = logging.getLogger(__name__)

_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]
_TOKEN_URL = "https://oauth2.googleapis.com/token"

# In-memory access-token cache {client_email: (token, expires_at)} — tokens
# live ~1h; caching avoids a token round-trip on every chat turn or click.
_TOKEN_CACHE: Dict[str, tuple] = {}


class SheetsError(Exception):
    """Human-readable Sheets failure (sharing off, bad link, revoked key…)."""


def parse_sa_key(key_json: str) -> Dict[str, str]:
    """Validate pasted service-account JSON. Returns {client_email, project_id}.

    Raises ValueError with a UI-safe message when it's not a usable key.
    """
    try:
        info = json.loads((key_json or "").strip())
    except Exception:
        raise ValueError("That isn't valid JSON — paste the full service-account key file contents.") from None
    if not isinstance(info, dict) or info.get("type") != "service_account":
        raise ValueError("That JSON isn't a service-account key (expected \"type\": \"service_account\").")
    if not info.get("client_email") or not info.get("private_key"):
        raise ValueError("Key is missing client_email or private_key — download a fresh key from Google Cloud.")
    return {"client_email": info["client_email"], "project_id": info.get("project_id") or ""}


def _key_info(key_json: str) -> Dict[str, Any]:
    try:
        return json.loads(key_json or "")
    except Exception as exc:
        raise SheetsError("The saved Google key is corrupted — remove it and paste it again.") from exc


def _access_token(key_json: str) -> str:
    """Mint (and cache) an OAuth access token for the service account."""
    info = _key_info(key_json)
    email = info.get("client_email", "")
    now = time.time()
    cached = _TOKEN_CACHE.get(email)
    if cached and cached[1] - now > 120:
        return cached[0]
    try:
        creds = service_account.Credentials.from_service_account_info(
            info, scopes=_SCOPES
        )
        from google.auth.transport.requests import Request

        creds.refresh(Request())
    except Exception as exc:
        raise SheetsError(f"Google rejected the key ({exc}). Check the key and that the Sheets API is enabled.") from exc
    if not creds.token:
        raise SheetsError("Google issued no token — try again in a minute.")
    _TOKEN_CACHE[email] = (creds.token, now + 3500)
    return creds.token


def _friendly_http_error(status: int, email: str) -> SheetsError:
    if status == 404:
        return SheetsError("Spreadsheet not found — check the pasted link.")
    if status in (401, 403):
        return SheetsError(
            f"Google says no access — share the sheet with {email} as Editor, then retry."
        )
    if status == 400:
        return SheetsError("Google rejected the request (often a bad tab name) — check the tab.")
    return SheetsError(f"Google Sheets returned HTTP {status}.")


async def _api(key_json: str, method: str, path: str, body: Optional[dict] = None) -> dict:
    token = _access_token(key_json)
    url = f"https://sheets.googleapis.com/v4/spreadsheets/{path}"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            if method == "GET":
                resp = await client.get(url, headers={"Authorization": f"Bearer {token}"})
            else:
                resp = await client.post(url, headers={"Authorization": f"Bearer {token}"}, json=body or {})
    except Exception as exc:
        raise SheetsError(f"Could not reach Google Sheets: {exc}") from exc
    if resp.status_code >= 400:
        try:
            email = _key_info(key_json).get("client_email", "")
        except SheetsError:
            email = ""
        raise _friendly_http_error(resp.status_code, email)
    try:
        return resp.json()
    except Exception:
        return {}


def _quote_tab(tab: str) -> str:
    """Quote a tab name for A1 notation ('My Tab' → 'My Tab' wrapped)."""
    t = (tab or "").strip()
    if not t:
        return t
    escaped = t.replace("'", "''")
    if any(c in t for c in (" ", "'", "!", "-", "(", ")", "/")) or not t[0].isalpha():
        return f"'{escaped}'"
    return escaped


async def get_spreadsheet(key_json: str, spreadsheet_id: str) -> Dict[str, Any]:
    """Return {title, tabs[]} for a sheet the key can access. Raises SheetsError."""
    if not spreadsheet_id:
        raise SheetsError("No spreadsheet selected.")
    data = await _api(
        key_json,
        "GET",
        f"{spreadsheet_id}?fields=properties.title,sheets.properties.title",
    )
    title = ((data.get("properties") or {}).get("title")) or ""
    tabs = [
        (s.get("properties") or {}).get("title", "")
        for s in data.get("sheets", [])
        if (s.get("properties") or {}).get("title")
    ]
    if not tabs:
        raise SheetsError("The spreadsheet has no readable tabs.")
    return {"title": title, "tabs": tabs}


async def get_headers(key_json: str, spreadsheet_id: str, tab: str) -> List[str]:
    """Read row 1 of a tab → cleaned header names. Raises SheetsError."""
    if not tab:
        raise SheetsError("Pick a tab first.")
    rng = quote(f"{_quote_tab(tab)}!1:1", safe="!'()*,")
    data = await _api(key_json, "GET", f"{spreadsheet_id}/values/{rng}")
    rows = data.get("values") or []
    if not rows or not rows[0]:
        raise SheetsError(f"Tab '{tab}' has an empty top row — put the column names (Name, Phone, …) in row 1.")
    return [str(c).strip() for c in rows[0] if str(c).strip()][:50]


async def append_row(
    key_json: str, spreadsheet_id: str, tab: str, values: List[str]
) -> bool:
    """Append one row to a tab. Returns True; raises SheetsError otherwise."""
    if not tab:
        raise SheetsError("Pick a tab first.")
    rng = quote(f"{_quote_tab(tab)}", safe="!'()*,")
    await _api(
        key_json,
        "POST",
        f"{spreadsheet_id}/values/{rng}:append"
        "?valueInputOption=USER_ENTERED&insertDataOption=INSERT_ROWS",
        {"values": [values]},
    )
    return True


async def check_access(key_json: str, spreadsheet_id: str) -> Dict[str, Any]:
    """Read-only probe: title + tabs, or a human error. Never writes."""
    try:
        info = await get_spreadsheet(key_json, spreadsheet_id)
        return {"ok": True, "title": info["title"], "tabs": info["tabs"], "error": ""}
    except SheetsError as exc:
        return {"ok": False, "title": "", "tabs": [], "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 — never leak internals to the UI
        logger.warning("Sheets access check failed: %s", exc)
        return {"ok": False, "title": "", "tabs": [], "error": "Could not reach Google Sheets."}
