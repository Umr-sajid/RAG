"""Unit tests for Data Saving / lead capture pure logic (no DB, no network).

Run: /home/ubuntu/RAG/venv/bin/python -m pytest tests/test_leadcapture.py -q
"""

import asyncio
import sys

sys.path.insert(0, "/home/ubuntu/RAG-test")

from app.services import leadcapture


def run(coro):
    return asyncio.run(coro)


def test_validators():
    assert leadcapture.is_valid_email("ali@example.com")
    assert leadcapture.is_valid_email("a.b+1@sub.domain.co")
    assert not leadcapture.is_valid_email("not-an-email")
    assert not leadcapture.is_valid_email("a@b")
    assert not leadcapture.is_valid_email("")
    assert leadcapture.is_valid_phone("03001234567")
    assert leadcapture.is_valid_phone("+92 300 1234567")
    assert leadcapture.is_valid_phone("(0300) 123-4567")
    assert not leadcapture.is_valid_phone("123")
    assert not leadcapture.is_valid_phone("abcdefg")
    assert not leadcapture.is_valid_phone("")


def test_extract_sheet_id():
    assert leadcapture.extract_sheet_id(
        "https://docs.google.com/spreadsheets/d/1AbC-_xYz1234567890/edit"
    ) == "1AbC-_xYz1234567890"
    assert leadcapture.extract_sheet_id("https://docs.google.com/spreadsheets/d/ABC123/viewform") == "ABC123"
    assert leadcapture.extract_sheet_id("not a url") is None
    assert leadcapture.extract_sheet_id("") is None
    assert leadcapture.extract_sheet_id(None) is None


def test_form_response_url():
    assert leadcapture.form_response_url(
        "https://docs.google.com/forms/d/e/1FAIpQLSfABC/viewform"
    ) == "https://docs.google.com/forms/d/e/1FAIpQLSfABC/formResponse"
    assert leadcapture.form_response_url(
        "https://docs.google.com/forms/d/e/1FAIpQLSfABC/formResponse"
    ) == "https://docs.google.com/forms/d/e/1FAIpQLSfABC/formResponse"
    assert leadcapture.form_response_url("https://example.com/x") is None
    assert leadcapture.form_response_url("https://docs.google.com/forms/d/ABC/edit") is None
    assert leadcapture.form_response_url("") is None


def test_niche_templates_cover_all_niches():
    for niche in ("ecommerce", "appointment", "real_estate", "gym", "restaurant", "generic"):
        assert niche in leadcapture.NICHE_TEMPLATES, niche
        names = [f["name"] for f in leadcapture.NICHE_TEMPLATES[niche]]
        assert "Name" in names and "Phone" in names, niche
    # Commerce collects a product; booking collects a time instead.
    ecom_types = [f["field_type"] for f in leadcapture.NICHE_TEMPLATES["ecommerce"]]
    appt_types = [f["field_type"] for f in leadcapture.NICHE_TEMPLATES["appointment"]]
    assert "product" in ecom_types and "appointment_time" not in ecom_types
    assert "appointment_time" in appt_types and "product" not in appt_types


def test_followup_questions_are_niche_aware():
    assert "phone number" in leadcapture.followup_question_for("Phone", "phone")
    assert "email" in leadcapture.followup_question_for("Email", "email").lower()
    assert "product" in leadcapture.followup_question_for("Product", "product").lower()
    q = leadcapture.followup_question_for("Preferred day & time", "appointment_time")
    assert "day and time" in q and "product" not in q
    assert leadcapture.followup_question_for("X", "weirdtype")  # never empty


def test_extract_slots_fast_path_needs_no_llm():
    # Phone + email are both regex-extracted; with no remaining fields the
    # LLM is never called (would raise if it were — no mock installed).
    fields = [
        {"name": "Phone", "field_type": "phone"},
        {"name": "Email", "field_type": "email"},
    ]
    found = run(leadcapture.extract_slots("call 03001234567 or me@x.com", fields))
    assert found["Phone"] == "03001234567"
    assert found["Email"] == "me@x.com"


def test_extract_slots_llm_json_parsed(monkeypatch):
    async def fake_generate_answer(**kwargs):
        assert kwargs["max_tokens"] <= 250
        return {"answer": '{"Name": "Ahmed", "Service": "haircut"}', "tokens_in": 1, "tokens_out": 1}

    monkeypatch.setattr(leadcapture, "generate_answer", fake_generate_answer)
    fields = [
        {"name": "Name", "field_type": "text"},
        {"name": "Service", "field_type": "choice"},
    ]
    found = run(leadcapture.extract_slots("I am Ahmed, need a haircut", fields))
    assert found == {"Name": "Ahmed", "Service": "haircut"}


def test_extract_slots_llm_failure_fails_open(monkeypatch):
    async def boom(**kwargs):
        raise RuntimeError("llm down")

    monkeypatch.setattr(leadcapture, "generate_answer", boom)
    fields = [{"name": "Name", "field_type": "text"}]
    assert run(leadcapture.extract_slots("I am Ahmed", fields)) == {}


def test_merge_slot_validates_types():
    data = {}
    leadcapture._merge_slot("Email", "email", "bad-email", data)
    assert "Email" not in data
    leadcapture._merge_slot("Email", "email", "ok@x.com", data)
    assert data["Email"] == "ok@x.com"
    leadcapture._merge_slot("Phone", "phone", "abc", data)
    assert "Phone" not in data
    leadcapture._merge_slot("Phone", "phone", "03001234567", data)
    assert data["Phone"] == "03001234567"
    leadcapture._merge_slot("Product", "product", "  black hoodie  ", data)
    assert data["Product"] == "black hoodie"
