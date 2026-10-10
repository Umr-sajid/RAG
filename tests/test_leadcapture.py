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


def test_slot_followup_phrasing():
    assert "name" in leadcapture.followup_question_for("Customer", "name").lower()
    assert "service" in leadcapture.followup_question_for("Service", "service").lower()
    assert "how many" in leadcapture.followup_question_for("Qty", "quantity").lower()
    # legacy types still phrased, never empty
    assert leadcapture.followup_question_for("Service", "choice")
    assert leadcapture.followup_question_for("Anything", "text")


def test_parse_sheet_header_csv():
    assert leadcapture.parse_sheet_header_csv("Name,Phone,Email\nAli,0300,x@y.com\n") == ["Name", "Phone", "Email"]
    assert leadcapture.parse_sheet_header_csv('"Full Name","Phone Number"\n') == ["Full Name", "Phone Number"]
    assert leadcapture.parse_sheet_header_csv("Name,,\n") == ["Name"]  # empties dropped
    assert leadcapture.parse_sheet_header_csv("") == []
    assert len(leadcapture.parse_sheet_header_csv(",".join(f"C{i}" for i in range(100)))) == 50  # capped


def test_parse_form_questions():
    html = (
        '<input type="text" name="entry.111" aria-label="Your Name">'
        '<textarea name="entry.222" aria-label="Phone number"></textarea>'
        '<input type="text" name="entry.333">'
    )
    qs = leadcapture.parse_form_questions(html)
    by_id = {q["entry_id"]: q["title"] for q in qs}
    assert by_id["111"] == "Your Name"
    assert by_id["222"] == "Phone number"
    assert "333" not in by_id  # no label, no title
    assert leadcapture.parse_form_questions("") == []


def test_suggest_mapping():
    cols = ["Name", "Phone Number", "Email", "Product", "Notes"]
    qs = [
        {"entry_id": "1", "title": "Name"},
        {"entry_id": "2", "title": "Phone"},
        {"entry_id": "3", "title": "Email address"},
        {"entry_id": "4", "title": "Which product?"},
        {"entry_id": "5", "title": "Unrelated question"},
    ]
    s = leadcapture.suggest_mapping(cols, qs)
    assert s["Name"] == "1"
    assert s["Phone Number"] == "2"  # contains-match
    assert s["Email"] == "3"
    assert s["Product"] == "4"
    assert "Notes" not in s
    # ambiguous duplicates are skipped, not guessed
    amb = leadcapture.suggest_mapping(["Phone"], [
        {"entry_id": "1", "title": "Phone"}, {"entry_id": "2", "title": "Phone"},
    ])
    assert amb == {}


def test_fetch_sheet_headers_bad_link():
    res = run(leadcapture.fetch_sheet_headers("not a sheet link"))
    assert res["columns"] == [] and "Sheet link" in res["error"]


def test_fetch_form_questions_bad_link():
    res = run(leadcapture.fetch_form_questions("https://example.com/nope"))
    assert res["questions"] == [] and "Form" in res["error"]


def test_greeting_like():
    assert leadcapture._is_greeting_like("thanks!")
    assert leadcapture._is_greeting_like("  OK  ")
    assert leadcapture._is_greeting_like("hello")
    assert not leadcapture._is_greeting_like("Thanks, anything else?")
    assert not leadcapture._is_greeting_like("03001234567")
    assert not leadcapture._is_greeting_like("")


def test_clean_direct_answer():
    assert leadcapture._clean_direct_answer("My name is Ahmed Raza", "name") == "Ahmed Raza"
    assert leadcapture._clean_direct_answer("hello, I am Sara", "name") == "Sara"
    assert leadcapture._clean_direct_answer("Ali 03001234567", "name") == "Ali"
    assert leadcapture._clean_direct_answer("I want the red handbag", "product") == "the red handbag"
    assert leadcapture._clean_direct_answer("red handbag", "product") == "red handbag"
    assert leadcapture._clean_direct_answer("thanks!", "name") == ""
    assert leadcapture._clean_direct_answer("hello", "phone") == ""


def test_assign_slots_free_path_uses_no_llm(monkeypatch):
    def boom(**kwargs):
        raise AssertionError("LLM must not be called on a simple answer")

    monkeypatch.setattr(leadcapture, "generate_answer", boom)

    class F:
        def __init__(self, name, field_type):
            self.name = name
            self.field_type = field_type

    by = {"Customer": F("Customer", "name"), "Mobile": F("Mobile", "phone")}
    specs = [{"name": "Customer", "field_type": "name"}, {"name": "Mobile", "field_type": "phone"}]
    # pending name, simple reply -> direct assign, no LLM
    got = run(leadcapture._assign_slots("My name is Ahmed", specs, by, "Customer"))
    assert got == {"Customer": "Ahmed"}
    # pending phone, plain number -> direct assign, no LLM
    got = run(leadcapture._assign_slots("03001234567", specs, by, "Mobile"))
    assert got == {"Mobile": "03001234567"}


def test_assign_slots_complex_falls_back_to_llm(monkeypatch):
    async def fake_generate_answer(**kwargs):
        return {"answer": '{"Order": "blue shirt"}', "tokens_in": 1, "tokens_out": 1}

    monkeypatch.setattr(leadcapture, "generate_answer", fake_generate_answer)

    class F:
        def __init__(self, name, field_type):
            self.name = name
            self.field_type = field_type

    by = {"Order": F("Order", "product")}
    specs = [{"name": "Order", "field_type": "product"}]
    # multi-value looking message with a foreign phone -> LLM path
    got = run(leadcapture._assign_slots(
        "red handbag, and my number is 03001234567", specs, by, "Order"))
    assert got == {"Order": "blue shirt"}


def _mkfields():
    class F:
        def __init__(self, name, field_type, required=True):
            self.name = name
            self.field_type = field_type
            self.required = required
    return [F("Name", "name"), F("Phone", "phone"), F("Product", "product")]


def test_correction_framing_detected():
    assert leadcapture._CORRECTION_RE.search("actually make it blue")
    assert leadcapture._CORRECTION_RE.search("change my number instead")
    assert not leadcapture._CORRECTION_RE.search("thanks a lot!")
    assert not leadcapture._CORRECTION_RE.search("03001234567")


def test_match_correction_slot():
    fields = _mkfields()
    assert leadcapture._match_correction_slot("the product", fields).name == "Product"
    assert leadcapture._match_correction_slot("my number please", fields).name == "Phone"
    assert leadcapture._match_correction_slot("update email", fields) is None  # no email column
    assert leadcapture._match_correction_slot("blah blah xyz", fields) is None


def test_clarification_question():
    q = leadcapture._clarification_question(_mkfields())
    assert "Name" in q and "Phone" in q and "Product" in q


def test_order_and_generic_id_slots():
    assert "order" in leadcapture.followup_question_for("Order ID", "order_id").lower()
    q = leadcapture.followup_question_for("Customer ID", "generic_id")
    assert q and "id" in q.lower()
    assert leadcapture._clean_direct_answer("my order id is ORD-123", "order_id") == "ORD-123"
    assert leadcapture._clean_direct_answer("Order #12345", "order_id") == "#12345"
    assert leadcapture._clean_direct_answer("my id is 42", "generic_id") == "42"
    assert "order_id" in leadcapture.LEAD_SLOTS and "generic_id" in leadcapture.LEAD_SLOTS


def test_mapping_schema_accepts_new_slots():
    import sys
    sys.path.insert(0, "/home/ubuntu/RAG-test")
    from app.schemas import LeadMappingItem
    assert LeadMappingItem(header="Order ID", slot="order_id").slot == "order_id"
    assert LeadMappingItem(header="CNIC", slot="generic_id").slot == "generic_id"


def test_other_slot_mention_routes_to_llm(monkeypatch):
    async def fake_generate_answer(**kwargs):
        return {"answer": '{"Customer": "Sara", "Order": "ORD-5"}', "tokens_in": 1, "tokens_out": 1}

    monkeypatch.setattr(leadcapture, "generate_answer", fake_generate_answer)

    class F:
        def __init__(self, name, field_type):
            self.name = name
            self.field_type = field_type

    by = {"Customer": F("Customer", "name"), "Order": F("Order", "order_id")}
    specs = [
        {"name": "Customer", "field_type": "name"},
        {"name": "Order", "field_type": "order_id"},
    ]
    # labeled data for another slot -> LLM split, never stuffed whole into Name
    got = run(leadcapture._assign_slots(
        "Sara, my order id is ORD-5", specs, by, "Customer"))
    assert got == {"Customer": "Sara", "Order": "ORD-5"}
    # pure answer still free (LLM would raise)
    def boom(**kwargs):
        raise AssertionError("must stay free")

    monkeypatch.setattr(leadcapture, "generate_answer", boom)
    got = run(leadcapture._assign_slots("Sara", specs, by, "Customer"))
    assert got == {"Customer": "Sara"}


def test_split_assign_multi_value_free(monkeypatch):
    def boom(**kwargs):
        raise AssertionError("split must resolve without LLM")

    monkeypatch.setattr(leadcapture, "generate_answer", boom)

    class F:
        def __init__(self, name, field_type):
            self.name = name
            self.field_type = field_type

    by = {
        "Customer": F("Customer", "name"),
        "Mobile": F("Mobile", "phone"),
        "Order": F("Order", "order_id"),
    }
    specs = [
        {"name": "Customer", "field_type": "name"},
        {"name": "Mobile", "field_type": "phone"},
        {"name": "Order", "field_type": "order_id"},
    ]
    got, residue = leadcapture._split_assign(
        "Sara, my order id is ORD-88231", specs, by, "Customer")
    assert not residue
    assert got == {"Order": "ORD-88231", "Customer": "Sara"}
    # prose never lands in slots
    assert leadcapture._segment_slot_match("many thanks", by) is None
    assert leadcapture._segment_slot_match("call 03001234567", by) == ("Mobile", "03001234567")
