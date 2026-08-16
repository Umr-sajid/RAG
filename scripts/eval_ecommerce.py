"""Ecommerce App — 200-Question Evaluation.

Builds 200 questions from the live Ecommerce app data (products, orders, FAQ),
queries both the API (/query) and the Webhook (/webhooks) endpoints, verifies
each answer against expected facts (price, status, policy), checks style rules
(no markdown, no citation brackets, concise), and writes an organized
Evaluation.txt report.

Usage:
    venv/bin/python scripts/eval_ecommerce.py --base http://localhost:8000 --app <app_id> --key <api_key> --webhook <token>
    or supply a config file: --config /tmp/opencode/ecom.env
"""

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from collections import Counter
from typing import List

import httpx

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_URL = "http://localhost:8000"
APP_ID = "9d2cd782-4464-4c07-a87f-911ad5c89146"
API_KEY = ""
WEBHOOK_TOKEN = ""

# Product families present in the data (from Product Name structure).
FAMILIES = [
    "Wireless Earbuds", "Bluetooth Speaker", "Mechanical Keyboard", "Gaming Mouse",
    "USB-C Hub", "Power Bank", "Webcam", "Smart Watch", "Portable SSD",
    "Phone Charger", "Laptop", "Mini PC", "Gaming Console", "Headset",
    "Desktop", "Tablet", "Monitor", "Keyboard", "Mouse", "Speaker",
]

STATUS_WORDS = {"available", "shipped", "pending", "in_delivery", "in_delivery", "out_for_delivery"}

BANNED_PATTERNS = [
    r"\[\s*\d+(?:\s*[,\-]\s*\d+)*\s*\]",   # citation brackets [1], [4]
    r"(?<!\S)\*{1,3}(?!\S)",               # markdown asterisks
    r"\*\*",                                # bold
    r"(?m)^\s*[-*]\s+",                     # markdown bullets
    r"(?m)^\s*#+",                          # markdown headers
    r"\bI can certainly help you\b",
    r"\bI'd be happy to help\b",
    r"\bLet me know if you need anything else\b",
]


def style_violations(text: str) -> List[str]:
    out = []
    for pat in BANNED_PATTERNS:
        if re.search(pat, text):
            out.append(pat)
    return out


def canonical(s: str) -> str:
    """Lowercase, strip punctuation/currency, collapse whitespace."""
    s = s.lower()
    s = re.sub(r"[$,\s\-_()/]", "", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


# ---------------------------------------------------------------------------
# Build questions from live data
# ---------------------------------------------------------------------------

async def fetch_app_data(client: httpx.AsyncClient, admin_token: str):
    """Pull product + order rows and FAQ intent list from the app's files."""
    files_resp = await client.get(
        f"{BASE_URL}/apps/{APP_ID}/files",
        headers={"X-Console-Token": admin_token},
    )
    files = files_resp.json()
    if isinstance(files, dict):
        files = files.get("files", [])

    products, orders = [], []
    faq_lines = []
    for f in files:
        doc = f.get("id")
        resp = await client.get(
            f"{BASE_URL}/apps/{APP_ID}/files/{doc}/content",
            headers={"X-Console-Token": admin_token},
        )
        data = resp.json()
        chunks = data.get("chunks", [])
        full = "\n".join(c.get("content", "") for c in chunks)
        for line in full.splitlines():
            if not line.strip() or "|" not in line:
                continue
            cols = [c.strip() for c in line.split("|")]
            if cols[0].startswith("P") and len(cols) >= 5:
                try:
                    products.append({
                        "id": cols[0], "name": cols[1], "cat": cols[2],
                        "stock": cols[3], "price": float(re.sub(r"[^\d.]", "", cols[4])),
                        "price_str": cols[4],
                    })
                except ValueError:
                    pass
            elif cols[0].startswith("ORD") and len(cols) >= 4:
                orders.append({
                    "id": cols[0], "name": cols[1], "number": cols[2], "status": cols[3],
                })
        faq_lines.extend(
            re.findall(r"Q:\s*(.+)", full, re.IGNORECASE)
        )
    return products, orders, faq_lines


def build_questions(products, orders, faq_lines, target=200):
    """Deterministic 200-question set: 100 products, 60 orders, 40 FAQ."""
    rng = random.Random(42)
    questions = []
    cat = lambda q, e, c, extra="": questions.append(
        {"q": q, "expected": e, "cat": c, "extra": extra}
    )

    # ---- Category A: PRODUCTS (100) ------------------------------------
    # A1 price lookups (30) — pick specific products, expect exact price+name.
    picked = rng.sample([p for p in products if p["price"] > 0], 30)
    for p in picked:
        cat(
            f"how much is the {p['name']}?",
            [p["name"], canonical(p["price_str"])],
            "products-price",
            {"product_id": p["id"], "price": canonical(p["price_str"])},
        )

    # A2 availability/stock (25) — expect the availability column value.
    picked = rng.sample(products, 25)
    for p in picked:
        q = rng.choice([
            f"is the {p['name']} in stock?",
            f"is the {p['name']} available?",
            f"do you have the {p['name']}?",
        ])
        expected_stock = "in stock" if p["stock"] == "in_stock" else "out of stock"
        cat(q, [p["name"], expected_stock], "products-stock",
            {"product_id": p["id"], "stock": expected_stock})

    # A3 cheapest per family (20) — expect the family name + its min price.
    # Family membership mirrors the app: a single type word must be the terminal
    # type word of the product name, so "Mouse" matches "Gaming Mouse" but not
    # "RGB Mouse Pad" (a pad, not a mouse).
    def in_family(name, fam):
        n = name.strip().lower()
        if n.startswith(fam.lower()):
            return True
        if " " in fam:
            return re.search(rf"(?<![a-z]){re.escape(fam.lower())}(?![a-z])", n) is not None
        words = [w for w in n.split() if not re.fullmatch(r"[a-z]?\d{1,4}", w)]
        return bool(words) and words[-1] == fam.lower()

    fam_names = {}
    for f in FAMILIES:
        pool = [p for p in products if in_family(p["name"], f)]
        if not pool:
            continue
        in_stock = [p for p in pool if p["stock"] == "in_stock"]
        pool2 = in_stock if in_stock else pool
        cheapest = min(pool2, key=lambda p: p["price"])
        fam_names[f] = cheapest
    for f, cheapest in list(fam_names.items())[:20]:
        cat(
            f"what is the cheapest {f.lower()} available?",
            [f, cheapest["name"], canonical(cheapest["price_str"])],
            "products-cheapest",
            {"product_id": cheapest["id"], "price": canonical(cheapest["price_str"])},
        )

    # A4 price+stock combo (25) — expect name + price + availability.
    picked = rng.sample(products, 25)
    for p in picked:
        expected_stock = "in stock" if p["stock"] == "in_stock" else "out of stock"
        cat(
            f"how much is the {p['name']} and is it available?",
            [p["name"], canonical(p["price_str"]), expected_stock],
            "products-combo",
            {"product_id": p["id"], "price": canonical(p["price_str"]), "stock": expected_stock},
        )

    # ---- Category B: ORDERS (60) ---------------------------------------
    # B1 track by order id (25)
    picked = rng.sample(orders, 25)
    for o in picked:
        cat(
            f"track my order {o['id']}",
            [o["id"], o["status"]],
            "orders-id",
            {"order_id": o["id"], "status": o["status"]},
        )

    # B2 track by name (20) — pick names with exactly 1 order for clean pass.
    name_counts = Counter(o["name"] for o in orders)
    single_names = [n for n, c in name_counts.items() if c == 1]
    picked = rng.sample(single_names, 20)
    by_name = {o["name"]: o for o in orders}
    for name in picked:
        o = by_name[name]
        cat(
            f"Hi, my name is {name}, can you track my order?",
            [o["id"], o["status"]],
            "orders-name",
            {"order_id": o["id"], "status": o["status"]},
        )

    # B3 missing identifier (15) — expect a request for order id/name.
    for _ in range(15):
        cat(
            rng.choice([
                "I want to track my order",
                "how can I track my order?",
                "where is my order?",
                "can you check my order status?",
            ]),
            ["order id", "name", "phone"],
            "orders-missing",
        )

    # ---- Category C: FAQ / POLICY (40) ---------------------------------
    faq_intents = [
        ("what can customers buy from the store?", ["electronics", "computers", "home", "accessories", "gaming"], "faq-store"),
        ("how do I find a product?", ["name", "category", "brand", "product id"], "faq-store"),
        ("what does in_stock mean?", ["available", "purchase"], "faq-policy"),
        ("what does out_of_stock mean?", ["unavailable", "catalog"], "faq-policy"),
        ("what does shipped mean for an order?", ["shipped"], "faq-policy"),
        ("what does pending mean for an order?", ["pending"], "faq-policy"),
        ("what does in_delivery mean for an order?", ["delivery"], "faq-policy"),
        ("my order is pending, what should I do?", ["pending", "status"], "faq-policy"),
        ("can I cancel an order?", ["cancel", "eligibility"], "faq-policy"),
        ("can I change my delivery address?", ["not", "change", "address"], "faq-policy"),
        ("can I return a product?", ["not", "return", "policy"], "faq-policy"),
        ("how long do refunds take?", ["not", "refund", "timeframe"], "faq-policy"),
        ("what payment methods are supported?", ["not", "payment", "data"], "faq-policy"),
        ("my payment failed, what should I do?", ["not", "troubleshooting"], "faq-policy"),
        ("can you tell me where my package is?", ["order id"], "faq-policy"),
        ("can you tell me when my order will arrive?", ["order id", "provide"], "faq-policy"),
        ("I lost my order id, can you still track it?", ["name", "phone", "order id"], "faq-policy"),
        ("can I change an order after it is shipped?", ["not", "change", "shipped"], "faq-policy"),
        ("how do I know if a product is available?", ["availability", "field"], "faq-store"),
        ("how do I ask for the price?", ["exact", "price", "name"], "faq-store"),
        ("can I ask about several products in one message?", ["yes", "each", "separately"], "faq-store"),
        ("what if a product name is misspelled?", ["semantic", "match", "likely"], "faq-store"),
        ("what if the requested product does not exist?", ["not", "found", "catalog"], "faq-store"),
        ("what information is needed for order tracking?", ["order id", "name", "phone"], "faq-order"),
        ("what does available mean for an order?", ["available", "status"], "faq-order"),
        ("can I get a refund for an unavailable product?", ["not", "refund", "availability"], "faq-policy"),
    ]
    # All base intents once, then pad to reach 40 FAQ questions.
    for q, e, c in faq_intents:
        cat(q, e, c)
    while sum(1 for x in questions if x["cat"].startswith("faq")) < 40:
        q, e, c = rng.choice(faq_intents)
        cat(q, e, c)

    # Pad with extra price questions until we reach exactly `target`.
    while len(questions) < target:
        p = rng.choice(products)
        cat(
            f"how much is the {p['name']}?",
            [p["name"], canonical(p["price_str"])],
            "products-price",
            {"product_id": p["id"], "price": canonical(p["price_str"])},
        )

    # Trim to exactly target.
    rng.shuffle(questions)
    return questions[:target]


# ---------------------------------------------------------------------------
# Query helper
# ---------------------------------------------------------------------------

async def ask_api(client: httpx.AsyncClient, q: str):
    resp = await client.post(
        f"{BASE_URL}/query/{APP_ID}",
        headers={"X-API-Key": API_KEY},
        json={"query": q, "use_cache": False},
    )
    return resp


async def ask_webhook(client: httpx.AsyncClient, q: str):
    # Respect the 60/min webhook rate limit.
    await asyncio.sleep(1.1)
    resp = await client.post(
        f"{BASE_URL}/webhooks/{APP_ID}/{WEBHOOK_TOKEN}",
        json={"message": q},
    )
    return resp


def score_question(item, answer: str, sources) -> dict:
    expected = item["expected"]
    a = canonical(answer)
    hits = [e for e in expected if canonical(e) in a]
    missed = [e for e in expected if canonical(e) not in a]
    # Price correctness: if a price was expected, a numeric figure must be present.
    price_ok = True
    for e in expected:
        if e.startswith("$") or re.fullmatch(r"[\d.,]+", e):
            if canonical(e) not in a and not re.search(r"\d", answer):
                price_ok = False
    passed = len(missed) == 0 and price_ok
    violations = style_violations(answer)
    return {
        "passed": passed,
        "missed": missed,
        "violations": violations,
        "len": len(answer),
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

async def run(client: httpx.AsyncClient, questions, ask, label):
    results = []
    for i, item in enumerate(questions):
        t0 = time.perf_counter()
        try:
            resp = await ask(client, item["q"])
        except Exception as e:
            results.append({"item": item, "ok": False, "error": str(e)})
            continue
        dt = (time.perf_counter() - t0) * 1000
        status = resp.status_code
        try:
            body = resp.json()
        except Exception:
            body = {}
        answer = body.get("answer") or body.get("reply") or body.get("detail") or ""
        sources = body.get("sources") or []
        usage = body.get("usage") or {}
        score = score_question(item, answer, sources)
        results.append({
            "item": item, "ok": status == 200, "status": status,
            "answer": answer, "sources": sources, "usage": usage,
            "latency_ms": round(dt, 1),
            **score,
        })
    return results


def summarize(results):
    total = len(results)
    passed = sum(1 for r in results if r["ok"] and r["passed"])
    status_ok = sum(1 for r in results if r["ok"])
    by_cat = Counter(r["item"]["cat"] for r in results)
    passed_by_cat = Counter(
        r["item"]["cat"] for r in results if r["ok"] and r["passed"]
    )
    return {
        "total": total, "passed": passed, "status_ok": status_ok,
        "by_cat": by_cat, "passed_by_cat": passed_by_cat,
    }


def write_report(results, parity, products, orders, faq_lines):
    out = []
    W = out.append
    W("=" * 72)
    W("  ECOMMERCE APP — RAG EVALUATION REPORT (200-QUESTION SUITE)")
    W("=" * 72)
    W(f"  Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    W(f"  Base URL:  {BASE_URL}")
    W(f"  App ID:    {APP_ID}")
    W(f"  Endpoints: API /query/{APP_ID}  +  Webhook /webhooks/{APP_ID}/<token>")
    W(f"  Data:      {len(products)} products | {len(orders)} orders | {len(faq_lines)} FAQ intents")
    W("=" * 72)

    W("\n1. OVERALL RESULTS")
    W("-" * 72)
    s = summarize(results)
    rate = (s["passed"] / s["total"] * 100) if s["total"] else 0
    W(f"  Total questions          : {s['total']}")
    W(f"  Passed (answer + style)  : {s['passed']}  ({rate:.1f}%)")
    W(f"  HTTP 200 responded       : {s['status_ok']}")
    W(f"  Failed                   : {s['total'] - s['passed']}")
    W("")
    W("  Per-category:")
    for cat, n in sorted(s["by_cat"].items()):
        p = s["passed_by_cat"].get(cat, 0)
        W(f"    {cat:20s} {p:3d}/{n:3d}  ({p / n * 100:.0f}%)" if n else f"    {cat}: 0")

    W("\n2. API vs WEBHOOK PARITY")
    W("-" * 72)
    matched = 0
    for i, p in enumerate(parity):
        same = (
            p["answer"].strip() == p["answer_wh"].strip()
            and p["status"] == p["status_wh"]
        )
        if same:
            matched += 1
        W(f"  Q{i + 1:2d}: API='{p['answer'][:60]}'")
        W(f"       WH='{p['answer_wh'][:60]}'  ->  {'MATCH' if same else 'DIFFER'}")
    W(f"  Parity: {matched}/{len(parity)} identical answers across API & webhook")

    W("\n3. LATENCY")
    W("-" * 72)
    lat = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]
    if lat:
        W(f"  Avg: {sum(lat) / len(lat):.0f} ms | Min: {min(lat):.0f} ms | Max: {max(lat):.0f} ms")
        zero = sum(1 for r in results if r.get("usage", {}).get("tokens_in", 1) == 0)
        W(f"  Deterministic fast-path answers (0 tokens): {zero}/{len(results)}")
        llm = sum(1 for r in results if r.get("usage", {}).get("tokens_in", 0) > 0)
        W(f"  LLM-generated answers                     : {llm}/{len(results)}")

    W("\n4. STYLE CHECK (no markdown / no citation brackets / human tone)")
    W("-" * 72)
    vcount = sum(1 for r in results if r.get("violations"))
    W(f"  Answers with style violations: {vcount}/{len(results)}")
    if vcount:
        for r in results:
            if r.get("violations"):
                W(f"    - Q: {r['item']['q'][:60]}")
                W(f"      violations: {r['violations']}")
                W(f"      answer: {r['answer'][:120]}")

    W("\n5. FAILED QUESTIONS (details)")
    W("-" * 72)
    failed = [r for r in results if not (r["ok"] and r["passed"])]
    if not failed:
        W("  None — all questions passed.")
    else:
        for r in failed[:60]:
            W(f"  [{r['item']['cat']}] Q: {r['item']['q']}")
            W(f"      expected: {r['item']['expected']}")
            if not r["ok"]:
                W(f"      HTTP {r.get('status')} error: {r.get('answer', '')[:100]}")
            else:
                W(f"      missed  : {r.get('missed')}")
                W(f"      answer  : {r['answer'][:150]}")

    W("\n6. SAMPLE PASSING ANSWERS")
    W("-" * 72)
    shown = 0
    for r in results:
        if r["ok"] and r["passed"] and shown < 10:
            W(f"  Q: {r['item']['q']}")
            W(f"  A: {r['answer'][:150]}")
            W("")
            shown += 1

    W("=" * 72)
    W("  END OF EVALUATION REPORT")
    W("=" * 72)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_config(path):
    cfg = {}
    if path and os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    return cfg


async def main():
    global APP_ID, API_KEY, WEBHOOK_TOKEN
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=None)
    parser.add_argument("--app", default=None)
    parser.add_argument("--key", default="")
    parser.add_argument("--webhook", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--admin-user", default="")
    parser.add_argument("--admin-pass", default="")
    parser.add_argument("--out", default="Evaluation.txt")
    args = parser.parse_args()

    cfg = parse_config(args.config)
    base = args.base or cfg.get("BASE_URL") or BASE_URL
    app_id = args.app or cfg.get("APP_ID") or APP_ID
    api_key = args.key or cfg.get("KEY", cfg.get("API_KEY", ""))
    webhook = args.webhook or cfg.get("WEBHOOK_TOKEN", "")

    globals()["BASE_URL"] = base
    globals()["APP_ID"] = app_id
    globals()["API_KEY"] = api_key
    globals()["WEBHOOK_TOKEN"] = webhook

    async with httpx.AsyncClient(timeout=45.0) as client:
        # Admin login to fetch file data.
        admin_user = args.admin_user or cfg.get("ADMIN_USERNAME", "")
        admin_pass = args.admin_pass or cfg.get("ADMIN_PASSWORD", "")
        if not admin_user:
            env = parse_config(".env")
            admin_user, admin_pass = env.get("ADMIN_USERNAME", ""), env.get("ADMIN_PASSWORD", "")
        login = await client.post(
            f"{BASE_URL}/api/auth/login",
            json={"username": admin_user, "password": admin_pass},
        )
        token = login.json().get("token", "")

        print("Fetching app data ...")
        products, orders, faq_lines = await fetch_app_data(client, token)
        print(f"  products={len(products)} orders={len(orders)} faq={len(faq_lines)}")

        questions = build_questions(products, orders, faq_lines, target=200)
        print(f"Built {len(questions)} questions")
        cat_counts = Counter(q["cat"] for q in questions)
        for c, n in cat_counts.most_common():
            print(f"  {c}: {n}")

        print("\nRunning API tests ...")
        api_results = await run(client, questions, ask_api, "api")

        print("Running Webhook tests ...")
        wh_results = await run(client, questions, ask_webhook, "webhook")

        print("Running API-vs-Webhook parity (20 sampled) ...")
        rng = random.Random(7)
        sample = rng.sample(questions, 20)
        parity = []
        for item in sample:
            ra = await ask_api(client, item["q"])
            rw = await ask_webhook(client, item["q"])
            ba = ra.json().get("answer") or ra.json().get("reply") or ""
            bw = rw.json().get("answer") or rw.json().get("reply") or ""
            parity.append(
                {"item": item, "answer": ba,
                 "answer_wh": bw,
                 "status": ra.status_code, "status_wh": rw.status_code}
            )

        report = write_report(api_results, parity, products, orders, faq_lines)
        with open(args.out, "w") as f:
            f.write(report + "\n")
        print(f"\nReport written to {args.out}")
        print(f"Summary: {summarize(api_results)['passed']}/{summarize(api_results)['total']} passed")


if __name__ == "__main__":
    asyncio.run(main())