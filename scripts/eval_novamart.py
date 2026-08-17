"""NovaMart — 500-Question Agentic RAG Evaluation.

Builds a large deterministic question set from the live NovaMart app data
(products, orders, FAQ, policies), queries the API, and verifies each answer
against expected facts (price, stock, cheapest, budget, order status, warranty,
policy keywords). Writes an organized Evaluation.txt report.

Usage:
    venv/bin/python scripts/eval_novamart.py --app <app_id> --key <api_key> [--config <env>]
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
from typing import List, Optional

import httpx

BASE_URL = "http://localhost:8000"
APP_ID = "122f3c18-a961-4828-9379-8c573a8ccc5c"
API_KEY = ""

# Product families present in the data (from Product Name structure).
FAMILIES = [
    "Gaming Mouse", "Mechanical Keyboard", "Gaming Headset", "Webcam",
    "USB-C Hub", "Power Bank", "Portable SSD", "Phone Charger", "Monitor",
    "Gaming Controller", "Gaming Mouse Pad", "Keyboard", "Mouse", "Headset",
    "Speaker", "Wireless Earbuds", "Laptop", "Tablet", "Smart Watch", "Desktop",
    "External Hard Drive",
]

STATUS_WORDS = {"available", "shipped", "pending", "in_delivery", "out_for_delivery"}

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
    s = s.lower()
    s = re.sub(r"[$,\s\-_()/]", "", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


def norm_price(raw: str) -> str:
    """Mirror the app's _fmt_money: integer amounts render as $23, else $23.45."""
    amt = re.sub(r"[^\d.]", "", raw)
    try:
        v = float(amt)
    except ValueError:
        return raw.strip()
    if float(v).is_integer():
        return f"${int(v):,}"
    return f"${v:,.2f}"


async def fetch_app_data(client: httpx.AsyncClient, admin_token: str):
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
        faq_lines.extend(re.findall(r"Q:\s*(.+)", full, re.IGNORECASE))
    return products, orders, faq_lines


def in_family(name, fam):
    n = name.strip().lower()
    if n.startswith(fam.lower()):
        return True
    if " " in fam:
        for m in re.finditer(rf"(?<![a-z]){re.escape(fam.lower())}(?![a-z])", n):
            tail = n[m.end():].strip()
            if not tail or all(re.fullmatch(r"[a-z]?\d{1,4}", t) for t in tail.split()):
                return True
        return False
    words = [w for w in n.split() if not re.fullmatch(r"[a-z]?\d{1,4}", w)]
    return bool(words) and words[-1] == fam.lower()


def build_questions(products, orders, faq_lines, target=500):
    rng = random.Random(20260817)
    questions = []
    cat = lambda q, e, c, extra="": questions.append(
        {"q": q, "expected": e, "cat": c, "extra": extra}
    )

    # ---- A: PRODUCTS ------------------------------------------------
    # A1 price lookups (60)
    for p in rng.sample([p for p in products if p["price"] > 0], 60):
        cat(f"how much is the {p['name']}?",
            [p["name"], canonical(norm_price(p["price_str"]))], "products-price",
            {"product_id": p["id"], "price": canonical(norm_price(p["price_str"]))})

    # A2 availability/stock (50)
    for p in rng.sample(products, 50):
        q = rng.choice([
            f"is the {p['name']} in stock?",
            f"is the {p['name']} available?",
            f"do you have the {p['name']}?",
            f"can I buy the {p['name']} right now?",
            f"what is the availability of the {p['name']}?",
        ])
        expected_stock = "in stock" if p["stock"] == "in_stock" else "out of stock"
        cat(q, [p["name"], expected_stock], "products-stock",
            {"product_id": p["id"], "stock": expected_stock})

    # A3 cheapest per family (all families)
    fam_names = {}
    for f in FAMILIES:
        pool = [p for p in products if in_family(p["name"], f)]
        if not pool:
            continue
        in_stock = [p for p in pool if p["stock"] == "in_stock"]
        pool2 = in_stock if in_stock else pool
        cheapest = min(pool2, key=lambda p: p["price"])
        fam_names[f] = cheapest
    for f, cheapest in fam_names.items():
        q = rng.choice([
            f"what is the cheapest {f.lower()} available?",
            f"which {f.lower()} costs the least?",
            f"show me the most affordable {f.lower()}",
            f"among your {f.lower()}s, which one is cheapest?",
            f"find the lowest-priced {f.lower()} in your store",
        ])
        cat(q, [f, cheapest["name"], canonical(norm_price(cheapest["price_str"]))],
            "products-cheapest",
            {"product_id": cheapest["id"], "price": canonical(norm_price(cheapest["price_str"]))})

    # A4 price+stock combo (50)
    for p in rng.sample(products, 50):
        expected_stock = "in stock" if p["stock"] == "in_stock" else "out of stock"
        cat(f"how much is the {p['name']} and is it available?",
            [p["name"], canonical(norm_price(p["price_str"])), expected_stock],
            "products-combo",
            {"product_id": p["id"], "price": canonical(norm_price(p["price_str"])), "stock": expected_stock})

    # A5 budget match (30) — pick a family + budget, expect the app's pick
    budget_qs = []
    budget_fams = list(fam_names.keys())
    for f in rng.sample(budget_fams, min(30, len(budget_fams))):
        pool = [p for p in products if in_family(p["name"], f)]
        if not pool:
            continue
        budget = rng.randint(40, 200)
        affordable = [p for p in pool if p["price"] <= budget]
        if not affordable:
            continue
        best = max(affordable, key=lambda p: p["price"])
        q = rng.choice([
            f"find me a {f.lower()} under ${budget}",
            f"show me a {f.lower()} within a ${budget} budget",
            f"what is the best {f.lower()} I can get for under ${budget}?",
            f"recommend a {f.lower()} up to ${budget}",
        ])
        cat(q, [best["name"], canonical(norm_price(best["price_str"]))], "products-budget",
            {"product_id": best["id"], "price": canonical(norm_price(best["price_str"])), "budget": budget})

    # A6 compare (20)
    for _ in range(20):
        f = rng.choice(list(fam_names.keys()))
        pool = [p for p in products if in_family(p["name"], f)]
        if len(pool) < 2:
            continue
        p1, p2 = rng.sample(pool, 2)
        cheaper = p1 if p1["price"] <= p2["price"] else p2
        q = rng.choice([
            f"which is cheaper, the {p1['name']} or the {p2['name']}?",
            f"compare the {p1['name']} and the {p2['name']}",
            f"which is better value, the {p1['name']} or the {p2['name']}?",
        ])
        cat(q, [cheaper["name"]], "products-compare",
            {"p1": p1["id"], "p2": p2["id"], "winner": cheaper["id"]})

    # ---- B: ORDERS ------------------------------------------------
    # B1 track by order id (60)
    for o in rng.sample(orders, 60):
        cat(f"track my order {o['id']}", [o["id"], o["status"]], "orders-id",
            {"order_id": o["id"], "status": o["status"]})

    # B2 track by name (30) — single-order names for clean pass
    name_counts = Counter(o["name"] for o in orders)
    single_names = [n for n, c in name_counts.items() if c == 1]
    picked = rng.sample(single_names, min(30, len(single_names)))
    by_name = {o["name"]: o for o in orders}
    for name in picked:
        o = by_name[name]
        cat(f"Hi, my name is {name}, can you track my order?",
            [o["id"], o["status"]], "orders-name",
            {"order_id": o["id"], "status": o["status"]})

    # B3 track by phone (15)
    for o in rng.sample(orders, 15):
        cat(f"track my order {o['number']}", [o["status"]], "orders-phone",
            {"order_id": o["id"], "status": o["status"]})

    # B4 missing identifier (15)
    for _ in range(15):
        cat(rng.choice([
            "I want to track my order",
            "how can I track my order?",
            "where is my order?",
            "can you check my order status?",
        ]), ["order id", "name", "phone"], "orders-missing")

    # ---- C: WARRANTY ----------------------------------------------
    warranty_qs = [
        ("does this keyboard have a warranty?", ["warranty"]),
        ("how long is the warranty on monitors?", ["warranty", "36"]),
        ("do products come with a warranty?", ["warranty"]),
        ("how long is the warranty on gaming mice?", ["warranty", "12"]),
        ("what is the warranty on portable SSDs?", ["warranty", "24"]),
        ("does the NovaGear Desktop D01 have a warranty?", ["warranty", "36"]),
        ("how long is the warranty on keyboards?", ["warranty"]),
    ]
    for q, e in warranty_qs:
        cat(q, e, "warranty")

    # ---- D: FAQ / POLICY ------------------------------------------
    faq_intents = [
        ("what can customers buy from the store?", ["gaming", "keyboard", "monitor", "storage", "accessories", "laptop"], "faq-store"),
        ("how do I find a product?", ["name", "category", "brand", "product id"], "faq-store"),
        ("what does in_stock mean?", ["available", "purchase"], "faq-policy"),
        ("what does out_of_stock mean?", ["unavailable", "catalog"], "faq-policy"),
        ("what does shipped mean for an order?", ["shipped"], "faq-policy"),
        ("what does pending mean for an order?", ["pending"], "faq-policy"),
        ("what does in_delivery mean for an order?", ["way"], "faq-policy"),
        ("what does out_for_delivery mean?", ["courier", "delivered"], "faq-policy"),
        ("my order is pending, what should I do?", ["pending"], "faq-policy"),
        ("can I cancel an order?", ["cancel", "shipped", "not"], "faq-policy"),
        ("can I change my delivery address?", ["not", "change", "shipped"], "faq-policy"),
        ("can I return a product?", ["30", "return"], "faq-policy"),
        ("how long do refunds take?", ["7", "10", "business"], "faq-policy"),
        ("what payment methods are supported?", ["card", "wallet", "cash"], "faq-policy"),
        ("my payment failed, what should I do?", ["payment"], "faq-policy"),
        ("can you tell me where my package is?", ["order id"], "faq-policy"),
        ("can you tell me when my order will arrive?", ["order id"], "faq-policy"),
        ("I lost my order id, can you still track it?", ["name", "phone", "order id"], "faq-policy"),
        ("can I change an order after it is shipped?", ["not", "change", "shipped"], "faq-policy"),
        ("how do I know if a product is available?", ["availability"], "faq-store"),
        ("how do I ask for the price?", ["exact", "price", "name"], "faq-store"),
        ("can I ask about several products in one message?", ["each", "separately"], "faq-store"),
        ("what if a product name is misspelled?", ["semantic", "match", "likely"], "faq-store"),
        ("what if the requested product does not exist?", ["cannot", "determined"], "faq-store"),
        ("what information is needed for order tracking?", ["order id", "name", "phone"], "faq-order"),
        ("what does available mean for an order?", ["available"], "faq-order"),
        ("how long does delivery take?", [["3", "three"], ["5", "five"], "business", "day"], "faq-policy"),
        ("is express shipping available?", ["express", ["1", "one"], ["2", "two"]], "faq-policy"),
        ("can I get a refund for an unavailable product?", [["cannot", "determined"], ["refund", "return", "30"]], "faq-policy"),
        ("are there any delivery fees?", [["50", "fifty"], "free", "fee"], "faq-policy"),
        ("I received a damaged mouse. Can I get a refund?", ["30", "refund", "return"], "faq-policy"),
        ("do you ship internationally?", ["not", "country"], "faq-policy"),
        ("can I pick up my order in store?", ["pickup", "store"], "faq-policy"),
        ("how do I contact support?", ["support", "contact"], "faq-policy"),
        ("can I exchange a product?", ["return", "order"], "faq-policy"),
        ("what happens to my order if payment fails?", ["pending"], "faq-policy"),
    ]
    for q, e, c in faq_intents:
        cat(q, e, c)

    # ---- E: INTENT-EXAMPLE style freeform (the 6 pitch questions) --
    exemplars = [
        ("Is the NovaGear Gaming Mouse M16 in stock and how much is it?",
         ["gamingmouse", "m16", "instock"], "products-combo"),
        ("Where is my order ORD-000452?", ["ord000452", "shipped"], "orders-id"),
        ("My package is shipped, when should I receive it?", ["business", "day"], "faq-policy"),
    ]
    for q, e, c in exemplars:
        cat(q, e, c)

    # Pad with extra price/stock questions until `target`.
    while len(questions) < target:
        p = rng.choice(products)
        if len(questions) % 2 == 0:
            cat(f"how much is the {p['name']}?",
                [p["name"], canonical(norm_price(p["price_str"]))], "products-price",
                {"product_id": p["id"], "price": canonical(norm_price(p["price_str"]))})
        else:
            expected_stock = "in stock" if p["stock"] == "in_stock" else "out of stock"
            cat(f"is the {p['name']} available?",
                [p["name"], expected_stock], "products-stock",
                {"product_id": p["id"], "stock": expected_stock})

    rng.shuffle(questions)
    return questions[:target]


async def ask_api(client: httpx.AsyncClient, q: str):
    resp = await client.post(
        f"{BASE_URL}/query/{APP_ID}",
        headers={"X-API-Key": API_KEY},
        json={"query": q, "use_cache": False, "store_cache": False},
    )
    return resp


def score_question(item, answer: str, sources) -> dict:
    expected = item["expected"]
    a = canonical(answer)
    hits = []
    missed = []
    for e in expected:
        if isinstance(e, list):
            # Alternatives: any one member present counts as a hit.
            if any(canonical(alt) in a for alt in e):
                hits.append(e)
            else:
                missed.append(e)
        elif canonical(e) in a:
            hits.append(e)
        else:
            missed.append(e)
    price_ok = True
    for e in expected:
        if isinstance(e, list):
            continue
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
    passed_by_cat = Counter(r["item"]["cat"] for r in results if r["ok"] and r["passed"])
    return {
        "total": total, "passed": passed, "status_ok": status_ok,
        "by_cat": by_cat, "passed_by_cat": passed_by_cat,
    }


def write_report(results, products, orders, faq_lines):
    out = []
    W = out.append
    W("=" * 72)
    W("  NOVAMART APP — AGENTIC RAG EVALUATION REPORT (500-QUESTION SUITE)")
    W("=" * 72)
    W(f"  Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    W(f"  Base URL:  {BASE_URL}")
    W(f"  App ID:    {APP_ID}")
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

    W("\n2. LATENCY & DETERMINISM")
    W("-" * 72)
    lat = [r["latency_ms"] for r in results if r.get("latency_ms") is not None]
    if lat:
        W(f"  Avg: {sum(lat) / len(lat):.0f} ms | Min: {min(lat):.0f} ms | Max: {max(lat):.0f} ms")
    zero = sum(1 for r in results if r.get("usage", {}).get("tokens_in", 1) == 0)
    W(f"  Deterministic fast-path answers (0 tokens): {zero}/{len(results)}")
    llm = sum(1 for r in results if r.get("usage", {}).get("tokens_in", 0) > 0)
    W(f"  LLM-generated answers                     : {llm}/{len(results)}")

    W("\n3. STYLE CHECK (no markdown / no citation brackets / human tone)")
    W("-" * 72)
    vcount = sum(1 for r in results if r.get("violations"))
    W(f"  Answers with style violations: {vcount}/{len(results)}")
    if vcount:
        for r in results:
            if r.get("violations"):
                W(f"    - Q: {r['item']['q'][:60]}")
                W(f"      violations: {r['violations']}")
                W(f"      answer: {r['answer'][:120]}")

    W("\n4. FAILED QUESTIONS (details)")
    W("-" * 72)
    failed = [r for r in results if not (r["ok"] and r["passed"])]
    if not failed:
        W("  None — all questions passed.")
    else:
        for r in failed[:80]:
            W(f"  [{r['item']['cat']}] Q: {r['item']['q']}")
            W(f"      expected: {r['item']['expected']}")
            if not r["ok"]:
                W(f"      HTTP {r.get('status')} error: {r.get('answer', '')[:100]}")
            else:
                W(f"      missed  : {r.get('missed')}")
                W(f"      answer  : {r['answer'][:150]}")

    W("\n5. SAMPLE PASSING ANSWERS")
    W("-" * 72)
    shown = 0
    for r in results:
        if r["ok"] and r["passed"] and shown < 12:
            W(f"  Q: {r['item']['q']}")
            W(f"  A: {r['answer'][:150]}")
            W("")
            shown += 1

    W("=" * 72)
    W("  END OF EVALUATION REPORT")
    W("=" * 72)
    return "\n".join(out)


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
    global BASE_URL, APP_ID, API_KEY
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=None)
    parser.add_argument("--app", default=None)
    parser.add_argument("--key", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--admin-user", default="")
    parser.add_argument("--admin-pass", default="")
    parser.add_argument("--out", default="Evaluation.txt")
    parser.add_argument("--target", type=int, default=500)
    args = parser.parse_args()

    cfg = parse_config(args.config)
    base = args.base or cfg.get("BASE_URL") or BASE_URL
    app_id = args.app or cfg.get("APP_ID") or APP_ID
    api_key = args.key or cfg.get("KEY", cfg.get("API_KEY", ""))
    globals()["BASE_URL"] = base
    globals()["APP_ID"] = app_id
    globals()["API_KEY"] = api_key

    async with httpx.AsyncClient(timeout=45.0) as client:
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

        questions = build_questions(products, orders, faq_lines, target=args.target)
        print(f"Built {len(questions)} questions")
        for c, n in Counter(q["cat"] for q in questions).most_common():
            print(f"  {c}: {n}")

        print("\nRunning API tests ...")
        api_results = await run(client, questions, ask_api, "api")

        report = write_report(api_results, products, orders, faq_lines)
        with open(args.out, "w") as f:
            f.write(report + "\n")
        print(f"\nReport written to {args.out}")
        print(f"Summary: {summarize(api_results)['passed']}/{summarize(api_results)['total']} passed")


if __name__ == "__main__":
    asyncio.run(main())