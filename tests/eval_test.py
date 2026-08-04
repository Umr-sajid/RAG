"""Q&A Precision and Retrieval Evaluation Script.

Runs a benchmark set of test questions against the RAG microservice API,
measures keyword match precision in synthesized answers, verifies source context retrieval,
and outputs a benchmark evaluation report.
"""

import argparse
import json
import sys
import time
from typing import Any, Dict, List
import httpx

DEFAULT_SAMPLE_DOC = """
# Gym Membership & Access Policies

## Operating Hours & Facilities
The central fitness facility operates Monday through Friday from 5:00 AM to 11:00 PM. On weekends (Saturday and Sunday), hours are 7:00 AM to 9:00 PM. Members have access to the weight room, cardio section, indoor swimming pool, and sauna.

## Cancellation & Refund Policy
To cancel a membership without penalty, a written 30-day notice must be submitted via the online portal. Early termination of annual contracts incurs a $50 administrative fee. Refunds for prepaid annual plans are calculated pro-rata minus the $50 fee.

## Personal Training Services
Personal training packages can be purchased in bundles of 5, 10, or 20 sessions. Single sessions cost $75. The 10-session package includes a free body composition analysis and costs $650 (code: PT10-PROMO).

## Guest Policy & Day Passes
Active members on the Gold tier may bring up to 2 guests per month free of charge. Additional guest day passes can be purchased at the front desk for $20 per day.
"""

SAMPLE_QA_PAIRS = [
    {
        "question": "What are the weekend operating hours for the gym?",
        "expected_keywords": ["7:00 AM", "9:00 PM", "Saturday", "Sunday"],
        "expected_source_contains": "Operating Hours",
    },
    {
        "question": "How do I cancel my gym membership and what is the notice period?",
        "expected_keywords": ["30-day", "written", "notice", "portal"],
        "expected_source_contains": "Cancellation",
    },
    {
        "question": "What is the promo code and price for the 10-session personal training package?",
        "expected_keywords": ["PT10-PROMO", "$650"],
        "expected_source_contains": "Personal Training",
    },
    {
        "question": "How many free guests can a Gold tier member bring each month?",
        "expected_keywords": ["2 guests", "Gold tier"],
        "expected_source_contains": "Guest Policy",
    },
]


def run_evaluation(base_url: str, app_id: str = None, api_key: str = None, mode: str = "simple"):
    """Execute evaluation suite against running RAG microservice."""
    client = httpx.Client(base_url=base_url, timeout=30.0)

    print(f"=== Starting RAG Microservice Evaluation Suite [{base_url}] ===")

    # Setup tenant app if not supplied
    if not app_id or not api_key:
        print("\n1. Provisioning test tenant application...")
        create_res = client.post(
            "/apps",
            json={
                "name": f"eval_test_app_{int(time.time())}",
                "mode": mode,
                "regex_boost_patterns": [
                    {"pattern": r"PT10-PROMO", "boost": 2.0},
                    {"pattern": r"\$\d+", "boost": 1.5},
                ],
            },
        )
        if create_res.status_code != 201:
            print(f"FAILED to create test app: {create_res.status_code} - {create_res.text}")
            sys.exit(1)

        app_data = create_res.json()
        app_id = app_data["id"]
        api_key = app_data["api_key"]
        print(f"   Created App ID: {app_id}")

    headers = {"X-API-Key": api_key}

    # Ingest document
    print("\n2. Ingesting test domain document...")
    ingest_res = client.post(
        f"/ingest/{app_id}",
        headers=headers,
        json={
            "source_uri": "doc://gym-policy-2026",
            "text": DEFAULT_SAMPLE_DOC,
            "metadata": {"category": "policy", "year": 2026},
        },
    )
    if ingest_res.status_code != 200:
        print(f"FAILED to ingest document: {ingest_res.status_code} - {ingest_res.text}")
        sys.exit(1)

    print(f"   Ingestion response: {ingest_res.json()['message']}")

    # Execute Q&A evaluation
    print("\n3. Executing Q&A Benchmark evaluation...")
    results: List[Dict[str, Any]] = []

    for idx, qa in enumerate(SAMPLE_QA_PAIRS, 1):
        question = qa["question"]
        expected_kw = qa["expected_keywords"]

        query_res = client.post(
            f"/query/{app_id}",
            headers=headers,
            json={"query": question, "mode": mode},
        )

        if query_res.status_code != 200:
            print(f"   [Test {idx}] ERROR ({query_res.status_code}): {query_res.text}")
            results.append({"id": idx, "pass": False, "precision": 0.0, "latency_ms": 0})
            continue

        resp_data = query_res.json()
        answer = resp_data["answer"]
        sources = resp_data.get("sources", [])
        latency_ms = resp_data["usage"]["latency_ms"]

        # Calculate keyword match precision
        matched_kw = [kw for kw in expected_kw if kw.lower() in answer.lower()]
        precision = len(matched_kw) / len(expected_kw) if expected_kw else 1.0

        # Verify retrieval hit
        source_hit = any(
            qa["expected_source_contains"].lower() in s.get("content", "").lower()
            for s in sources
        )

        test_passed = precision >= 0.5 and source_hit

        print(f"\n   [Test {idx}] {question}")
        print(f"   - Answer: {answer[:120]}...")
        print(f"   - Matched Keywords ({len(matched_kw)}/{len(expected_kw)}): {matched_kw}")
        print(f"   - Source Retrieval Hit: {'YES' if source_hit else 'NO'}")
        print(f"   - Latency: {latency_ms} ms | Precision: {precision * 100:.1f}% | Status: {'PASS' if test_passed else 'FAIL'}")

        results.append(
            {
                "id": idx,
                "question": question,
                "pass": test_passed,
                "precision": precision,
                "source_hit": source_hit,
                "latency_ms": latency_ms,
            }
        )

    # Output Summary Report
    print("\n" + "=" * 60)
    print("                RAG EVALUATION SUMMARY REPORT")
    print("=" * 60)
    passed_count = sum(1 for r in results if r["pass"])
    avg_precision = sum(r["precision"] for r in results) / len(results) if results else 0
    avg_latency = sum(r["latency_ms"] for r in results) / len(results) if results else 0

    print(f" Total Tests Run      : {len(results)}")
    print(f" Passed Tests          : {passed_count} / {len(results)}")
    print(f" Average Precision     : {avg_precision * 100:.1f}%")
    print(f" Average Latency (ms)  : {avg_latency:.1f} ms")
    print("=" * 60)

    if passed_count < len(results):
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG Microservice Q&A Precision.")
    parser.add_argument("--base-url", default="http://localhost:8000", help="Base URL of RAG API service")
    parser.add_argument("--app-id", default=None, help="Existing App ID UUID")
    parser.add_argument("--api-key", default=None, help="Existing App API Key")
    parser.add_argument("--mode", default="simple", choices=["simple", "agentic"], help="Query mode")

    args = parser.parse_args()
    run_evaluation(args.base_url, args.app_id, args.api_key, args.mode)
