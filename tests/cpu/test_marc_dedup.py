"""CPU tests for exact and near-duplicate detection between MARC row sets."""

import pytest

from marc.dedup import find_duplicates

pytestmark = pytest.mark.cpu


def row(rid, intent, names):
    return {"id": rid, "request": {"intent": intent, "natural_language_constraints": "",
            "candidates": [{"name": n, "description": f"{n} does useful things for agents"} for n in names]}}


def test_exact_and_near_duplicates_are_found_and_distinct_rows_are_not():
    base = "send transactional receipt emails from our production payments flow with eu data residency and a status page"
    train = [row("t1", base, ["Sendburst", "Eurolatte"]), row("t2", "scrape product prices from shops daily", ["A", "B"])]
    evalr = [
        row("e1", base, ["Eurolatte", "Sendburst"]),  # same content, candidates reordered: exact
        row("e2", base + " please", ["Sendburst", "Eurolatte"]),  # one word added: near
        row("e3", "transcribe sales calls and log summaries to the crm", ["C", "D"]),
    ]
    res = find_duplicates(evalr, train, threshold=0.7)
    assert ("e1", "t1") in res["exact"]
    assert any(a == "e2" and b == "t1" for a, b, _ in res["near"])
    assert not any(a == "e3" for a, *_ in res["near"])
