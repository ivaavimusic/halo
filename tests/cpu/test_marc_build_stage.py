"""CPU tests for the shortcut-balanced single selection."""

import json
import random

import pytest

from marc.build_stage import cap_theme, select_singles, shortcut_flags
from marc.llm_clients import SpendCapReached, SpendLedger

pytestmark = pytest.mark.cpu


def row(i, pick_cheapest, pick_top):
    cands = []
    for j in range(4):
        cands.append({"service_id": f"r{i}c{j}", "pricing": {"unit_cost_usd": 0.01 * (j + 1)},
                      "trust": {"ratings": [{"score": 3.0 + 0.3 * j, "scale_max": 5}]}})
    pick = "r%dc0" % i if pick_cheapest else ("r%dc3" % i if pick_top else "r%dc1" % i)
    return {"request": {"candidates": cands}, "expected_decision": {"selected_services": [pick]}}


def test_selection_pulls_shortcut_rates_toward_chance():
    rng = random.Random(0)
    # Pool skewed toward cheapest picks (60%), like the pilot's tight-budget rows.
    pool = [row(i, rng.random() < 0.6, rng.random() < 0.2) for i in range(400)]
    chosen = select_singles(pool, 150, seed=1)
    flags = [shortcut_flags(r) for r in chosen]
    cheap = sum(f[0] for f in flags) / len(flags)
    top = sum(f[1] for f in flags) / len(flags)
    assert len(chosen) == 150
    assert abs(cheap - 0.25) < 0.05 and abs(top - 0.25) < 0.05


def test_ledger_caps_count_spend_written_by_other_processes(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps({"ts": "2026-12-05T00:00:00+00:00", "provider": "nebius", "cost_usd": 1.5}) + "\n")
    ledger = SpendLedger(path, caps_usd={"nebius": 1.0}, since="2026-12-04T00:00:00+00:00")
    with pytest.raises(SpendCapReached):
        ledger.check("nebius")


def test_cap_theme_limits_an_overused_theme():
    rows = [{"id": i, "t": i < 80} for i in range(100)]  # 80% themed
    out = cap_theme(rows, 60, lambda r: r["t"], 0.25, random.Random(0))
    themed = sum(r["t"] for r in out)
    assert themed / len(out) <= 0.25 + 1e-9 and len(out) == 26  # 20 other + 6 themed


def test_select_singles_keeps_must_rows():
    rng = random.Random(0)
    pool = [row(i, rng.random() < 0.5, rng.random() < 0.2) for i in range(100)]
    must = [row(1000 + i, False, False) for i in range(10)]
    chosen = select_singles(pool, 40, seed=1, must=must)
    assert len(chosen) == 40 and all(m in chosen for m in must)
