"""CPU tests for the shortcut-balanced single selection."""

import random

import pytest

from marc.build_stage import select_singles, shortcut_flags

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
