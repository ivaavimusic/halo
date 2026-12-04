"""Post-hoc calibration of MARC's stated confidence: Platt scaling fitted on a held-out split, never on the eval.

    python3 -m marc.calibration --fit-rows heldout.jsonl --fit-outputs heldout.outputs.jsonl \
        --eval-rows test.jsonl --eval-outputs eval.outputs.jsonl --out calibration.json

``p = sigmoid(a * logit(confidence) + b)``, with ``a, b`` minimising log loss against exact correctness on the fit
split. The fitted pair is what a caller applies to the model's ``confidence`` field.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from marc.eval_suite import compute_ece_and_brier
from marc.model_scoring import _to_decision, decision_signature, parse_decision


def _load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def confidence_and_correct(rows: list[dict], outputs: dict[str, str]) -> tuple[list[float], list[int]]:
    conf, ok = [], []
    for row in rows:
        d = parse_decision(outputs.get(row["id"], ""))
        gold = _to_decision(json.loads(row["expected_decision_json"]))
        if d is None:
            conf.append(0.0)
            ok.append(0)
            continue
        pred = _to_decision(d)
        conf.append(pred.confidence)
        ok.append(int(decision_signature(pred) == decision_signature(gold)))
    return conf, ok


def _logit(p: float) -> float:
    p = min(1 - 1e-4, max(1e-4, p))
    return math.log(p / (1 - p))


def apply(a: float, b: float, confidences: list[float]) -> list[float]:
    return [1 / (1 + math.exp(-(a * _logit(c) + b))) for c in confidences]


def fit(confidences: list[float], correct: list[int]) -> tuple[float, float]:
    """Grid search then coordinate refinement of the log loss; two parameters, no optimiser dependency."""

    def loss(a: float, b: float) -> float:
        total = 0.0
        for p, y in zip(apply(a, b, confidences), correct, strict=True):
            p = min(1 - 1e-6, max(1e-6, p))
            total -= y * math.log(p) + (1 - y) * math.log(1 - p)
        return total / len(correct)

    best = min((loss(a / 10, b / 10), a / 10, b / 10) for a in range(0, 31) for b in range(-30, 31))
    _, a, b = best
    step = 0.05
    while step > 1e-3:
        candidates = [(loss(a + da, b + db), a + da, b + db) for da in (-step, 0, step) for db in (-step, 0, step)]
        new = min(candidates)
        if new[1:] == (a, b):
            step /= 2
        _, a, b = new
    return round(a, 4), round(b, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("fit-rows", "fit-outputs", "eval-rows", "eval-outputs", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()

    def outputs(path: str) -> dict[str, str]:
        return {r["id"]: r["text"] for r in _load(path)}

    fit_conf, fit_ok = confidence_and_correct(_load(args.fit_rows), outputs(args.fit_outputs))
    eval_conf, eval_ok = confidence_and_correct(_load(args.eval_rows), outputs(args.eval_outputs))
    a, b = fit(fit_conf, fit_ok)
    report = {
        "method": "Platt scaling on logit(stated confidence), fitted on the SFT held-out split",
        "a": a,
        "b": b,
        "fit_rows": len(fit_ok),
        "fit_accuracy": round(sum(fit_ok) / len(fit_ok), 4),
        "fit_ece_brier_raw": compute_ece_and_brier(fit_conf, fit_ok),
        "fit_ece_brier_calibrated": compute_ece_and_brier(apply(a, b, fit_conf), fit_ok),
        "eval_rows": len(eval_ok),
        "eval_ece_brier_raw": compute_ece_and_brier(eval_conf, eval_ok),
        "eval_ece_brier_calibrated": compute_ece_and_brier(apply(a, b, eval_conf), eval_ok),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))  # noqa: T201 - the CLI's result


if __name__ == "__main__":
    main()
