"""Fixed evaluation sample and contrastive pairs for the steering experiment (seed 0). No model calls.

Sample (eval_sample.jsonl): 240 MARC-eval-unseen rows stratified by decision type (single 90, workflow 50,
clarify 50, abstain 50) + 60 rows of the round-1 held-out dev split (192 rows, stratified) = 300.
Permutation check (perm_sample.jsonl): the first 100 of the 240 eval rows, candidates reordered with
marc.model_scoring.permuted_row (seed 0).

Pairs (pairs.jsonl): from MARC-train single rows only (held-out ids excluded; never eval rows, never the 53 real
asks). Kept: rows where at least one rejected candidate is rejected because it LACKS the needed capability.
  fit   = gold service + those capability-lacking candidates            (answer: single, the gold)
  nofit = the capability-lacking candidates only                         (answer: abstain)
Half of the pairs are also shown in the sparse shape of real asks (context {}, structured_constraints []), so the
direction is about "a candidate has the capability", not about request shape.
"""
import json
import random
import re
import sys

CAP = re.compile(r"capabilit|\black(s|ing)?\b|does not (offer|provide|support|cover|do|handle)|doesn't (offer|provide|support)|"
                 r"not (a|an) [\w-]+ (service|tool|api|provider)|unrelated|irrelevant|wrong (domain|category)", re.I)
NON_CAP = re.compile(r"\$|cost|pric|cheap|budget|subscription|usdc|payment|soc ?2|residen|gdpr|hipaa|rating|uptime|latency|rate.?limit|complian|auth|card|region|protocol|"
                     r"self.?host|open.?source|status|review|verified|volume|certif", re.I)


def with_request(row: dict, req: dict, rid: str, decision: str) -> dict:
    msgs = [dict(m) for m in row["messages"]]
    msgs[1]["content"] = json.dumps(req, ensure_ascii=False)
    return {"id": rid, "messages": msgs, "request_json": msgs[1]["content"], "pair_label": decision}


def main() -> None:
    train, ev, held, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    rng = random.Random(0)
    eval_rows = [json.loads(x) for x in open(ev)]
    held_rows = [json.loads(x) for x in open(held)]
    want = {"single": 90, "workflow": 50, "clarify": 50, "abstain": 50}
    sample = []
    for m, n in want.items():
        pool = sorted([r for r in eval_rows if r["decision_type"] == m], key=lambda r: r["id"])
        sample += [{**r, "subset": "eval"} for r in rng.sample(pool, n)]
    by = {}
    for r in held_rows:
        by.setdefault(r["decision_type"], []).append(r)
    hs = []
    for m, rs in sorted(by.items()):
        k = round(60 * len(rs) / len(held_rows))
        hs += [{**r, "subset": "heldout"} for r in rng.sample(sorted(rs, key=lambda r: r["id"]), k)]
    sample += hs[:60]
    with open(f"{out}/eval_sample.jsonl", "w") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sys.path.insert(0, "/Users/avigaba/Documents/Development/Halo/halo-private")
    from marc.model_scoring import permuted_row  # noqa: PLC0415
    prng = random.Random(0)
    with open(f"{out}/perm_sample.jsonl", "w") as f:
        for r in [r for r in sample if r["subset"] == "eval"][:100]:
            f.write(json.dumps(permuted_row(r, prng), ensure_ascii=False) + "\n")

    held_ids = {r["id"] for r in held_rows}
    rows = [json.loads(x) for x in open(train)]
    rows = [r for r in rows if r.get("kind") == "marc" and r["decision_type"] == "single" and r["id"] not in held_ids]
    rng.shuffle(rows)
    pairs = []
    for r in rows:
        g = json.loads(r["expected_decision_json"])
        req = json.loads(r["request_json"])
        gold = g["selected_services"][0]
        lack = [x["service_id"] for x in g.get("rejected_services") or []
                if CAP.search(x.get("reason", "")) and not NON_CAP.search(x.get("reason", ""))]
        if not lack:
            continue
        cands = {c["service_id"]: c for c in req["candidates"]}
        if gold not in cands or any(s not in cands for s in lack):
            continue
        sparse = len(pairs) % 2 == 1
        base = dict(req)
        if sparse:
            base["context"] = {}
            base["structured_constraints"] = []
        fit = {**base, "candidates": [c for c in req["candidates"] if c["service_id"] in set(lack) | {gold}]}
        nofit = {**base, "candidates": [c for c in req["candidates"] if c["service_id"] in set(lack)]}
        pairs.append({"src": r["id"], "sparse": sparse, "gold": gold,
                      "fit": with_request(r, fit, r["id"] + "-fit", "single"),
                      "nofit": with_request(r, nofit, r["id"] + "-nofit", "abstain")})
        if len(pairs) >= 240:
            break
    with open(f"{out}/pairs.jsonl", "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(len(sample), "sample rows;", len(pairs), "pairs", sum(p["sparse"] for p in pairs), "sparse")


if __name__ == "__main__":
    main()
