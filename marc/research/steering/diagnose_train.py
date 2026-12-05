"""Diagnosis counts on the round-3 MARC training rows (MARC-train default config, kind == 'marc'). No model calls.

    python3 marc/research/steering/diagnose_train.py <MARC-train data/train.jsonl> <realworld.jsonl> <out.json>

1. Abstain rows by WHY nothing fits, from the gold rejected_services reasons (one reason per candidate):
   capability (the candidate lacks what the ask needs), budget (price/budget), other limit (rating, uptime, latency,
   rate limit, compliance, protocol, auth, payment method, region, self-hosting/open source, evidence).
   A row is "capability gap for every candidate" when every rejected candidate is rejected for capability only.
   The loose count also accepts a reason that names a missing capability next to a limit (e.g. "lacks X and over budget").
2. Whether the needed capability is stated as a structured constraint (capabilities contains X) or only in text.
3. Rows shaped like real asks: empty context, no structured constraints, no budget, short intent.
"""
import collections
import json
import re
import sys

BUDGET = re.compile(r"\$|cost|price|pricing|budget|expensive|exceed|per[- ]call|per[- ]request|fee", re.I)
LIMIT = re.compile(r"rating|review|uptime|latency|rate[ _-]?limit|complian|soc ?2|hipaa|gdpr|pci|iso|protocol|graphql|"
                   r"\bauth|oauth|api[ _]key|payment method|crypto|card|region|eu\b|self[- ]host|open[- ]source|license|"
                   r"verified|status|incident|volume|certif|deprecat|archiv|sla|p95|ms\b|requests per", re.I)
CAP = re.compile(r"lack|missing|does not (offer|provide|support|list|state|include|cover|have)|doesn't|no [a-z_ ]*capabilit|"
                 r"capabilit|not (a|an) |only (offers|provides|does|handles)|not support|cannot|can't|unrelated|irrelevant|"
                 r"no (support|feature)|focus(es|ed)? on|is a .* (tool|service|api), not", re.I)


def reason_kind(text: str) -> str:
    if BUDGET.search(text):
        return "budget"
    if LIMIT.search(text):
        return "limit"
    if CAP.search(text):
        return "capability"
    return "other"


def main() -> None:
    train = [json.loads(x) for x in open(sys.argv[1])]
    marc = [r for r in train if r.get("kind") == "marc"]
    out = {"marc_rows": len(marc), "modes": dict(collections.Counter(r["decision_type"] for r in marc))}
    ab = [r for r in marc if r["decision_type"] == "abstain"]
    row_class = collections.Counter()
    loose = collections.Counter()
    cap_where = collections.Counter()
    examples = collections.defaultdict(list)
    for r in ab:
        g = json.loads(r["expected_decision_json"])
        req = json.loads(r["request_json"])
        kinds = [reason_kind(x.get("reason", "")) for x in g.get("rejected_services") or []]
        if not kinds:
            cls = "no_reasons"
        elif all(k == "capability" for k in kinds):
            cls = "capability_gap_every_candidate"
        elif "capability" not in kinds and all(k == "budget" for k in kinds):
            cls = "budget_only"
        elif "capability" not in kinds and "budget" not in kinds:
            cls = "other_limit_only"
        elif "capability" not in kinds:
            cls = "budget_and_other_limit"
        else:
            cls = "mixed_capability_and_limit"
        row_class[cls] += 1
        caps = [bool(CAP.search(x.get("reason", ""))) for x in g.get("rejected_services") or []]
        if caps and all(caps):
            loose["every_candidate_reason_mentions_a_missing_capability"] += 1
        elif any(caps):
            loose["some_candidates_capability_others_limits"] += 1
        else:
            loose["no_capability_reason_at_all"] += 1
        if len(examples[cls]) < 2:
            examples[cls].append({"id": r["id"], "intent": req["intent"][:160],
                                  "reasons": [x.get("reason", "")[:110] for x in g["rejected_services"][:3]]})
        if cls == "capability_gap_every_candidate":
            sc = req.get("structured_constraints") or []
            has_struct_cap = any(c.get("key") == "capabilities" for c in sc)
            meta = json.loads(r.get("label_meta_json") or "{}")
            nl_cap = any(c.get("key") == "capabilities" for c in meta.get("nl_hard_constraints") or [])
            cap_where["structured_capabilities_constraint" if has_struct_cap else
                      ("nl_hard_constraint_only" if nl_cap else "intent_text_only")] += 1
    out["abstain_rows"] = len(ab)
    out["abstain_by_why"] = dict(row_class.most_common())
    out["abstain_loose_capability_mention"] = dict(loose)
    out["capability_gap_rows_where_capability_is_stated"] = dict(cap_where)
    out["abstain_examples"] = examples

    def shape(req: dict) -> dict:
        return {"empty_context": not req.get("context"), "no_structured": not req.get("structured_constraints"),
                "no_budget": req.get("max_total_budget_usd") in (None, 0),
                "empty_nl": not (req.get("natural_language_constraints") or "").strip(),
                "short_intent": len(req.get("intent") or "") <= 200}

    sh = collections.Counter()
    real_like = collections.Counter()
    for r in marc:
        s = shape(json.loads(r["request_json"]))
        for k, v in s.items():
            sh[k] += v
        if s["empty_context"] and s["no_structured"] and s["no_budget"]:
            real_like["no_context_no_structured_no_budget"] += 1
            real_like[f"  of which {r['decision_type']}"] += 1
            if s["short_intent"]:
                real_like["  ... and intent <= 200 chars"] += 1
    out["train_field_shape"] = dict(sh)
    out["real_ask_shaped_rows"] = dict(real_like)
    rw = [json.loads(x) for x in open(sys.argv[2])]
    rsh = collections.Counter()
    for r in rw:
        for k, v in shape(json.loads(r["request_json"])).items():
            rsh[k] += v
    out["realworld_field_shape_53"] = dict(rsh)
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "abstain_examples"}, indent=1))
    for k, v in examples.items():
        print(k, json.dumps(v[0])[:400])


if __name__ == "__main__":
    main()
