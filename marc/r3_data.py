"""Round-3 additions to MARC-train: two new configs, each checked against every test set we score on.

typed_decisions             LocalLLaMA/typed-decisions (Apache-2.0), split ``train`` only: one row per question
                            (state, question, allowed answers -> the gold argmax label), in the warm-up format
                            that ``marc.typed_bench`` scores. Test cases are never read as training data.
warmup_tool_decision_extra  More AgentToolDecisions-180K rows from the same builder and seed as the published
                            ``warmup_tool_decision`` config, minus every row id and decision group already in it.

Both are dropped row by row if they match a typed-decisions TEST case or a MARC-eval-unseen row exactly
(normalised text) or nearly (word 8-gram containment >= 0.6, measured on the smaller item).

    python -m marc.r3_data --atd-glob '<dir>/train-*.parquet' --warmup-published <warmup_tool_decision/train.jsonl> \
        --out-dir <dir>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from marc.aux_data import ATD_REPO, build_warmup
from marc.eval_model import _server_rows, load_split
from marc.typed_bench import DATASET as TD_REPO
from marc.typed_bench import REVISION as TD_REVISION
from marc.typed_bench import SYSTEM, load_cases, options

NEAR_DUP = 0.6
COLS = ["id", "kind", "scenario_type", "decision_type", "topology", "messages", "request_json",
        "expected_decision_json", "label_meta_json", "provenance_json", "license", "source"]
ATD_SOURCE = ("MaziyarPanahi/AgentToolDecisions-180K (upstream nvidia/When2Call, "
              "nvidia/Nemotron-SFT-Agentic-v2)")


def _toks(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def _grams(s: str, n: int = 8) -> set[bytes]:
    t = _toks(s)
    return {hashlib.md5(" ".join(t[i:i + n]).encode()).digest()[:8] for i in range(max(0, len(t) - n + 1))}


class TestIndex:
    def __init__(self, items: dict[str, str]):
        self.grams = {k: _grams(v) for k, v in items.items()}
        self.exact = {" ".join(_toks(v)) for v in items.values()}
        self.idx: dict[bytes, set[str]] = collections.defaultdict(set)
        for k, g in self.grams.items():
            for x in g:
                self.idx[x].add(k)

    def match(self, *texts: str) -> str | None:
        """'exact:<set>' / 'near:<set>' for the first test item this text duplicates, else None."""
        for t in texts:
            if " ".join(_toks(t)) in self.exact:
                return "exact"
        g = _grams(texts[0])
        hits = collections.Counter(k for x in g for k in self.idx.get(x, ()))
        for k, h in hits.items():
            if h / max(1, min(len(g), len(self.grams[k]))) >= NEAR_DUP:
                return "near:" + k.split(":")[0]
        return None


def _state(case_state: Any) -> Any:
    return json.loads(case_state) if isinstance(case_state, str) else case_state


def typed_rows() -> list[dict]:
    n_train = 1200
    cases = [r for off in range(0, n_train, 100) for r in _server_rows(TD_REPO, "all", "train", off, 100)]
    rows = []
    for c in cases:
        assert c["split"] == "train"
        qs, gold = json.loads(c["questions"]), json.loads(c["gold"])
        for name, q in qs.items():
            user = {"question": q["instructions"], "choices": options(q), "state": _state(c["state"])}
            rows.append({
                "id": f"td-{c['id']}-{name}", "kind": "typed_decisions", "scenario_type": c["workflow"],
                "decision_type": None, "topology": None,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
                    {"role": "assistant", "content": json.dumps({"answer": gold[name]["label"]}, ensure_ascii=False)},
                ],
                "request_json": None, "expected_decision_json": None, "label_meta_json": None,
                "provenance_json": json.dumps({"dataset": TD_REPO, "revision": TD_REVISION, "split": "train",
                                               "case": c["id"], "question": name}),
                "license": "apache-2.0", "source": f"{TD_REPO} (train split)",
            })
    return rows


def warmup_extra(atd_glob: str, published: Path, seed: int) -> list[dict]:
    pub = [json.loads(line) for line in published.read_text().splitlines() if line.strip()]
    ids = {r["id"] for r in pub}
    groups = {json.loads(r["provenance_json"])["group_id"] for r in pub}
    out = []
    for r in build_warmup(atd_glob, 2 * len(pub), seed):
        p = r["provenance"]
        if r["id"] in ids or p["group_id"] in groups:
            continue
        out.append({"id": r["id"], "kind": "warmup_tool_decision", "scenario_type": r["task_family"],
                    "decision_type": None, "topology": None, "messages": r["messages"], "request_json": None,
                    "expected_decision_json": None, "label_meta_json": None,
                    "provenance_json": json.dumps(p, ensure_ascii=False), "license": p["license"].lower(),
                    "source": ATD_SOURCE})
    assert all(json.loads(r["provenance_json"])["dataset"] == ATD_REPO for r in out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--atd-glob", required=True)
    ap.add_argument("--warmup-published", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    tests = {f"typed:{c['id']}": json.dumps(_state(c["state"]), ensure_ascii=False) for c in load_cases()}
    tests |= {f"marc:{r['id']}": next(m["content"] for m in r["messages"] if m["role"] == "user")
              for r in load_split("singularity-layer/MARC-eval-unseen", "test")}
    index = TestIndex(tests)
    report = {}
    for name, rows in (("typed_decisions", typed_rows()),
                       ("warmup_tool_decision_extra", warmup_extra(a.atd_glob, a.warmup_published, a.seed))):
        kept, drops = [], collections.Counter()
        for r in rows:
            user = next(m["content"] for m in r["messages"] if m["role"] == "user")
            hit = index.match(json.dumps(json.loads(user)["state"], ensure_ascii=False), user)
            if hit:
                drops[hit] += 1
            else:
                kept.append(r)
        d = a.out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        with (d / "train.jsonl").open("w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps({k: r[k] for k in COLS}, ensure_ascii=False) + "\n")
        report[name] = {"built": len(rows), "kept": len(kept), "dropped": dict(drops),
                        "by_type": dict(collections.Counter(r["scenario_type"] for r in kept))}
    report["checked_against"] = {"typed_decisions_test_cases": sum(k.startswith("typed:") for k in tests),
                                 "marc_eval_unseen_rows": sum(k.startswith("marc:") for k in tests),
                                 "near_dup_threshold": NEAR_DUP}
    (a.out_dir / "r3_data_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
