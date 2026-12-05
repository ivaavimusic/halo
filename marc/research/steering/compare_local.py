"""Side-by-side of two local gen_mlx.py reports (same rows, same MLX bf16 runtime): eval sample, held-out sample,
permutation check, real-world v2."""
import json
import sys

runs, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
A, B = json.load(open(f"{runs}/{a}.json")), json.load(open(f"{runs}/{b}.json"))
RA, RB = (json.load(open(f"{runs}/{x}.rw_v2.json"))["table"][x] for x in (a, b))
keys = ["exact_match", "exact_match_single", "exact_match_workflow", "exact_match_abstain", "exact_match_clarify",
        "abstain_precision", "abstain_recall", "clarify_precision", "valid_json_rate", "hard_violation_rate", "ece"]
rows = []
for sub in ("eval", "heldout"):
    for k in keys:
        rows.append((f"{sub}.{k}", A[sub].get(k), B[sub].get(k)))
rows.append(("permutation.consistency", A["permutation"]["consistency"], B["permutation"]["consistency"]))
for k in ("v2_exact", "picked_when_only_abstain_fits", "gave_up_when_a_pick_is_required"):
    rows.append((f"realworld.{k}", RA[k], RB[k]))
out = {"a": a, "b": b, "rows": rows}
print(f"{'metric':42s} {a:>14s} {b:>14s}")
for k, x, y in rows:
    print(f"{k:42s} {str(x):>14s} {str(y):>14s}")
json.dump(out, open(f"{runs}/compare_{a}_vs_{b}.json", "w"), indent=1)
