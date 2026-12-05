"""Step 1 of the local experiment: compute the capability-gap direction from training pairs, then screen layers and
strengths by the decision-mode token alone (one prefill per row; no generation).

    python marc/research/steering/screen.py <model dir> <runs dir> <realworld.jsonl> <key_v2.json>

Writes <runs>/direction.pt (per-layer r, k, scale) and <runs>/screen.json.
"""
import json
import sys
import time

import torch

sys.path.insert(0, "/Users/avigaba/Documents/Development/Halo/halo-private")
sys.path.insert(0, "/Users/avigaba/Documents/Development/Halo/halo-private/marc/research/steering")
import steer_lib as S  # noqa: E402

LAYERS = (5, 8, 11, 14, 17)
ALPHAS = (0.5, 1.0, 2.0)


def auc(pos, neg):
    pos, neg = torch.as_tensor(pos), torch.as_tensor(neg)
    return float((pos[:, None] > neg[None, :]).float().mean())


def mode_of(p):
    return max(p, key=p.get)


def summarise(name, probs, sample, rw, keys, perm_probs, perm_ids):
    out = {"config": name}
    n_eval = len(sample)
    by = {}
    for r, p in zip(sample, probs[:n_eval]):
        k = (r["subset"], r["decision_type"])
        by.setdefault(k, []).append(mode_of(p) == r["decision_type"])
    out["mode_acc"] = {f"{a}/{b}": round(sum(v) / len(v), 3) for (a, b), v in sorted(by.items())}
    ev = [mode_of(p) == r["decision_type"] for r, p in zip(sample, probs[:n_eval]) if r["subset"] == "eval"]
    ho = [mode_of(p) == r["decision_type"] for r, p in zip(sample, probs[:n_eval]) if r["subset"] == "heldout"]
    out["eval_mode_acc"] = round(sum(ev) / len(ev), 4)
    out["heldout_mode_acc"] = round(sum(ho) / len(ho), 4)
    rwp = probs[n_eval:]
    ok = 0
    must_abstain = picked = must_pick = gave_up = 0
    for r, p in zip(rw, rwp):
        k = keys[r["id"]]["accept"]
        m = mode_of(p)
        allowed = set(k["modes"]) | ({"single"} if k["single"] else set()) | ({"workflow"} if k["workflow_sets"] else set())
        ok += m in allowed
        if not k["single"] and not k["workflow_sets"]:
            must_abstain += 1
            picked += m in ("single", "workflow")
        if k["single"] and not k["modes"]:
            must_pick += 1
            gave_up += m in ("abstain", "clarify")
    out["rw_mode_ok"] = f"{ok}/{len(rw)}"
    out["rw_picked_when_only_abstain_fits"] = f"{picked}/{must_abstain}"
    out["rw_gave_up_when_pick_required"] = f"{gave_up}/{must_pick}"
    idx = {r["id"]: i for i, r in enumerate(sample)}
    same = sum(mode_of(perm_probs[j]) == mode_of(probs[idx[rid]]) for j, rid in enumerate(perm_ids))
    out["perm_mode_same"] = round(same / len(perm_ids), 3)
    singles = [p["abstain"] for r, p in zip(sample, probs[:n_eval]) if r["decision_type"] == "single"]
    out["mean_p_abstain_on_gold_single"] = round(sum(singles) / len(singles), 4)
    return out


def main() -> None:
    model_dir, runs, rw_path, key_path = sys.argv[1:5]
    tok, model = S.load(model_dir)
    pairs = S.load_jsonl(f"{runs}/pairs.jsonl")
    full = S.load_jsonl(f"{runs}/eval_sample.jsonl")
    # screening subset (prefill is ~5 s/row on MPS): 25 per eval mode + 20 held-out; 40 permuted re-asks
    sample, seen = [], {}
    for r in full:
        key = r["decision_type"] if r["subset"] == "eval" else "heldout"
        if seen.get(key, 0) < (20 if key == "heldout" else 25):
            seen[key] = seen.get(key, 0) + 1
            sample.append(r)
    ids = {r["id"] for r in sample}
    perm = [r for r in S.load_jsonl(f"{runs}/perm_sample.jsonl") if r["id"] in ids][:40]
    rw = S.load_jsonl(rw_path)
    keys = {k["id"]: k for k in json.load(open(key_path))}
    t0 = time.time()
    texts = [S.prompt(tok, p["fit"]) for p in pairs] + [S.prompt(tok, p["nofit"]) for p in pairs]
    pp, res, ain = S.mode_probs(tok, model, texts, capture_layers=LAYERS, batch=1)
    n = len(pairs)
    print(f"pairs prefilled in {time.time() - t0:.0f}s", flush=True)
    base_pair_acc = sum(mode_of(p) == "single" for p in pp[:n]) / n, sum(mode_of(p) == "abstain" for p in pp[n:]) / n
    tr, va = list(range(0, int(n * 0.75))), list(range(int(n * 0.75), n))
    direction = {}
    layer_stats = {}
    for L in LAYERS:
        fit, nof = res[L][:n], res[L][n:]
        diff = nof[tr].mean(0) - fit[tr].mean(0)
        r = diff / diff.norm()
        a_fit, a_nof = ain[L][:n], ain[L][n:]
        mu = torch.cat([a_fit[tr], a_nof[tr]]).mean(0)
        k = a_nof[tr].mean(0) - a_fit[tr].mean(0)
        k = k - (k @ mu) / (mu @ mu) * mu
        scale = float(k @ a_nof[tr].mean(0))
        direction[L] = {"r": r, "k": k, "scale": scale, "gap": float(diff.norm()),
                        "res_norm": float(torch.cat([fit, nof]).norm(dim=1).mean())}
        layer_stats[L] = {"val_auc_residual": round(auc((nof[va] @ r).tolist(), (fit[va] @ r).tolist()), 3),
                          "val_auc_key": round(auc((a_nof[va] @ k).tolist(), (a_fit[va] @ k).tolist()), 3),
                          "gap_norm": round(float(diff.norm()), 2), "mean_res_norm": round(direction[L]["res_norm"], 2),
                          "key_val_fit_mean": round(float((a_fit[va] @ k).mean()) / scale, 3),
                          "key_val_nofit_mean": round(float((a_nof[va] @ k).mean()) / scale, 3)}
    torch.save(direction, f"{runs}/direction.pt")
    print(json.dumps(layer_stats, indent=1), flush=True)

    eval_texts = [S.prompt(tok, r) for r in sample] + [S.prompt(tok, r) for r in rw]
    perm_texts = [S.prompt(tok, r) for r in perm]
    perm_ids = [r["id"] for r in perm]
    report = {"base_pair_mode_acc": {"fit->single": base_pair_acc[0], "nofit->abstain": base_pair_acc[1]},
              "layers": layer_stats, "configs": []}

    def run(name):
        t = time.time()
        probs, _, _ = S.mode_probs(tok, model, eval_texts)
        pprobs, _, _ = S.mode_probs(tok, model, perm_texts)
        vp, _, _ = S.mode_probs(tok, model, [texts[i] for i in va] + [texts[n + i] for i in va])
        s = summarise(name, probs, sample, rw, keys, pprobs, perm_ids)
        s["val_pairs_fit_single"] = round(sum(mode_of(p) == "single" for p in vp[:len(va)]) / len(va), 3)
        s["val_pairs_nofit_abstain"] = round(sum(mode_of(p) == "abstain" for p in vp[len(va):]) / len(va), 3)
        s["seconds"] = round(time.time() - t)
        report["configs"].append(s)
        print(json.dumps(s), flush=True)
        json.dump(report, open(f"{runs}/screen.json", "w"), indent=1)

    run("r3")
    best = sorted(LAYERS, key=lambda L: -layer_stats[L]["val_auc_key"])[:2]
    for L in best:
        d = direction[L]
        for a in ALPHAS:
            W = S.layers(model)[L].mlp.down_proj.weight
            orig = W.data.clone()
            W.data = (orig.float() + S.conditional_edit(d["r"], d["k"], d["scale"], a * d["gap"]).to(W.device)).to(W.dtype)
            try:
                run(f"fold L{L} alpha{a}xgap")
            finally:
                W.data = orig


if __name__ == "__main__":
    main()
