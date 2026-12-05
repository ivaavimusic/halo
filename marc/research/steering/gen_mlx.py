"""Full greedy decisions on the fixed sample through a local mlx_lm.server (bf16, Metal), then the scores.

    python gen_mlx.py <mlx model dir> <runs dir> <realworld.jsonl> <key_v2.json> <label> [rw|all]

Prompts are the judges' prompt text (chat template + schema hint), sent to /v1/completions, temperature 0,
1024 new tokens, 8 in flight. Writes <runs>/<label>.outputs.jsonl, .perm.jsonl, .rw.jsonl and <label>.json.
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, "/Users/avigaba/Documents/Development/Halo/halo-private")
from transformers import AutoTokenizer  # noqa: E402

from marc.model_scoring import permutation_consistency, score, with_schema_hint  # noqa: E402

model, runs, rw_path, key_path, label = sys.argv[1:6]
runs = os.path.abspath(runs)
WHICH = sys.argv[6] if len(sys.argv) > 6 else "all"  # "rw" = only the 53 real asks
PORT = 8093
URL = f"http://127.0.0.1:{PORT}"


def load(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def complete(text):
    body = json.dumps({"prompt": text, "temperature": 0, "max_tokens": 1024, "stop": ["<|im_end|>"]}).encode()
    req = urllib.request.Request(f"{URL}/v1/completions", data=body, headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.loads(r.read())["choices"][0]["text"]
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(5)
    return f"ERROR {err}"


def run(rows, tok):
    texts = {r["id"]: tok.apply_chat_template(with_schema_hint(r["messages"])[:2], tokenize=False, add_generation_prompt=True)
             for r in rows}
    out = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(complete, t): rid for rid, t in texts.items()}
        for i, f in enumerate(cf.as_completed(futs), 1):
            out[futs[f]] = f.result()
            if i % 25 == 0:
                print(f"{label}: {i}/{len(rows)} in {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    tok = AutoTokenizer.from_pretrained(model)
    sample, perm, rw = load(f"{runs}/eval_sample.jsonl"), load(f"{runs}/perm_sample.jsonl"), load(rw_path)
    srv = subprocess.Popen(["uv", "run", "--no-project", "--with", "mlx-lm", "mlx_lm.server", "--model", model,
                            "--port", str(PORT), "--decode-concurrency", "8", "--prompt-concurrency", "8",
                            "--max-tokens", "1024"], stdout=open(f"{runs}/{label}.server.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"{URL}/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                time.sleep(2)
        res = {}
        sets = (("rw", rw),) if WHICH == "rw" else (("rw", rw), ("sample", sample), ("perm", perm))
        for name, rows in sets:
            res[name] = run(rows, tok)
            with open(f"{runs}/{label}.{name}.jsonl", "w") as f:
                for rid, t in res[name].items():
                    f.write(json.dumps({"id": rid, "text": t}) + "\n")
    finally:
        srv.terminate()
        srv.wait()
    report = {"label": label, "model": model}
    if WHICH == "rw":
        subprocess.run([sys.executable, "-m", "marc.realworld_v2_report", "--key", key_path, "--rows", rw_path,
                        "--out", f"{runs}/{label}.rw_v2.json", "--gen", f"{label}={runs}/{label}.rw.jsonl"],
                       cwd="/Users/avigaba/Documents/Development/Halo/halo-private", check=True)
        return
    for sub in ("eval", "heldout"):
        rows = [r for r in sample if r["subset"] == sub]
        report[sub] = score(rows, res["sample"])
    report["permutation"] = permutation_consistency([r for r in sample if r["id"] in res["perm"]], res["sample"], res["perm"])
    json.dump(report, open(f"{runs}/{label}.json", "w"), indent=1)
    subprocess.run([sys.executable, "-m", "marc.realworld_v2_report", "--key", key_path, "--rows", rw_path,
                    "--out", f"{runs}/{label}.rw_v2.json", "--gen", f"{label}={runs}/{label}.rw.jsonl"],
                   cwd="/Users/avigaba/Documents/Development/Halo/halo-private", check=True)


if __name__ == "__main__":
    main()
