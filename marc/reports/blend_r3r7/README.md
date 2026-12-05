# r3/r7 weight blends (WiSE-FT style): stopped at the sanity check

Plan: W = (1-a) r3 + a r7 for a in {0.2, 0.3, 0.4, 0.5, 0.6}, plus `mlp50` (a 0.5 on MLP tensors only), each scored
on the full round-7 gate, real-world v2 and the 49-row holdout, in one H200 job with a pure-r3 rerun (a=0) as the
harness check.

Result: **stopped, no alpha gated or picked, nothing uploaded.** The a=0 weights are byte-identical to r3
(sha256 68f6e6fd...), yet the MARC-eval runs did not reproduce round 3: EM 0.929 / 0.931 / 0.928 (r3 0.932), valid
JSON 0.991-0.994 (0.995), token ECE 0.0265-0.0269 (0.0234). Greedy outputs differed between its own seed runs on
~470 of 1,000 rows; the round-7 job's three seed runs were byte-identical. Held-out, typed-decisions, real-world v2,
holdout, ARC and MMLU did reproduce exactly. The gap (0.3-0.4 point) is as large as the strict gate's tolerance, so
the job was cancelled at 24 min.

Likely cause: seven vLLM engines at `gpu_memory_utilization` 0.11 on one GPU. The 1,000-row set no longer fits the
smaller KV cache, so scheduling and preemption vary; the a=0 lane also ran while the other engines started.

Two findings for the rerun:
- Copying the bucket-mounted repo (`cp -a /src/.`) took **12.3 min**. That also explains the 12-minute gap in the
  round-7 eval job. Mount a tarball or only `marc/` plus the three JSONL files.
- Run the lanes one after another, each alone on the GPU at the default memory share (one engine per model,
  `marc.eval_lane`), score a=0 first and stop if it is off. About 5 min per model.

Partial numbers (not gated, same unreliable harness): `summary.json` -> `partial_blend_results_not_gated`.

## Rerun (2026-12-05, $0.39): stopped by my own check, no blend scored

Setup as proposed: source as one archive (startup 13 s instead of 12 min) and one model at a time with the GPU to
itself. a=0 reproduced every gated metric exactly: EM 0.932, workflow 0.855, ECE 0.0234, held-out, Laya, MMLU,
real-world v2, holdout (permutation +0.0012). The in-job check also required seeds 1 and 2 to match. Those reuse the
engine with a warm prefix cache, and their outputs drift (EM 0.927 / 0.930), so the script stopped the job. That
check was stricter than the founder's rule: the gate reads EM, workflow and ECE from seed 0. Agent error. Fix: check
seed 0 only, or reset the prefix cache between steps. A full run is about 30 min, about $2.5.

## Final run (2026-12-05, $1.81): no blend passes; r3 stays

a=0 reproduced r3 exactly on seed 0 (seeds 1-2 drift slightly on the reused engine, reported as noise).

| | r3 | a .2 | a .3 | a .4 | a .5 | mlp .5 |
|---|---:|---:|---:|---:|---:|---:|
| main EM | .932 | .931 | .931 | .934 | .929 | .930 |
| held-out | .927 | .938 | .922 | .922 | .922 | .927 |
| single / workflow | .946 / .855 | .946 / .840 | .950 / .840 | .956 / .850 | .950 / .830 | .950 / .835 |
| order | .936 | .946 | .947 | .944 | .947 | .949 |
| abstain recall | .953 | .967 | .953 | .940 | .953 | .953 |
| ECE | .0234 | .0302 | .0259 | .0265 | .0270 | .0236 |
| MMLU | .476 | .473 | .465 | .463 | .465 | .463 |
| Laya | .760 | .757 | .758 | .759 | .758 | .760 |
| real-world v2 | .679 | .698 | .698 | .755 | .792 | .717 |
| holdout 49 | .490 | .469 | .469 | .449 | .490 | .449 |

Strict: none. Relaxed: none (each has 3-5 drops of 1 point or more: workflow, MMLU, confidence AUROC, abstain).
Nothing uploaded. Closest trade-off: a .5 (real-world v2 +11 points, holdout equal) at workflow -2.5 and MMLU -1.1.
Real-world v2 labels came partly from DeepSeek, which also taught r7; the holdout shows no gain at any alpha.
