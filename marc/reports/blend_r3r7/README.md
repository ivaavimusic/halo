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
