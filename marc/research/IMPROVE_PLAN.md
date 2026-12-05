# MARC round 5: improvement plan (research only, nothing spent)

Written 2026-12-05. Research and planning only: no GPU, HF Jobs, Modal or API money was spent. Per-row outputs
came from the existing run bucket (`hf://buckets/singularity-layer/marc-runs/round{1,3,4}/...outputs.jsonl`) and
from `~/wt/marc-rw/scored/` (real-world). Codex (`codex exec`, read-only) reviewed the plan in two rounds.

## In plain words

- Round 3 makes two kinds of mistakes. On our own test it sometimes misreads numbers ("15 reviews is below the
  minimum of 10") and says "nothing fits" when something does. On real questions from the web it does the opposite:
  it picks a service that cannot do the job and invents a reason ("whisper.cpp does speaker diarization").
- The main cause of the real-world gap is a mismatch with the training data. Every real question arrives with no
  structured limits and no context. That combination almost never appears in training (11 of 9,999 rows have no
  context), so the model fills the gaps with made-up preferences.
- Round 4 failed for a reason we can now see. It trained the finished round 3 again, mostly on "pick one" rows.
  That made the model more eager to pick, so it got better at picking and worse at saying "nothing fits".
- The plan: retrain from the base model with the same recipe and the same amount of training. Change three things.
  The second pass over the data shows each question with its options in a new order. About 10% of rows are
  rewritten to look like real questions (no context, no structured limits). About 500 new rows teach "the closest
  option still lacks the feature, so say nothing fits", balanced with rows where the option does have it.
- Before training, try one free weight merge of round 1 and round 3, which make different mistakes. It costs about
  $2 to score.
- Be honest about the odds. The gate requires that none of about 20 numbers goes down. Codex puts the chance that any
  single run clears all of them at 5-10%. If nothing clears, round 3 stays.
- Cost of round 5: about $9 of GPU on the main path, $25 at most with both follow-ups, plus about $15 of labelling
  calls for new data. Well under the $40 GPU line.
- Two shortcuts are off the table. One is voting over several option orders inside the judges' command: it makes the
  order test pass by construction, which the competition rules count as "a check switched off to pass"
  (AGENTS.md:203). The other is training on, or tuning against, the 53 real-world questions.

## 1. What round 3 gets wrong (evidence)

### MARC-eval-unseen (1,000 rows, r3 EM 0.932, 68 errors)

| Error | r3 | r1 | Example / note |
|---|---:|---:|---|
| single -> abstain | 7 | 1 | Numeric slips: "has 15 reviews, below the minimum 10 -> abstain"; "$25, still under the $30 budget ... abstain" |
| single, wrong pick | 18 | 17 | 6 picked the cheapest candidate (price shortcut); tradeoff_single 9, conflicting_evidence 4 |
| clarify -> single | 5 | 4 | picks instead of asking |
| abstain -> single | 4 | 13 | r3 fixed most of r1's under-abstaining here |
| invalid JSON | 5 | 3 | 4 of 5 are runaway self-talk inside the JSON ("But wait, let me re-check..."), 1-4k chars |
| workflow misses | 29 | 36 | r3: 15 right services but wrong edges, 14 wrong services (r1 also had 2 workflow -> abstain) |

- Flips: r1 right and r3 wrong on 27 rows (single 15, workflow 9). r3 right and r1 wrong on 33 (workflow 16,
  abstain 10, single 7). Both wrong on 41. Picking the better of r1 and r3 per row would score 0.959, so their errors
  are complementary. r3 vs r4: 20 / 19 flips.
- **Held-out dev (192): 14 errors.** 6 wrong single picks (r1: 3) and 8 workflow misses (5 edges, 3 services). No
  mode confusions. The held-out drop is entirely wrong picks and workflow edges.
- **Order consistency (300 rows, 3 seeds): 0.936 vs r1 0.948.** Only aggregates are stored (permuted outputs are not
  saved). Wrong single picks are the most likely source, since those are the decisions with several plausible
  answers.

### Real-world (53 real asks; key: 29 abstain, 23 single, 1 workflow; r3 0.585, GPT-6.1-Terra 0.755)

- **Confusions:** 8 abstain -> single, 5 single -> abstain (GPT also misses 4 of those 5, so the key is arguable),
  12 of 23 single picks wrong. GPT's single-pick accuracy is the same, 0.478. GPT's whole lead is that it abstains on
  29 of 29.
- **All 8 false picks are invented abilities.** Examples: "whisper.cpp ... offering speaker diarization", "Postmark
  is self-hosted", "CoinCap ... provides stock/futures/options". Several also invent a user preference that the
  request never states ("matching user preference local/free", "risk-averse").
- **Distribution shift:**

| Field | Real-world (53) | MARC train (9,999) |
|---|---:|---:|
| Empty context | 53 (100%) | 11 (0.1%) |
| Empty structured constraints | 53 (100%) | 424 (4%) |
| Empty NL constraints | 18 (34%) | 433 (4%) |
| 10 candidates | 9 (17%) | 19 (0.2%) |

  Real candidates also carry coarse capability tags ("saas_app", "payment processing"). Synthetic candidates have
  tags that line up with the request.
- **Noise caveat (from Codex):** 31 of 53 correct has a 95% Wilson interval of 0.45-0.71, and one row is worth 1.9
  points. Answering "abstain" every time scores 0.547. The 53 rows can show a boundary problem, but they cannot be
  used to select a model.

### Why round 4 and the blend failed

- r4 continued training round 3 on every single row plus half of the others, with no matching extra abstain or
  clarify rows. That moved the mode prior toward "pick". Real-world false picks went from 8/29 to 13/29, abstain
  recall from 0.953 to 0.913, and ECE from 0.023 to 0.031.
- The linear blend only interpolates along r4's delta from r3, so it moves along the same trade-off.
- Lesson: order augmentation must keep the mode mix and the token budget fixed, and must start from base, not
  continue from round 3.

## 2. Techniques considered (with arXiv ids) and verdicts

| Technique | Papers | Verdict for MARC |
|---|---|---|
| Permutation / order augmentation, consistency objectives | 2403.13590 (teacher-student permutation debiasing), 2503.23483 (order independence with fine-tuning), 2603.21016 (PA-GRPO, permutation-consistency reward), 2406.03009 | **Use** as a balanced second pass in a from-base run (rank 1). A consistency loss needs a custom trainer: skip |
| Replay / data mixing against forgetting | 2403.08763 | **Use**: keep typed, warm-up and general rows at r3 frequencies in both passes |
| Hard negatives, abstain/clarify data | 2504.18851 (When2Call: models call tools when they should not; preference training beat SFT there) | **Use** near-miss rows, balanced with near-miss positives (rank 1) |
| Rejection-sampling FT / self-training | 2308.01825 (RFT), 2203.14465 (STaR) | **Conditional** follow-up on hard train prompts (rank 3) |
| GRPO / RL with verifiable rewards | 2402.03300 (GRPO), 2411.15124 (Tulu 3 RLVR), 2509.04259 (RL's Razor: on-policy RL forgets less) | **Defer.** Halo's GRPO is offline (off-policy), so the RL's Razor argument does not carry over. With 8 samples and a 10% per-sample success rate, only ~57% of groups have any signal |
| DPO / ORPO / KTO | 2305.18290, 2403.07691, 2402.01306 | **Fallback** (rank 4): pairs in both directions, mined on train only |
| Merging beyond linear | 2306.01708 (TIES), 2311.03099 (DARE), 2403.19522 (Model Stock), 2203.05482 (soups), 2109.01903 (WiSE-FT) | **One probe** (rank 5): TIES of the r1 and r3 task vectors. No sweeps |
| LoRA vs full FT | 2405.09673 (LoRA learns less, forgets less) | **Skip**: full FT already raised MMLU; LoRA would have to recover workflow and typed gains |
| Calibration / abstention thresholds | 1706.04599 (temperature scaling), 2405.01563 (conformal abstention) | **Report only.** The token-ECE metric has no temperature knob in the judges' path. A confidence threshold cannot fix both directions (r3 over-abstains on eval and under-abstains on real asks) |
| Self-consistency / permutation voting at inference | 2203.11171, 2310.07712 | **Not in the judges' command** (order test passes by construction = rules issue). Fine as a disclosed serving option, scored separately |
| Constrained JSON decoding | 2408.02442 (format restrictions can hurt reasoning) | **Serving option only.** It fixes the 5 runaway outputs, but it changes the token probabilities behind ECE/AUROC. Must be applied to base and MARC alike if ever used |

## 3. Ranked shortlist

Costs use the observed HF Jobs H200 rate of $5.00/h. The r3 train ran 53 min ($4.45); a full gate eval runs ~23
min ($1.92). Pass chances are Codex's judgement for "every r3 gate metric holds". They are estimates, not
measurements.

### 1. From-base r5a: balanced reshuffled second pass + sparse rewrites + near-miss rows

- **Should raise:** order consistency, single, held-out (second pass with reshuffled candidates); real-world EM and
  abstain recall (sparse rewrites, near-miss abstains). It may also cut the "cheapest" shortcut picks.
- **Risk:** abstain precision (0.953) and clarify precision (1.0, so a single false clarify fails), if the new rows
  shift the prior. Token ECE (0.0234) can move either way.
- **Cost:** ~1.0 h train + 0.4 h gate = **~$7**. About $12 of labelling.
- **Pass chance:** 5-10%.
- **Exact change.** New `marc/r5_data.py` (from `r4_data.py`) builds config `MARC-train:r5_mix`, one file trained for
  1 epoch:
  - Pass A is r3's rows unchanged: the MARC `default` rows, `typed_decisions`, `warmup_tool_decision_extra`, the
    warm-up and the general rows.
  - Pass B is the same rows again. Every MARC row (all four modes, not just singles) gets its candidates reshuffled
    with `model_scoring.permuted_row`, using a fixed seed. Also reorder the gold `rejected_services` to follow the new
    candidate order; today `permuted_row` leaves the target in the old order. Check that each reshuffled answer still
    names the same services and workflow edges.
  - In pass B, replace about 1,000 MARC rows (10%, taken pro rata across modes) with **sparse** versions:
    `context: {}` and `structured_constraints: []`. Only rows qualify where every hard constraint's key and value
    already appear in the NL text. The deterministic validator must re-check the gold, and the label must not change.
    Rows that fail the check are dropped, not relabelled. Hand-audit 50 before training.
  - Add about 500 new rows that replace an equal number of pass-B MARC rows, keeping 50/20/15/15:
    - ~250 near-miss pairs from the real catalog, train brands only. Each pair is an ask for a specific feature whose
      most similar candidate lacks it (abstain), plus the same ask with a candidate that has it (single).
    - ~250 newly harvested real asks (`marc/realworld.py`, new posts only). Dedup by URL, by 8-gram match against the
      53, and by source thread. Keep a row only when three labellers agree (add a third family).
  - **Held-out:** exclude the 192 round-1 held-out ids explicitly, as `r4_data.py` does. Merging the configs into one
    changes Halo's 2% split, so the held-out set must be removed by id.
  - **Fresh holdout:** separately, build an untouched ~100-row real-ask holdout from sources not used for training.
    Score it once, at the end.
- **Config:** `marc/configs/sft_qwen35_0.8b_r5.yaml` is r3's config with `dataset: [singularity-layer/MARC-train:r5_mix@train]`
  and `num_train_epochs: 1.0`. Keep lr 2e-5 cosine, warm-up 20, seed 42, packing 8192 and the same effective batch.
  Check that the step count is ~622 and the tokens seen are ~7.5M, matching r3.

### 2. Order-only ablation (only if r5a fails, and the failure is in single/held-out/order)

- **What:** the same recipe as r5a with pass B reshuffled only: no sparse rows, no new rows. It shows whether the
  reshuffle alone raises single, held-out and order without moving abstain or ECE.
- **Should raise:** single, held-out, order. Little risk to real-world (no prior shift), but no gain there either.
- **Cost:** ~$7. Pass chance 3-6%.

### 3. Verified rejection-sampling fine-tune (RFT) on hard train prompts (conditional)

- **What:**
  - Take the best SFT model (r5a or r3) and find the train prompts it gets wrong, or answers with token confidence
    below 0.8. Mine on train only. Expect about 15-25% of prompts.
  - Sample 8 answers per prompt at T=1.0 with vLLM. Keep only answers whose whole decision (mode, services, workflow
    edges) matches gold and that have no hard violation and a rationale under 600 characters.
  - Fine-tune 1 epoch at lr 5e-6 on those answers, mixed 1:3 with r5a's own data (replay).
- **Should raise:** the numeric slips (single -> abstain), clarify -> single, workflow edges; also valid JSON, since
  runaway answers are filtered out.
- **Risk:** ECE, and the mode prior if one error type dominates the kept answers. Balance by mode.
- **Cost:** 0.3 h sampling + 0.5 h train + 0.4 h gate = **~$6**. Pass chance 2-4%.
- **Before training:** measure the share of prompts with at least one correct and one wrong sample. If it is under
  30%, skip this step. Offline GRPO (`scripts/training/grpo/offline.py`, `drop_degenerate_groups`, `kl_beta>0`) is
  the variant only if that share is high.

### 4. Balanced preference tuning (fallback to 3)

- **What:** DPO (`scripts/training/preference/dpo.py`, sigmoid, beta 0.1) on pairs mined from train only. Use pick ->
  abstain and abstain -> pick errors in equal numbers, plus clarify -> single, so the boundary does not move one way.
- **Should raise:** abstain/clarify boundary, real-world.
- **Risk:** precision/recall trade, ECE.
- **Cost:** ~$6. Pass chance 1-3%.

### 5. One TIES merge of r1 and r3 (run first: no training)

- **What:** task vectors `r1 - base` and `r3 - base`, TIES at density 0.5, sign election, weight 1.0. Merge on the
  Mac CPU (0.8B, free), then run one gate eval. No density sweep, and no looking at the 53 rows to choose.
- **Should raise:** single and held-out (from r1) while keeping workflow and abstain (from r3). The 0.959 oracle
  shows the errors are complementary. It does not show that a merge can capture them.
- **Risk:** workflow, abstain, ECE (the linear blends lost all three).
- **Cost:** **~$2** (eval only). Pass chance 0.5-2%. Stop at once if workflow, abstain or ECE drops.

## 4. Recommended round 5 recipe (order of work)

1. **Free:** freeze the judges' command and all test sets. Build and lock the fresh real-ask holdout (~$3 of
   labelling).
2. **$2:** TIES r1+r3 probe, one gate eval. If it passes every metric, it becomes the candidate and you stop.
3. **$0 GPU, ~$12 API:** build `r5_mix` (two passes, sparse rewrites, near-miss and real-ask rows). Hand-audit
   samples. Run the dedup report against MARC-eval-unseen, the typed-decisions test, the 53 and the holdout.
4. **$7:** train r5a from base. Run the unchanged gate vs r3 (`python3 -m marc.compare_rounds --r1 marc/reports/round3
   --new <r5a> --typed-new <typed report> --typed-bar 0.7595`), plus real-world 53 (report only) and the fresh
   holdout (first look). Save per-row outputs, including the permuted ones.
5. **Only on failure, picked by train/dev evidence and not by test probing:** step 2 or step 3 above ($6-7 each).
6. If nothing clears every metric, **keep round 3**. Report the best candidate as an ablation in the writeup.

**Budget:** main path (steps 2 + 4) about **$9 GPU**; worst case with both follow-ups about **$22-25 GPU**. Labelling is
about $15. Total under $40.

## 5. Where Codex disagreed (two rounds)

1. **Inference voting/canonicalisation.** I proposed it as rank-adjacent. Codex: in the judges' evaluator it makes
   the order test compare identical inputs, which is gaming. **Accepted:** dropped from the judges' path (AGENTS.md:203).
2. **Order augmentation timing.** In round 1 Codex wanted it delayed to a separate run ("r4 shows order gains can
   hide damage"). After the point that r4 confounded reshuffling with continuation and a mode-mix shift, Codex
   **agreed** to put a matched-budget reshuffled pass in r5a.
3. **GRPO.** Codex ranked it low: offline GRPO is off-policy, so RL's Razor does not apply, and groups often tie. It
   preferred RFT, but noted that self-generated targets do not guarantee low KL. **Accepted:** RFT first, GRPO only
   after a measured mixed-group pilot.
4. **ECE.** I claimed seed soups or a lower final LR would protect calibration. Codex **disagreed**: the soups paper
   reports no calibration gain, the r3/r4 blends made ECE worse, and the cosine schedule already ends near zero.
   Nothing is known to protect a 0.0234 ECE. Open risk, unresolved.
5. **Real-world set.** Codex: n=53 cannot select a model (always-abstain scores 0.547), and some keys are arguable.
   **Accepted:** use it to diagnose, and use a fresh holdout for the first-look decision.
6. **Overall odds.** Codex is far more pessimistic than I was: 5-10% for the best option to clear a strict
   no-regression gate on ~20 metrics. **Not resolved:** a strict gate on noisy small sets (192 held-out rows, where
   one row is 0.5 points; clarify precision at 1.0) may reject a truly better model. Changing the gate is a founder
   decision, not something this plan does.
