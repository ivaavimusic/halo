# Changing one MARC behaviour without retraining: research notes (2026-12-05, $0)

Goal: "abstain when no candidate has the capability the ask needs" and "pick when one clearly fits", nothing else
moves. Constraint: the judges load plain HF weights in vLLM, so any intervention must live inside existing weight
matrices. vLLM's Qwen3.5 / Qwen3-Next code builds `o_proj` and `down_proj` with `bias=False`, so an added bias tensor
does not ship. Qwen3.5-0.8B has `tie_word_embeddings: true` and 24 layers (every 4th is full attention, the rest
Gated DeltaNet).

| Technique | arXiv | Mechanism | Side effects reported | Ships in vLLM plain weights? |
|---|---|---|---|---|
| Persona vectors ("evil" trait) | 2507.21509 | mean-difference trait direction; subtract at inference, or add during finetuning ("preventative steering") | large inference-time coefficients lower MMLU; preventative steering keeps MMLU | inference add needs a bias: no. Preventative needs training |
| CAA / ActAdd | 2312.06681 / 2308.10248 | add contrastive mean difference to the residual stream | "minimal" capability loss claimed; 2611.06001 finds only 37.5% of settings within 1 point | constant add = bias: no |
| ITI | 2306.03341 | shift a few heads along a direction | explicit trade-off with strength | bias: no |
| Refusal direction / abliteration | 2406.11717 | project the direction out of every matrix writing to the residual: `W <- W - r r^T W` | GSM8K +1.5 to -18.8 (2512.13655); abliterated models make different non-refusal decisions (2607.17427) | **yes** (pure weight edit) but all-or-nothing: removes, cannot add |
| ReFT / LoReFT | 2404.03592 | trained low-rank hidden-state intervention | strong efficiency | needs training; position-specific part does not fold |
| Task arithmetic / negation | 2212.04089 | add/subtract finetune deltas | negation leaves controls mostly intact | yes, but needs a finetuned delta (training) |
| ROME / MEMIT | 2202.05262 / 2210.07229 | closed-form rank-1/rank-k edit of an MLP output matrix keyed on an input pattern | good locality for facts | **yes** (edits `down_proj` in place) |
| LoRA + replay | 2405.09673 | low-rank finetune; forgets less than full FT | out-of-domain kept better | yes after merge; needs training (GPU) |
| Abstention directions | 2611.20441, 2611.35741 | mean-difference abstention direction in middle layers | steering the other way also lowered harmful-prompt refusals | as CAA |

(Ids from 2026 were found by a search agent reading the abstracts; I did not open those full texts.)

**Pick for MARC: a conditional rank-1 `down_proj` edit (ROME-style key -> CAA-style value).** At a middle layer L:
`r` = unit mean difference of the residual after L (no-fit minus fit), `k` = mean difference of the `down_proj`
input, made orthogonal to the mean input, scaled so the edit gives `+alpha*r` on the average no-fit ask and
`-alpha*r` on the average fit ask: `W_down[L] += alpha * r k^T / (k . mean_a_nofit)`. It is one in-place matrix
change (same shape, same keys), so vLLM loads it unchanged. Unlike abliteration it pushes both ways (abstain on
no-fit, pick on clear fit), which is exactly the pair of weak spots. Risk: the key also fires on unrelated tokens
and prompts, so order consistency, calibration and workflow can move; hybrid linear-attention models have no
published steering evidence.

Pairs come from MARC-train only (single rows where some candidates are rejected for lacking the capability;
fit = gold + those candidates, no-fit = those candidates only; half shown in the sparse real-ask shape). Never the 53
real asks, the eval set or the held-out split.

Practitioner notes (HN): abliteration threads (item 40665721) report anything from "lobotomized" to negligible
change; the persona-vector thread (44777760) agrees steering during training is the safe form.
