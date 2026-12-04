---
license: apache-2.0
language:
- en
pretty_name: MARC eval (unseen providers)
task_categories:
- text-generation
tags:
- agents
- tool-selection
- service-selection
- evaluation
- white-circle-halo-competition
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test.jsonl
---

# MARC eval (unseen providers)

**Built for the White Circle Halo Competition** (`ft-hf` track). Held-out evaluation for
[`singularity-layer/Singularity-MARC-0.8B`](https://huggingface.co/singularity-layer/Singularity-MARC-0.8B); training
data: [`singularity-layer/MARC-train`](https://huggingface.co/datasets/singularity-layer/MARC-train).

{n_eval} rows: {eval_mix}. Every candidate brand here is absent from training (brand-level split), and no row is an
exact or near duplicate of a training row (MinHash over intent, constraints and candidate names/descriptions,
Jaccard >= 0.6). Same generation and three-way validation as the train set; single picks balanced so the
cheapest / top-rated / first-listed candidate is the answer at chance rate ({eval_sc}).

Score a model by exact decision match (type + services + DAG edges), hard-constraint violation rate, abstention
precision/recall and calibration: `python -m marc.eval_suite --eval-file <test.jsonl> --preds-file <preds.jsonl>`
in the code repository. Do not train on this set.

Team lead: @ivaavimusic
