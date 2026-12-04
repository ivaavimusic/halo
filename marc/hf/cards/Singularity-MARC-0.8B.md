---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
datasets:
- singularity-layer/MARC-train
- singularity-layer/MARC-eval-unseen
language:
- en
tags:
- agents
- tool-selection
- decision-model
- x402
- white-circle-halo-competition
---

# Singularity-MARC-0.8B

**Built for the White Circle Halo Competition** (`ft-hf` track): `Qwen/Qwen3.5-0.8B` post-trained with
[Halo](https://github.com/whitecircle/halo) on
[`singularity-layer/MARC-train`](https://huggingface.co/datasets/singularity-layer/MARC-train) to choose services for
software agents: a single pick, a workflow DAG, abstain, or clarify, under hard and soft constraints and real-world
evidence, across REST, MCP, x402, GraphQL, CLI and cloud services.

**Status: card prepared before training. Results, training recipe and the reproduce command are added after the run;
no number is reported here until it is measured.**

| Metric on MARC-eval-unseen | Qwen3.5-0.8B (base) | Singularity-MARC-0.8B |
|---|---|---|
| Exact decision match | TBD | TBD |
| Hard-constraint violation rate | TBD | TBD |
| Abstention precision / recall | TBD | TBD |
| Workflow exact match | TBD | TBD |
| ECE / Brier | TBD | TBD |

Sibling model: [`singularity-layer/Singularity-xMESH-0.8B`](https://huggingface.co/singularity-layer/Singularity-xMESH-0.8B).

Team lead: @ivaavimusic
