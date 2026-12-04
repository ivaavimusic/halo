# Third-party notices for the MARC datasets

The MARC training data mixes MARC's own generated rows with three third-party datasets. Every row records its
source in a `provenance` block (dataset, revision, row id, license). Data built by `marc/aux_data.py`.

## MaziyarPanahi/AgentToolDecisions-180K (tool-decision warm-up)

- Source: https://huggingface.co/datasets/MaziyarPanahi/AgentToolDecisions-180K , revision
  `22b91136648789a2881183dfc2f77d756659444c`, train split only (its validation and test splits are not used).
- Dataset card license: `other` (mixed upstream terms). Each row carries `source_license`; we keep only rows whose
  recorded license is CC BY 4.0, Apache-2.0 or MIT. In the train split every row is recorded as **CC BY 4.0**.
- Upstream data, credited by that dataset: NVIDIA `nvidia/Nemotron-SFT-Agentic-v2` and `nvidia/When2Call`
  (pinned revisions are recorded per row in `provenance.upstream_revision`). Thanks to NVIDIA and to Maziyar
  Panahi for releasing the data openly.
- Changes we made: one row per decision group; stratified sample by task family; agent states compacted (a
  system message that repeats the policy removed, the policy clipped to 2,000 characters, message text to 800,
  tool descriptions to 200, last 8 messages kept; tool names, required parameters and tool calls untouched);
  rewritten as chat rows with a JSON answer.
- License of our derived rows: CC BY 4.0, with this attribution.

## LocalLLaMA/typed-decisions (round-3 typed-decision rows)

- Source: https://huggingface.co/datasets/LocalLLaMA/typed-decisions , revision
  `93e940ed20f3671d74b4bdc15e49050355fa397a`, config `all`, **train split only**. Its test split is used only to
  score models (`marc/typed_bench.py`), never as training data.
- License: **Apache-2.0** (dataset card). Thanks to its authors for releasing the data and the benchmark openly.
- Changes we made: one chat row per question (agent state, question, allowed answers -> the gold label in JSON);
  dropped every row whose state is an exact or near duplicate (word 8-gram containment >= 0.6) of a test case or
  a MARC-eval-unseen row (140 rows, 28 cases). Built by `marc/r3_data.py`.
- The extra AgentToolDecisions rows of round 3 (`warmup_tool_decision_extra`) follow the section above.

## OpenAssistant/oasst2 (general-instruction regression guard)

- Source: https://huggingface.co/datasets/OpenAssistant/oasst2 , revision `179dd21fc5`, file
  `2023-11-05_oasst2_ready.trees.jsonl.gz`.
- License: **Apache-2.0**. Text written by OpenAssistant volunteers (human, not model output).
- Changes we made: English first-turn prompts with the reviewers' top-ranked (rank 0) human reply; reviewed,
  not deleted, not synthetic; dropped messages with toxicity > 0.1 or spam / PII / inappropriate labels > 0.3,
  and any mentioning OpenAssistant itself; exact-duplicate prompts removed.

## Models that generated or graded MARC rows

Listed with versions in `marc/MODELS.md`; every MARC row records its author and grader model, provider,
revision and prompt template id in `provenance`. Authors: `openai/gpt-oss-120b` (Apache-2.0),
`deepseek-ai/DeepSeek-V4-Flash-0731` (MIT), `zai-org/GLM-5.3-Flash` (MIT). Graders: the same open models plus
`mistral-large-2512` (Mistral Large 3, Apache-2.0). Evidence extraction: `Qwen/Qwen3-30B-A3B-Instruct-2507`
(Apache-2.0). Web evidence via Firecrawl search, statuspage.io public JSON and the HN Algolia API, each
evidence field citing its URL and retrieval time.
