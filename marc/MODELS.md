# MARC data-generation models: inventory, licenses, roles

Checked 2026-12-04. Model lists come from each provider's `/v1/models` endpoint (raw dumps are not committed).
Licenses come from the model's HuggingFace page (`cardData.license`) at the commit noted.
Prices are USD per 1M tokens (input / output) as the provider's API reports them.

## Rule we follow (Competition Terms 4.2)

- Licenses must permit the use, and every model + version used is attributed (each dataset row stores
  `generator.model`, `generator.provider`, `generator.prompt_template_id`, and the grader's model).
- **Authors** (models whose text becomes a training row) must be open-weight, under a license that allows
  training other models on their outputs. Provider terms must also allow it.
- **Graders / verifiers** may be any model whose terms allow the call. A grader's text never enters a row;
  only its pass/fail verdict and blind decision (used to accept or reject) are stored.
- Excluded as authors: Gemma (Gemma Terms treat models trained on outputs as "Model Derivatives"),
  Llama-family models such as Hermes-4-405B (Llama licence naming obligations), Muse Spark Open, proprietary
  Mistral models (Medium/Large 4/Small 4 without a published open licence), OpenAI API models (terms forbid
  training competing models), and anything with an unresolvable license (`reflection/beam`).

## Provider terms on outputs

| Provider | Output ownership | Restriction on training other models with outputs | Source |
|---|---|---|---|
| Nebius Token Factory | Customer keeps rights to inputs, outputs and models fine-tuned or distilled | None found; model licence governs | https://docs.tokenfactory.nebius.com/legal/legal-quick-guide , https://docs.nebius.com/legal/specific-terms/ai-features |
| Baseten Model APIs | Outputs are Customer Content, owned by customer (§1, §6.1) | None on outputs; third-party models follow their own licence (§1, §4.4(b)) | https://www.baseten.co/terms-and-conditions/ |
| Mistral La Plateforme | Customer owns all Output (§3.1) | Only image outputs for competing image products (§3.3); no text restriction | https://legal.mistral.ai/terms/commercial-terms-of-service |
| OpenAI (credits later) | Customer owns output | Terms forbid using output to develop competing models | grader-only |

## Candidate models

| Model (id as served) | Version / HF commit | Licence | Hosted on (price in/out) | Role |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | HF `b5c939de8f` | Apache-2.0 | Baseten (0.10/0.50), Nebius (0.15/0.60) | **Author** (primary) |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | HF `7872f01b1d` | MIT | Baseten (0.13/0.26) | **Author** (primary) |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | HF `08c8657f02` | MIT | Nebius (0.30/1.20), Baseten (0.30/1.20), Mistral (`deepseek-v4-1-flash-1017`) | Author / grader |
| `zai-org/GLM-5.3-Flash` | HF `46a050bec1` | MIT | Nebius (0.15/0.50), Baseten (0.15/0.50) | **Author** / grader |
| `zai-org/GLM-5.2` | HF `cf457fa734` | MIT | Nebius, Baseten (1.40/4.40) | Author (too costly for bulk) |
| `zai-org/GLM-5.3` | HF `ba32f8c19c` | `glm-5.3` custom ("other") | Nebius, Baseten, Mistral (`zai-glm-5-3`) | Grader only until licence text is read |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | HF `0d7cf23991` | Apache-2.0 | Nebius (0.10/0.30) | Author (cheap) / grader |
| `Qwen/Qwen3.8-27B` | HF `37561816e6` | Apache-2.0 | Nebius (0.45/3.00) | Author (costly output) |
| `mistral-large-2512` (Mistral Large 3) | HF `mistralai/Mistral-Large-3-675B-Instruct-2512` `51330c9da6` | Apache-2.0 | Mistral (0.50/1.50, list price) | **Grader** (also licensed to author) |
| `ministral-14b-2512` / `ministral-8b-2512` | HF `d5c22c88d8` / `d2ff65a33f` | Apache-2.0 | Mistral | Author / grader (small) |
| `thinkingmachines/Inkling-2-Small` | HF `885d78bfca` | Apache-2.0 | Nebius (0.30/1.00) | Author / grader |
| `MiniMaxAI/MiniMax-M3.1-Flash` | HF `ce7f4df87d` | `minimax-community` ("other") | Nebius (0.15/0.60) | Grader only (licence not reviewed) |
| `moonshotai/Kimi-K3` | HF `0352df43ab` | `kimi-k3` ("other") | Nebius, Baseten (3.00/15.00) | Not used (cost) |
| NVIDIA Nemotron 3 / 3.5 | HF page needs sign-in | NVIDIA Open Model License (not verified here) | Nebius, Baseten | Not used until licence is verified |
| `google/gemma-3-27b-it` | `005ad3404e` | Gemma | Nebius | Excluded as author |
| `NousResearch/Hermes-4-405B` | `88e3dce03c` | llama3 | Nebius | Excluded as author |
| `mistral-medium-*`, `mistral-large-4`, `mistral-small-2603` | proprietary | n/a | Mistral | Grader only |

## Roles chosen for the pilot

Authors and graders are always from different families, so a row is accepted only when two independent
model families agree, plus the code validator.

| Author | Grader | Why |
|---|---|---|
| `deepseek-ai/DeepSeek-V4-Flash-0731` (Baseten) | `openai/gpt-oss-120b` (Baseten) | cheapest open pair |
| `openai/gpt-oss-120b` (Baseten) | `zai-org/GLM-5.3-Flash` (Nebius) | spreads spend across providers |
| `zai-org/GLM-5.3-Flash` (Nebius) | `mistral-large-2512` (Mistral) | third family, third provider |

The final table of what was actually used, with token counts and spend, is in `MARC_HANDOFF.md` → Progress.
