# Model endpoints and capabilities

Checked 13 Oct 2026 with a synthetic test image (shapes, colours, a short label). No exam data was sent.

## Swiss AI serving (open models)

Base URL in `.env` as `SWISSAI_BASE_URL`. Model list from `GET /models`. Vision tested with an
`image_url` data URL in a chat completion.

Every chat model on the list was probed. Embedding and reranker models are not chat models and were skipped.
The `RCP-AIaaS` group has a rate limit of 15 requests per minute.

| Model ID | Vision | Note |
|---|---|---|
| `CSCS-Inference/google/gemma-4-31B-it` | Yes | Exact |
| `SwissAI-Research/Qwen/Qwen3.8-27B` | Yes | Exact |
| `RCP-AIaaS/Qwen/Qwen3.5-397B-A17B` | Yes | Exact |
| `RCP-AIaaS/Qwen/Qwen3.6-35B-A3B` | Yes | Exact |
| `RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017` | Yes | Exact. Was `DeepSeek-V4.1-Flash` until the rename; vision rechecked 6 Nov 2026 |
| `RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506` | Yes | Exact |
| `RCP-AIaaS/zai-org/GLM-5.3-Flash` | Yes | Exact |
| `RCP-AIaaS/epfl-aiaas/large`, `small` | Yes | Exact. Unknown underlying model |
| `CSCS-Inference/moonshotai/Kimi-K2.7-Code` | Yes | Misread "Q" as "O" |
| `CSCS-Inference/swiss-ai/Apertus-v1.5-70B` (both groups) | Partly | Shapes right, text wrong ("0 - 4759") |
| `CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking` | Partly | Same model with reasoning; answer leaks `<|inner_prefix|>` tokens |
| `CSCS-Inference/swiss-ai/Apertus-v1.5-8B`, `-thinking` (both groups) | Partly | Shapes right, text wrong |
| `RCP-AIaaS/swiss-ai/Apertus-large`, `Apertus-small` | Partly | Shapes right, text wrong. "small" called orange yellow |
| `CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | No | HTTP 400 "not a multimodal model" |
| `CSCS-Inference/zai-org/GLM-5.2`, `GLM-5.3` | No | HTTP 400 |
| `CSCS-Inference/swiss-ai/Apertus-70B-Instruct-2509`, `Apertus-8B-Instruct-2509` | No | HTTP 400. Older Apertus generation |
| `RCP-AIaaS/deepseek-ai/DeepSeek-V4-Flash-0731` | No | HTTP 400 |
| `RCP-AIaaS/openai/gpt-oss-120b` | No | Accepts the request, answers "cannot see the image" |
| `RCP-AIaaS/google/medgemma-27b-text-it`, Meditron models | No | HTTP 400. Medical models, out of scope anyway |

Apertus v1.5 reads drawings but not small text reliably. For the Structures exams that means it can see
a force diagram but will misread load values and labels. Give it the labels as text.

Consequence for the harness: text-only models get the written parts of an exam plus a text
description of each drawing. Vision models get the task page images as well.

## Gemma 4 and multi-image prompts (13 Oct 2026)

- A long text prompt plus 2 to 3 page images makes gemma-4-31B-it ignore the images. At full image size it emits deterministic repetition garbage at temperature 0.
- Images with a short instruction only give coherent answers.
- A short garbage prefix still appears sometimes (1 of 6 probes) and then recovers. Inspect results for non-Latin noise.

## API surface of the Swiss AI endpoint (checked 13 Oct 2026)

- `POST /chat/completions` with `image_url` parts: works on the vision models above.
- `POST /responses`: exists for the `CSCS-Inference` models, returns 404 for the `RCP-AIaaS` models.
- `input_file` parts (PDF) are rejected: "Unsupported chat content part type: 'input_file'. Supported: image_url, input_image, input_text, ...".
- `GET /files`: 404. No Files API.

Consequence: PDF pages must be rendered to images and sent as `image_url`.

## Kimi K2.7 Code: left out of the baseline (13 Nov 2026)

`CSCS-Inference/moonshotai/Kimi-K2.7-Code` is not part of the baseline. It failed twice, for two different reasons:

- October 2026: the gateway closed every call at about 60 s. Kimi answered 1 task of 12.
- November 2026 sweep: 207 of 213 calls failed. 177 returned an empty answer, 27 got HTTP 403 in one burst on 8 Nov, and 3 got HTTP 500.

Why the answers are empty: Kimi thinks before every answer, and the thinking counts against the token limit. On a
real exam task (`2016_summer` task 1) all 8000 tokens went to thinking (`reasoning_tokens: 8000`), and the answer
was empty.

What we tried, on 13 Nov 2026:

- `chat_template_kwargs: {thinking: false}` and `{enable_thinking: false}`: the thinking moves into the answer
  text. On the real task it still ran to 8000 tokens with no result.
- `thinking: {type: disabled}` and `reasoning_effort: low`: no effect.
- More tokens: the server returns HTTP 500 at 12000 tokens or more.

A score from these runs would measure the server setup, not the model. So Kimi has no baseline score. It is not in the score tables.

To bring Kimi back, ask the CSCS serving team for one of these: a higher token limit, a switch that stops the
thinking, or a general (non-Code) Kimi model. A follow-up call that asks for the final answer after the thinking is
cut off would also work, but that is a harness technique and belongs in `metaharness/`, not in the baseline.
