# Third-party data, tokenizers and models

Nothing in this table is redistributed in this repository. Configurations reference these
resources by pinned revision; the builders download them from their original hosts.
Check each licence before reuse; where the licence status is uncertain it is marked.

## Datasets

| Resource | Used for | Licence | Notes |
|---|---|---|---|
| FLORES-200 (Meta) | Parallel evaluation | CC BY-SA 4.0 | The maintainers ask that the text not be re-hosted in crawlable form or used for training |
| Dialectal-Arabic-MMLU (MBZUAI) | Parallel evaluation | CC BY 4.0 | Evaluation benchmark; not used for fitting |
| UD Maghrebi Arabic-French Arabizi | Arabizi evaluation | CC BY-SA 4.0 | User-written comments; lines with contact details are dropped |
| Shami corpus (GU-CLASP) | Fitting and reserved evaluation slice | Apache-2.0 | User-written web text |
| Wikipedia dumps via `wikimedia/wikipedia` | Fitting and reserved evaluation slice | CC BY-SA 3.0 / GFDL | |
| ArzEn-MultiGenre | Independent evaluation | CC BY 4.0 (dataset) | Underlying subtitles, novels and lyrics are third-party works; statistics only |
| QCRI Arabic POS dialect tweets | Independent evaluation | Apache-2.0 | Tweets are personal writing; handles and links are removed |

## Tokenizers (tokenizer files only; no weights are downloaded by the tokenizer benchmark)

| Tokenizer | Source repository | Licence or terms |
|---|---|---|
| Qwen2.5, Qwen3, Qwen3.5 | `Qwen/*` | Apache-2.0 |
| Llama 3.2 | `NousResearch/Llama-3.2-1B` (mirror; file hash equals the gated Meta original) | Llama 3.2 Community License |
| Gemma 3 | `unsloth/gemma-3-270m` (mirror; equivalence to the gated original not verified) | Gemma Terms of Use |
| Phi-4-mini | `microsoft/Phi-4-mini-instruct` | MIT |
| Mistral Nemo | `mistralai/Mistral-Nemo-Instruct-2407` | Apache-2.0 |
| DeepSeek-V3 | `deepseek-ai/DeepSeek-V3` | See repository |
| `o200k_base`, `cl100k_base` | `tiktoken` | MIT (library) |
| Fanar, SILMA | `QCRI/Fanar-1-9B-Instruct`, `silma-ai/SILMA-9B-Instruct-v1.0` | Apache-2.0; Gemma Terms of Use |
| AraBERT, AraGPT2 | `aubmindlab/*` | Custom licence in the AraGPT2 repository; none declared for AraBERT metadata |
| AraT5 | `UBC-NLP/AraT5v2-base-1024` | **No licence declared** |
| XLM-R, NLLB-200, ByT5 | `FacebookAI/xlm-roberta-base`, `facebook/nllb-200-distilled-600M`, `google/byt5-small` | MIT; CC BY-NC 4.0; Apache-2.0 |
| AraToken | `mariklolik/AraToken` | Apache-2.0 |
| Jais, ALLaM, AceGPT-v2 | `inception42/jais-family-590m`, `humain-ai/ALLaM-7B-Instruct-preview`, `FreedomIntelligence/AceGPT-v2-8B-Chat` | Apache-2.0 as tagged; AceGPT-v2's tokenizer appears to be Llama 3's |

Token-count statistics computed with these tokenizers are reported; no tokenizer file is
copied into this repository.

## Models

| Model | Used for | Licence |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | Optional GPU timing runs and the frozen-model pilot | Apache-2.0 |

## Source code

All code under `src/`, `tests/` and `experiments/` was written for this project. No
third-party source code is vendored. Runtime dependencies are listed in `pyproject.toml`
and are installed from PyPI under their own licences.
