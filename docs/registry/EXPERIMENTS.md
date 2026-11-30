# Experiment registry

Every run in this repository is **exploratory** and used development splits only; the
held-out split of each corpus has never been read. Each output directory holds a `run.json`
with the resolved configuration, its hash, library versions, hardware and the code revision.
Revision ids refer to the project's private development history and do not resolve in this
repository; the configurations and code here reproduce the runs. Earlier, superseded runs
are not included.

| Experiment | Track | Configuration | Date | Outputs |
|---|---|---|---|---|
| `baseline-arabic-specific-tokenizers-dev-v2` | A measurement | `configs/baseline/arabic_specific_dev_v2.yaml` | 2026-11-30 | `reports/baseline/arabic_specific_dev_v2` |
| `baseline-arabic-specific-tokenizers-dialect_ext_dev-v2` | A measurement | `configs/baseline/arabic_specific_dialect_ext_dev_v2.yaml` | 2026-11-30 | `reports/baseline/arabic_specific_dialect_ext_dev_v2` |
| `baseline-arabic-specific-tokenizers-independent_native-v1` | A measurement | `configs/baseline/arabic_specific_independent_native_dev_v1.yaml` | 2026-11-30 | `reports/baseline/arabic_specific_independent_native_dev_v1` |
| `baseline-arabic-specific-tokenizers-levantine_native-v1` | A measurement | `configs/baseline/arabic_specific_levantine_native_dev_v1.yaml` | 2026-11-30 | `reports/baseline/arabic_specific_levantine_native_dev_v1` |
| `baseline-arabic-specific-tokenizers-wiki_native-v1` | A measurement | `configs/baseline/arabic_specific_wiki_native_dev_v1.yaml` | 2026-11-30 | `reports/baseline/arabic_specific_wiki_native_dev_v1` |
| `baseline-tokenizer-fertility-v2` | A measurement | `configs/baseline/tokenizers_dev_v2.yaml` | 2026-11-30 | `reports/baseline/tokenizers_dev_v2` |
| `baseline-tokenizer-fertility-dialect-ext-v2` | A measurement | `configs/baseline/tokenizers_dialect_ext_dev_v2.yaml` | 2026-11-30 | `reports/baseline/tokenizers_dialect_ext_dev_v2` |
| `inference-prefill-qwen2.5-0.5b-k1-v2` | D inference | `configs/inference_cost/qwen05b_prefill_k1_dev_v2.yaml` | 2026-11-30 | `reports/inference_cost/qwen05b_prefill_k1_dev_v2` |
| `inference-prefill-qwen2.5-0.5b-k32-v2` | D inference | `configs/inference_cost/qwen05b_prefill_k32_dev_v2.yaml` | 2026-11-30 | `reports/inference_cost/qwen05b_prefill_k32_dev_v2` |
| `normalization-token-savings-v2` | B normalization | `configs/normalization/token_savings_dev_v2.yaml` | 2026-11-30 | `reports/normalization/token_savings_dev_v2` |
| `normalization-token-savings-dialect-ext-v2` | B normalization | `configs/normalization/token_savings_dialect_ext_dev_v2.yaml` | 2026-11-30 | `reports/normalization/token_savings_dialect_ext_dev_v2` |
| `vocab-ceiling-dev-v3` | C vocabulary | `configs/vocab/ceiling_dev_v3.yaml` | 2026-11-30 | `reports/vocabulary_adaptation/ceiling_dev_v3` |
| `input-only-distill-qwen05b-b1024-v1` | C vocabulary | `configs/vocab/input_only_b1024_v1.yaml` | 2026-11-30 | `reports/vocabulary_adaptation/input_only_b1024_v1` |
| `input-only-distill-qwen05b-b4096-v1` | C vocabulary | `configs/vocab/input_only_b4096_v1.yaml` | 2026-11-30 | `reports/vocabulary_adaptation/input_only_b4096_v1` |
| `vocab-parity-dev-v1` | C vocabulary | `configs/vocab/parity_dev_v1.yaml` | 2026-11-30 | `reports/vocabulary_adaptation/parity_dev_v1` |
| `vocab-table-selection-dev-v1` | C vocabulary | `experiments/vocabulary_adaptation/table_selection.py` | 2026-11-30 | `reports/vocabulary_adaptation/table_selection_dev_v1` |
| `vocab-transfer-independent-dev-v1` | C vocabulary | `configs/vocab/transfer_independent_dev_v1.yaml` | 2026-11-30 | `reports/vocabulary_adaptation/transfer_independent_dev_v1` |
| `vocab-transfer-independent-large-dev-v1` | C vocabulary | `configs/vocab/transfer_independent_large_dev_v1.yaml` | 2026-11-30 | `reports/vocabulary_adaptation/transfer_independent_large_dev_v1` |

## What each experiment is for

| Experiment | Question | Type |
|---|---|---|
| `baseline-tokenizer-fertility-*-v2` | Token cost of Arabic varieties against parallel English and MSA, 15 tokenizers | Exploratory evidence |
| `baseline-arabic-specific-tokenizers-*` | What existing Arabic-specific tokenizers (AraToken extension, Jais, ALLaM, AraGPT2) and Qwen3.5 already achieve, on translated and native text | Exploratory evidence (reference ceiling) |
| `normalization-token-savings-*-v2` | Token effect of 15 transforms under 8 frozen tokenizers | Exploratory evidence (mostly negative) |
| `inference-prefill-*-v2` | Whether the token premium becomes a latency premium at two prompt lengths | Harness validation plus a directional result; one small model, batch 1 |
| `vocab-ceiling-dev-v3` | Token reduction available from 256 to 32,768 added or reused tokens, by method and fitting text | Exploratory evidence, tokenizer-only |
| `vocab-parity-dev-v1` | Allocation of the budget across four varieties, on native dev sets | Exploratory evidence, tokenizer-only |
| `vocab-table-selection-dev-v1` | Pooled table against per-variety tables at equal total size | Exploratory evidence, tokenizer-only (negative) |
| `vocab-transfer-independent-large-dev-v1` | Whether the mixed-over-MSA advantage persists at 16,384 and 32,768 tokens with equal fitting-text size | Exploratory evidence, tokenizer-only |
| `vocab-transfer-independent-dev-v1` | Whether the allocation finding holds on native text from sources that contributed no fitting text | Exploratory evidence, tokenizer-only |
| `input-only-distill-qwen05b-b*-v1` | Whether merged tokens can be read by a frozen model after embedding-only distillation | Small pilot; replication of a published mechanism |

## Evidence classes

- **Harness validation**: checks that the measurement works (round-trip reconstruction, base counts
  equal to the tokenizer benchmark, permuted-embedding control, identical reruns). Not evidence about Arabic.
- **Exploratory evidence**: computed on dev data with analysis choices made after seeing results.
  Everything in this registry.
- **Confirmatory evidence**: a frozen config run once on held-out data. None exists.

## Reproduction

```bash
ate corpus-build     --config configs/corpus/<name>.yaml      # flores_core_v2, dialect_ext_v2, levantine_native_v2, wiki_native_v1, independent_native_v1
ate fit-corpus-build --config configs/vocab/fit_corpus_native_v3.yaml   # needs the files listed in the config under data/raw/fit
ate bench-tokenizers | bench-normalization | bench-inference | vocab-ceiling | input-only-pilot --config <config>
python experiments/vocabulary_adaptation/table_selection.py
python experiments/build_report.py
```
