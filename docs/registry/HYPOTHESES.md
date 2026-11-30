# Hypothesis registry

Every hypothesis the project has stated, with the criterion as written before the run and
the outcome. All outcomes are **exploratory** (dev split); none is confirmatory. "Stated in"
gives the config that carries the wording. Intervals are cluster-bootstrap 95% unless noted.

Status values: supported / falsified / mixed / inconclusive / untested, always with
"(exploratory)" implied.

| ID | Hypothesis and falsification criterion | Stated in | Outcome | Evidence |
|---|---|---|---|---|
| H1 | LLM tokenizers spend more tokens on Arabic than on parallel English. Falsified per tokenizer if the CI of the ratio includes 1. | `configs/baseline/tokenizers_dev_v2.yaml` | **Supported** for all 11 lossless general-purpose tokenizers on two corpora. MSA/English: 1.25 [1.24, 1.26] (mistral-nemo) to 1.66 [1.64, 1.68] (llama-3.2), 3.03 for cl100k_base on FLORES; 1.15 to 1.52, 2.79 on DA-MMLU. | `reports/baseline/tokenizers_*_v2` |
| H1b | The premium differs across Arabic varieties. | same | **Mixed.** Per parallel item, Levantine, Egyptian, Emirati and Saudi are within about 8% of MSA either way (0.92 to 1.08 across tokenizers); Moroccan costs 2 to 17% more on DA-MMLU. Dialect text is shorter in characters but costs more tokens per character. Translated text only. | `parity_vs_msa.csv` |
| H1c | Latin-script Arabic costs more than Arabic script. | (descriptive) | **Supported for romanised MSA** under every current BPE LLM tokenizer (2.25 to 2.45 times English against 1.25 to 1.66); reversed for cl100k_base and for byte-level ByT5. **Untested for natural Arabizi** (no paired data). | `tokenizers_dev_v2` |
| H2 | A conservative, typography-only normalization profile reduces Arabic token counts. Falsified per cell if the CI includes 0. | `configs/normalization/token_savings_dev_v2.yaml` | **Supported statistically, rejected practically.** 118 of 136 cells exclude 0, but the pooled saving is 0.05 to 0.49% and the largest single cell is 1.0%. | `reports/normalization/*_v2` |
| H2b | (Ablation) Letter-merging normalization saves tokens. | same | **Falsified** for taa marbuta (-0.8 to -5.5% in all 16 tokenizer/corpus cells) and alef maqsura (-0.1 to -0.5% in all cells). Mixed for hamza carriers (-0.7 to +0.4%) and alef variants (-3.1 to +0.8%): cl100k_base gains, most others lose. | same |
| H3 | Prefill latency grows with prompt tokens, so the Arabic token premium appears as a prefill premium. Falsified if the prefill-ratio CI includes 1 while the token ratio does not. | `configs/inference_cost/*_v2.yaml` | **Falsified at about 45 prompt tokens** (prefill ratio 1.00 [0.99, 1.02] with 1.65 times the tokens). **Supported at about 1,400 tokens** (1.49 [1.47, 1.51]); end-to-end 1.05 [1.03, 1.08] with 16 decode tokens. One 0.5B model, batch 1. | `reports/inference_cost/*_v2` |
| H4 | At most 8,192 new tokens fitted on native Arabic reduce MSA dev tokens by at least 15%. Falsified per base if below 15%. | `configs/vocab/ceiling_dev_v3.yaml` | **Supported** (tokenizer-only): 26.2% [25.3, 27.5] Qwen2.5, 26.7% Llama 3.2, 19.9% Gemma 3 on translated MSA; 24 to 28% on native MSA. | `ceiling_dev_v3`, `parity_dev_v1` |
| H4b | Vocabulary fitted on one variety transfers to others. Falsified if MSA-fitted merges give under half the reduction that dialect-fitted merges give on a dialect. | same | **Falsified on native text**: Syrian 14.4% [14.1, 14.8] against 41.3% [40.8, 41.7]; Moroccan 19.0% against 40.3%. Not falsified on translated dialect text (23.3% against 14.0% on DA-MMLU Syrian), which behaves like MSA. Same-source caveat applies to the native sets. | `ceiling_dev_v3`, `parity_dev_v1` |
| H5 | Minimax parity selection raises the minimum reduction across four native dev sets by at least 2 points while the mean falls by at most 1 (Qwen2.5, 4M chars per variety, at 1,024 and 8,192). Falsified if the minimum rises under 1 point or the mean falls over 2. | `configs/vocab/parity_dev_v1.yaml` | **Inconclusive at 1,024** (min 7.9 to 10.6, but mean 14.1 to 12.2, a fall of 1.9). **Falsified at 8,192** (min 24.1 to 25.4, mean 30.8 to 27.9, a fall of 2.9). The weighted variant is no better than pooled. | `parity_dev_v1` |
| H6 | With equal total rows, choosing per text among four variety-specific tables beats one pooled table on every native dev set. Falsified if pooled is at least as good on two or more. | `experiments/vocabulary_adaptation/table_selection.py` | **Falsified**: pooled wins on all four at every budget (8,192 total: 24 to 35% against 17 to 31%). | `table_selection_dev_v1` |
| H7 | With the model frozen, self-distilled input embeddings let a prompt compressed with merged tokens predict its continuation almost as well as the raw prompt. GO: NLL ratio at most 1.02, upper bound at most 1.03, on three varieties; NO-GO: above 1.10 or under half of the mean-init loss recovered. | `configs/vocab/input_only_b*_v1.yaml` | **GO at budget 1,024** (distilled ratio 1.003 to 1.006, upper bounds at most 1.009, for 5 to 8% fewer prompt tokens). **NO-GO at budget 4,096 as trained** (1.020 to 1.044; on Egyptian no better than mean-init; training loss still falling). Replication of a published mechanism on a 0.5B model. | `input_only_b*_v1` |
| H8 | Clitic-boundary-constrained merges save about as many tokens as unconstrained ones. | (descriptive) | **Supported with a heuristic splitter** (within 0.7 points up to 8,192); says nothing about quality or about a real analyser. | `ceiling_dev_v3` |
| H9 | Script-routed reuse of K ids beats the base tokenizer. | (descriptive) | **Falsified below about 2,048 ids** (-47% at 256, -1% at 2,048 on MSA); 20.5% at 8,192 and 34.4% at 32,768, below continued merges at every equal budget. | `ceiling_dev_v3` |

| H10 | On native dialect text from sources that contributed no fitting text, a pooled four-variety vocabulary of 8,192 tokens beats an MSA-only one by at least 8 points on at least two dialect sets (GO); under 4 points on all is NO-GO. | `configs/vocab/transfer_independent_dev_v1.yaml` | **GO**: gap of 9.5 to 12.5 points on all five sets (Egyptian x2, Levantine, Gulf, Maghrebi); pooled 22.0 to 26.2%, MSA-only 11.4 to 14.8%. Same-source numbers in H4b were inflated by about 4 to 12 points. | `transfer_independent_dev_v1` |

| H11 | The mixed-over-MSA advantage on independent dialect text persists at 32,768 tokens with equal fitting-text size (16M chars): at least 8 points on at least two sets; falsified if under 4 on all five. | `configs/vocab/transfer_independent_large_dev_v1.yaml` | **Supported**: 8.0 to 12.0 points on all five sets (mixed 29.8 to 34.8%, MSA-only 20.6 to 25.0%); cost on native MSA 3.6 points. Mixed 32,768 is level with AraToken's 131k-token extension on these sets (uncontrolled reference). | `transfer_independent_large_dev_v1` |

## Untested hypotheses on the books

| ID | Hypothesis | Blocked on |
|---|---|---|
| U1 | Native Arabizi costs more tokens than the same content natively written in Arabic script. | Paired native data (`ANNOTATION_PROTOCOL.md`) |
| U2 | Arabic-English code-switched text costs more than either monolingual rendering. | Same |
| U3 | The dialect gain is due to dialect rather than informal register (the two are confounded in the fitting text). | Formal dialect and informal MSA fitting text |
| U4 | An adapted model with a mixed vocabulary matches the no-vocabulary-change control in bits per character. | Model-level pilot |
| U5 | Any normalization transform preserves task accuracy. | Quality evaluation |
| U6 | Conservative normalization saves more on social-media text. | Social-media corpus with a clean licence |

## Before held-out data may be read

The confirmatory set must be chosen from this registry, with primary comparisons, metrics,
margins and the analysis frozen in committed configs. Nothing here is frozen yet.
