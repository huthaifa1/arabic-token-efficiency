# Findings to date

Everything here is **exploratory**: computed on development splits, with analysis choices
made after seeing results. The held-out split of every corpus is unread. Intervals are
cluster-bootstrap 95% (resampling source articles or exam subjects) unless stated. Result
files, run records and exact configurations are under `reports/` and `configs/`; the
experiment-to-configuration map is in `registry/EXPERIMENTS.md`.

Tokenizer revisions, corpus sources and checksums are fixed in the configurations and
manifests. Library versions and hardware are in each `run.json`. The runs reported here
used `tokenizers` 0.23.3, `transformers` 5.24.1, `tiktoken` 0.14.0 and, for GPU runs,
PyTorch 2.15 on one RTX 5060 Ti (16 GB).

## 1. Token cost of Arabic against parallel English

Method: token counts without special tokens; ratio of summed tokens over parallel
sentences; 15 tokenizers pinned by revision (`configs/baseline/tokenizers_dev_v2.yaml`).

| Tokenizer | FLORES-200 dev, MSA/English (994 pairs, 281 articles) | Dialectal-Arabic-MMLU dev (914 pairs, 31 subjects) |
|---|---|---|
| mistral-nemo | 1.25 [1.24, 1.26] | 1.15 [1.14, 1.17] |
| o200k_base | 1.38 [1.37, 1.40] | 1.26 [1.25, 1.28] |
| gemma-3 | 1.47 [1.45, 1.49] | 1.34 [1.33, 1.36] |
| qwen2.5 | 1.63 [1.61, 1.65] | 1.48 [1.46, 1.52] |
| llama-3.2 | 1.66 [1.64, 1.68] | 1.52 [1.50, 1.56] |
| cl100k_base | 3.03 [2.99, 3.08] | 2.79 [2.72, 2.87] |

- The premium is present for every lossless general-purpose tokenizer on both corpora.
  This replicates prior work with current tokenizers; it is not a new result.
- The two corpora differ by about 0.1 in ratio, more than either interval. Corpus choice
  matters more than sampling noise.
- On these translated corpora, Levantine, Egyptian, Emirati and Saudi text costs within
  about 8% of MSA per parallel item; Moroccan costs 2 to 17% more. Section 4 shows why
  translated dialect text is a weak basis for dialect conclusions.
- Romanised MSA costs 2.25 to 2.45 times English under every current BPE tokenizer tested.
  This is romanised MSA written by translators, not natural Arabizi.

Existing Arabic-specific tokenizers, relative to the Qwen3 tokenizer: AraToken's released
extension removes 40.2% of tokens on FLORES MSA, Jais 37.1%, ALLaM 36.6%; Qwen3.5's new
general vocabulary removes 19.9% (`configs/baseline/arabic_specific_*`).

## 2. Normalization with a frozen tokenizer

Method: 15 transforms, each labelled with a reversibility and semantic-risk class; token
saving `1 - tokens(normalized) / tokens(raw)` paired per sample; 8 tokenizers; two corpora.

| Profile | Risk label | Pooled saving, range over tokenizers and corpora |
|---|---|---|
| conservative (NFC, presentation forms, tatweel, invisible characters, whitespace) | low | 0.05% to 0.49% |
| strip short vowels | medium | 0.16% to 1.24% |
| fold alef variants | medium | -3.06% to +0.76% |
| fold alef maqsura | high | -0.51% to -0.06% |
| fold hamza carriers | high | -0.73% to +0.35% |
| fold taa marbuta | high | -5.52% to -0.75% |

- The conservative profile is statistically distinguishable from zero in most cells and
  practically irrelevant on this text.
- Folding taa marbuta or alef maqsura increases tokens for every tokenizer tested. A
  plausible reason is that vocabularies were learned from standard spelling.
- No meaning-preservation or task-quality evaluation has been run, so no transform is
  described as safe. These corpora are edited prose; social-media text is untested.

## 3. Vocabulary budget (tokenizer-level only)

Method: merges are learned by continuing BPE over the base tokenizer's token ids on
natively written fitting text, with every sentence that occurs in an evaluation corpus
removed. Applying the first B merges gives the budget-B vocabulary. Encoding is lossless;
round-trip reconstruction failed 0 times in every condition. This is the published
"continued BPE training" recipe, used here as an instrument.

With merges fitted on 40M characters of MSA Wikipedia and the Qwen2.5 base, MSA token
reduction on Dialectal-Arabic-MMLU dev is 9.3% at 1,024 tokens, 26.2% [25.3, 27.5] at 8,192
and 38.1% at 32,768 (Llama 3.2: 26.7% at 8,192; Gemma 3: 19.9%). Alternatives at 8,192:
merges constrained to heuristic clitic boundaries 24.1%, whole-word additions 20.4%,
script-routed reuse of 8,192 ids 19.7 to 20.5% (and worse than the base tokenizer below
about 2,048 ids).

## 4. Where the vocabulary is fitted

Method: same budget and base tokenizer, different fitting text; evaluation on natively
written development text from sources that contributed **no** fitting text (Egyptian
subtitles, novels and lyrics; dialect tweets, 175 per dialect).
Configurations: `configs/vocab/transfer_independent_dev_v1.yaml`,
`transfer_independent_large_dev_v1.yaml`. Qwen2.5 base, fitting text 16M characters in
both rows of each pair:

| Fitted on | Budget | Egyptian (ArzEn) | Egyptian tweets | Levantine tweets | Gulf tweets | Maghrebi tweets | Native MSA |
|---|---|---|---|---|---|---|---|
| MSA Wikipedia | 8,192 | 15.6% | 14.3% | 15.8% | 13.6% | 12.2% | 29.1% |
| Four-variety mix | 8,192 | 24.2% | 26.2% | 26.0% | 22.3% | 22.0% | 24.1% |
| MSA Wikipedia | 32,768 | 25.0% | 22.8% | 23.7% | 21.7% | 20.6% | 40.2% |
| Four-variety mix | 32,768 | 33.0% | 34.8% | 34.1% | 30.3% | 29.8% | 36.6% |
| AraToken extension (about 131k tokens; reference, not controlled) | | 32.7% | 31.7% | 31.4% | 32.2% | 29.7% | 38.6% |

- The mixed fit beats the MSA-only fit by 8 to 12 points on all five independent dialect
  sets at both budgets, at a cost of 3.6 to 5.0 points on native MSA. The ordering is the
  same on the Llama 3.2 and Gemma 3 tokenizers. Two criteria stated before the runs were
  met.
- On translated "Syrian" exam questions the MSA-fitted vocabulary looks adequate (23%). On
  natively written Syrian text it gives 13 to 14%. Translated dialect benchmarks hide the
  effect.
- On development slices reserved from the fitting sources themselves, reductions are 4 to
  12 points higher than on independent text. Same-source evaluation overstates the gain;
  the independent-text numbers above are the ones to use.
- **Unresolved confound.** The only conversational fitting source is Levantine, and it is
  the best single donor for every tweet set, including Egyptian and Gulf. The effect may
  be driven by informal register rather than by dialect.
- Allocation rules tried and rejected: minimax parity across varieties (criteria not met),
  per-text selection among variety-specific tables (a single pooled table wins at equal
  total size).

No model has been adapted to any of these vocabularies. These are properties of tokenizers.

## 5. Inference timing

Method: Qwen2.5-0.5B, half-precision, batch size 1, eager PyTorch; prefill and a fixed
16-token greedy decode timed separately with CUDA synchronisation; paired prompts in
interleaved random order; median of 5 repeats.

| Prompt length | Token ratio MSA/English | Prefill-time ratio | End-to-end ratio |
|---|---|---|---|
| about 45 tokens (60 prompts) | 1.65 | 1.00 [0.99, 1.02] | 1.00 [1.00, 1.01] |
| about 1,400 tokens (30 prompts) | 1.62 | 1.49 [1.47, 1.51] | 1.05 [1.03, 1.08] |

For short prompts a fixed per-pass overhead dominates and the token premium has no
measurable latency effect. One small model on one consumer GPU: a check of the harness and
a direction, not a serving benchmark.

## 6. Frozen-model pilot: input-only merged tokens

Method: merged tokens are used only in the prompt; the model (Qwen2.5-0.5B) is frozen; one
new input embedding per merged token is trained to match the model's own next-token
distributions on the unmerged text. Evaluation: the first 60% of each of 300 parallel
FLORES dev sentences is the prompt, raw or compressed, and the remaining 40% is scored in
its ordinary base tokens. The reported number is the ratio of total negative
log-likelihood of that identical continuation under the two prompts. Because the scored
tokens are the same in both conditions, the ratio is directly comparable (it equals the
ratio in bits per character of the continuation).

| Added tokens | Prompt tokens saved | No training (mean of constituents) | After distillation | Pre-stated rule |
|---|---|---|---|---|
| 1,024 | 5 to 8% | 1.019 to 1.020 | 1.003 to 1.006 | met |
| 4,096 | 15 to 18% | 1.039 to 1.061 | 1.020 to 1.044 | not met |

This replicates a published mechanism at small scale. It measures likelihood on single
sentences, not task quality, and does not demonstrate a serving benefit.

## 7. Corrections made during the project

An internal audit and later experiments overturned several earlier statements. They are
listed in `registry/NEGATIVE_RESULTS.md`; the important ones:

- Early intervals ignored clustering and were up to 2.9 times too narrow.
- An early "10 to 16% end-to-end latency premium" was timing noise; the figure is about 5%.
- An early conclusion that MSA-fitted vocabulary transfers well to dialects held only on
  translated text.
- An apparent match between a small pooled vocabulary and AraToken's large one on dialect
  text was a same-source artefact at that budget.
