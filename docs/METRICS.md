# Metrics

Definitions used by the code in `src/arabic_token_efficiency/`. Where a metric is only a proxy,
this file says what it does not measure.

## 1. Tokenization efficiency

All counts are for the text alone: no BOS/EOS, no chat template.

| Metric | Definition | Caveat |
|---|---|---|
| tokens per sample | `len(encode(text))` | Depends on sentence length; compare only on parallel data. |
| tokens per word (fertility) | `sum(tokens) / sum(whitespace words)` | Arabic attaches clitics to words, so a "word" carries more content than an English word. Not comparable across languages. |
| tokens per character | `sum(tokens) / sum(Unicode code points)` | Diacritics and tatweel are code points; romanised text uses more characters for the same content. |
| tokens per byte | `sum(tokens) / sum(UTF-8 bytes)` | Arabic letters are 2 bytes, ASCII 1 byte. |
| chars per token | inverse of tokens per character | Reported because prior work uses it. |
| token ratio (parity) | `sum(tokens, variety) / sum(tokens, reference)` over parallel items | The headline cross-language measure. Reference is English unless stated. |
| unknown-token rate | `sum(unk tokens) / sum(tokens)` | A tokenizer with a non-zero rate is lossy; its counts understate cost and it is excluded from parity figures. |
| tokenization latency | median wall time of full single-threaded passes, one text per call | CPU cost only; it is orders of magnitude below model inference time. |

Corpus-level ratios are ratios of sums, not means of per-sample ratios, so long samples are
not down-weighted. Per-sample distributions (mean, median, p95, max) are reported alongside.

### Uncertainty

Paired bootstrap over items (`evaluation/stats.py`): resample parallel items with replacement,
recompute the ratio of sums, take percentile intervals (default 2,000 resamples, 95%). The
interval reflects item sampling variation within the corpus. It does **not** cover variation
across corpora, genres or translators, which is usually larger; replication on a second
corpus is the check for that.

### What parity is not

A token ratio above 1 means more tokens are billed or processed for the same content. It does
not by itself mean proportionally higher latency or cost: fixed per-request overhead, batching,
KV caching and output length all intervene. See section 4.

## 2. Normalization

Each transform in `normalization/transforms.py` carries two labels.

**Reversibility**

- `canonical`: output is canonically equivalent Unicode (NFC). The abstract text is unchanged.
- `lossy`: information is discarded; the input cannot be recovered from the output.

No transform currently implemented is reversible in the strict sense of an inverse function.
A reversible scheme would need a side channel recording what was removed, whose cost would
have to be counted against the saving. This is listed as open work, not assumed.

**Semantic risk**

| Class | Meaning | Transforms |
|---|---|---|
| none | No reader-visible change | `nfc` |
| low | Typography only; meaning-bearing letters and marks kept | `presentation_forms`, `strip_tatweel`, `strip_invisible`, `whitespace`, `arabic_indic_digits`, `arabic_punctuation` |
| medium | Removes information that sometimes disambiguates | `strip_harakat`, `strip_shadda_dagger`, `alef_variants`, `collapse_elongation`, `presentation_word_ligatures` |
| high | Merges distinct letters; routinely changes words, names or dialect spelling | `alef_maqsura`, `taa_marbuta`, `hamza_carriers` |

The risk labels are this project's prior judgement, informed by the literature
(`LITERATURE_REVIEW.md` section 5). They are hypotheses to be tested by downstream
evaluation, not findings. The **conservative profile** contains only `none` and `low`
transforms that do not alter digits or punctuation: `nfc`, `presentation_forms`,
`strip_tatweel`, `strip_invisible`, `whitespace`.

Texts where even "low" transforms need care: Quranic and liturgical text (tatweel as a
diacritic carrier, word ligatures, full vocalisation), poetry (layout), names, code, and
Persian/Kurdish/Urdu text in Arabic script (ZWNJ, different letter inventory). The pipeline
keeps ZWNJ/ZWJ, tatweel that carries a mark, and whole-word ligatures for this reason.

**Reported per profile, tokenizer and variety**

| Metric | Definition |
|---|---|
| token saving | `1 - sum(tokens normalized) / sum(tokens raw)`, paired bootstrap CI over samples. Negative values mean the transform increased the count. |
| samples changed | share of samples whose text changed (applicability) |
| chars removed | `1 - chars(normalized) / chars(raw)` |
| word types merged | `1 - types(normalized) / types(raw)` over whitespace word types |
| samples with more tokens | count of samples whose token count went up |

**Meaning preservation is not measured by any of the above.** "Word types merged" counts
collisions but cannot tell a harmless merge (a stretched and an unstretched spelling of one
word) from a harmful one (two different words). The planned evidence, in order of cost:

1. Model-based probe: change in a causal LM's negative log-likelihood of the reference English
   translation given the Arabic source, raw vs normalized, paired.
2. Task accuracy: Dialectal-Arabic-MMLU multiple-choice accuracy with raw vs normalized prompts.
3. Human judgement of a stratified sample of changed texts by native speakers of the variety.

A transform is called "meaning-preserving" in project outputs only after (2) shows no
degradation within a pre-registered margin and (3) finds no systematic meaning change.

## 3. Vocabulary adaptation (planned)

| Metric | Definition |
|---|---|
| token ratio vs base tokenizer | paired, same texts |
| bits per character | `total NLL in bits / total characters`; comparable across tokenizers, unlike perplexity per token |
| retained-language regression | change in English (and other-script) task scores and BPC after adaptation |
| downstream task scores | accuracy / chrF on held-out tasks, with CI |
| adaptation cost | GPU-hours, energy, and trainable parameter count |

Per-token perplexity and per-token loss are not comparable across tokenizers and are not used
for cross-tokenizer claims.

## 4. Inference economics

Measured by `inference/benchmark.py` with CUDA synchronisation around each phase.

| Metric | Definition |
|---|---|
| prefill latency | one forward pass over the prompt, including the first-token argmax |
| decode latency | fixed number of greedy steps with KV cache |
| end-to-end latency | prefill + decode |
| tokens per second | prompt tokens / prefill time; decode tokens / decode time |
| peak GPU memory | `torch.cuda.max_memory_allocated` over the timed loop (allocator view, excludes CUDA context) |
| GPU-hours per workload | wall time of the timed loop / 3600 |
| energy | NVML board power integrated over the timed loop; includes idle draw; unreliable below a few hundred ms; `None` when NVML power is unavailable |

Decode length is forced equal across conditions so that input-representation effects are not
confounded with output length. Output-side cost (Arabic output also costs more tokens) is a
separate measurement.

**Cost** (`inference/cost.py`)

- *Estimated API cost*: token counts times list price. Always labelled an estimate. A
  provider's server-side tokenizer, caching discounts and hidden tokens can differ; only an
  invoice is a measured bill, and none has been collected.
- *Local cost per task*: GPU seconds per task times an hourly rate, plus adaptation compute
  amortised over a stated task volume. `break_even_tasks` gives the volume at which
  adaptation pays for itself.
- *Quality-adjusted cost*: cost per task divided by task success rate. A cheaper condition
  that fails more often can cost more per completed task; this is the number to optimise.
