# Research plan

## Question

Can Arabic text be represented and processed with fewer tokens while preserving semantic
meaning, dialectal understanding, downstream model quality and safety?

No approach is assumed to work. Each track starts from a measured baseline and has a stated
condition under which it is dropped.

## Tracks and research questions

### Track A: Baseline measurement

- **A1.** How many more tokens does Arabic cost than meaning-equivalent English under current
  tokenizers, per family?
- **A2.** Does the premium differ across MSA, dialects, Arabizi and code-switched text?
- **A3.** Does the answer change with the corpus (genre, translator, register)?

Status: A1-A3 measured on two parallel corpora on dev (see `FINDINGS.md`). Arabizi is
measured unpaired on one Algerian corpus; code-switching is not yet measured on real data.

### Track B: Normalization with a frozen tokenizer

- **B1.** How many tokens does each transform save, per tokenizer and variety, and how often
  does it apply?
- **B2.** Which transforms preserve meaning, by model-based and human evidence?
- **B3.** Do savings survive in realistic text (social media, user prompts), where tatweel,
  elongation and diacritics are more common than in edited prose?
- **B4.** Is any reversible scheme (transform plus side channel) cheaper than the raw text?

Drop condition: if the conservative profile saves under 1% of tokens on realistic user text
as well as on edited text, Track B is reported as a negative result and not developed further.

### Track C: Vocabulary adaptation in open-weight models

- **C1.** For a small model, how far do vocabulary extension and token reuse reduce Arabic and
  dialect token counts at a fixed number of new or reassigned tokens?
- **C2.** With which embedding initialisation and how little training does the adapted model
  recover base-model quality (bits per character, task accuracy) in Arabic, and what does it
  lose in English?
- **C3.** Do vocabularies fitted on MSA transfer to dialects, and does dialect-fitted data help?
- **C4.** How do extension and reuse compare head-to-head on identical data and budget?

AraToken (extension) and R-BPE (reuse) already cover C1-C2 for MSA. This track is a
replication plus the dialect and head-to-head parts; it is not claimed as new.

Drop condition: if a 0.5-0.6B pilot cannot recover base-model Arabic BPC within the budget in
the compute estimate in `ROADMAP.md`, the track stops before any larger model.

### Track D: Inference economics

- **D1.** How does a token-count reduction translate into prefill latency, decode latency,
  memory and energy on a local GPU, as a function of prompt length and batch size?
- **D2.** For an adapted model, does a larger embedding/softmax offset the shorter sequence?
- **D3.** What is the cost per successfully completed task, including adaptation cost
  amortised over a task volume?
- **D4.** For hosted APIs, what is the estimated billing difference, and does a measured
  invoice agree?

D4's measured part needs API credit and explicit approval; only estimates are in scope now.

## What prior work has established

Summarised from `LITERATURE_REVIEW.md` (see it for sources and verification status).

- Subword tokenizers charge non-English languages more tokens for the same content, and this
  is a cost and context-length disadvantage (Petrov et al. 2023; Ahia et al. 2023).
- Arabic-fitted vocabularies reduce Arabic token counts: AraToken by vocabulary extension on
  Qwen3 with normalization built into the new tokenizer; R-BPE by reusing token ids of unused
  scripts, with fertility down about 24% on average and mixed downstream results.
- Stripping diacritics changes token counts and model behaviour; this has been studied for
  several models (Inoue et al. 2026).
- Compression is not a reliable predictor of downstream quality (Schmidt et al. 2024;
  Zouhar et al. 2023), so fewer tokens cannot be assumed better.

## Open questions this project can address

Ordered by how credible the gap is after the literature review.

1. **Arabizi and code-switching token cost and mitigation.** No verified prior measurement
   across tokenizer families; R-BPE's script routing does not touch Latin-script Arabic.
2. **Measured serving cost.** Neither AraToken nor R-BPE measures inference latency, memory
   or energy; token counts are used as a proxy.
3. **Multi-dialect efficiency with real dialect data**, including whether MSA-fitted
   vocabularies transfer.
4. **Frozen-tokenizer normalization beyond diacritics**, with meaning checks. Our first
   measurements suggest the effect is small on edited text; this may end as a documented
   negative result, which is still useful to practitioners.
5. **Generation quality after token reduction**, beyond multiple-choice accuracy and BPC.

## What would be a meaningful contribution

A paper is defensible if it delivers at least the first two of:

1. A reproducible, multi-family, multi-variety benchmark of Arabic token cost including
   Arabizi and code-switching, with paired design and uncertainty.
2. Measured inference economics linking token reduction to latency, memory, energy and
   quality-adjusted cost, including the break-even volume for adaptation.
3. A head-to-head of normalization, vocabulary extension and token reuse under one protocol,
   with dialect transfer and retained-language regression.

Negative results are part of the contribution: if normalization saves little and letter
merging costs tokens, that is worth reporting.

## Baselines and ablations required

| Track | Baselines | Ablations |
|---|---|---|
| A | English parallel text; byte-level tokenizer (ByT5); MSA as reference for dialects | Corpus (FLORES vs DA-MMLU); script (Arabic vs romanised) |
| B | Raw text; identity pipeline | Each transform alone; conservative profile; transform x tokenizer x variety |
| C | Unmodified base model; base model with the same continued pretraining and no vocabulary change (separates training gain from tokenizer gain); AraToken tokenizer; R-BPE procedure | Number of new tokens; initialisation (mean of subtokens, FOCUS-style, random); trainable set (embeddings only, plus LoRA, plus top layers); MSA-fitted vs dialect-fitted vocabulary |
| D | Same model, raw English and raw Arabic prompts | Prompt length; batch size; precision; adapted vs base vocabulary size |

## Threats to validity

- **Translationese.** Both parallel corpora are translated from English. Translated Arabic
  may be longer or more MSA-like than native text, biasing the premium in either direction.
- **Dialect authenticity.** Several FLORES dialect files are close to MSA; the Najdi file is
  65% identical. Dialect findings rest mainly on Dialectal-Arabic-MMLU, which is exam-question
  register and one translation team.
- **Arabizi coverage.** Only Algerian Arabizi with French mixing is available under a clean
  licence. Levantine, Egyptian and Gulf Arabizi are not covered by real data.
- **Register.** No social-media or chat text yet; normalization targets are rarer in edited
  text, so current savings may understate real-world effects.
- **Proxy metrics.** Token counts are not cost; BPC and multiple-choice accuracy are not
  generation quality.
- **Benchmark contamination.** FLORES and MMLU-derived sets are public; models may have seen
  them. This affects quality evaluation, not token counting.
- **Hardware specificity.** Latency ratios from one consumer GPU under WSL2 at batch size 1
  may not hold for batched serving stacks (vLLM, TGI) or other accelerators.
- **Multiple comparisons.** Many tokenizer x variety x transform cells; see the protocol.
- **Safety.** Normalization or vocabulary changes could alter refusal behaviour or filter
  effectiveness; not yet evaluated.

## Minimum evidence for a defensible paper

1. Confirmatory token-cost results on held-out data for at least three tokenizer families and
   at least MSA, Syrian, Egyptian, Gulf, Arabizi and code-switched text, from at least two
   independent corpora per paired claim.
2. Real (not translated) text for at least the Arabizi and code-switching conditions.
3. For any transform or adaptation presented as beneficial: a downstream quality comparison
   with CI on held-out data, an English-retention check, and a native-speaker review sample.
4. Measured latency, memory and energy at more than one prompt length and batch size, with
   the adaptation cost included in a break-even analysis.
5. Direct comparison with AraToken and R-BPE on shared data, or a clear statement of why a
   comparison was not possible.
6. Public code, configs, manifests and seeds that regenerate every table.

## Phases

| Phase | Content | Status |
|---|---|---|
| 1 | Repository, package, configs, data validation, tests, literature | Done |
| 2 | First benchmark: 15 tokenizers, two corpora, normalization ablation, first latency runs | Done (exploratory, dev) |
| 3 | Assessment and ranking of follow-ups | Done |
| 3b | Internal audit and fixes; clean reruns; second literature pass | Done |
| 4a | Vocabulary ceiling, cross-variety transfer and allocation, tokenizer-only, native dev text | Done (exploratory) |
| 4b | Independent native evaluation sources; paired Arabizi and code-switching set | Next |
| 5 | Model-level pilot of dialect-inclusive vocabulary on a 0.5-0.6B model, gated by 4b | After 4b |
| 6 | Freeze hypotheses and configs; confirmatory runs on held-out data; paper draft | After 4b-5 |

## Revision after the first results

- Track B (normalization) is closed as a method; it remains as a negative result.
- Track C's question is no longer "does vocabulary adaptation reduce tokens" (published)
  but "how should a small budget be allocated across Arabic varieties, and does the gain
  survive adaptation" (`CANDIDATE_INTERVENTIONS.md`, Candidate A).
- The open-questions list above is superseded by `registry/NOVELTY_MATRIX.md`: measured
  serving latency after vocabulary change is no longer open; break-even and energy are.
- The drop condition for Track C was met on the tokenizer side (15% gate passed); the
  model-level gate has not been attempted.
