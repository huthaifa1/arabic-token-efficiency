# Vocabulary adaptation

This track changes the model, so it is kept separate from tokenizer-only measurements. No
training run is started until the gates below are met.

## Status (2026-11-30)

Tokenizer-only studies are done on dev data; one small frozen-model pilot has been run; no
model has been adapted. Results: `docs/FINDINGS.md`,
`reports/PRELIMINARY_RESULTS.md`. Candidate methods and go/no-go criteria:
`docs/CANDIDATE_INTERVENTIONS.md`.

| Experiment | Config or script | Type |
|---|---|---|
| Vocabulary ceiling by method, fitting text and budget | `configs/vocab/ceiling_dev_v3.yaml` | Tokenizer-only |
| Allocation across four varieties on native dev text | `configs/vocab/parity_dev_v1.yaml` | Tokenizer-only |
| Pooled table against per-variety tables | `table_selection.py` | Tokenizer-only |
| Input-only super-tokens with self-distilled embeddings | `configs/vocab/input_only_b1024_v1.yaml`, `..._b4096_v1.yaml` | Frozen-model pilot (GPU, minutes) |

Reproduce:

```bash
# Place the files listed under `files:` in configs/vocab/fit_corpus_native_v3.yaml in data/raw/fit/
# (Wikipedia shards from the pinned `wikimedia/wikipedia` revision; Shami corpus files from the
# pinned GitHub commit). Each file is checksummed before use. Then build the evaluation corpora
# (flores_core_v2, dialect_ext_v2, levantine_native_v2, wiki_native_v1, independent_native_v1).
ate fit-corpus-build --config configs/vocab/fit_corpus_native_v2.yaml
ate fit-corpus-build --config configs/vocab/fit_corpus_native_v3.yaml
ate vocab-ceiling    --config configs/vocab/ceiling_dev_v3.yaml     # fit corpus v2
ate vocab-ceiling    --config configs/vocab/parity_dev_v1.yaml      # fit corpus v3
ate vocab-ceiling    --config configs/vocab/transfer_independent_dev_v1.yaml
ate vocab-ceiling    --config configs/vocab/transfer_independent_large_dev_v1.yaml
python experiments/vocabulary_adaptation/table_selection.py
ate input-only-pilot --config configs/vocab/input_only_b1024_v1.yaml   # needs a CUDA GPU
```

Gate 1 below (at least 15% tokenizer-only reduction) is passed. Gates 2 to 5 stand for any
model adaptation.

The sections below are the original design notes.

## Questions

See Track C in `docs/RESEARCH_PLAN.md`. AraToken (vocabulary extension) and R-BPE (token
reuse) already cover the MSA case; this track is a replication plus dialect transfer and a
head-to-head under one protocol.

## Candidate methods

| Method | Tokenizer change | Checkpoint compatibility | Main risk |
|---|---|---|---|
| Vocabulary extension | Add N Arabic tokens; new embedding and output rows | All existing ids keep their meaning; matrices grow | New rows start untrained; larger softmax |
| Token reuse (R-BPE style) | Reassign ids of unused scripts to Arabic tokens | Matrix size unchanged | Loses the reassigned scripts; needs script routing |
| Full tokenizer replacement | New vocabulary | Needs embedding transfer (FOCUS, ZeTT, OMP) | Largest quality drop before training |

Embedding initialisation options: mean of the old subtoken embeddings, FOCUS-style weighted
combination, random. Training options: embeddings only; embeddings plus LoRA; embeddings plus
top layers; continued pretraining of everything.

## Feasibility analysis that needs no training

Runnable on CPU with the existing benchmark code, and the first step of this track:

1. Train candidate Arabic vocabularies (BPE/Unigram, several sizes) on licensed training
   text that is disjoint from every evaluation corpus.
2. Measure token-count reduction on dev for MSA and each dialect, as a function of the number
   of added or reassigned tokens. This gives the ceiling for any adapted model.
3. For reuse: count how many ids of a base tokenizer are free to reassign under stated
   retention rules.

These are tokenizer-only gains. They say nothing about model quality.

## Separating tokenizer gain from adaptation gain

Every adapted model is compared against two baselines, not one:

- the unmodified base model, and
- the base model given the *same* continued pretraining data and steps with *no* vocabulary
  change.

Only the difference from the second baseline is attributable to the vocabulary. Quality is
compared in bits per character and task accuracy, never in per-token loss.

## Gates before any training

1. Tokenizer-only ceiling from step 2 above is at least a 15% token reduction on dev for
   Arabic at the chosen vocabulary size; otherwise the track stops.
2. Training data is selected, licensed, and verified disjoint from evaluation data.
3. A throughput pilot of at most 15 minutes measures tokens per second and memory on the
   local GPU, and the compute estimate is updated with the measured figures.
4. The evaluation set, metrics, margins and the two baselines are frozen in a config.
5. The run fits the approved budget; anything beyond the local GPU needs explicit approval.

## First model

A 0.5-0.6B open-weight model with an Apache-2.0 licence (Qwen2.5-0.5B or Qwen3-0.6B), which
also allows comparison with AraToken's Qwen3 results.
