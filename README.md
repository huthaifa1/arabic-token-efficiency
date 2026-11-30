# Arabic Token Efficiency

**Can Arabic text be processed by language models with fewer tokens and lower computational
cost, without sacrificing meaning, model quality or safety?**

This repository contains the code, experiment configurations, data manifests and results of
an independent, graduate-level research project on that question. It covers Modern Standard
Arabic (MSA), regional dialects, Latin-script Arabic (Arabizi) and Arabic-English
code-switching.

> **Status: exploratory research in progress.** Every result here was computed on development
> data. A held-out split exists for each corpus and has never been read. No model has been
> fine-tuned or adapted. Nothing in this repository is a confirmed finding, a published
> result, or a claim of novelty. See [Research status](#research-status) for exactly what is
> implemented, measured and merely proposed.

## The problem

Language models read and write text as tokens. Token count sets API price, how much fits in
the context window, and part of inference time. Subword tokenizers are fitted mostly on
English-heavy text, so the same content costs more tokens in other languages. For Arabic the
problem has three layers:

1. **Script and morphology.** Arabic attaches clitics to words and is written in a script
   that general-purpose vocabularies cover thinly.
2. **Dialects.** Most Arabic speakers write in a regional dialect in everyday use. Dialects
   differ from MSA in vocabulary and spelling and have no standard orthography, yet most
   tokenizer work fits and evaluates on MSA.
3. **Script choice.** Arabic is often typed in Latin characters with digits standing for
   letters, and mixed with English. Tokenizers treat this as neither Arabic nor English.

A token count is not a cost. Whether fewer tokens means lower latency or a smaller bill
depends on prompt length, output length, batching and the serving stack. This project
measures both and keeps them apart.

## Existing approaches

| Approach | Representative work | What it shows | What it leaves open |
|---|---|---|---|
| Arabic-fitted vocabulary added to an LLM | AraToken (arXiv 2512.18399) | Large reduction in Arabic tokens after vocabulary extension | Fitted and evaluated mainly on MSA; no inference measurements |
| Reusing token ids of unused scripts | R-BPE (EMNLP 2025) | About 24% lower Arabic fertility with unchanged model size | MSA focus; mixed downstream results; small budgets not studied |
| Continuing BPE merges on an existing tokenizer | Purason et al. (arXiv 2512.03989) and others | A general recipe for extending a pretrained tokenizer, Arabic included | How a budget should be split across varieties of one language |
| Input-only embeddings for new tokens | Token Distillation (arXiv 2505.20133) | New tokens can be learned with the model frozen | Serving-level evaluation; dialects |
| Text normalization | Diacritics and elongation studies | Removing diacritics or elongation changes token counts | Other orthographic transforms; meaning preservation |

The methods in the first four rows are prior work and are **not** claimed here. A fuller
review with per-citation verification status is in
[`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md),
[`docs/LITERATURE_REVIEW_PART2.md`](docs/LITERATURE_REVIEW_PART2.md) and
[`docs/registry/NOVELTY_MATRIX.md`](docs/registry/NOVELTY_MATRIX.md).

## What this project investigates

| Track | Question | Status |
|---|---|---|
| A. Measurement | How much more do current tokenizers charge for Arabic varieties than for the same content in English? | Benchmark implemented; exploratory results |
| B. Normalization | Can meaning-preserving orthographic normalization reduce tokens under a frozen tokenizer? | Implemented; exploratory results are mostly negative |
| C. Vocabulary allocation | When a small budget of new tokens is added to a tokenizer, which varieties and registers should it be fitted on? | Tokenizer-level studies implemented; model-level evaluation not started |
| D. Inference economics | When does a token reduction become a latency, memory or energy reduction? | Harness implemented; two small exploratory runs |

Hypotheses, the criteria that would falsify them, and their current status are listed in
[`docs/registry/HYPOTHESES.md`](docs/registry/HYPOTHESES.md).

## Preliminary observations

All numbers are exploratory, from development splits, with cluster-bootstrap 95% intervals
in the linked files. Tokenizers are pinned to exact revisions in the configs. Details,
sample sizes and caveats: [`docs/FINDINGS.md`](docs/FINDINGS.md); full tables:
[`reports/PRELIMINARY_RESULTS.md`](reports/PRELIMINARY_RESULTS.md).

- **Arabic costs more tokens than parallel English under every general-purpose tokenizer
  tested.** On FLORES-200 (994 sentence pairs) the MSA/English token ratio ranges from 1.25
  (Mistral Nemo) to 1.66 (Llama 3.2), and is 3.03 for the older `cl100k_base`.
- **Normalizing text for a frozen tokenizer saves almost nothing, and merging letters makes
  things worse.** A typography-only profile saves 0.05 to 0.49% of tokens. Folding taa
  marbuta or alef maqsura *increases* token counts for all eight tokenizers tested.
- **Where a vocabulary is fitted matters as much as how large it is** (tokenizer-level
  only). With 8,192 tokens added by continued BPE, a vocabulary fitted on MSA Wikipedia
  reduces tokens on independent, natively written dialect text by 12 to 16%; the same budget
  fitted on mixed-variety text that includes conversational writing gives 22 to 26%.
  Translated dialect benchmarks do not show this difference. Dialect and register are
  confounded in the current fitting data, and separating them is the next experiment.
- **More tokens become more latency only for long prompts.** On a 0.5B model at batch size
  1, Arabic prompts with 1.65 times the tokens of their English counterparts had the same
  prefill time at about 45 tokens (ratio 1.00) and 1.49 times the prefill time at about
  1,400 tokens.

Things that did not work are recorded in
[`docs/registry/NEGATIVE_RESULTS.md`](docs/registry/NEGATIVE_RESULTS.md), including earlier
statements of this project that later checks corrected.

## Research status

| Category | Contents |
|---|---|
| **Implemented and tested** | Corpus builders with checksums, split and leakage control; 15 normalization transforms with risk labels; tokenizer benchmark for Hugging Face, `tokenizers` and `tiktoken` backends; cluster-aware paired bootstrap; continued-BPE and parity-aware vocabulary trainers; inference timing harness; report generator; 249 unit and integration tests |
| **Completed experiments (exploratory, dev split)** | Token cost of 15 tokenizers on two parallel corpora; 7 Arabic-specific tokenizers on five corpora; 15 normalization profiles on 8 tokenizers; vocabulary budget studies from 256 to 32,768 tokens on three base tokenizers; prefill/decode timing at two prompt lengths; a frozen-model pilot of input-only tokens |
| **Preliminary observations** | The four bullets above. None has been confirmed on held-out data |
| **Proposed methods** | Four candidates with controls and go/no-go criteria in [`docs/CANDIDATE_INTERVENTIONS.md`](docs/CANDIDATE_INTERVENTIONS.md) |
| **Unverified hypotheses** | Arabizi and code-switching token cost on paired native data; whether dialect or register drives the allocation effect; whether any tokenizer-level gain survives model adaptation; effect of any transform on task quality or safety |

## What would count as a meaningful improvement

A method is considered worthwhile only if, on held-out data and with configurations frozen
in advance, it shows all of the following:

1. Fewer tokens on natively written text in several Arabic varieties, not only on MSA or on
   translated benchmarks.
2. No loss in downstream quality beyond a margin fixed beforehand, measured in units that
   are comparable across tokenizers (bits per character, task accuracy), with a control
   that received the same training without the vocabulary change.
3. No regression in English.
4. A measured reduction in latency, memory or energy for a realistic workload, with the
   cost of adaptation included in a break-even analysis.

## Quick start

Requires Python 3.11 or newer. No GPU, cloud account or API key is needed for anything in
this section.

```bash
git clone https://github.com/huthaifa1/arabic-token-efficiency.git
cd arabic-token-efficiency
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                      # 249 tests, offline, about 2 seconds
```

The exact package versions used for the reported runs are in `requirements-lock.txt`
(`pip install -r requirements-lock.txt` before the editable install to match them).

### Offline demo (nothing is downloaded)

```bash
ate corpus-build        --config configs/corpus/seed.yaml
ate bench-tokenizers    --config configs/demo/tokenizers_offline.yaml
ate bench-normalization --config configs/demo/normalization_offline.yaml
ate transforms          # the normalization registry with risk labels
```

### Small tokenizer comparison (downloads a few MB of tokenizer files)

```bash
ate bench-tokenizers    --config configs/demo/tokenizers.yaml
ate bench-normalization --config configs/demo/normalization.yaml
```

This compares the Qwen2.5 and XLM-RoBERTa tokenizers and a byte baseline, and writes
`summary.csv`, `parity_vs_eng.csv`, `latency.csv` and `run.json` under `reports/demo/`.

The demos use `data/sample/seed_samples.jsonl`: 25 short, **machine-generated** sentences
(CC0) that exist to exercise the pipeline. They are not native-speaker data and their
output is not a research result.

### Reproducing the reported results

The corpora are public but are not redistributed here. The builders download them from
pinned, checksummed sources (about 32 MB for the two parallel corpora):

```bash
ate corpus-build        --config configs/corpus/flores_core_v2.yaml
ate corpus-build        --config configs/corpus/dialect_ext_v2.yaml
ate bench-tokenizers    --config configs/baseline/tokenizers_dev_v2.yaml
ate bench-normalization --config configs/normalization/token_savings_dev_v2.yaml
python experiments/build_report.py
```

The vocabulary studies need about 950 MB of Wikipedia shards and the Shami corpus; the
steps are in [`experiments/vocabulary_adaptation/README.md`](experiments/vocabulary_adaptation/README.md).
Everything above runs on CPU in minutes.

### Optional: local GPU experiments

```bash
pip install -e ".[inference]"       # PyTorch
ate bench-inference   --config configs/inference_cost/qwen05b_prefill_k32_dev_v2.yaml
ate input-only-pilot  --config configs/vocab/input_only_b1024_v1.yaml
```

These download a 0.5B open-weight model (about 1 GB) and were run on a single 16 GB
consumer GPU; each takes under 10 minutes.

## Repository layout

```text
configs/            experiment configurations (corpus, baseline, normalization, inference_cost, vocab, demo)
data/
  sample/           machine-generated demo sentences (CC0)
  manifests/        provenance, checksums and leakage reports for every built corpus
src/arabic_token_efficiency/
  config.py         typed, validated configs; exploratory runs cannot read held-out data
  datasets/         loaders, deduplication, split and leakage control
  normalization/    15 transforms with reversibility and semantic-risk labels
  tokenizers/       uniform access to several tokenizer libraries
  evaluation/       metrics, cluster-aware paired bootstrap, benchmark runners
  inference/        prefill/decode timing, energy sampling, cost models
  vocab/            continued-BPE and parity-aware trainers, vocabulary studies, input-only pilot
  reporting/        tables and figures
experiments/        one README per track; report generator
reports/            run outputs (CSV, run records, figures) and PRELIMINARY_RESULTS.md
docs/               methodology, metrics, literature, findings, limitations, roadmap, registries
tests/              unit and integration tests
```

## Language varieties and data

| Corpus | Varieties | Authorship | Licence | Role |
|---|---|---|---|---|
| FLORES-200 | MSA, North/South Levantine, Egyptian, Moroccan, Tunisian and others; romanised MSA; English | Human translation from English | CC BY-SA 4.0 | Parallel evaluation |
| Dialectal-Arabic-MMLU | MSA, Syrian, Egyptian, Emirati, Saudi, Moroccan, English | Human translation from English | CC BY 4.0 | Parallel evaluation |
| UD Maghrebi Arabic-French Arabizi | Algerian Arabizi | Native, user-written | CC BY-SA 4.0 | Arabizi evaluation (unpaired) |
| Shami corpus | Syrian, Lebanese, Palestinian, Jordanian | Native, user-written | Apache-2.0 | Tokenizer fitting; 10% reserved for evaluation |
| Wikipedia (ar, arz, ary, en) | MSA, Egyptian, Moroccan, English | Native, with bot-generated content in arz and ary | CC BY-SA 3.0 / GFDL | Tokenizer fitting; 10% of lines reserved for evaluation |
| ArzEn-MultiGenre | Egyptian | Native (subtitles, novels, lyrics) | CC BY 4.0 | Independent evaluation |
| QCRI Arabic POS dialect tweets | Egyptian, Levantine, Gulf, Maghrebi | Native tweets | Apache-2.0 | Independent evaluation |
| Bundled seed sample | Several | Machine-generated | CC0 | Tests and demos only |

No dataset text is included in this repository except the seed sample. Evaluation corpora
are never used for fitting. Provenance, known problems and gaps:
[`docs/registry/DATA_PROVENANCE.md`](docs/registry/DATA_PROVENANCE.md).

## Methodology in brief

- **Exploratory and confirmatory work are separated.** Every corpus has a development and a
  held-out split. A configuration marked exploratory cannot load held-out data.
- **Paired comparisons** wherever possible: the same sentence across varieties, the same
  text before and after a transform.
- **Cluster-aware uncertainty.** Intervals resample source articles or exam subjects, not
  individual sentences.
- **Leakage control.** Development samples that duplicate, nearly duplicate or share a
  passage with a held-out sample are removed at build time.
- **Provenance.** Each result directory holds a `run.json` with the configuration, its
  hash, library versions, hardware and the code revision.
- **Native and translated text are kept apart**, as are human-written and machine-generated
  text.

Full protocol: [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md). Metric
definitions and what each does not measure: [`docs/METRICS.md`](docs/METRICS.md).

## Six-month roadmap

| Months | Goal | Evidence produced |
|---|---|---|
| 1 | Separate dialect from register in vocabulary fitting with matched corpora | Controlled tokenizer-level comparison on independent native text |
| 1-2 | Collect a native-speaker pilot set: the same content in Arabic script, Arabizi and code-switched form, starting with Syrian Arabic | First paired measurement of Arabizi and code-switching token cost |
| 2-3 | Provider-independent token-count benchmark for commercial models using official counting endpoints | Observed counts across varieties, separated from local estimates |
| 3-4 | Model-level pilot on a 0.5B open model: MSA-fitted against mixed-variety vocabulary, with a same-training control | Bits per character per variety, English retention |
| 4-5 | Scale the best configuration to a 7-9B open model; batched serving measurements | Quality, latency, memory, energy, break-even volume |
| 5-6 | Freeze hypotheses and configurations; confirmatory runs on held-out data; write-up | Confirmatory results, including null results |

Details and decision gates: [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Limitations

The main ones, described fully in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md):

- All results are exploratory and tokenizer-level, except two small timing runs and one
  frozen-model pilot on a 0.5B model.
- The parallel corpora are translations from English; several FLORES dialect files are close
  to MSA.
- Independent native dialect evidence rests on small samples (175 tweets per dialect).
- No permissively licensed native data was found for Levantine, Egyptian or Gulf Arabizi,
  or for typed Arabic-English code-switching.
- Type checking is not enforced; tokenizer wrappers are tested only through runs that need
  network access.

## Citation

If you use this code, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

## Licence

Code: Apache-2.0 ([`LICENSE`](LICENSE)). Bundled seed sample: CC0-1.0. Datasets, tokenizers
and models referenced by the configurations keep their own licences, listed in the
configurations and in [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md); none of them is
redistributed here.

This is independent research. It has no institutional sponsor or external funding and has
not been peer reviewed.
