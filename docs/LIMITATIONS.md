# Limitations and known issues

## Evidence

- **Exploratory only.** Every number comes from development data with analysis choices made
  after seeing results. No hypothesis or configuration has been frozen, and no confirmatory
  run exists.
- **Tokenizer-level.** The vocabulary results describe tokenizers. No model has been adapted,
  so nothing is known about downstream quality, English retention or safety behaviour after
  any vocabulary change.
- **One small model for timing and for the frozen-model pilot** (0.5B parameters, batch size
  1, eager PyTorch, one consumer GPU shared with other workloads). Ratios within a run are
  more trustworthy than absolute times; none of it is a serving benchmark.
- **Many comparisons.** Tokenizer x variety x transform x budget grids are large and no
  primary comparisons have been named.

## Data

- **Translated benchmarks.** FLORES-200 and Dialectal-Arabic-MMLU are translated from
  English. Their dialect text behaves like MSA for vocabulary purposes.
- **Weak dialect files.** FLORES Najdi is 65% identical to the MSA file; Ta'izzi-Adeni and
  Mesopotamian are near-MSA.
- **Small independent samples.** Independent native dialect evidence is 175 tweets per
  dialect plus one Egyptian corpus. Gulf evidence rests on 175 tweets.
- **Dialect and register are confounded** in the fitting text: Wikipedia for MSA, Egyptian
  and Moroccan; conversational web text for Levantine only.
- **Wikipedia in Egyptian and Moroccan Arabic** contains template-generated articles; a
  length filter is the only guard so far.
- **Missing conditions.** No permissively licensed native data was found for Levantine,
  Egyptian or Gulf Arabizi, or for typed Arabic-English code-switching. The Arabizi data in
  use is Algerian, unpaired and mixed with French.
- **Machine-generated seed sample.** The 25 bundled sentences are for tests and demos; they
  are not validated by native speakers and are never reported as data.

## Methods

- **No meaning-preservation evaluation** for any normalization transform. Risk labels are
  prior judgements, not findings.
- **Heuristic clitic splitter.** The morphology-constrained variant uses a small rule set,
  not a morphological analyser.
- **Normalization reversibility.** No transform is reversible in the strict sense.

## Software

- **Tokenizer wrappers** are exercised by the benchmark runs but have no offline unit tests
  beyond the built-in reference segmenters.
- **Type checking is not enforced.** `mypy` currently reports about 30 issues, mostly from
  pandas typing.
- **Mirrors of gated tokenizers.** The Llama 3.2 tokenizer is read from a mirror whose file
  hash matches the gated original. The Gemma 3 mirror could not be verified against the
  gated original.
- **Run records** cite revisions from the project's private development history; the
  configurations and code in this repository reproduce them, but the commit ids will not
  resolve here.
- **Manifest hashes** of built corpora depend on library versions; rebuild corpora locally
  rather than comparing hashes across machines.

## Literature notes

The literature reviews were compiled with AI-assisted search. Each citation carries a
verification level; several numbers were read through summarising tools and one study could
not be opened. Treat items not marked as fully read as leads, and check them before citing.
