# Baseline: tokenizer fertility and parity

**Kind:** exploratory (dev split). **Configs:** `configs/baseline/tokenizers_dev_v2.yaml`
(FLORES-200), `configs/baseline/tokenizers_dialect_ext_dev_v2.yaml` (Dialectal-Arabic-MMLU and
UD Arabizi).

**Hypothesis.** For meaning-equivalent sentences, general-purpose LLM tokenizers spend more
tokens on Arabic than on English, and the premium differs across varieties and scripts.
Falsified for a tokenizer if the 95% CI of its Arabic/English token ratio includes 1.

**Baseline.** Token count of the parallel English sentence under the same tokenizer; MSA is a
second reference for dialect comparisons.

**Reproduce.**

```bash
ate corpus-build --config configs/corpus/flores_core_v2.yaml
ate corpus-build --config configs/corpus/dialect_ext_v2.yaml
ate bench-tokenizers --config configs/baseline/tokenizers_dev_v2.yaml
ate bench-tokenizers --config configs/baseline/tokenizers_dialect_ext_dev_v2.yaml
```

**Outputs** (`reports/baseline/<run>/`): `per_sample.parquet` (not tracked), `summary.csv`,
`parity_vs_eng.csv`, `parity_vs_msa.csv`, `latency.csv`, `tokenizers.csv`, `run.json`.

**Failure conditions.** A tokenizer that emits unknown tokens is lossy and its parity is not
interpretable (reported, excluded from figures). A tokenizer file that ships with truncation
or padding enabled silently corrupts counts; the direct `tokenizers` backend disables both.
Parity against English is meaningless for Arabic-only vocabularies, which fragment English.

**Limitations.** Translated text in both corpora; edited register only; Arabizi is unpaired
and Algerian only; several FLORES dialect files are close to MSA. Latency is single-threaded
CPU tokenization on a shared desktop and is not model inference time.
