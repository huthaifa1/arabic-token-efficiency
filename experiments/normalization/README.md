# Normalization: token savings with frozen tokenizers

**Kind:** exploratory (dev split). **Configs:** `configs/normalization/token_savings_dev_v2.yaml`,
`configs/normalization/token_savings_dialect_ext_dev_v2.yaml`.

**Hypothesis.** A conservative, typography-only profile reduces Arabic token counts under
frozen tokenizers. Falsified for a tokenizer/variety if the 95% CI of the saving includes 0.
Higher-risk transforms are measured individually as ablations only.

**Baseline.** Token count of the unmodified text under the same tokenizer (paired per sample).

**Reproduce.**

```bash
ate transforms          # registry with reversibility and risk labels
ate bench-normalization --config configs/normalization/token_savings_dev_v2.yaml
ate bench-normalization --config configs/normalization/token_savings_dialect_ext_dev_v2.yaml
```

**Outputs** (`reports/normalization/<run>/`): `token_savings.csv`, `change_statistics.csv`,
`run.json`.

**Failure conditions.** A saving whose interval excludes zero but is far below 1% is not a
practical benefit. A transform that raises the token count for some tokenizers is a negative
result and is reported. Token savings are not evidence of meaning preservation.

**Limitations.** No meaning-preservation measurement yet (see `docs/METRICS.md` section 2).
Corpora are edited, translated text, where tatweel, elongation and stray whitespace are rare;
applicability on social-media text is unmeasured. No Arabizi-to-Arabic-script transform is
implemented: it is lossy, dialect-dependent and needs a model, so it is deferred until there
is paired Arabizi data to evaluate it on.
