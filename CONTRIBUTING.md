# Contributing

This is an individual research project, and issues and pull requests are welcome,
especially from native speakers of Arabic dialects.

## Ground rules

- **Never commit dataset text, model weights or credentials.** Corpora are rebuilt from
  pinned sources; only manifests are tracked.
- **Keep native, translated and machine-generated text distinguishable.** New data sources
  need a licence, a provenance note and an authorship label.
- **Exploratory work uses development splits only.** A configuration that reads held-out
  data must be marked confirmatory and committed before it is run.
- **State what a number does not show.** Token counts are not cost, and likelihood is not
  task quality.

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check src tests experiments
ruff format --check src tests experiments
```

New experiments need a configuration with a hypothesis, a baseline and a falsification
criterion, and an entry in `docs/registry/`.

## Reporting data or licence problems

If you believe a referenced dataset is used contrary to its licence, or that any file here
contains personal data, please open an issue; it will be treated as a priority.
