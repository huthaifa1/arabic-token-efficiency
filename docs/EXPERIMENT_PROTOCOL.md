# Experiment protocol

Rules every experiment in this repository follows. The code enforces the ones marked
**[enforced]**; the rest are review checklist items.

## 1. Exploratory vs confirmatory

| | Exploratory | Confirmatory |
|---|---|---|
| Purpose | Find effects, debug, choose settings | Test a hypothesis fixed in advance |
| Data | `dev` split only **[enforced]** | `heldout` split |
| Config | May change between runs | Frozen and committed before the run |
| Reporting | Labelled exploratory; no claims of generality | May support claims in a paper |
| Repeats | Free | One run per frozen config; reruns only for a documented bug |

A config with `kind: exploratory` and `split: heldout` is rejected at load time. The held-out
split is read only by a confirmatory config whose hypothesis, metrics, analysis and success
threshold were committed first. Each read of held-out data is recorded in `FINDINGS.md`.
The held-out split has not been read.

## 2. Required contents of every experiment

Carried in the YAML config and copied into `run.json` beside the results:

| Item | Where |
|---|---|
| Hypothesis, with the condition that falsifies it | `hypothesis` |
| Baseline | `baseline` |
| Frozen configuration and its hash | resolved config + `config_hash` in `run.json` |
| Dataset version and provenance | `corpus_manifest` -> `data/manifests/*.json` (source URLs, revisions, sha256, licences) |
| Random seed | `seed` (default 20261129) |
| Model and tokenizer revision | pinned 40-character commit **[enforced for Hub tokenizers]** |
| Hardware and library versions | `hardware`, `packages` in `run.json` |
| Code version | git commit and dirty flag in `run.json` |
| Metrics | named in `METRICS.md` |
| Output artifact paths | `output_dir`, `artifacts` |
| Reproduction command | experiment README |
| Failure conditions and limitations | experiment README |

A result produced from a dirty tree is acceptable for exploration and is marked as such in
the report; confirmatory runs must come from a clean commit.

## 3. Data

- Corpora are built only by `ate corpus-build --config configs/corpus/<name>.yaml`.
- Every remote file is pinned (URL or Hub revision) and checksummed; a mismatch aborts the
  build **[enforced]**.
- The built parquet file's sha256 is stored in the manifest, and loading a corpus whose file
  does not match its manifest fails **[enforced]**.
- Raw and processed data are not committed. Manifests are.
- FLORES-200, Dialectal-Arabic-MMLU and the UD Arabizi treebank are evaluation sets. They are
  never used as training or adaptation data, and their text is not re-hosted.

### Leakage control **[enforced at build time]**

1. Parallel items are assigned to a split as a group; a group never spans splits.
2. Source documents never span splits (FLORES article URLs are checked; `dev` and `devtest`
   share none).
3. Within each variety, any dev sample whose character-5-gram Jaccard similarity to a
   held-out sample is at least 0.8 is removed, together with its whole parallel group.
   Removal is always from dev, so the held-out set is fixed by its sources.
4. The manifest records how many samples each rule removed, with examples.

Known residual risks: similarity below the threshold (paraphrases, shared exam passages),
and contamination of the *models* by these public benchmarks, which matters for quality
evaluation but not for token counting.

### Varieties

Variety labels come from the source and are not merged. FLORES `ars_Arab` is labelled
`najdi`, not Gulf; 65% of its dev sentences are identical to the MSA file, so it is not used
as dialect evidence. Gulf evidence comes from Emirati and Saudi text in Dialectal-Arabic-MMLU.
A result for one variety is not assumed to hold for another.

## 4. Statistics

- Comparisons are paired wherever the design allows: same item across varieties, same text
  raw vs normalized, same prompt across conditions.
- Report an effect size with a 95% paired-bootstrap interval, the number of pairs, and the
  resampling unit.
- When many tokenizer x variety x transform cells are examined, exploratory tables are
  descriptive. Confirmatory tests name their primary comparisons in advance; secondary cells
  are reported without significance language.
- Report null and negative results. A transform that increases tokens is a result.
- State practical significance separately from statistical significance. With a few thousand
  paired samples, a 0.05% saving has an interval that excludes zero and is still irrelevant.

## 5. Timing measurements

- Warm-up before timing; median of repeats; conditions interleaved in a seeded random order so
  drift does not align with a condition.
- Synchronise CUDA before reading the clock.
- Record what else was running. A shared desktop GPU under WSL2 is noisy; ratios within one
  session are more trustworthy than absolute milliseconds.
- Batch size, precision, attention backend and decode length are part of the config.

## 6. Claims

- No statement of novelty without naming the closest prior work (`LITERATURE_REVIEW.md`).
- No statement that a transform is safe or meaning-preserving on token counts alone.
- "Estimated" for anything computed from list prices; "measured" only for timings, energy
  readings and invoices actually collected.
- Tokenizer-only gains and adaptation gains are reported in separate rows: token count under
  a new tokenizer is a property of the tokenizer; quality after adaptation is a property of
  the tokenizer plus training.

## 7. Adding an experiment

1. Write the config under `configs/<track>/` with hypothesis and baseline.
2. Run on dev; record what was learned in `FINDINGS.md` and the registries.
3. If it merits confirmation, freeze a new confirmatory config, commit, then run once on
   held-out.
4. Regenerate the report with `python experiments/build_report.py`.
