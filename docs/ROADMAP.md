# Six-month roadmap

Each stage has a gate. A stage that fails its gate is written up as a negative result and
the plan changes; it is not retried until it passes.

| Months | Stage | Work | Gate to continue |
|---|---|---|---|
| 1 | Dialect or register? | Fit vocabularies on corpora matched for size and deduplication across formal MSA, informal MSA, formal dialect and informal dialect; evaluate on independent native text with source-aware intervals | A fitted-text effect of at least 8 points survives when register is held fixed, or when dialect is held fixed. Otherwise report which factor carries it |
| 1-2 | Native pilot data | Syrian Arabic pilot following `ANNOTATION_PROTOCOL.md`: the same content written natively in Arabic script, in Arabizi and code-switched; second-speaker validation | At least 100 validated items per condition with agreement above the protocol's threshold |
| 2-3 | Commercial tokenizers | Provider-independent token-count benchmark using only official counting mechanisms, with caching, rate limiting and a hard zero-spend guard; observed counts kept apart from local estimates | Counts obtained for at least three providers on the pilot data and the parallel corpora |
| 3-4 | Small-model adaptation | 0.5B open model; conditions: unchanged, same training without vocabulary change, MSA-fitted extension, mixed-variety extension, strongest reproducible external method; bits per character per variety, English retention, parameter overhead | Mixed-variety model no worse than the same-training control within a margin fixed beforehand, and English within 2% |
| 4-5 | Scale and serving | Best configuration on a 7-9B open model; batched latency, memory and energy; break-even volume for adaptation cost | A token reduction that changes cost per completed task for a realistic long-prompt workload |
| 5-6 | Confirmation | Freeze hypotheses, metrics and configurations; single confirmatory runs on held-out data; write-up including null results | n/a |

## Compute

Stages 1 to 3 run on CPUs and a single 16 GB GPU. Stage 3-4 is estimated at tens of GPU-hours
on that GPU and starts with a short measured throughput pilot. Stage 4-5 needs a GPU with
24 to 80 GB of memory.

## Evidence that would count as success

See "What would count as a meaningful improvement" in the README. In short: fewer tokens on
natively written text in several varieties, no quality loss against a same-training
control, no English regression, and a measured cost reduction with adaptation cost
included, all on held-out data with configurations frozen in advance.
