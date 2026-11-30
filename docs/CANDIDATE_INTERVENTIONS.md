# Candidate interventions

Four technically distinct candidates, written after the vocabulary-ceiling, parity and
table-selection experiments and the second literature pass. Each has a stated hypothesis,
controls and go/no-go criteria. Evidence cited is exploratory (dev split) unless stated;
tokenizer-only evidence is labelled as such and says nothing about model quality.

Vocabulary expansion is not assumed to be the answer. Candidate C does not touch the
vocabulary at all, and Candidate D is a measurement rather than a method.

Summary:

| | Candidate | Mechanism | Novelty (see `registry/NOVELTY_MATRIX.md`) | Status |
|---|---|---|---|---|
| A | Dialect- and register-aware allocation of a small vocabulary budget | Which merges to add, fitted on which text | Low-medium risk of being done; the method (continued BPE) is not new, the allocation question is open | Tokenizer-level GO on independent native text; model-level gate not yet run |
| B | Prefill-only super-tokens with self-distilled input embeddings | New input rows, frozen model, unchanged output vocabulary | Mechanism already published; only the serving evaluation and dialect setting could be new | Small pilot run (see section B) |
| C | Arabizi to Arabic-script canonicalisation as a lossy cost transform | Rewrite the prompt, no model or tokenizer change | Low-medium risk; nobody found measuring cost, quality and safety together | Blocked on paired data |
| D | Break-even and energy accounting for token reduction | Measurement and cost model | Latency itself is done in prior work; break-even volume and energy are not | Harness exists; needs batched serving runs |

Rejected alternatives are listed at the end.

---

## A. Dialect-aware allocation of a small vocabulary budget

### Hypothesis

For a fixed budget B of new tokens (256 to 8,192) added to an existing LLM tokenizer by
continuing BPE merges, *which Arabic varieties the merges are fitted on* matters more than
the size of B within that range, and a vocabulary fitted on MSA alone leaves most of the
saving on natively written dialect text unrealised. A deliberately allocated mixed budget
recovers it at a small cost to MSA.

### Formulation

Base tokenizer with encoder `enc`. A merge list `M = (m_1 .. m_B)`, each `m_i = (a, b)` over
base-token ids or earlier merge ids, defines an extended encoder `enc_M` (apply merges in
rank order to `enc(x)`); it is lossless because every merge expands back to base ids.

For variety `v` with fitting corpus `D_v`, let `T_v(M) = sum over x in D_v of |enc_M(x)|` and
`c_v(M) = T_v(M) / T_v(empty)` the remaining token share. Three selection rules:

- **Pooled frequency** (baseline): `m_{i+1} = argmax_p sum_v count_v(p | M)`. Standard
  continued BPE on the concatenated text; allocation is whatever frequency dictates.
- **Minimax parity**: `v* = argmax_v c_v(M)`, then `m_{i+1} = argmax_p count_{v*}(p | M)`.
  Each merge serves the currently worst-compressed variety (parity-aware BPE applied to a
  retrofit, with dialects as the groups).
- **Explicit shares**: fix weights `w_v` with `sum w_v = 1` and take
  `m_{i+1} = argmax_p sum_v w_v * count_v(p | M) / T_v(empty)`; `w` is chosen from an
  expected traffic mix rather than from corpus sizes.

New embedding rows are initialised from the constituents (mean, or the distillation of
Candidate B) and the model is then adapted; that part follows published practice.

### Related work

Continued BPE on an existing tokenizer with mean-of-constituents initialisation is published
(Purason et al.; also Smith et al., Herold et al., AdaptiVocab, Yamaguchi et al.), with
Standard and Moroccan Arabic in scope. Parity-aware BPE is published for tokenizers trained
from scratch across languages. AraToken reports, in an unpublished appendix, that an
MSA-fitted vocabulary gains less on dialect tweets. No controlled allocation study across
dialects of one language was found. A Kuwaiti-dialect tokenization study could not be opened
and must be read before any claim.

### Potential novelty

Not the method. The contribution would be the controlled finding and a recommendation:
how a small budget should be split across Arabic varieties, the size of the cross-variety
transfer failure on native text, and the fact that translated dialect benchmarks hide it.

### Evidence so far (tokenizer-only, Qwen2.5 base, dev, native text)

Token reduction at 8,192 added tokens; rows are the fitting text, 4M characters each
(`reports/vocabulary_adaptation/parity_dev_v1`):

| Fitted on | MSA | Egyptian | Moroccan | Syrian | min | mean |
|---|---|---|---|---|---|---|
| MSA only | 28.1% | 22.9% | 19.0% | 13.4% | 13.4% | 20.9% |
| Levantine only | 9.3% | 15.3% | 10.5% | 41.3% | 9.3% | 19.1% |
| Egyptian only | 21.9% | 32.2% | 18.3% | 20.5% | 18.3% | 23.2% |
| Moroccan only | 16.4% | 17.2% | 40.3% | 12.2% | 12.2% | 21.5% |
| Pooled, four varieties | 24.1% | 29.6% | 34.2% | 35.2% | 24.1% | 30.8% |
| Minimax parity, four varieties | 26.3% | 25.8% | 25.4% | 34.0% | 25.4% | 27.9% |

- A single-variety vocabulary loses half to two thirds of its saving on another variety's
  native text. On the translated dialect sets the same MSA-fitted vocabulary looks fine
  (23% on "Syrian"), which is why this was invisible in the first experiments.
- The pooled four-variety fit is a strong baseline: within 3 to 6 points of each
  specialised fit on every variety.
- For reference, AraToken's released 131k-token extension of Qwen3 saves 38.6% on native
  MSA, 35.3% on native Syrian, 34.4% on Egyptian and 25.3% on Moroccan. A pooled budget of
  8,192 reaches 35.2% on Syrian and 34.2% on Moroccan (with a same-source advantage, see
  limitations) and 24.1% on MSA.
- Minimax parity did not meet its pre-stated criteria. At 1,024 tokens the minimum rose
  from 7.9% to 10.6% but the mean fell from 14.1% to 12.2% (1.9 points, more than the 1
  allowed): inconclusive. At 8,192 the minimum rose from 24.1% to 25.4% and the mean fell
  from 30.8% to 27.9% (2.9 points): falsified. It equalises varieties by spending most
  merges on MSA and taking them from Moroccan and Egyptian. Whether that is desirable depends on the traffic mix, so explicit shares are
  the form worth carrying forward, not minimax as a default.

### Check on independent native text (run after the criteria below were written)

`transfer_independent_dev_v1`: Egyptian subtitles, novels and lyrics (ArzEn-MultiGenre) and
QCRI dialect tweets, none of which contributed fitting text. At 8,192 tokens the pooled
vocabulary gives 22.0 to 26.2% against 11.4 to 14.8% for MSA-only, a gap of 9.5 to 12.5
points on all five sets, including Gulf, which has no fitting text. **The tokenizer-level
GO criterion is met.** Three corrections follow from the same run:

- The same-source reductions above are inflated by roughly 4 to 12 points.
- AraToken's 131k-token extension gives 30 to 33% on the same independent text, ahead of
  the 8,192-token pooled vocabulary. The apparent parity on reserved slices was an artefact.
- The conversational Levantine fit is the best single donor for every tweet set, including
  Egyptian and Gulf. Informal register and dialect are confounded in the fitting sources,
  so "dialect-aware" may really be "register-aware"; the next study must separate them.

A follow-up with equal fitting-text size (`transfer_independent_large_dev_v1`) shows the
gap persists at larger budgets: at 32,768 tokens the mixed fit gives 29.8 to 34.8% on the
five independent sets against 20.6 to 25.0% for MSA-only, and is level with AraToken's
131k-token extension there, for a cost of 3.6 points on native MSA.

### Expected advantages

Embedding and softmax growth of at most 8,192 rows (about 5% of a 150k vocabulary) rather
than 130k; a vocabulary that serves dialect users rather than only MSA; a recommendation
that transfers to any continued-BPE or token-reuse method.

### Failure modes

- The same-source advantage inflates dialect numbers: every native dev set is reserved from
  the source its fitting text came from. Independent native sources may show a smaller gap.
- Tokenizer-only gains may not survive adaptation: dialect merges are rarer in any
  adaptation corpus and may be learned worse than MSA merges.
- Wikipedia in Egyptian and Moroccan Arabic contains template-generated text; merges may
  fit boilerplate.
- No native Gulf text is available for fitting or evaluation.

### Controls

- Base model, unchanged.
- Same adaptation data and steps with no vocabulary change (separates training gain from
  vocabulary gain).
- MSA-only vocabulary of the same size (the status quo in prior work).
- Pooled-frequency vocabulary (the simplest mixed allocation).
- AraToken's released tokenizer as the large-budget reference.
- Evaluation on native text from a source disjoint from all fitting sources.

### Compute

Tokenizer-only part: measured 3 minutes wall on 6 workers for 27 trainings and their
evaluation (`parity_dev_v1`); 14 minutes for the 39-condition ceiling study with budgets to
32,768. Model-level pilot on a 0.5B model: embeddings plus LoRA for four vocabularies and
two baselines, estimated 20 to 60 local GPU-hours, to be replaced by a measured throughput
pilot first.

### Go / no-go

- GO to a model-level pilot if, on native dev text from a source *independent* of the
  fitting sources, the pooled or share-weighted vocabulary at 8,192 tokens still beats the
  MSA-only vocabulary by at least 8 points on at least two dialects while losing at most 5
  points on MSA.
- NO-GO if the gap falls below 4 points on independent data: the effect was a same-source
  artefact.
- At model level: GO to a larger model only if the mixed-vocabulary model's bits per
  character on each dialect is no worse than the no-vocabulary-change control within a
  margin fixed beforehand, and English bits per character does not rise by more than 2%.

---

## B. Prefill-only super-tokens with self-distilled input embeddings

### Hypothesis

Merged tokens can be used only when the model *reads* a prompt, leaving its output
vocabulary, softmax and weights untouched. One new input embedding per super-token, trained
by distilling the frozen model's own behaviour on the constituent tokens, lets a compressed
prompt condition the model almost as well as the raw prompt. Because generation is
unchanged, there is no output-side regression to guard against, and the cost of a larger
vocabulary is memory for embedding rows rather than a larger softmax.

### Formulation

Frozen model `f` with input embedding `E`. For a merge table `M`, add rows `E'[z]` for each
super-token `z`. For text `x` with base ids `x_1..x_n` and compressed ids `z_1..z_k`, where
`z_j` ends at base position `t(j)`:

`L(E') = mean over j of KL( f(. | x_1..x_t(j)) || f(. | z_1..z_j ; E') )`

Only `E'` receives gradients (B x d parameters). Initialisation: mean of constituent
embeddings. At inference the prompt is encoded with `enc_M`; generated tokens are base
tokens and are fed back as base tokens.

### Related work

Token Distillation (Dobler et al.) trains input embeddings for new tokens by matching the
frozen model's hidden states and includes an Arabic compression experiment on Mistral-7B.
Feher et al. use merged tokens for prefill only with unchanged output embeddings. Kaplan et
al. add input-matrix-only words. The mechanism is therefore published.

### Potential novelty

None at mechanism level. Possibly: evaluation as a serving optimisation (time to first
token, KV-cache memory, prompt-cache interaction), sub-word merges at small budgets, and the
dialect allocation of Candidate A applied to input-only tables. Claimable only after reading
the two closest papers in full.

### Evidence so far

Pilot on Qwen2.5-0.5B (frozen, bf16), merges from the four-variety mix, self-distillation
on 4M characters of native fitting text, evaluated on 300 parallel FLORES dev sentences per
variety: the first 60% of each sentence is the prompt (raw or compressed) and the model's
negative log-likelihood of the remaining base tokens is compared. Ratios are to the raw
prompt, with cluster-bootstrap 95% intervals
(`reports/vocabulary_adaptation/input_only_b*_v1`).

| Budget | Variety | Prompt tokens saved | Mean-init, no training | Distilled | Permuted control |
|---|---|---|---|---|---|
| 1,024 | MSA | 5.3% | 1.019 [1.013, 1.025] | 1.006 [1.003, 1.009] | 1.033 |
| 1,024 | North Levantine | 8.1% | 1.019 [1.014, 1.024] | 1.003 [1.000, 1.006] | 1.025 |
| 1,024 | Egyptian | 7.9% | 1.020 [1.015, 1.025] | 1.005 [1.003, 1.008] | 1.025 |
| 4,096 | MSA | 15.0% | 1.061 [1.050, 1.072] | 1.027 [1.020, 1.035] | 1.095 |
| 4,096 | North Levantine | 17.9% | 1.040 [1.032, 1.048] | 1.020 [1.011, 1.033] | 1.052 |
| 4,096 | Egyptian | 17.8% | 1.039 [1.031, 1.046] | 1.044 [1.024, 1.068] | 1.058 |

- **Budget 1,024: GO criteria met.** 0.9M trained parameters, 800 steps, 260 s on the local
  GPU. Distillation removes about two thirds to five sixths of the mean-init loss, and the
  permuted control is clearly worse, so the harness is sensitive.
- **Budget 4,096: NO-GO by the pre-stated rule.** 3.7M parameters, 1,200 steps, 369 s. The
  distilled ratio exceeds 1.02 on two varieties, and on Egyptian distillation did not
  improve on mean initialisation at all. The training loss was still falling and noisy
  (KL 1.08 to about 0.3 nats per position), and rare super-tokens received few updates, so
  under-training is the likely cause; that is a post-hoc explanation, not a result.
- The quantity that matters is quality lost per token saved: about 0.5% likelihood for 5 to
  8% fewer prompt tokens at 1,024, and 2 to 4% for 15 to 18% at 4,096 as trained. Neither is
  a task-level measurement, and prompts were single sentences, where prefill time is
  dominated by fixed overhead anyway.
- This is a replication of a published mechanism on a small model. It shows the mechanism
  works locally and cheaply at a small budget; it does not show a serving benefit.

### Expected advantages

Trains in minutes on one consumer GPU; no risk to generation quality by construction; any
number of tables can coexist because rows are only read, so the vocabulary budget becomes a
memory budget.

### Failure modes

- A single embedding may not carry what several tokens carried once it is attended to from
  later positions; deep merges (many constituents) are the likely breaking point.
- Benefit is confined to prefill, which our measurements show matters only for long prompts
  (prefill-time ratio tracks tokens at about 1,000 tokens, not at about 40).
- Prompt caches keyed on token ids would need the compressed ids.
- Rare super-tokens see few updates; quality may be uneven across the table.

### Controls

Raw prompt (upper bound); mean-initialised embeddings without training (lower bound);
embeddings permuted across super-tokens (sensitivity of the harness); a token-deletion
baseline matched in prompt length (does the model use the super-tokens at all); downstream
task accuracy, not only likelihood.

### Compute

Measured in the pilot (section above). Scaling estimate for a 7 to 9B model: it must fit
unquantised for backpropagation to the input layer, so 24 to 48 GB; a few GPU-hours.

### Go / no-go

Fixed before the pilot ran: GO if the distilled NLL ratio to the raw prompt is at most 1.02
on MSA, North Levantine and Egyptian with the upper interval bound at most 1.03; NO-GO if
it exceeds 1.10 on any variety or distillation recovers less than half of the mean-init
degradation; otherwise inconclusive. The permuted control must be worse than distilled.

---

## C. Arabizi to Arabic-script canonicalisation as a lossy cost transform

### Hypothesis

Rewriting Latin-script Arabic into Arabic script before it reaches the model reduces token
count, and for models that handle Arabizi poorly it may also improve task quality; the
transliteration errors it introduces cost less than the tokens it saves. The sign of the
effect is not known in advance and may differ by tokenizer.

### Formulation

A transliterator `g` maps an Arabizi prompt `x` to Arabic script `g(x)`. For a task with
success indicator `s`, cost per completed task is

`C = (c_in * |enc(x')| + c_out * E|y|) / P(s = 1 | x')`, with `x' = x` or `g(x)`,

plus the cost of running `g`. The transform is worthwhile when `C(g(x)) + cost(g) < C(x)`.
Output-side handling (answer in Arabizi or in Arabic script) is a separate factor.

### Related work

Arabizi transliteration systems exist with 69 to 89% word accuracy, mostly Egyptian;
dialect-trained LLMs transliterate better than general ones; Arabizi changes safety
behaviour. No source was found that measures token cost, task quality and safety together.

### Potential novelty

Treating script canonicalisation as a cost lever evaluated like any lossy compression.
Low-medium risk of being done.

### Evidence so far

Only indirect. In FLORES, romanised MSA costs 1.5 to 1.9 times the tokens of the same
sentences in Arabic script under current tokenizers (the opposite under cl100k_base), and
2.1 times the prefill time at about 2,000 tokens. That text is romanised MSA written by
translators, not natural Arabizi. Real Algerian Arabizi costs 0.34 to 0.38 tokens per byte,
but it is unpaired. Arabic-script merges do nothing for Arabizi (about 3%).

### Expected advantages

No change to model or tokenizer; works with hosted APIs; the saving on the input side could
be large.

### Failure modes

Transliteration is ambiguous and dialect-specific; names, code-switched English words and
digits used as letters are easy to corrupt; the model may answer in the wrong script; a
safety filter tuned on Arabic script may behave differently; the transliterator's own cost
may exceed the saving for short prompts.

### Controls

Original Arabizi; gold Arabic-script version written by the same author (upper bound for a
perfect transliterator); a rule-based transliterator and an LLM-based one; a round-trip
meaning check by native speakers; refusal-rate comparison on a safety probe.

### Compute

CPU for token counts; a few local GPU-hours for task accuracy with small open models.

### Go / no-go

Blocked until the paired set of `ANNOTATION_PROTOCOL.md` exists (same content written
natively in Arabic script and in Arabizi). Then: GO if Arabic script costs at least 20%
fewer tokens than the author's own Arabizi under at least three tokenizer families and a
transliterator recovers at least 90% of that saving with no drop in task accuracy beyond a
margin fixed beforehand. NO-GO if native Arabizi is not more expensive than native Arabic
script, which would make the premise false.

---

## D. Break-even and energy accounting for token reduction

### Hypothesis

A token reduction of r on the input side reduces serving cost by roughly r times the share
of time spent in prefill, and adaptation pays for itself only above a task volume that can
be stated in advance. For many chat workloads that volume is high enough that a small
input-only table (Candidate B) is the only economically sensible variant.

### Formulation

With prefill time `a + b * n_in` and decode time `d * n_out` per request, a reduction r of
input tokens saves `b * r * n_in`. Break-even volume for adaptation costing `G` GPU-seconds:
`N* = G / (b * r * n_in)`, adjusted by task success rate. All four quantities are measurable.

### Related work

Throughput after vocabulary extension is measured in several papers, two with Arabic
numbers. Break-even volume and energy were not found.

### Evidence so far

Qwen2.5-0.5B, batch 1, frozen rerun with equal decode length: at about 45 prompt tokens the
prefill-time ratio Arabic/English is 1.00 [0.99, 1.02] despite 1.65 times the tokens; at
about 1,400 tokens it is 1.49 [1.47, 1.51] and the end-to-end ratio is 1.05 [1.03, 1.08].
An earlier figure of 10 to 16% end-to-end was decode noise and is withdrawn.

### Failure modes

Batch-1 eager PyTorch is not a serving engine; batching changes the picture; energy from
NVML is whole-board and coarse.

### Controls and compute

Same model and prompts with a serving engine at several batch sizes and prompt lengths; a
few GPU-hours locally for models up to 3B, 24 to 48 GB for 7 to 9B models.

### Go / no-go

GO as a paper section if batched measurements confirm a prefill share large enough that a
25% input reduction changes cost per task by at least 5% for a realistic long-prompt
workload. Otherwise it is reported as a caution against equating token counts with cost.

---

## Rejected or parked

| Idea | Evidence | Decision |
|---|---|---|
| Conservative normalization as a token saver | Under 0.6% on four corpora | Rejected as a method; kept as a negative result |
| Letter-merging normalization | Increases tokens in most tokenizer/transform cells | Rejected |
| Script-routed token reuse at small budgets | Worse than the base tokenizer below about 2,048 reused ids; below continued merges up to 8,192 | Rejected for small budgets; a published method at large ones |
| Whole-word additions | 14 to 20% against 19 to 26% for merges at 8,192 on translated text | Rejected |
| Clitic-boundary constraint (heuristic splitter) | Within 0.7 points of unconstrained; MorphBPE reports the constraint raises fertility | Parked: an ablation at best, and real segmenters carry GPL or non-commercial terms |
| Per-text selection among variety-specific tables | Pooled table wins on all four native sets at equal total rows (for example 24 to 35% against 17 to 31% at 8,192) | Rejected |
| Minimax parity as the default allocation | Inconclusive at 1,024, falsified at 8,192 | Rejected as a default; kept as one point in the allocation study |
| MSA-fitted vocabulary "transfers to dialects" | True on translated text, false on native text | Rejected |
