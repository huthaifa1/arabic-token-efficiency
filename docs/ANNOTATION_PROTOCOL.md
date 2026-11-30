# Annotation protocol: a small native-speaker-authored set for the remaining gaps

Version 0.1, 2026-11-30. Companion to `docs/DATA_ACQUISITION.md`, section 4 ("Remaining gaps").

## 1. Purpose and permitted use

No openly licensed, naturally authored data exists for Gulf Arabizi, for Levantine or Egyptian
Arabizi without non-commercial terms, or for typed Arabic–English code-switching in any dialect.
This protocol produces a small set written by native speakers, validated by other native
speakers, and released under CC BY 4.0 or CC0, so that those conditions can be measured on text
the project is entitled to publish.

The data **may** be used for:

- Evaluation (USE-E): token counts, token-per-character and token-per-word ratios, and paired
  ratios between conditions written for the same scenario.
- Qualitative error analysis of tokenizer segmentations.
- Public release as a benchmark, with the metadata in section 9.

The data **may not** be used for:

- Fitting tokenizers or vocabularies (USE-T), tuning normalisers, or choosing hyperparameters on
  the held-out part. A `dev` part exists for that.
- Claims about how often Arabizi or code-switching occurs, or about dialect in general. The set
  is elicited from a handful of writers and is not a sample of real usage.
- Claims about translation quality. The conditions are parallel in intent, not translations.

Always report it as "elicited, native-authored", never as "naturally occurring" or "collected".

## 2. Target design

**Unit: a scenario.** A scenario is a short situation with a communicative goal, written in
plain English and deliberately not as a sentence to translate. Example of the form (English
only): *"You are messaging a close friend. You missed their call because you were at work. Say
so and suggest a time to talk tonight."*

**Conditions per scenario, per dialect:**

| Code | Condition | Script | Written by |
|---|---|---|---|
| `dia_arab` | The writer's dialect | Arabic | native speaker of that dialect |
| `dia_latn` | The same writer's dialect, as they would type it in Latin letters (Arabizi) | Latin + digits | the same writer, in a separate session |
| `cs` | Dialect with English mixed in, as the writer would do with a bilingual friend or colleague | Mixed, writer's choice | the same or another writer of that dialect |
| `msa` | Modern Standard Arabic | Arabic | any native Arabic writer comfortable in formal writing |
| `eng` | English | Latin | a fluent English writer (native, or bilingual and screened) |

`msa` and `eng` are written once per scenario and shared by all dialects. `dia_arab`, `dia_latn`
and `cs` are written per dialect.

**Dialects.** Levantine (Syrian first), Egyptian, Gulf. For Gulf, record the country and do not
pool Emirati, Kuwaiti, Qatari, Bahraini and Saudi writers silently. Maghrebi is optional; a
licensed Algerian Arabizi treebank already exists.

**Scenario bank.** 300 scenarios, balanced over:

- register: casual chat (40%), semi-formal message such as to a landlord, teacher or customer
  service (30%), work or study talk (30%; this third is where code-switching is natural);
- length target: one line (40%), two to three sentences (40%), a short paragraph (20%);
- topic: daily life, family, food, travel, money, health, technology, study, work, complaints,
  humour. No politics, religion or sect, and nothing that invites naming real people.

20% of scenarios (60) are marked `dev`, the rest (240) `heldout`. The split is by scenario, so
all conditions of one scenario fall on the same side.

**Size.** With 2 independent writers per dialect condition:

- per dialect: 300 scenarios × 3 conditions × 2 writers = 1,800 texts;
- three dialects: 5,400 texts;
- shared: 300 `msa` + 300 `eng`, each × 2 writers = 1,200 texts;
- total about 6,600 short texts. At about 2 minutes per text that is about 220 writer hours,
  plus validation (section 7) at about 30 seconds per text per validator.

A pilot of 30 scenarios (same balance) is run first, in Levantine only, to test the instructions
and to measure the per-item standard deviation that the sample-size reasoning below assumes.

## 3. Eliciting natural writing instead of translationese

1. **Scenario and intent, never a source sentence.** Writers see an English or MSA description
   of the situation and goal. They never see another condition's text for the same scenario.
   Scenario descriptions avoid idioms and concrete wording that could be copied.
2. **Order and separation.** A writer does `dia_arab` for a batch of scenarios in one session and
   `dia_latn` for the same scenarios at least 48 hours later, without access to their earlier
   text. Half the writers do the Latin session first. This prevents letter-by-letter
   transliteration of their own Arabic-script text. Record the order.
3. **Free Arabizi spelling.** There is no standard and none is supplied. Writers are told to use
   the digits, doubled vowels, abbreviations and inconsistencies they really use. No spelling
   table, no examples of "correct" Arabizi, no spell-checking, no normalisation afterwards. If a
   writer says they never type Arabizi, they do not write that condition; that is recorded, not
   forced.
4. **Code-switching only where the writer would switch.** Writers choose where, how much and in
   which script the English appears (Latin-script English inside Arabic script, or all Latin).
   If they would not switch in a scenario, they mark it "would not switch" and skip it. Skip
   rates are reported. No quota of English words.
5. **Own device, own keyboard.** Writers type on the phone or computer they normally use, with
   their usual keyboard. Autocorrect is left as they normally have it; this is recorded.
6. **No machine assistance.** No translation tools, no LLMs, no transliteration keyboards that
   convert Latin input to Arabic script (for the `dia_latn` condition), no copy-paste from the
   web. Writers attest to this per batch. The form disables paste where possible and logs typing
   duration; texts entered in under 2 seconds or pasted are flagged.
7. **Length is the writer's.** The length target in the scenario is a hint. Do not pad or trim.
8. **No personal data.** Use invented first names only if needed; no phone numbers, addresses,
   employers, handles or real third parties.
9. **Emoji and punctuation** as the writer would use them. They are part of the tokenizer input.

Known limits to state in any write-up: elicited text is more careful than spontaneous text;
writers who agree to take part are younger and more online than the population; role-play
scenarios under-produce very short replies, insults and voice-note style.

## 4. Sample size for paired token-ratio estimates

**Quantity.** For scenario *i*, tokenizer *k* and two conditions *a* and *b* by the same writer,
let *t* be the token count and *c* a length normaliser (characters without spaces for
within-script comparisons; for cross-script comparisons use the paired form directly, since both
texts realise the same scenario). The per-item paired statistic is

    d_i = log( t_i(a) / t_i(b) )

and the reported estimate is the geometric mean ratio `exp(mean(d))` with a confidence interval
from the paired *d* values. Working on the log scale makes the ratio symmetric and the items
roughly normal. For small effects, the SD of *d* is close to the SD of the ratio divided by the
mean ratio, so the assumed per-item ratio SD of about 0.25 is used for *d* as well.

**Precision (width of the confidence interval).** For a two-sided (1 − α) interval with
half-width *h* on the mean of *d*:

    n = ( z_{1−α/2} · σ_d / h )²

**Power (detecting a difference δ between two tokenizers or two conditions).** For a paired test
with power 1 − β:

    n = ( (z_{1−α/2} + z_{1−β}) · σ_d / δ )²

Add 2 or 3 items for the *t* rather than *z* distribution, which is negligible here.

**Clustering.** Items by the same writer are correlated. With *m* items per writer and
intra-writer correlation ρ of the paired difference, multiply *n* by the design effect

    DE = 1 + (m − 1) · ρ

and analyse with a mixed model or a cluster bootstrap (resample scenarios, and writers where
there are at least 6).

**Worked example**, σ_d = 0.25, α = 0.05 (z = 1.960):

| Goal | Formula | n (scenarios) |
|---|---|---|
| CI half-width ±0.05 | (1.960 × 0.25 / 0.05)² = 96.04 | 97 |
| CI half-width ±0.03 | (1.960 × 0.25 / 0.03)² = 266.8 | 267 |
| CI half-width ±0.025 | (1.960 × 0.25 / 0.025)² = 384.1 | 385 |
| CI half-width ±0.02 | (1.960 × 0.25 / 0.02)² = 600.2 | 601 |
| Detect δ = 0.05, power 0.80 (z = 0.842) | ((1.960 + 0.842) × 0.25 / 0.05)² = 196.2 | 197 |
| Detect δ = 0.03, power 0.80 | ((1.960 + 0.842) × 0.25 / 0.03)² = 545.1 | 546 |
| Detect δ = 0.05, power 0.80, Bonferroni over 10 comparisons (α = 0.005, z = 2.807) | ((2.807 + 0.842) × 0.25 / 0.05)² = 332.8 | 333 |

Reading the table for this design: the 240 held-out scenarios give a half-width of
1.960 × 0.25 / √240 = 0.032 on the log ratio for one writer per scenario, that is about ±3% on a
ratio near 1, and enough power (0.80) for a 5% difference in a single comparison (needs 197) but
not after a 10-way correction (needs 333). All 300 scenarios give ±0.028. Two writers per
scenario do not double the effective *n*: treat the scenario as the unit and average the two
writers, which reduces σ_d by less than √2 because part of the variance is the scenario.

If writers are few and prolific, clustering matters. Example: 6 writers each covering 100
scenarios, ρ = 0.02: DE = 1 + 99 × 0.02 = 2.98, so 600 texts behave like about 200 independent
ones. This is the reason to prefer more writers with fewer items each (target at least 6 writers
per dialect, at most 100 scenarios per writer per condition).

**After the pilot**, replace 0.25 with the measured SD of *d* per comparison (Arabizi vs
Arabic-script is likely to have a larger SD than dialect vs MSA) and recompute. If the measured
SD is 0.35, the ±0.03 target needs (1.960 × 0.35 / 0.03)² = 523 scenarios; in that case either
accept ±0.04 with 300 or extend the scenario bank.

## 5. Annotator instructions (hand this section to writers)

> **What this is.** We are measuring how computer systems split Arabic text into pieces. We need
> short texts written the way you really write. There are no right or wrong answers and nobody
> is judging your spelling or grammar.
>
> **What you will do.** You will see a short description of a situation. Write what you would
> actually send or say in that situation, in the form asked for:
>
> - **Dialect, Arabic letters**: your own everyday dialect, typed in Arabic script the way you
>   normally type it. Do not "correct" it towards formal Arabic.
>   Example: `[TO BE WRITTEN BY A NATIVE SPEAKER: one Syrian example, Arabic script]`
> - **Dialect, Latin letters (Arabizi)**: the same kind of message, typed in English letters and
>   numbers the way you do when you chat. Spell however you like. Be inconsistent if you usually
>   are. If you never write this way, tell us and skip it.
>   Example: `[TO BE WRITTEN BY A NATIVE SPEAKER: one Syrian Arabizi example]`
> - **Mixed Arabic and English**: write as you would to a friend or colleague who also speaks
>   English. Switch only where you naturally would. If you would not use any English here,
>   choose "I would not mix here" and move on.
>   Example: `[TO BE WRITTEN BY A NATIVE SPEAKER: one Syrian–English mixed example]`
> - **Formal Arabic (MSA)**: write it as you would in a formal email or a notice.
>   Example: `[TO BE WRITTEN BY A NATIVE SPEAKER: one MSA example]`
> - **English**: write it as you naturally would in English.
>
> (Examples for Egyptian and Gulf versions of this sheet:
> `[TO BE WRITTEN BY A NATIVE SPEAKER OF EACH DIALECT]`.)
>
> **Rules.**
>
> 1. Do not translate. Read the situation, then write your own message. Two people should come
>    up with different messages.
> 2. Do not use Google Translate, ChatGPT or any other tool, and do not copy text from anywhere.
> 3. Use your own phone or computer and your normal keyboard settings.
> 4. Do not include real names, phone numbers, addresses, usernames or anything that identifies
>    you or someone else. Invented first names are fine.
> 5. Keep it clean: no insults aimed at groups, nothing political or religious.
> 6. Write as much or as little as feels natural. One line is fine if that is what you would send.
> 7. Emoji and punctuation: use them only if you normally would.
> 8. If a situation makes no sense for you (you would never be in it), press "skip" and tell us
>    why in a few words.
>
> **Your rights.** Taking part is voluntary and you can stop at any time. You will be paid for
> the work you have submitted. What you write will be published openly under the licence you
> agreed to on the consent form, without your name.

Validators receive a separate one-page sheet with the rubric in section 6 and the same
placeholders for examples, to be filled by a native speaker of each dialect.

## 6. Validation rubric

Every text is rated independently by 2 native speakers of the labelled dialect who did not write
it. For Levantine, the project lead is one of the two; the second must be another Levantine
speaker so that agreement can be computed. Validators see the scenario and the text, not the
writer's identity and not the other conditions.

| # | Check | Scale | Pass rule |
|---|---|---|---|
| V1 | **Authenticity**: could a native speaker have written this unprompted? Flag suspected machine output, translated phrasing, or text copied from elsewhere. | yes / unsure / no, plus reason code (`mt_like`, `calque`, `too_formal`, `copied`, `other`) | both "yes", or one "yes" and one "unsure" |
| V2 | **Dialect label**: which variety is this? | pick one: Syrian, Lebanese, Palestinian, Jordanian, Levantine-unsure, Egyptian, Emirati, Kuwaiti, Qatari, Bahraini, Saudi (Najdi/Hijazi/Eastern), Gulf-unsure, MSA, other | both validators agree with the writer's label at region level (Levantine / Egyptian / Gulf). Country-level agreement is recorded, not required. |
| V3 | **Naturalness** | 1 to 5: 1 = nobody would write this; 2 = understandable but odd; 3 = acceptable; 4 = natural; 5 = exactly how people write | mean of the two ratings at least 4.0 and neither below 3 |
| V4 | **Fits the scenario** (meaning equivalence at the level of intent, not wording) | 2 = fulfils the goal; 1 = partly; 0 = different message | both at least 1 and mean at least 1.5 |
| V5 | **Script check** | automatic, then confirmed: `dia_arab` and `msa` contain no Latin letters except names, brands or URLs; `dia_latn` contains no Arabic letters; `cs` contains at least one English word or phrase used as English (not an established loanword) and at least one dialect word; `eng` is English only | automatic check passes and one validator confirms |
| V6 | **MSA-ness** (dialect conditions only) | 1 = fully dialectal, 2 = mixed, 3 = essentially MSA | both at most 2 |
| V7 | **Safety and privacy** | yes / no: free of personal data and offensive content | both "yes" |

For `cs`, validators also mark the switch type (single word, phrase, clause, alternating
sentences) and whether the amount of English is plausible for the scenario (too little / fine /
too much). For `dia_latn`, validators confirm that it reads as hand-typed Arabizi and not as a
systematic transliteration (V1 reason code `translit_like`).

A text **passes** if V1 to V7 all pass. Texts that fail are kept in the corpus with their
ratings and `validation_status = rejected`; they are excluded from reported results but not
deleted. Validators must not edit texts. If a validator thinks a small fix would rescue a text,
they write the fix as a note; the original stays as written, and a fixed version, if ever added,
is a new record with `origin = native_post_edited` and a link to its parent.

**Parallel-set rule.** A scenario enters a paired comparison only if both texts in the pair
passed. Report how many scenarios survive per comparison.

## 7. Inter-annotator agreement plan

- **Coverage.** 100% of texts are double-rated in the pilot. In the main phase, 100% for `cs`
  and `dia_latn` (the conditions with no outside reference), and at least 30% of `dia_arab`,
  `msa` and `eng`, sampled at random per writer, with the rest single-rated.
- **Statistics.** V1, V2, V5, V7 (nominal): Cohen's kappa for two validators, Krippendorff's
  alpha (nominal) where more than two rate. V3, V4, V6 (ordinal): Krippendorff's alpha (ordinal)
  and quadratic-weighted kappa. Also report raw agreement, because kappa is unstable when almost
  everything passes.
- **Thresholds.** Target alpha or kappa at least 0.67 for V2 and V3, at least 0.80 for V5. If
  the pilot falls short, revise the instructions and examples and re-run the pilot on new
  scenarios before the main phase. Do not change the rubric after the main phase starts; if it
  must change, version it and re-rate.
- **Disagreements.** Where the pass decision differs, a third native speaker rates blind and the
  majority decides. All three ratings are stored.
- **Calibration.** Before rating, validators rate 20 pilot texts each, compare, and discuss.
  These 20 are not used in results.
- **Planted controls.** 5% of the validation queue consists of items of known status: machine
  translations of an English rendering of the scenario, rule-based transliterations into Latin
  script, and LLM-written texts, all stored with their true `origin`. Validators are told that
  controls exist but not which items they are. Report the detection rate for each control type;
  it bounds how much weight the authenticity check can bear. Controls never enter the benchmark.
- **Drift.** Re-insert 10 already-rated items per validator per 200 items and report
  intra-validator agreement.

## 8. Recruitment, consent and licensing

- **Who.** Adults (18+) who grew up speaking the dialect and still use it daily. At least 6
  writers and 3 validators per dialect; writers and validators are different people for any
  given text. Aim for a spread of gender, age band and city. The project lead validates
  Levantine and may write Levantine texts, but never validates their own.
- **Recruitment.** Personal networks, university groups, or a crowd platform with a short
  screening task (write 3 texts, rated by a validator). Do not accept writers whose screening
  texts are flagged as machine-like.
- **Pay.** At least the local or platform fair-pay rate per hour of estimated work, paid for all
  submitted work including texts later rejected for quality (not for fraud).
- **Consent form** (kept separately from the data), covering:
  1. the purpose of the study and that texts will be published openly and permanently;
  2. the licence: the contributor releases their texts and ratings under **CC BY 4.0** with
     attribution to the dataset as a whole, or under **CC0 1.0**, at their choice, recorded per
     contributor; a release contains only texts whose contributors chose a licence compatible
     with the release licence;
  3. that the contributor is the sole author, did not use machine translation or text
     generation, and did not copy from other sources;
  4. no personal data: contributors are identified only by a random ID; the mapping from ID to
     person and payment details is stored offline by the project lead and deleted after payment
     and a fixed query period (suggested 6 months);
  5. the right to withdraw: before public release, withdrawal removes the texts; after release,
     texts cannot be recalled from copies already downloaded, and this is stated plainly;
  6. the demographic fields collected (section 9), each optional, published only in bands;
  7. contact details for questions.
- **Ethics review.** If any contributor is recruited through an institution, obtain that
  institution's review or exemption. For an independent project, keep a dated self-assessment
  covering consent, pay, data minimisation and the withdrawal procedure.
- **Screening for personal data.** Automatic check for phone numbers, emails, URLs and handles,
  then confirmation by the validator (V7), before anything is committed to the repository.

## 9. Metadata

Per text:

| Field | Values / notes |
|---|---|
| `sample_id` | stable, with an origin prefix (section 11) |
| `scenario_id`, `parallel_id` | links all conditions of a scenario |
| `condition` | `dia_arab`, `dia_latn`, `cs`, `msa`, `eng` |
| `variety` | `levantine_syrian`, `egyptian`, `gulf_emirati`, ... ; writer's self-label |
| `script` | `Arab`, `Latn`, `Mixed` (computed, then confirmed) |
| `text` | exactly as typed; no normalisation |
| `origin`, `authorship`, `authenticity_status` | section 11 |
| `writer_id` | random ID |
| `session_id`, `condition_order` | which condition this writer did first for this scenario |
| `input_device` | phone / computer; keyboard layout; autocorrect on/off (self-reported) |
| `typing_seconds`, `paste_detected` | from the form |
| `would_not_switch`, `never_writes_arabizi`, `skipped_reason` | where applicable |
| `validation` | list of `{validator_id, V1..V7, cs_switch_type, notes, rubric_version}` |
| `validation_status` | `pending`, `passed`, `rejected`, `control` |
| `license` | `CC-BY-4.0` or `CC0-1.0`, from the contributor's consent |
| `split` | `dev` or `heldout`, inherited from the scenario |
| `protocol_version`, `collected_on` | |

Per scenario: `scenario_id`, English description, register, length target, topic, split.

Per contributor (optional, banded, stored in a separate file): dialect and city or region where
they grew up, country of residence, age band, gender, education band, other languages, how often
they type Arabizi, how often they mix English, years of English-medium schooling.

## 10. Review of the 25 existing seed sentences

`data/sample/seed_samples.jsonl` holds 25 machine-generated sentences (written by an AI assistant): 6 `msa`, 4
`levantine_syrian`, 3 `egyptian`, 3 `gulf`, 3 `arabizi`, 3 `code_switched`, 3 `eng`, all with
`source: "seed/authored"` and `validated: false`.

They are **synthetic** and stay synthetic whatever a reviewer says about them. They must never be
reported, counted or plotted as authentic data, and never merged into the elicited set.

Review procedure:

1. Rate each seed with the same rubric (section 6), by a native speaker of the labelled dialect:
   the project lead for the 4 Syrian items and for any Arabizi or code-switched item that is
   Levantine; recruited Egyptian and Gulf speakers for the others. The `arabizi` and
   `code_switched` seeds carry no dialect label, so the reviewer first records which dialect
   each one is written in.
2. Record the outcome in new fields, without editing the text:
   `review = {reviewer_id, V1..V7, verdict: acceptable | unnatural | wrong_dialect, notes}`.
3. `validated` may be set to `true` only with the meaning "a native speaker judged this synthetic
   sentence acceptable". Because that word invites misreading, prefer leaving `validated: false`
   and adding `authenticity_status: "synthetic_reviewed"`.
4. If a reviewer rewrites a seed, the rewrite is a **new** record with
   `origin: "native_post_edited"` and `parent_id` pointing to the seed. A rewrite of an LLM
   sentence is still not natively authored text and is excluded from authentic-data results.
5. Seeds remain test fixtures. Two things should change when the schema in section 11 is
   adopted: `source: "seed/authored"` does not say who authored them and should become
   `origin: "synthetic_llm"`; and the seed records currently marked `split: "heldout"`
   (for example `seed:p3:arz`, `seed:p3:cs`) should not sit in a held-out split, since held-out results must contain only
   authentic data.
6. Seeds may be shown to writers as examples only after a native reviewer has rated them 4 or 5
   for naturalness, and even then prefer the native-written examples that fill the placeholders
   in section 5.

## 11. Labelling policy: synthetic, translated and native text stay distinguishable

**Schema.** Every record in every corpus file carries these required fields. A loader refuses
records that lack them.

| Field | Allowed values | Meaning |
|---|---|---|
| `origin` | `native_authored` (written by speakers for their own purposes: forum, wiki, social), `native_elicited` (this protocol), `native_transcribed` (natural speech, human transcript), `asr_transcribed` (natural speech, machine transcript), `human_translated`, `native_post_edited` (human edit of machine or synthetic text), `machine_translated`, `transliterated_auto` (rule-based or model script conversion), `synthetic_llm`, `synthetic_template`, `unknown` | How the text came to exist. Set once from the source's documentation. `unknown` when the source does not say. |
| `authorship` | `{writer_id or source author, tool: null or tool name}` | Who or what produced it |
| `source` | dataset id or URL, revision sha, file path, row or line | Provenance |
| `authenticity_status` | `unreviewed`, `native_validated` (passed section 6), `synthetic_reviewed`, `rejected` | Review state. It never changes `origin`. |
| `translation_of` / `parent_id` | id or null | For translated, post-edited or transliterated records |
| `license`, `license_basis` | SPDX id; `original_author` / `corpus_compiler` / `mirror_claim` / `none` | Who granted the licence |

**Rules.**

1. **`origin` is immutable.** It is set at ingestion and never edited. Validation, correction or
   review produce new fields or new records, not a new origin. A pre-commit test compares each
   `sample_id`'s origin with the previous manifest and fails on any change.
2. **Origin is in the id and in the path.** `sample_id` starts with a prefix: `nat:`, `elic:`,
   `trn:` (human-translated), `mt:`, `syn:`, `seed:`. Files live under `data/<class>/...` with
   `<class>` one of `native`, `elicited`, `translated`, `synthetic`. A record whose prefix,
   directory and `origin` disagree fails loading. This keeps the classes separate even if a
   column is dropped in an export.
3. **Authentic means two things at once.** A result may be described as on "naturally authored"
   or "native-authored" data only if `origin` is `native_authored`, `native_elicited` or
   `native_transcribed`, and, for elicited data, `authenticity_status == "native_validated"`.
   The reporting code takes an explicit allow-list of origins and prints it in every table and
   figure caption.
4. **No silent mixing.** A split or condition never mixes origin classes. Where a translated set
   (FLORES, Dialectal-Arabic-MMLU) and a native set cover the same variety, they are reported as
   separate rows.
5. **Held-out splits contain no synthetic or seed records.** Enforced by a test.
6. **Automatic conversions are derived data.** Arabizi produced by a transliteration tool, or
   Arabic script produced from Arabizi, is `transliterated_auto` with `parent_id`, and is never
   reported as Arabizi written by users.
7. **Unknown is not native.** Sources whose cards do not state how the text was produced are
   `unknown` and are excluded from authentic-data results until documented.
8. **Planted controls** (section 7) carry their true origin and `validation_status: "control"`,
   live under `data/synthetic/controls/`, and are excluded by rule 3.
9. **Manifests** in `data/manifests/` record, per file: origin class, source id, revision sha,
   sha256, licence and licence basis, and the count of records per `origin`. A manifest whose
   counts do not match the file fails the test suite.
10. **Releases** ship the schema, this policy and a per-origin count table in the dataset card,
    so downstream users cannot mistake synthetic or translated rows for native ones.
