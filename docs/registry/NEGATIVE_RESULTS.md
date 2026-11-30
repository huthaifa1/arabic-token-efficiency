# Negative results

Things that did not work, were wrong, or were smaller than hoped. Exploratory (dev split)
unless noted. Kept because they are as informative as the positive ones and because they
stop the project repeating itself.

## Methods that did not deliver

| # | What was tried | Result | Why it probably failed | Where |
|---|---|---|---|---|
| N1 | Typography-only normalization as a token saver (NFC, presentation forms, tatweel, invisible characters, whitespace) | 0.05 to 0.49% pooled saving; largest cell 1.0% | Edited text contains almost none of these features; no presentation forms occur at all | `normalization/*_v2` |
| N2 | Folding taa marbuta to haa | 0.8 to 5.5% **more** tokens for every tokenizer | Vocabularies were learned from standard spelling; non-standard spelling fragments | same |
| N3 | Folding alef maqsura to yaa | 0.1 to 0.5% more tokens for every tokenizer | Same | same |
| N4 | Folding alef variants and hamza carriers | Loses up to 3.1% for most tokenizers, gains under 1% for cl100k_base | Tokenizer-specific; no generic recommendation possible | same |
| N5 | Script-routed token reuse at small budgets | Worse than the base tokenizer below about 2,048 reused ids; below continued merges at every equal budget up to 32,768 | A small standalone Arabic vocabulary cannot compete with the Arabic already inside a 150k vocabulary | `ceiling_dev_v3` |
| N6 | Adding whole words instead of merges | 14 to 20% at 8,192 against 19 to 26% for merges | Whole words do not share pieces; lower utilisation (47% of added tokens used against about 80% for merges, measured in v1) | same |
| N7 | Per-text selection among variety-specific tables | Pooled table wins on all four native sets at equal total rows | Varieties share enough vocabulary that splitting the budget wastes it | `table_selection_dev_v1` |
| N8 | Minimax parity as a general improvement over pooled merges | Raises the minimum by 2.7 points at 1,024 and 1.3 at 8,192, but lowers the mean by 1.9 and 2.9, mostly by taking merges from Moroccan and Egyptian; pre-stated criteria not met | The pooled fit was already balanced; equalising is not the same as improving | `parity_dev_v1` |
| N9 | Arabic-script merges for Arabizi | About 3% on Algerian Arabizi, the same as on English | Different script; the 3% is digits and punctuation | `ceiling_dev_v3` |
| N10 | MSA-fitted vocabulary for dialect users | 13 to 23% on native dialect text against 32 to 41% for dialect-fitted | Native dialect vocabulary differs far more than translated "dialect" benchmarks suggest | `parity_dev_v1` |

## Claims of ours that turned out wrong

| # | Earlier claim | Correction | Found by |
|---|---|---|---|
| W1 | "End-to-end latency premium of 10 to 16% for long Arabic prompts" | Decode-time noise between runs with different decode lengths. With equal decode length: 1.05 [1.03, 1.08]. | Audit F3; rerun |
| W2 | "Letter merging increases tokens for every tokenizer" | False for hamza carriers and alef variants under cl100k_base. | Audit F8 |
| W3 | "Moroccan costs 4 to 8% more than MSA" | Range across tokenizers and corpora is -3% to +17%. | Audit spot-check |
| W4 | Intervals reported as 95% CIs | Ignored clustering; DA-MMLU intervals were 2.3 to 2.9 times too narrow. | Audit F1 |
| W5 | "MSA-fitted vocabulary transfers well to dialects" (v1 of the ceiling study) | True only on translated formal text; false on native text. | Ceiling v2 |
| W6 | `collapse_elongation` savings on DA-MMLU | Mostly underscore blanks and Roman numerals; the transform now touches Arabic letters only and saves 0.00% on these corpora. | Audit F4 |
| W7 | Earlier gap statement "measured serving cost is open for Arabic" | Prior work measures throughput after vocabulary extension, including Arabic. Only energy and break-even remain open. | Literature pass 2 |
| W8 | "Continued BPE merges" and "input-only distilled embeddings" as possible contributions | Both published (Purason et al.; Dobler et al., Feher et al.). | Literature pass 2 |

| W9 | "A pooled 8,192-token vocabulary matches AraToken's 131k tokens on native Syrian and beats it on Moroccan" | Same-source artefact at that budget. On independent dialect text AraToken's extension gives 30 to 33% against 22 to 26% for 8,192 pooled tokens (a mixed vocabulary needs about 32,768 tokens to reach it). | Independent-text check |
| W10 | Same-source native dev slices as the measure of dialect gains | They overstate pooled-vocabulary reductions by about 4 to 12 points. | Independent-text check |

## Harness problems caught

| # | Problem | Effect | Fix |
|---|---|---|---|
| P1 | AraT5 tokenizer file ships with truncation and padding to 30 tokens | Every text counted as 30 tokens | Disabled in the direct backend |
| P2 | Dirty-tree flag evaluated at the end of a run | Clean runs recorded as dirty while unrelated files were added | Revision captured once at process start; scope limited to code, configs and manifests |
| P3 | Leakage rule missed shared passages | 434 dev samples in DA-MMLU overlapped held-out passages (133 caught before) | Containment rule added; corpora rebuilt as v2 with identical held-out sets |
| P4 | Single-sentence latency run used the first 60 sentences (one domain) | Unrepresentative prompts | Seeded random blocks |
| P5 | Shared random stream across comparisons | Interval endpoints depended on which other comparisons ran | One independent stream per comparison |
| P6 | Gemma mirror equivalence | Hash of the gated original cannot be read without a token | Still open; labelled unverified |

## What a null result here does not show

N1 to N4 are on edited, translated text. Social-media text has more elongation, tatweel
and stray characters (CANDLE reports 4.8 to 12.8% from elongation removal on Saudi social
text), so normalization may matter there; that is hypothesis U6, not a contradiction.
