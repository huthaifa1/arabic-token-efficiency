# Literature review: Arabic token efficiency

Compiled 2026-11-29. Scope: reducing LLM token counts for Arabic (MSA, dialects, Arabizi, Arabic-English code-switching) by (1) text normalization with a frozen tokenizer, (2) tokenizer/vocabulary adaptation of open-weight models, (3) measured inference-cost savings, without quality loss.

Conventions. Every source below was opened during this review unless marked **not verified**. "Abstract only" means the claim was checked against the abstract page and not the full text. Fertility = subword tokens per whitespace word. Section 9 lists exactly what was checked per source.

## 1. The two closest prior works

### 1.1 AraToken (Kashirskiy, Lipinski, Makarov; arXiv 2512.18399)

Two versions exist and they differ substantially.

**arXiv v1 (20 Dec 2025, the only arXiv version; [abs](https://arxiv.org/abs/2512.18399)).** PDF read in full.

- Method: (a) a normalization pipeline (NFKC; Alif variants and Alif Wasla to bare Alif; Arabic-Indic digits and Arabic punctuation to Latin forms; Tatweel removed; diacritics dropped or kept) placed inside the tokenizer's normalizer; (b) BPE, WordPiece and SentencePiece Unigram tokenizers trained from scratch on Arabic Wikipedia plus "ArabicText-Large" (about 120M tokens); (c) a "Language Extension Pipeline" (LEP) that adds the Arabic pieces to Qwen3-0.6B-Base, initializes new rows as the mean of their Qwen3 sub-token embeddings, freezes old embedding rows by gradient masking, and unfreezes layers 24-27. No LoRA.
- Results: best tokenizer (Unigram, diacritics dropped, normalized) fertility 1.199, 5.03 chars/token, 0.10% OOV; the same tokenizer trained without normalization 1.311 (an 8.5% reduction; 8-9% for all three algorithms). LEP eval loss 8.28 to 2.43 in 800 steps on 100K samples. Preserving the four Alif forms gave lower loss (2.43) than unifying them (3.03).
- Internal inconsistency: the abstract says "18% lower fertility (1.199 vs 1.35)"; 1.199 vs 1.350 is 11.2%, and 1.350 is the unnormalized BPE/WordPiece figure, not SentencePiece.
- Stated limitations: Qwen3-0.6B only, no downstream evaluation, MSA only. v1 has no comparison against the stock Qwen3 tokenizer, no latency measurement, and the 8.28 "baseline" is the extended model before training, not Qwen3 with its own tokenizer. v1 contains no repository URL.

**Repository version ([mariklolik/Aratoken](https://github.com/mariklolik/Aratoken), Apache-2.0, last push 2026-11-05).** README and `paper/manuscript.tex` read. The README says the paper is "under review at IEEE Access"; this is not a published, peer-reviewed version and its numbers are not on arXiv. It is much stronger than v1:

- Retrained on FineWeb2-HQ Arabic. Fertility 1.212 vs 2.179 for the Qwen3 tokenizer and 1.833 for AraBERT; 4.43 vs 2.59 characters per token. Alif unification is now off by default.
- Vocabulary extension adds 130,890 rows; "hybrid" initializer (mean of sub-token mean and a character-n-gram analogical estimate) beats mean, WECHSEL-style and FOCUS-style initializers on bits-per-character (1.347 vs 1.381 / 1.358 / 1.358 at 2,000 steps).
- Arabic BPC, Qwen3-0.6B at 500M tokens: LEP 1.322 vs continued pretraining with the original tokenizer (CPT) 1.405. Qwen3-1.7B at 2,000 steps: 1.260 vs 1.267.
- OALL v2 macro accuracy 0.405 (LEP) vs 0.392 (base) vs 0.379 (CPT); the manuscript states the differences do not survive multiple-comparison correction, and that on four classification tasks the 0.6B models mostly score at chance.
- English cost: WikiText-103 BPC 1.138 (LEP) vs 1.068 (CPT) vs 1.020 (base); MMLU/ARC-Easy average 4.0 points below base for LEP.
- Dialects: fertility on 2,089 ArSarcasm tweets is 2.51 (AraToken with byte fallback) vs 3.21 (Qwen3), a 21.8% gain versus about 44% on MSA (my arithmetic from 1.216 vs 2.180); 5.1% of tweet words hit unknown pieces without byte fallback.
- Inference: efficiency is argued from characters per token ("at a fixed generation speed in tokens per second it produces 1.71 times as much text"). I found no wall-clock latency, throughput or cost measurement in the manuscript.
- Not covered: Arabizi, code-switching, dialect-fitted vocabularies, models above 1.7B, normalization applied to an unmodified tokenizer.

### 1.2 R-BPE (Hamdan, Al Mraikhat, Zaraket; EMNLP 2025, pp. 22940-22948)

[ACL Anthology](https://aclanthology.org/2025.emnlp-main.1169/); PDF read in full.

- Method: token reuse rather than expansion. Classify every token of the original BPE vocabulary by Unicode script; the user names preserved scripts (here Arabic, Latin, Greek); token IDs of all other scripts become reusable. A new Arabic BPE tokenizer of that size is trained on text containing only preserved scripts. At encode time text is split into script spans: Arabic spans go through the new tokenizer and an ID map into reused slots, everything else through the original tokenizer; decoding inverts this, with a windowing fix for partial-UTF-8 byte tokens. Vocabulary size, embedding matrix shape and model size are unchanged. Reused rows are initialized as the mean of the constituent original sub-token embeddings.
- Data: a curated 1 GB Arabic corpus (social-science and humanities books, school curricula), custom Unicode normalization close to NFKC.
- Tokenizer results (Aya and ANTCorpus): Arabic fertility LLaMA 3.1 2.37 to 1.87 (-21.11%), Command R 2.21 to 1.67 (-24.43%), Qwen3 2.38 to 1.72 (-27.73%); average -24.42%; English fertility unchanged. Arabic premium vs English on FLORES-200 falls 24.6-32.1%; continued-word proportion on UD PADT falls 50.9-67.4%. Reused slots: 16,632 (LLaMA), 60,214 (Command R), 41,752 (Qwen).
- Model results (LLaMA 3.1 8B, continued pretraining, 8 epochs, 8xH100): ArabicMMLU 35.40 (R-BPE) vs 37.89 (same training, original tokenizer) vs 35.44 (base); in-domain subset 41.21 vs 36.72 vs 36.12; English MMLU 44.04 vs 44.80 vs 44.33. Packed sequences 49,600 vs 68,629.
- Internal inconsistency: the paper reports training of 10 h vs 7 h 20 min and calls it "a 7.33% reduction"; 7 h 20 min is 7.33 hours and the reduction is about 26.7%. Treat the 7.33% headline as unreliable.
- Stated limitations: all Arabic-script text is rerouted, so Urdu/Persian etc. are sacrificed; other scripts' capabilities are deliberately discarded; only mean initialization tried; one model, one 1 GB domain corpus; 2.5-point ArabicMMLU deficit versus plain continued pretraining.
- Not covered: dialects, Arabizi (which stays on the original Latin path by construction), code-switching evaluation, inference latency or cost, normalization as a variable.
- Code: [U4RASD/r-bpe](https://github.com/U4RASD/r-bpe) (the paper's short link redirects there), PyPI `rbpe` 0.1.2. **No licence**: GitHub reports `license: null`, there is no LICENSE file in the root listing, and PyPI metadata has no licence field. It cannot be assumed reusable without asking the authors.

## 2. Tokenizer fertility, fairness and cost

Established:

- [Petrov et al., NeurIPS 2023](https://arxiv.org/abs/2305.15425): the same content can differ in tokenized length by up to 15x across languages, and over 4x even for byte/character models; consequences are cost, latency and usable context (abstract only).
- [Ahia et al. 2023](https://arxiv.org/abs/2305.13707): across 22 languages, commercial per-token pricing overcharges many languages that also get worse results (abstract only; arXiv page lists no venue).
- [Rust et al., ACL 2021](https://aclanthology.org/2021.acl-long.243/): a dedicated monolingual tokenizer matters about as much as pretraining data size; swapping it into a multilingual model helps almost everywhere. Source of the fertility and continued-word metrics.
- [Ali et al. 2024](https://arxiv.org/abs/2310.08754): 24 models at 2.6B scale; English-centric tokenizers cost up to 68% more training compute and degrade multilingual quality, but fertility and parity are "a questionable proxy" for downstream performance.

Arabic-specific evidence:

- [Jais](https://arxiv.org/abs/2308.16149): BPE trained from scratch on balanced Arabic/English, 84,992 entries; reports Arabic fertility 1.050 vs 4.171 for GPT-2 on its own validation data (Table 4, verified in PDF). Text was pre-normalized.
- [ALLaM](https://arxiv.org/abs/2407.15390): trains an Arabic tokenizer and merges all missing tokens into the Llama-2 vocabulary, initializing by averaging original sub-token embeddings, then continued pretraining. Fertility values appear only in a figure (**numbers not verified**).
- [AraLLaMA / "Second Language (Arabic) Acquisition", ACL 2025](https://arxiv.org/abs/2412.12310): progressive vocabulary expansion, 12,800 Arabic subwords added to LLaMA2 with mean initialization; reports fertility 1.7063 vs 5.3844 for LLaMA2 (the AceGPT tokenizer), 66.55M vs 210.03M tokens on one corpus, and claims 3x faster Arabic decoding. (The LLaMA2 fertility here is far above other papers' figures; metric definitions differ across papers.)
- [AceGPT, NAACL 2024](https://arxiv.org/abs/2309.12053): keeps the 32K Llama-2 vocabulary; identified as the highest-fertility Arabic LLM in [Arabic Stable LM](https://arxiv.org/abs/2412.04277), which itself keeps a tiktoken-derived tokenizer and lists the resulting throughput loss as a limitation.
- [Fanar](https://arxiv.org/abs/2501.13944): tokenizer details **not verified** (HTML version returned 404; abstract is silent). [MorphBPE](https://arxiv.org/abs/2502.00894) (morphology-aware BPE, tested on Arabic among four languages) is reported by secondary sources to be Fanar's tokenizer; not confirmed here.
- [SILMA-9B](https://huggingface.co/silma-ai/SILMA-9B-Instruct-v1.0): built on Gemma 2, Gemma licence; the model card gives no tokenizer changes.
- [AraBERT, LREC 2020 per its arXiv page](https://arxiv.org/abs/2003.00104): Farasa morphological pre-segmentation followed by SentencePiece Unigram, about 60K vocabulary (64K in the unsegmented v0.1). [Alyafeai et al. 2021](https://arxiv.org/abs/2106.07540): six tokenizers on Arabic classification; no single winner (abstract only).
- [RightNow-Arabic-0.5B, 2026](https://arxiv.org/abs/2605.28827): 27,032 Arabic tokens injected into Qwen2.5-0.5B with mean initialization after NFKC/alif/yaa/tatweel normalization; fertility 2.18 to 1.80 measured on a 368-word sample; the "17.3% speedup" is inferred, not measured; authors state dialects are handled poorly.
- [Tahakom 2025](https://arxiv.org/abs/2510.13481) compares tokenizer designs for an Arabic LLM (abstract only).
- Community tooling, not peer-reviewed: the [Arabic Tokenizers Leaderboard](https://huggingface.co/spaces/MohamedRashad/arabic-tokenizers-leaderboard) (fertility and total tokens on classical Arabic, quotes and Moroccan Wikipedia; no licence stated) and [artok](https://github.com/Moshe-ship/artok) (MIT; token "tax" across 18 commercial and open tokenizers with `--tashkeel` and `--dialects` modes; its numbers are self-reported and were not checked).

Limitations of this cluster: fertility is computed on different corpora with different word definitions and normalization, so numbers do not transfer between papers; almost all Arabic measurements are on MSA; cost is usually inferred from token counts.

Implication: the "Arabic costs more tokens" premise is well established and is not a contribution. Our measurement must fix the corpus, word segmentation and normalization, and report characters or bytes per token alongside fertility.

## 3. Vocabulary adaptation and embedding initialization

Established:

- [Hewitt 2021](https://www.cs.columbia.edu/~johnhew/vocab-expansion.html): default small random initialization lets new tokens dominate the softmax; initializing at the mean of existing embeddings bounds the KL shift.
- [WECHSEL, NAACL 2022](https://aclanthology.org/2022.naacl-main.293/): replace the tokenizer and initialize from aligned static embeddings. [FOCUS, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.829/): new tokens as combinations of overlapping tokens, weighted in an auxiliary embedding space (XLM-R).
- [Mundra et al., CoNLL 2024](https://arxiv.org/abs/2407.05841): initializing inside the convex hull of existing embeddings is sufficient; simple multivariate initialization matches elaborate methods after continued pretraining (RoBERTa, LLaMA 2).
- [Zero-Shot Tokenizer Transfer, NeurIPS 2024](https://arxiv.org/abs/2405.07883): a hypernetwork predicts embeddings for an arbitrary tokenizer; the residual gap closes with under 1B tokens of training. [Goddard and Fernandes Neto 2025](https://arxiv.org/abs/2506.06607): training-free transplantation by Orthogonal Matching Pursuit over shared anchor tokens, shipped in mergekit's tokensurgeon; reports beating mean, WECHSEL, FOCUS and ZeTT zero-shot (abstract only, no numbers).
- [Trans-tokenization, COLM 2024](https://arxiv.org/abs/2408.04303): initialize target tokens from translation-aligned source tokens; swappable embedding tables.
- [Chinese-LLaMA](https://arxiv.org/abs/2304.08177): +20,000 Chinese tokens plus secondary pretraining.
- [Yamaguchi et al., Findings of EMNLP 2024](https://arxiv.org/abs/2402.10712): five vocabulary-adaptation methods on four generative LLMs; inference speedups "up to 271.5%" (includes Arabic per my recollection of the paper; **language list not re-verified**). [Yamaguchi et al., Computational Linguistics](https://arxiv.org/abs/2406.11477): vocabulary expansion with only 30K target sentences.
- [Kiulian et al. 2024](https://arxiv.org/abs/2410.18836): bilingual vocabulary replacement for Ukrainian, Arabic and Georgian (abstract only; shares an author with R-BPE).

Limitations: all methods need some continued training to reach parity, usually trade away capability elsewhere (English in AraToken, other scripts in R-BPE), and are mostly validated on small models or encoders. Savings apply only to open weights.

Implication: approach (2) is a crowded area with two Arabic-specific instances in the last twelve months. Initializer choice is unlikely to be a contribution by itself. The open variables are data (dialect, Arabizi, mixed text), retention, and real serving cost.

## 4. Compression versus quality

- [Goldman et al., Findings of EMNLP 2024](https://arxiv.org/abs/2403.06265): better-compressing BPE correlates with better downstream results, more for generation and small models (English, partial Turkish replication).
- [Schmidt et al., EMNLP 2024](https://arxiv.org/abs/2402.18376): PathPiece minimizes token count for a vocabulary and does not improve quality; pre-tokenization matters more. [Zouhar et al., ACL 2023](https://arxiv.org/abs/2306.16842): Rényi efficiency correlates with BLEU at 0.78, compressed length at only -0.32.
- [Picky BPE](https://arxiv.org/abs/2409.04599) (cited by R-BPE as EMNLP 2024) removes under-trained tokens without hurting compression. [SuperBPE, COLM 2025](https://arxiv.org/abs/2503.13423): whitespace-spanning tokens, up to 33% fewer tokens, +4.0% average over 30 tasks and 27% less inference compute, but only for 8B models trained from scratch in English.
- Tokenizer-free contrast: [ByT5](https://arxiv.org/abs/2105.13626), [MrT5](https://arxiv.org/abs/2410.20771) (learned deletion, up to 75% shorter sequences), [BLT](https://arxiv.org/abs/2412.09871) (entropy-based byte patches). All require a different architecture and pretraining.
- Prompt compression as a competing lever: [LLMLingua, EMNLP 2023](https://arxiv.org/abs/2310.05736) (up to 20x), [LLMLingua-2, Findings of ACL 2024](https://arxiv.org/abs/2403.12968) (1.6-2.9x latency gain at 2-5x compression). A 2026 single-author audit ([Lukauskas, arXiv 2608.26175](https://arxiv.org/abs/2608.26175)) reports that English-trained extractive compressors transfer poorly to other languages (abstract only; **whether Arabic is among its ten languages is not verified**).

Implication: fewer tokens is not a quality guarantee, and two careful studies disagree with the simple compression story. Every token-reduction result in this project needs a paired quality measurement, and prompt compression is a required baseline for approach (1) because it is lossy while orthographic normalization is nearly lossless.

## 5. Arabic normalization

- Standard practice (alef/yaa/taa-marbuta unification, diacritic and tatweel removal) is implemented in [CAMeL Tools, LREC 2020](https://aclanthology.org/2020.lrec-1.868/) (MIT). Habash's *Introduction to Arabic NLP* (2010) is the usual reference; **not opened, cited from memory and via other papers**.
- [CODA*, LREC 2018](https://aclanthology.org/L18-1574/) defines a unified conventional orthography for dialects (title and authors verified; abstract not on the page). [Alhafni et al., ArabicNLP 2024](https://arxiv.org/abs/2407.03020) train seq2seq CODAfication models for five city dialects; code and models released ([CAMeL-Lab/codafication](https://github.com/CAMeL-Lab/codafication), MIT).
- [Inoue, Alhafni, Habash, Baldwin, Findings of EACL 2026](https://aclanthology.org/2026.findings-eacl.22) is the closest work to approach (1). Nine LLMs, three benchmarks (ArabicMMLU, ArabCulture, AraTrust), three conditions (diacritics removed, as found, fully diacritized). On the diacritic-rich Wild2MaxDiacs corpus, tokens per word for Llama-3.1 are 2.6 / 4.2 / 5.8, Qwen3 2.4 / 4.7 / 7.8, GPT-4o 2.4 / 4.1 / 6.3, Jais 1.9 / 5.0 / 9.3 (Table 2, verified in PDF). Removing naturally occurring diacritics mostly gives small, non-significant benchmark changes, with five significant drops; keeping them is often slightly better; full diacritization hurts (Jais Chat loses 14.4 points on ArabicMMLU). Zero-shot multiple-choice only; no dialect, alef/yaa/taa-marbuta or tatweel conditions; no cost analysis.
- [Gorman and Pinter, "Don't Touch My Diacritics"](https://arxiv.org/abs/2410.24140) argue against stripping diacritics and for consistent Unicode normalization (arXiv page lists no venue; cited as 2025 by Inoue et al.).
- AraToken's own ablation finds Alif unification raises LM loss, and its authors turned it off.

Limitations: older normalization evidence comes from feature-based and BERT-era pipelines where the model was trained on normalized text. For a frozen LLM the question reverses: the model saw mostly unnormalized text, so normalizing input can move it off-distribution.

Implication: diacritic stripping as a token saver is already measured for nine tokenizers, with quality effects. What is not measured is the rest of the normalization inventory, non-MSA text, generation tasks, and the money/latency side.

## 6. Dialects, Arabizi, code-switching

- Resources: [MADAR, LREC 2018](https://aclanthology.org/L18-1535/) (25-city parallel corpus; title/authors verified, description from the NLLB paper), [NADI 2024](https://arxiv.org/abs/2407.04910) (best dialect-to-MSA BLEU 20.44), [AraDiCE](https://arxiv.org/abs/2409.11404) (about 45K post-edited dialect samples), [DialectBench](https://arxiv.org/abs/2403.11009) (281 varieties, 10 tasks), [Alexandria, ACL 2026](https://arxiv.org/abs/2601.13099) (107K human-translated dialect turns, 13 countries).
- FLORES-200 dialect quality: the [NLLB paper](https://arxiv.org/abs/2207.04672) states that Arabic varieties were either translated from English or adapted from the MSA set, some with only a term-list review. [Abdulmumin et al., WMT 2024](https://arxiv.org/abs/2409.00626) relay GitHub issue reports that Mesopotamian, Ta'izzi-Adeni, Najdi and Moroccan sets are "too similar to Standard Arabic"; Alexandria repeats this. This is issue-tracker evidence relayed by papers, not a formal audit; I found no published audit of the Arabic dialect sets.
- Arabizi: [NArabizi treebank, ACL 2020](https://aclanthology.org/2020.acl-main.107/) (1,500 Algerian Arabizi sentences plus 50K unlabeled), [TUNIZI](https://arxiv.org/abs/2004.14303) (Tunisian Arabizi sentiment). The only tokenizer-level Arabizi study found is a Hugging Face card, [OiQ/daa-tokenizers](https://huggingface.co/OiQ/daa-tokenizers) (MIT; Moroccan Darija in Arabic script, Arabizi and mixed; 40 tokenizer configurations; no paper). One 2026 essay ([arXiv 2602.18468](https://arxiv.org/abs/2602.18468)) reports Arabic-variety token inflation of 1.6-4x from a very small parallel sample.
- Code-switching: [ArzEn, LREC 2020](https://aclanthology.org/2020.lrec-1.523/) (12 h Egyptian Arabic-English speech, transcribed). ["Lost in the Mix"](https://arxiv.org/abs/2506.14012) shows code-switched input degrades LLM comprehension (abstract only; **Arabic inclusion not verified**). No study of token counts for Arabic-English mixed text was found.
- Dialect tokenization numbers: AraToken's manuscript table (Qwen3 fertility 2.18 on MSA vs 3.21 on dialectal tweets) and artok's unverified dialect mode are the only figures found.

Implication: dialect evaluation should not rest on FLORES-200 dialect sets; MADAR, AraDiCE, Alexandria and naturally occurring tweets are safer. Arabizi and code-switching are where evidence is thinnest, and R-BPE's script routing structurally cannot help Arabizi.

## 7. Research gaps (conservative)

| # | Candidate gap | Closest prior work | Assessment |
|---|---|---|---|
| G1 | Normalization as a token saver for an **unmodified** tokenizer, across the full inventory (alef/yaa/taa-marbuta, tatweel, digits, punctuation, Unicode presentation forms, diacritics), with quality checks | Inoue et al. 2026 (diacritics only, nine models); artok `--tashkeel` (counts only, unverified) | Partly open. Diacritics are done. The other operations change few characters and may save very little on MSA; the gap may be real but small. Likely larger for tatweel/elongation and noisy social text. Must report null results honestly. |
| G2 | Normalization built into a **new** tokenizer | AraToken v1 and repo version | **Covered. Do not claim.** AraToken already shows 8-9% fertility reduction from normalization at tokenizer-training time and an Alif ablation. |
| G3 | Vocabulary expansion or token reuse for Arabic in open-weight LLMs | AraToken (expansion, Qwen3 0.6B/1.7B), R-BPE (reuse, LLaMA 3.1 8B), ALLaM, AraLLaMA, RightNow, Kiulian et al. | **Covered. Do not claim.** Only narrower variants remain: dialect-fitted vocabularies, larger instruct models, retention of English and other scripts, head-to-head of expansion vs reuse on identical data. AraToken lists dialect fitting as its own future work, so this may close soon. |
| G4 | Measured serving cost (latency, throughput, memory, price per request) rather than token-count proxies | Yamaguchi et al. 2024 (speedups, other methods); AraLLaMA ("3x faster" claim); R-BPE (training time, with an arithmetic inconsistency); AraToken (characters per token only) | Appears open for Arabic. Caveat: a 130K-row expansion enlarges the softmax and embedding table, so token savings do not map one-to-one to latency; this is exactly why measurement is needed. |
| G5 | Token efficiency on dialects | AraToken manuscript appendix (one tweet set, MSA-fitted vocabulary, gain shrinks from about 44% to 21.8%); artok | Open as a systematic, multi-dialect measurement with adaptation fitted on dialect data. |
| G6 | Arabizi and Arabic-English code-switching token cost and mitigation | OiQ Darija card (no paper, Moroccan only); R-BPE (Latin path untouched) | Most credible gap. Risk: transliterating Arabizi to Arabic script changes content and is error-prone; it must be evaluated as a lossy transformation, like prompt compression. |
| G7 | Quality evaluation beyond multiple-choice and BPC | R-BPE (ArabicMMLU), AraToken (BPC, OALL at chance-level scale), Inoue et al. (zero-shot MCQ) | Open: none evaluates generation quality or instruction-following after token reduction. Schmidt et al. and Zouhar et al. warn that compression alone is not predictive. |
| G8 | Normalization vs prompt compression as alternative token-cutting levers for Arabic | LLMLingua-2; Lukauskas 2026 | Plausibly open, but depends on unverified Arabic coverage in the 2026 audit. |

Overlap flags for the project's three approaches:

- Approach 1 (normalization, frozen tokenizer): diacritics covered by Inoue et al. 2026; normalization-inside-a-new-tokenizer covered by AraToken. The frozen-tokenizer, non-diacritic, non-MSA part is not covered by either.
- Approach 2 (tokenizer/vocabulary adaptation): covered by both AraToken (expansion) and R-BPE (reuse). Novelty can only come from data regime, scale, retention and evaluation.
- Approach 3 (measured inference savings): neither AraToken nor R-BPE measures inference latency or cost; R-BPE measures training time only.

## 8. Could not verify

- AraToken's journal status (README says under review at IEEE Access); repo-version numbers come from the authors' README and manuscript source, not from a published paper.
- Fanar's tokenizer and its relation to MorphBPE; ALLaM's numeric fertility values; language lists of Yamaguchi et al. 2024, "Lost in the Mix" and Lukauskas 2026.
- Habash (2010) and the Farasa paper were not opened. CODA* and MADAR abstracts were not available on their Anthology pages.
- artok's and the leaderboard's numbers; the OiQ Darija card's findings (model card only).
- Publication venue of "Don't Touch My Diacritics", Picky BPE and AraDiCE (arXiv pages list none).
- No formal audit of FLORES-200 Arabic dialect sets was found; the critique rests on GitHub issues relayed by two papers.

## 9. Verification status

| Citation | URL | What was verified |
|---|---|---|
| AraToken v1 | https://arxiv.org/abs/2512.18399 | Abs page and full PDF read; all v1 numbers confirmed; abstract's "18%" found inconsistent with tables |
| AraToken repo version | https://github.com/mariklolik/Aratoken | README and manuscript.tex read; numbers as stated by authors; not peer-reviewed |
| R-BPE | https://aclanthology.org/2025.emnlp-main.1169/ | Anthology page and full PDF read; tables 1-4 confirmed; "7.33%" found inconsistent with reported hours |
| Petrov et al. 2023 | https://arxiv.org/abs/2305.15425 | Abs page; abstract numbers only |
| Ahia et al. 2023 | https://arxiv.org/abs/2305.13707 | Abs page; venue not shown |
| Rust et al. 2021 | https://aclanthology.org/2021.acl-long.243/ | Anthology page; abstract |
| Ali et al. 2024 | https://arxiv.org/abs/2310.08754 | Abs page; abstract numbers; venue not shown |
| Alyafeai et al. 2021 | https://arxiv.org/abs/2106.07540 | Abs page; abstract |
| AraBERT | https://arxiv.org/abs/2003.00104 | Abs page and PDF passage on Farasa and vocabulary size |
| Jais | https://arxiv.org/abs/2308.16149 | Abs page and PDF Table 4 |
| ALLaM | https://arxiv.org/abs/2407.15390 | HTML section 2.2 (first 100K chars); fertility numbers not in text |
| AraLLaMA | https://arxiv.org/abs/2412.12310 | Abs page and PDF passages quoted above |
| AceGPT | https://arxiv.org/abs/2309.12053 | Abs page; tokenizer fact via AraLLaMA and Arabic Stable LM |
| Arabic Stable LM | https://arxiv.org/abs/2412.04277 | Abs page and HTML; relative fertility only |
| Fanar | https://arxiv.org/abs/2501.13944 | Abs page only; tokenizer not verified |
| MorphBPE | https://arxiv.org/abs/2502.00894 | Abs page; abstract |
| SILMA-9B | https://huggingface.co/silma-ai/SILMA-9B-Instruct-v1.0 | Model card |
| RightNow-Arabic-0.5B | https://arxiv.org/abs/2605.28827 | Abs page and HTML |
| Tahakom | https://arxiv.org/abs/2510.13481 | Abs page; abstract |
| Arabic Tokenizers Leaderboard | https://huggingface.co/spaces/MohamedRashad/arabic-tokenizers-leaderboard | app.py read; numbers not checked |
| Hewitt 2021 | https://www.cs.columbia.edu/~johnhew/vocab-expansion.html | Page read (Stanford mirror refused connection) |
| WECHSEL | https://aclanthology.org/2022.naacl-main.293/ | Anthology page; abstract |
| FOCUS | https://aclanthology.org/2023.emnlp-main.829/ | Anthology page; abstract |
| Mundra et al. 2024 | https://arxiv.org/abs/2407.05841 | Abs page; abstract |
| ZeTT | https://arxiv.org/abs/2405.07883 | Abs page; abstract |
| Goddard and Fernandes Neto 2025 | https://arxiv.org/abs/2506.06607 | Abs page; abstract |
| Trans-tokenization | https://arxiv.org/abs/2408.04303 | Abs page; abstract |
| Chinese-LLaMA | https://arxiv.org/abs/2304.08177 | Abs page; 20,000 tokens confirmed |
| Yamaguchi et al. 2024a | https://arxiv.org/abs/2402.10712 | Abs page; 271.5% confirmed; language list not checked |
| Yamaguchi et al. 2024b | https://arxiv.org/abs/2406.11477 | Abs page; abstract |
| Kiulian et al. 2024 | https://arxiv.org/abs/2410.18836 | Abs page; abstract |
| Goldman et al. 2024 | https://arxiv.org/abs/2403.06265 | Abs page; abstract |
| Schmidt et al. 2024 | https://arxiv.org/abs/2402.18376 | Abs page; abstract |
| Zouhar et al. 2023 | https://arxiv.org/abs/2306.16842 | Abs page; correlations confirmed |
| Picky BPE | https://arxiv.org/abs/2409.04599 | Abs page; venue from R-BPE reference list |
| SuperBPE | https://arxiv.org/abs/2503.13423 | Abs page; numbers confirmed |
| ByT5 / MrT5 / BLT | https://arxiv.org/abs/2105.13626, https://arxiv.org/abs/2410.20771, https://arxiv.org/abs/2412.09871 | Abs pages; abstracts |
| LLMLingua / LLMLingua-2 | https://arxiv.org/abs/2310.05736, https://arxiv.org/abs/2403.12968 | Abs pages; numbers confirmed |
| Lukauskas 2026 | https://arxiv.org/abs/2608.26175 | Abs page; Arabic coverage not confirmed |
| CAMeL Tools | https://aclanthology.org/2020.lrec-1.868/ | Anthology page; licence from GitHub API |
| CODA* | https://aclanthology.org/L18-1574/ | Title, authors, venue only |
| Alhafni et al. 2024 | https://arxiv.org/abs/2407.03020 | Abs page; abstract |
| Inoue et al. 2026 | https://aclanthology.org/2026.findings-eacl.22 | Anthology page and PDF; Table 2 and results text confirmed |
| Gorman and Pinter | https://arxiv.org/abs/2410.24140 | Abs page; venue not shown |
| MADAR | https://aclanthology.org/L18-1535/ | Title, authors, venue only |
| NADI 2024 | https://arxiv.org/abs/2407.04910 | Abs page; numbers confirmed |
| AraDiCE | https://arxiv.org/abs/2409.11404 | Abs page; venue not shown |
| DialectBench | https://arxiv.org/abs/2403.11009 | Abs page; abstract |
| Alexandria | https://arxiv.org/abs/2601.13099 | Abs page and HTML sentence on FLORES |
| NLLB / FLORES-200 | https://arxiv.org/abs/2207.04672 | PDF passage on Arabic languoids |
| Abdulmumin et al. 2024 | https://arxiv.org/abs/2409.00626 | PDF passage on Arabic dialect GitHub issues |
| NArabizi | https://aclanthology.org/2020.acl-main.107/ | Anthology page; abstract |
| TUNIZI | https://arxiv.org/abs/2004.14303 | Abs page; no numbers in abstract |
| ArzEn | https://aclanthology.org/2020.lrec-1.523/ | Anthology page; abstract |
| Lost in the Mix | https://arxiv.org/abs/2506.14012 | Abs page; Arabic inclusion not confirmed |
| Boisnard 2026 | https://arxiv.org/abs/2602.18468 | Abs page only |
| OiQ Darija tokenizers | https://huggingface.co/OiQ/daa-tokenizers | Model card only |
| Habash 2010; Farasa 2016 | n/a | Not opened |

## 10. Reusable implementations

Licence as reported by the GitHub API (`spdx_id`) or the hosting page on 2026-11-29. "None detected" means the API returned `license: null`; such code is not licensed for reuse by default.

| Repo | URL | Licence | Verified? |
|---|---|---|---|
| AraToken (normalizer, tokenizers, LEP, initializers, eval scripts) | https://github.com/mariklolik/Aratoken | Apache-2.0 | Yes (API and README) |
| R-BPE | https://github.com/U4RASD/r-bpe | None detected (also none on PyPI) | Yes; absence confirmed |
| CAMeL Tools (normalization, morphology) | https://github.com/CAMeL-Lab/camel_tools | MIT | Yes (API) |
| CODAfication | https://github.com/CAMeL-Lab/codafication | MIT | Yes (API) |
| do_diacritics_matter (Inoue et al.) | https://github.com/mbzuai-nlp/do_diacritics_matter | None detected | Yes; absence confirmed |
| AraBERT preprocessing | https://github.com/aub-mind/arabert | None detected by API | Repo exists; licence file not inspected |
| WECHSEL | https://github.com/CPJKU/wechsel | MIT | Yes (API) |
| FOCUS | https://github.com/konstantinjdobler/focus | MIT | Yes (API) |
| ZeTT | https://github.com/bminixhofer/zett | None detected | Yes; absence confirmed |
| tokenkit | https://github.com/bminixhofer/tokenkit | Apache-2.0 | Yes (API); contents not inspected |
| mergekit (tokensurgeon, OMP transplant) | https://github.com/arcee-ai/mergekit | LGPL-3.0 | Yes (API) |
| Trans-tokenizers | https://github.com/LAGoM-NLP/transtokenizer | MIT | Yes (API); contents not inspected |
| Chinese-LLaMA-Alpaca | https://github.com/ymcui/Chinese-LLaMA-Alpaca | Apache-2.0 | Yes (API) |
| Vocabulary expansion comparison (Mundra et al.) | https://github.com/AI4Bharat/VocabAdaptation_LLM | None detected | Repo exists; link to paper not confirmed |
| Picky BPE | https://github.com/pchizhov/picky_bpe | None detected | Yes; absence confirmed |
| SuperBPE | https://github.com/PythonNut/superbpe | MIT | Yes (API); contents not inspected |
| LLMLingua | https://github.com/microsoft/LLMLingua | MIT | Yes (API) |
| artok | https://github.com/Moshe-ship/artok | MIT | Yes (API and README) |
| OiQ Darija tokenizers | https://huggingface.co/OiQ/daa-tokenizers | MIT | Model card only |
| Arabic Tokenizers Leaderboard | https://huggingface.co/spaces/MohamedRashad/arabic-tokenizers-leaderboard | None stated | app.py read |
