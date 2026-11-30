# Literature review, part 2: deeper and wider

Compiled 2026-11-30. Continues `LITERATURE_REVIEW.md` (part 1) and does not repeat it. Sources already analysed there (AraToken, R-BPE, Inoue et al. 2026, Petrov, Ahia, Rust, Ali, SuperBPE, Hewitt, WECHSEL, FOCUS, Mundra, LLMLingua) are only referred to.

Conventions. Every source was opened during this pass unless marked **not verified**. "Abs only" means only the arXiv/Anthology abstract page was read. "HTML" means the arXiv HTML full text was read through a summarising fetch tool that sees the first 100K characters; numbers were taken from its report of tables and text, not from my own reading of the PDF, so table-level numbers should be re-checked before they are quoted in a paper. "Venue per search listing" means the venue came from a search result (usually an ACL Anthology or proceedings URL) that was not itself opened. Section 9 gives the per-source status.

Headline finding of this pass: three of the project's planned "method" ideas already exist in close form, and two of them have already been run on Arabic.

- Continuing BPE merges on an existing LLM tokenizer: [Purason et al., arXiv 2512.03989](https://arxiv.org/abs/2512.03989) (includes Standard and Moroccan Arabic), [Smith et al., arXiv 2607.15232](https://arxiv.org/abs/2607.15232) (includes Arabic, with measured per-token decode cost), [Herold et al., arXiv 2509.26124](https://arxiv.org/abs/2509.26124) (measured vLLM throughput).
- Input embeddings for merged tokens learned by distilling the frozen model's own behaviour on the constituent tokens: [Token Distillation, arXiv 2505.20133](https://arxiv.org/abs/2505.20133), including a 1,000-token Arabic compression experiment on Mistral-7B with measured throughput.
- Merged tokens used only on the prefill side with the output vocabulary untouched: [Feher et al., arXiv 2411.18553](https://arxiv.org/abs/2411.18553).

## 1. Fertility and fairness beyond part 1

**Causes of token premiums.** [Arnett, Chang, Biderman, Bergen, NeurIPS 2025](https://arxiv.org/abs/2510.21909) (abs only) train about 7,000 comparable monolingual tokenizers for 97 languages. Premiums persist with data size, vocabulary size and content controlled; train/test similarity does not explain them; vocabulary size and pre-tokenization do. A larger shared vocabulary does not remove the premium, a per-language "optimal" vocabulary size does, and superword tokenizers (merges across whitespace) reduce premiums and improve compression. Limitation: monolingual tokenizers trained from scratch; says nothing about retrofitting. Arabic inclusion **not verified** (language list not on the abs page).

**Parity as a training objective.** [Parity-aware BPE, Foroutan et al.](https://arxiv.org/abs/2508.04796) (HTML; ACL 2026 per search listing) picks each merge from the language that currently compresses worst on a parallel dev set. On an unbalanced 30-language set with a 128K vocabulary the Gini coefficient of per-line token cost falls from 0.064 to 0.011 with global compression essentially unchanged (8.13 vs 8.12); downstream accuracy differences on 13 benchmarks are within standard error (hybrid variant: median +0.19 points). Arabic is in the 30-language set (38.19 vs 39.04 accuracy, random baseline 32.00, differences inside the error bars). Limitations: needs parallel data to estimate cost; all models trained from scratch (100B tokens each); retrofitting to a pretrained model not tested. Implication: this is the existing formalisation of "allocate merges to the worst-off variety". If we allocate a new-token budget across dialects, parity-aware selection is the baseline to beat or to adopt, not something to reinvent.

**Does fertility predict accuracy?** [Lundin et al., "The Token Tax", AfricaNLP 2026](https://arxiv.org/abs/2509.05486) (abs only): 10 models on AfriMMLU (16 African languages, 5 subjects); all 50 model-subject slopes of accuracy on fertility are negative, 24 significant at p<0.05, 12 after FDR correction. The same abstract's "doubling tokens roughly quadruples training cost" is an attention-scaling argument, not a measurement. Arabic inclusion **not verified**. Against a causal reading: [Arnett and Bergen 2024](https://arxiv.org/abs/2411.14198) (abs only) attribute the agglutinative/fusional performance gap mostly to dataset size measured with byte premiums, and find no evidence for morphological alignment; [Kanjirangat et al., EMNLP 2025](https://arxiv.org/abs/2509.20045) (abs only) find tokenization parity predicts dialectal extractive-QA performance while "information parity" predicts topic classification (their dialect datasets include NADI-2023 per a search snippet; **not verified** on the page). Together with Ali et al. and Schmidt et al. in part 1: fertility correlates with accuracy across languages, but the confound with training-data quantity is not resolved.

**Cost and latency analyses.** [Somide 2026, "The African Language Tax"](https://arxiv.org/abs/2606.24460) (abs only; single author, 20 African languages, 11 tokenizers, parallel FLORES-200 text) reports a median premium of 1.88x on o200k_base and up to 8.92x for N'Ko, and converts this to cost, "equivalent generation latency" and usable-context multipliers. The latency figures appear to be derived from token counts; no wall-clock measurement is evident from the abstract. This is the template that a paired Arabic study would follow, done for another language group. [EfficientXLang](https://arxiv.org/abs/2507.00246) (HTML) shows the opposite direction for reasoning traces: thinking in Arabic used 28.2% (DeepSeek R1), 68.1% (Qwen 2.5) and 47.4% (Qwen 3) fewer thinking tokens than in English on four maths sets, with accuracy losses that are small for DeepSeek R1 and large for Qwen 2.5; the paper's Qwen 3 accuracy table duplicates the Qwen 2.5 one, so treat those numbers cautiously. [Abagyan et al. 2025](https://arxiv.org/abs/2506.10766) (abs only) show a "universal" tokenizer chosen before pretraining improves later language adaptation (up to 20.2% higher win rates).

**Arabic numbers found in this pass.** The [Jais 3 technical report](https://arxiv.org/abs/2611.10224) (PDF text extracted locally) states "cl100k needs 4.17 tokens per Arabic word against 1.86 for the Jais 3 tokenizer"; its tokenizer (250,624 entries; 64,256 for the 0.9B model) was trained on a corpus that is "roughly a quarter Arabic" and was left unchanged during Arabic adaptation. [Abouzahir et al., HeaLing-EACL 2026](https://arxiv.org/abs/2602.05374) (abs only) report that Arabic medical text is fragmented into more pieces than English; a search snippet gives about 2.4 vs 1.5-1.6 tokens per word, **not verified** on the page. A journal article, "Evaluating LLM Tokenization Efficiency on Kuwaiti Dialect, MSA and Other Arabic Dialects" (Big Data and Cognitive Computing, [doi:10.3390/bdcc10100356](https://doi.org/10.3390/bdcc10100356)), is reported by a search snippet to compare twelve tokenizers on Kuwaiti, Qatari, Egyptian, Levantine and MSA text (MSA fertility 1.98, compression 2.71; ArabianGPT and ALLaM lowest fertility). **Not verified: the publisher page returned HTTP 403**, so authors, data design and numbers are unconfirmed. It must be obtained and read before any dialect-benchmark claim is made.

Unresolved: no study found pairs Arabic varieties with Arabizi and code-switched renderings of the same content; whether premiums cause accuracy loss or merely co-occur with low data.

Implication: cross-lingual premium measurement is saturated. A dialect-level premium table exists at least once (Kuwaiti study) and partially in AraToken. Only the paired, script- and register-controlled design is plausibly new.

## 2. Arabic morphological segmentation and subword tokenization

**Segmenters and licences.**

| Tool | Reference | Licence status |
|---|---|---|
| Farasa | [Abdelali et al., NAACL 2016 Demos, pp. 11-16](https://aclanthology.org/N16-3003/) (bibliographic data verified; abstract not on page) | **Not verified.** `farasa.qcri.org` did not resolve; `alt.qcri.org/farasa` shows only "Copyright 2020 QCRI - ALT group" and no licence. Do not assume commercial or redistribution rights. |
| MADAMIRA | [Pasha et al., LREC 2014, pp. 1094-1101](https://aclanthology.org/L14-1479/) | Columbia Technology Ventures lists a free "[Non-commercial License](https://inventions.techventures.columbia.edu/licenses/madamira-non-commercial--108)" and directs commercial use to a separate contact. Agreement text is behind sign-in; **terms not read**. |
| CAMeL Tools | part 1 | Code MIT. The [package table](https://camel-tools.readthedocs.io/en/latest/reference/packages.html) lists `morphology-db-msa-r13`, `morphology-db-egy-r13` and both `disambig-mle-calima-*` packages as **GPL v2**. A segmentation pipeline built on these databases inherits GPL obligations for the data; our Apache-2.0 code can call them but should not bundle them. |

ATB/D3 scheme definitions (Habash 2010) were not opened in either pass.

**Morphology-aware tokenizer training.**

- [MorphBPE](https://arxiv.org/abs/2502.00894) (HTML of arXiv v1) forbids BPE merges across morpheme boundaries; Arabic boundaries come from the ATB, a dialectal segmentation dataset, Quranic morphology and 1M Farasa segmentations. Decoder LMs of 300M and 1B parameters trained from scratch on English, Russian, Hungarian and Arabic. Arabic morphological-consistency F1 0.00 (BPE) vs 0.66 at a 96K vocabulary; cross-entropy lower; **fertility rises slightly**. arXiv v1 had no downstream evaluation. The published version ([Findings of ACL 2026, pp. 41610-41621](https://aclanthology.org/2026.findings-acl.2068/), abstract only) adds "significant" Belebele gains for Russian and Arabic and states the gains are not explained by shorter tokens; no numbers on the page.
- Part 1 could not confirm the Fanar link. It is now confirmed from both sides: MorphBPE v1 says it "has been developed and implemented in Fanar", and the [Fanar report](https://arxiv.org/abs/2501.13944) section 5.3 (PDF text extracted locally) names its tokenizer MorphBPE, reports "optimal morphological alignment at 45K tokens for Arabic", merges 32K English with 45K Arabic tokens into 76,800 entries, and removes diacritics in preprocessing. Its evaluation is a training-loss curve and an alignment/fertility figure; no task-level ablation.
- [MYTE, ACL 2024](https://arxiv.org/abs/2403.10691) (abs only): morpheme-driven byte encoding, shorter sequences for all 99 languages, largest for non-Latin scripts; a new encoding plus retraining. Arabic inclusion **not verified**.
- [SPLINTER, Findings of ACL 2025](https://arxiv.org/abs/2503.14433) (abs only): linearises root-and-pattern morphology before BPE/Unigram; intrinsic evaluation on Hebrew, Arabic and Malay, downstream only for Hebrew BERT.
- [MorphPiece](https://arxiv.org/abs/2307.07262) (abs only; "under review, patent pending"): English GPT-2-scale only.
- [Vemula et al. 2025](https://arxiv.org/abs/2508.08424) (abs only; Telugu, small BERTs): algorithm choice (Unigram over BPE) matters more than morphological alignment; morphological pre-segmentation helps BPE, not Unigram.

**Does alignment help?** [Arnett, Hudspeth, O'Connor, ICML 2025 Tokenization Workshop](https://arxiv.org/abs/2507.06378) (abs only): MorphScore for 70 languages, five pretrained models, seven tasks; "morphological alignment explains little of the variance in model performance". Arabic inclusion **not verified**. This directly contradicts the MorphBPE narrative at the cross-lingual level, although the two measure different things (post-hoc correlation across languages vs controlled training within a language).

Limitations of the cluster: positive evidence comes from models trained from scratch at 1B parameters or below, or from encoders; none tests morphology-constrained *extension* of a pretrained LLM vocabulary. AraBERT's Farasa pre-segmentation (part 1) and MorphBPE both lengthen sequences. No source found reports LLM-scale task gains from Arabic morphological alignment with numbers that I could verify.

Implication: a clitic-boundary constraint on new merged tokens is untested for retrofits, but prior evidence predicts fewer token savings and an uncertain quality benefit. It is an ablation, not a headline. It also drags in GPL data or non-commercial tools.

## 3. Vocabulary expansion, replacement, reuse, and continued merges

### 3.1 Continuing BPE on an existing tokenizer (closest to our "merge extension")

- **[Purason, Chizhov, Yamshchikov, Fishel, "Teaching Old Tokenizers New Words"](https://arxiv.org/abs/2512.03989)** (HTML including appendix; Findings of EACL 2026 per search listing). Method: "continued BPE training", i.e. re-run BPE merge learning on in-domain text *as tokenized by the existing tokenizer*, appending merges; for byte-level and SentencePiece BPE. Budgets 1k, 2k, 4k, 8k, 16k, 32k new tokens; Llama-3, Llama-2, Qwen-2.5, Mistral Nemo; 70 languages at 100M characters each, including Standard Arabic (`arb_Arab`) and Moroccan Arabic (`ary_Arab`). Embedding initialisation: mean of constituent sub-token embeddings (FVT). Versus the "naive" approach (train a separate tokenizer and append its unseen tokens): up to 9.6% better bytes-per-token on average; 0.0% unreachable added tokens versus 3.6-10.5%. The advantage is small for Arabic script on Llama-3 (about +0.7% group average; `arb` +0.6 to +1.3%, `ary` +0.4 to +0.9%) and larger on Qwen-2.5 (`arb` +1.5 to +3.8%). Continued pretraining of Llama-3.2 1B/3B on Estonian/English: 26% less training time, but no downstream difference between naive and continued extension, and both sit slightly below the unmodified tokenizer (3B: EN-ET COMET 0.822 vs 0.835; Belebele-ET 48.7 vs 52.9). Also leaf-based vocabulary pruning: up to 62.5% of Llama-3.1-8B's tokens removable without noticeable loss on Estonian/English. No inference latency. Stated limitations: bilingual settings only, BPE only, one language for downstream. Code: `github.com/taidopurason/tokenizer-extension` (URL from the paper via search summary; repository and licence **not opened**).
- **[Smith et al. (Liquid AI), "In-Place Tokenizer Expansion"](https://arxiv.org/abs/2607.15232)** (HTML). Keeps the existing merge table fixed, continues BPE on a multilingual corpus, 65,536 to 128,000 entries; every new token decomposes exactly into source tokens; mean initialisation with tied embeddings; Stage 1 trains only the new rows (600B tokens), Stage 2 full continued pretraining (400B tokens). Arabic is a language the source tokenizer already covered: 1.40x fewer tokens, per-character decode speedup 1.27-1.30x on three devices, Global-MMLU Arabic 51.4 to 53.2. Measured per-token decode slowdown from doubling the vocabulary: 7.4-9.4% (8B MoE, Q4 quantised, batch 1, on-device); 26% at 192K and 37% at 256K on a Snapdragon device; prefill roughly unchanged. A zero-shot swap costs 5.8 points on an 8-benchmark aggregate before training. Negative findings: training the *whole* embedding matrix in Stage 1 collapses generation (HumanEval+ 43.9 to 1.8) while multiple-choice scores hold; an English-heavy Stage 2 mixture does the same. Limitation: the minimum training budget was not determined.
- **[Herold et al. (eBay), "Vocabulary Customization"](https://arxiv.org/abs/2509.26124)** (HTML). Appends to the merge list only tokens that split into exactly two tokens under the current tokenizer, so no input can get longer. +30K tokens on Llama-3.1 8B, mean initialisation, 10,000 steps of full training (under 24 h on 480 H100s). Up to 20% shorter inputs; forward pass +1% slower; vLLM requests per second on one H100 29.19 to 35.23 (300-word requests) and 1.95 to 2.52 (3,000 words). The model emits the new tokenization in 95-98% of cases. English e-commerce only.
- **[Didenko 2026](https://arxiv.org/abs/2608.00582)** (abs only; TokShop at COLM 2026, non-archival): names the "merge ordering problem" of copying tokens from another tokenizer and proposes BPE-guided insertion at fixed vocabulary size with rows selected by script. Ukrainian token counts fall 33.5% and 36.6% on two models, English changes by at most 0.05%, 77-79% of rows keep their IDs. This is R-BPE-style script-based row reuse combined with reachable merges; no model training reported in the abstract.

### 3.2 Token-n-gram and multi-token units

- **[AdaptiVocab, Nakash et al.](https://arxiv.org/abs/2503.19693)** (HTML; COLM 2025 per search listing): replaces about 10,000 low-frequency tokens with n-grams (n up to 3) of existing tokens chosen by a frequency-times-length saving score, vocabulary size constant. Initialisation is exponentially weighted over constituents, favouring the last constituent for input embeddings and the first for output embeddings. Fine-tunes embeddings plus first and last layers (about four hours on one A6000). Over 25% fewer tokens on three English niche domains for two 7B models; quality collapses without fine-tuning and recovers to parity with it. No latency measurement.
- **[zip2zip, Geng et al.](https://arxiv.org/abs/2506.01084)** (HTML v2; ICML 2025 workshop per search listing): LZW over token IDs builds per-context "hypertokens" at inference; a hyper-encoder computes their input and output embeddings; LoRA training on about 0.1B tokens (about 10 H100-hours for a 4B model). 15-40% shorter sequences; measured prefill throughput +102.6% and decode +46.6% in the best H100 setting; byte-level perplexity rises modestly; GSM8K collapses (0.82 to 0.15). Phi-3 family only; no Arabic.
- **[Feher, Vulić, Minixhofer, "Retrofitting LLMs with Dynamic Tokenization"](https://arxiv.org/abs/2411.18553)** (HTML v3; ACL 2025 per search listing): batch-level BPE merges over the model's own subword tokens, with a ZeTT hypernetwork producing embeddings for merged tokens. XLM-R on XNLI: average -1.9 points at more than 20% shorter sequences; Arabic is among the worst (71.6 to 67.8). Mistral-7B: applied to **prefill and scoring only, input embeddings from the hypernetwork, output embeddings unchanged, no model training**, minimal degradation up to about 17% reduction. Efficiency is reported in FLOPs, not wall-clock. Requires a hypernetwork (about three days on a TPU v4-32 pod for a 7B model).
- Earlier: [Multi-Word Tokenization, EMNLP 2023 Industry](https://arxiv.org/abs/2402.09949) (abs only; encoders, no numbers in the abstract); [Generation with Dynamic Vocabulary, EMNLP 2024](https://arxiv.org/abs/2410.08481) (abs only; phrase units on the output side, MAUVE +25%, latency -20%); [LBPE](https://arxiv.org/abs/2411.05504) (abs only; changes encoding order, not the vocabulary; arXiv flags text overlap with another submission). "TokenAdapt/Supertokens" ([arXiv 2505.09738](https://arxiv.org/abs/2505.09738)) was **withdrawn by arXiv administrators** for not meeting quality standards and should not be cited as evidence.

### 3.3 Trimming, replacement, expansion at low data

- [Vocabulary trimming, Findings of EMNLP 2023](https://arxiv.org/abs/2305.15020) (abs only): about half the vocabulary of multilingual LMs can be removed per target language without loss.
- [Yamaguchi et al., Findings of EMNLP 2024](https://arxiv.org/abs/2402.10712) (HTML): part 1's open item is resolved. Targets are German, Japanese, **Arabic** and Swahili; BLOOM-1B/7B, TigerBot-7B, Mistral-7B; LoRA adaptation for up to four days. The "271.5%" and "331%" speedups are **ratios of prompt token counts**, and the authors list "token counts, not actual latency" as a limitation. One Arabic model is 7.63% slower on English-prompted NLI.
- [Yamaguchi et al., Computational Linguistics 52(1), 2026](https://aclanthology.org/2026.cl-1.9/) (HTML of arXiv v3): ten languages including Arabic, 30K sentences, Llama2/Llama3/Gemma2. Budgets of 50-5,000 new tokens; default 100. Speed is measured as generated tokens per second, up to 4.58x (Telugu). More than about 1K tokens stops helping speed and hurts generation. Mean and "Align" initialisation match or beat the source on generation, rarely on classification. English task drops average 5.3-18.7 points. Arabic held-out perplexity 8.3 (source) vs 9.4 (Mean) vs 9.3 (Align). This is the closest precedent for small budgets.
- [EEVE](https://arxiv.org/abs/2402.14714) (abs only; Korean, staged freezing, 2B tokens); [Csaki et al. 2023](https://arxiv.org/abs/2311.05741) (abs only; Hungarian, Thai); [ReTok](https://arxiv.org/abs/2410.04335) (abs only; replace tokenizer, train only input and output layers); [Kuwain 1.5B](https://arxiv.org/abs/2504.15120) (abs only; Arabic injected into a small English model, +8% average on Arabic benchmarks; 26K added tokens per a search snippet, **not verified**).

### 3.4 Input-only or asymmetric vocabularies

- Token Distillation (section 4) trains input embeddings only and states that tokens can be added to the input matrix alone, noting that some implementations assume otherwise.
- Feher et al. (above) do prefill-only dynamic tokens with the output vocabulary unchanged.
- [Kaplan et al., "From Tokens to Words", ICLR 2025](https://arxiv.org/abs/2410.05864) (HTML v1; venue per search listing): on Llama2-7B, adds about 4.3K multi-token words to the **input matrix only**, with vectors read from the model's own hidden state where the word is "detokenized" and passed through a linear map fitted on single-token words; no model fine-tuning. Next-token top-1 on the original vocabulary 56.7% vs 57.7% baseline. No token-reduction or latency numbers. Extended by [Mehta et al., "Defragmenting Language Models", COLM 2026](https://arxiv.org/abs/2604.16656) (HTML): interpretability-based candidate selection and initialisation for 14 languages (Persian yes, **Arabic no**), about 20 points better than mean/FOCUS initialisation for several non-Latin languages, up to 3x token-efficiency gains (Burmese); expands both input and output.
- [Pixel-level fallback, COLM 2025](https://arxiv.org/abs/2504.02122) (abs only): an input-side pixel encoder supplies embeddings for out-of-vocabulary text and reduces decoding latency through input compression.
- [Chung et al. 2020](https://arxiv.org/abs/2010.12821) (abs only) is the standard reference for decoupled input and output embeddings.

Unresolved: no paper found evaluates input-only merged tokens as a serving optimisation with measured time-to-first-token, cache behaviour and unchanged generation, and none on dialectal Arabic. That is a deployment and evaluation gap, not a method gap.

Implication: "merge extension with constituent-based initialisation" is published at least three times, twice with Arabic in scope and with 1k-32k budgets that bracket our 256-8,192. It must be presented as a replication. Our comparison set is: Purason (continued vs naive), Herold (two-token rule), AdaptiVocab (n-gram replacement), Yamaguchi 2026 (tiny budgets), AraToken and R-BPE.

## 4. Embedding initialisation for new tokens

| Method | Needs | Reported gap to the unmodified model | Source status |
|---|---|---|---|
| Mean of constituents (FVT) | nothing | Large before training. Biomedical tasks 60.8 vs 66.5; definition correctness 18.6 vs 95.8 (Token Distillation tables). Liquid's zero-shot swap: -5.8 on an 8-task aggregate. | HTML |
| Exponentially weighted constituents (AdaptiVocab) | nothing | Better than mean per its ablation; still unusable without fine-tuning (judge score about 1.5-1.9 vs about 3). | HTML |
| ZeTT hypernetwork ([NeurIPS 2024 per part 1](https://arxiv.org/abs/2405.07883)) | 200K hypernetwork steps per base model (one day TPU v3-8 for XLM-R; three days TPU v4-32 for Mistral-7B) | XLM-R XNLI 71.2 vs 72.6; Arabic 67.9 vs 68.9 with 22% shorter sequences. Mistral-7B natural-language average 73.0 vs 76.9 zero-shot, 74.9 after about 800M tokens. | HTML |
| OMP transplant ([Goddard and Fernandes Neto](https://arxiv.org/abs/2506.06607)) | a donor model sharing anchor tokens; no training | Claims best zero-shot preservation among mean, WECHSEL, FOCUS, ZeTT; mismatched number tokenization breaks maths. No numbers in the abstract. | Abs only |
| **Token Distillation** ([Dobler, Elliott, de Melo](https://arxiv.org/abs/2505.20133); ICLR 2026 per search listing) | 25-100 context snippets per token; only the new input vector is trained against the frozen model; 2,500 tokens in under 10 minutes on one GPU; about 3.2M tokens of text versus about 3.2B for ZeTT | Biomedical 64.6 vs 66.5 original (mean 60.8); French 72.9 vs 73.2. **Arabic, 1,000 AdaptiVocab tokens on Mistral-7B, 36% fewer tokens: 44.2 (distilled) vs 36.2 (mean) vs 47.4 (original); 47.5 vs 46.9 after 1,000 steps of training.** Fails on tied-embedding Llama-3.2-3B without an added next-token loss. | HTML incl. appendices |
| Interpretability-based (Kaplan; Mehta) | a linear/Procrustes map fitted on existing tokens | About 1 point top-1 loss (Kaplan); about +20 points over FVT/FOCUS on non-Latin languages (Mehta) | HTML |
| [OFA, Findings of NAACL 2024](https://arxiv.org/abs/2311.08849); [HyperOFA, ACL SRW 2025](https://arxiv.org/abs/2504.21018) | external aligned static vectors; a small hypernetwork | Faster convergence of continued pretraining; encoders | Abs only |
| [MATT](https://arxiv.org/abs/2510.21954) | attention-pattern distillation warm-up, "a few GPU hours" | No numbers in the abstract | Abs only |
| [Cross-tokenizer distillation (ALM), NeurIPS 2025](https://arxiv.org/abs/2503.20083) | self-distillation of the whole model across tokenizers | Tokenizer transfer including subword to byte level; no numbers in the abstract | Abs only |

Token Distillation is the paper to read in full. Its objective is an MSE between the frozen model's hidden states on the original sub-token sequence and on the sequence containing the new token, at positions that attend to the new token; this is "distilling the model's own behaviour on the constituents" in exactly the sense of our idea (f). Its stated limitations matter for us: it does not match the original tokenization zero-shot; it works less well for short, ambiguous sub-word pieces (which is what BPE super-tokens at small budgets often are, rather than whole words); output embeddings are outside the objective.

The task brief mentioned "AToken" and "Teaching a language model to speak the language of tools" as possible initialisation papers. A search found no embedding-initialisation paper named AToken; [arXiv 2506.23394](https://www.arxiv.org/abs/2506.23394) with the latter title is a Bulgarian function-calling fine-tuning paper per the search result (**not opened**, apparently unrelated).

Implication: initialisation is not a contribution (part 1 said this; it is now stronger). A fair experiment must include mean, AdaptiVocab-exponential and Token Distillation, and should report the pre-training gap separately from the post-training gap.

## 5. Tokenizer transfer and adaptation cost

- Embedding-only transfer: [Artetxe, Ruder, Yogatama, ACL 2020](https://aclanthology.org/2020.acl-main.421/) learn a new embedding layer for a frozen monolingual encoder and match mBERT on XNLI-type benchmarks and XQuAD. (The brief attributes MAD-X to this paper; MAD-X is a separate adapter framework by Pfeiffer et al. 2020, **not opened** here.) [de Vries and Nissim, Findings of ACL 2021](https://arxiv.org/abs/2012.05628) relearn only GPT-2's lexical embeddings for Italian and Dutch. [Marchisio et al., Findings of ACL 2023](https://arxiv.org/abs/2212.10503) cut the cost by 2.3x with a shallow mini-model. [Chen et al., NeurIPS 2023](https://arxiv.org/abs/2307.01163) show periodic embedding resets during pretraining make later relearning faster.
- Data needed to recover after a tokenizer change, as reported: under 1B tokens after a ZeTT initialisation (Mistral-7B); 2B tokens (EEVE); about 260M tokens for 1,000 Arabic tokens with a distilled initialisation (Token Distillation, embeddings plus first and last layers); 10,000 steps for +30K tokens (Herold); 600B + 400B tokens for +62K tokens with mean initialisation at production quality (Liquid); and [Dagan, Synnaeve, Rozière 2024](https://arxiv.org/abs/2402.01035) (HTML), who find for code models that switching tokenizer during fine-tuning is safe only beyond about 50B tokens, with a clear gap at 5B. These span three orders of magnitude and are not comparable: budgets, initialisers and quality bars differ. No paper found reports a dose-response curve of recovery against training tokens *per added token*.
- Forgetting: Yamaguchi 2026 reports English drops of 5.3-18.7 points after low-resource expansion; AraToken (part 1) loses 4 points on English MMLU/ARC; Liquid reports up to 9% per-character decode regression for English and code plus small maths dips; Jais 3 avoids the problem by not touching the tokenizer and replaying base-model data. Csaki et al. use data mixing against forgetting.

Unresolved: the cheapest reliable recipe for budgets of a few hundred to a few thousand tokens; whether embedding-only training suffices at that scale (Liquid's negative finding concerns training *old* rows, not new ones).

Implication: at 256-8,192 new tokens the relevant precedents (Yamaguchi 2026, Token Distillation) suggest tens to hundreds of millions of training tokens may suffice, but this is extrapolation. A dose-response curve is a legitimate, modest empirical contribution.

## 6. Byte-level, tokenizer-free and learned compression

- Architectures (all abs only unless noted): [CANINE, TACL 2022](https://arxiv.org/abs/2103.06874) (+2.8 F1 on TyDi QA over mBERT with 28% fewer parameters); [Charformer, ICLR 2022](https://arxiv.org/abs/2106.12672) (28-100% faster than byte and subword baselines); [MEGABYTE](https://arxiv.org/abs/2305.07185); [MambaByte, COLM 2024](https://arxiv.org/abs/2401.13660) (2.6x speedup via speculative decoding); [SpaceByte](https://arxiv.org/abs/2404.14408) (larger blocks at word boundaries; whitespace heuristic); [dynamic token pooling, ACL 2023](https://arxiv.org/abs/2211.09761); [BLT](https://arxiv.org/abs/2412.09871) (up to 8B parameters, 4T bytes); [H-Net](https://arxiv.org/abs/2507.07955) (learned chunking; advantage over BPE grows for Chinese, code and DNA).
- Non-Latin evidence: [MrT5](https://arxiv.org/abs/2410.20771) (HTML) trains and evaluates on 15 languages including Arabic. XNLI: 65.31% vs 64.72% (ByT5) with 55.6% shorter sequences and 45.1% lower runtime; TyDiQA-GoldP 77.73 vs 79.58 F1 at 47.5% shorter. Arabic-specific rows are in an appendix that was **not read**. H-Net's Chinese result is the only LLM-scale non-Latin evidence found; none for Arabic. UTF-8 encodes each Arabic letter in two bytes, so byte models start from a 2x length handicap on Arabic that learned pooling must recover.
- Soft and learned context compression (abs only): [gist tokens, NeurIPS 2023](https://arxiv.org/abs/2304.08467) (up to 26x prompt compression, 40% FLOPs reduction, but only 4.2% wall-time speedup); [ICAE, ICLR 2024](https://arxiv.org/abs/2307.06945) (4x, about 1% extra parameters); [500xCompressor](https://arxiv.org/abs/2408.03094) (6-480x, retaining 62-73% of capability). All English.
- Extractive prompt compression across languages: part 1's open item is resolved. [Lukauskas 2026](https://arxiv.org/abs/2608.26175) (HTML; single author) **includes MSA**. LLMLingua-2 normalised utility for Arabic vs English: 0.81/0.88 vs 0.88/0.95 at keep-rate 0.75; 0.52/0.69 vs 0.74/0.82 at 0.5; 0.16/0.29 vs 0.57/0.62 at 0.33 (GPT-5.4-mini / Claude Haiku 4.5 as readers). Raw accuracy with GPT-5.4-mini: 95.0% full context, 69.3% no context, 73.3% at keep-rate 0.33. The gap is attributed to English-only supervision; deterministic baselines show no comparable gap; translate-then-compress is competitive in three of five languages tested (Arabic not in that arm). Translated passages, short contexts, no multiplicity correction.

Limitations: every tokenizer-free result needs a new architecture and pretraining; soft compression needs a trained compressor and has been tested in English.

Implication: these are context, not baselines we can run within budget, except LLMLingua-2, which now has a quantified Arabic failure mode at aggressive rates. That strengthens part 1's point that near-lossless token reduction and lossy compression must be compared at matched quality.

## 7. Dialects, Arabizi, code-switching

**Arabizi to Arabic script.**

| System | Data | Result | Status |
|---|---|---|---|
| [Darwish 2013](https://arxiv.org/abs/1306.6755) | Arabizi mixed with English | detection 98.5%; conversion 88.7% word accuracy; about a third of errors are spelling or morphological variants of the reference | Abs only; no venue on arXiv |
| [3arrib, Al-Badrashiny et al., CoNLL 2014](https://aclanthology.org/W14-1604/) | Egyptian only, CODA target | 69.4% exact match on blind test (abstract); dev 77.5%, 79.1% with Alif/Ya normalisation; Egyptian words 84.6% vs 46.2% on embedded English words | PDF text extracted locally |
| [Shazal, Usman, Habash, WANLP 2020](https://aclanthology.org/2020.wanlp-1.15/) | joint detection and transliteration, code-mixed output | 80.6% word accuracy, 58.7 BLEU on blind test | Anthology abstract |
| [Nile-Chat](https://arxiv.org/abs/2507.04569) | Egyptian, both scripts; 255M Latin-script words produced by Claude transliteration | transliteration BLEU 51.5-57.8 for Nile-Chat models vs 2.1-4.1 for Qwen2.5-14B, Gemma-3-12B, ALLaM-7B and Llama-3.1-8B; test-set size not stated | HTML |
| [Jais 3](https://arxiv.org/abs/2611.10224) | synthetic Arabizi corpus of 25.1B tokens in four dialect groups; DarijaBench and EgyptianBench transliteration, 1,000 examples per direction, LLM-judge score | Jais-3-7B scores 93.5 on Darija transliteration; smaller models plateau near 79 | PDF text extracted locally; judge-based metric |
| [Mahdi 2025](https://arxiv.org/abs/2511.16683) | Tunisian, 100 samples per a search snippet | no numbers in the abstract | Abs only; single author |

Reading: published word-level accuracy for dedicated systems is roughly 70-89% under exact match against a single reference in an orthography that has no standard, on Egyptian data; general LLMs without dialect training were near-useless at transliteration in mid-2025, while dialect-trained 2025-2026 models are far better but are scored by BLEU or LLM judges, not exact match. No per-dialect error rates on a common test set were found. Any Arabizi canonicalisation step is therefore lossy with an error rate that must be measured by us.

**LLM understanding of Arabizi.** [Al Almaoui, Bouillon, Hengchen, MT Summit 2025](https://arxiv.org/abs/2502.20973) (HTML; venue per search listing): 671 WhatsApp segments from 31 speakers (Lebanese, Egyptian, Algerian), direct translation to MSA and English by seven LLMs without deromanisation. Average BLEU: Egyptian 9.6, Lebanese 7.5, Algerian 4.2; GPT-4o best (BLEU 14.3, COMET 0.758), Jais 30B worst (1.3). Translation into English scores higher than into MSA.

**Safety.** [Al Ghanim et al., EMNLP 2024](https://arxiv.org/abs/2406.18725) (abs only): Arabizi and transliterated Arabic prompts elicit unsafe content from GPT-4 and Claude 3 Sonnet that Arabic-script prompts do not. Script conversion changes refusal behaviour; an Arabizi canonicaliser must therefore be evaluated for safety effects in both directions.

**Token cost of Arabizi.** Only [Boisnard 2026](https://arxiv.org/abs/2602.18468) (part 1: tiny sample; the figures 1.62x MSA, 1.59x Arabic-script Darija and 1.86x Arabizi relative to English for GPT-4.1 come from a search snippet in this pass and are **not verified**). Nile-Chat and Jais 3 train heavily on Arabizi and report no token counts for it.

**Dialect LLM evaluation.** [DialectalArabicMMLU, LREC 2026](https://arxiv.org/abs/2510.27543) (abs only): 3K questions manually translated into Syrian, Egyptian, Emirati, Saudi and Moroccan (15K pairs; 22K with MSA and English), 19 open models of 1-13B. Already one of our corpora. [Palm](https://arxiv.org/abs/2503.00151) (abs only): instruction pairs for 22 countries and 20 topics; the size is not in the abstract. [AL-QASIDA](https://arxiv.org/abs/2412.04193) (abs only): nine LLMs, eight varieties; models understand dialect better than they produce it, and "no simple measurable properties of the input text strongly predict" dialect performance, which cautions against expecting token counts to explain quality. [Atlas-Chat](https://arxiv.org/abs/2409.17912) (abs only): Darija models at 2B/9B/27B, no tokenizer change mentioned. [NADI 2025](https://arxiv.org/abs/2509.02038) (search summary only, page **not opened**) and [Casablanca](https://arxiv.org/abs/2410.04527) (abs only; eight dialects with code-switching annotation) are **speech** resources and are not directly usable for text token-cost work, contrary to what the brief suggested.

**Code-switching.** [Lost in the Mix](https://arxiv.org/abs/2506.14012) (HTML): part 1's open item is resolved; Arabic is included. Embedding Arabic nouns in English lowers accuracy (Llama-3.1-8B 0.59 to 0.48; ALLaM-7B 0.58 to 0.55); embedding English in Arabic raises it (Mistral-7B 0.35 to 0.48). The code-switched text is LLM-generated and token counts are not analysed. [CodeMixBench, EMNLP 2025](https://arxiv.org/abs/2507.18791) (abs only): 18 languages, synthetic; a search snippet says MSA and Egyptian are included, **not verified**. No natural Arabic-English code-switched *text* benchmark for LLMs was found; ArzEn (part 1) is transcribed speech.

Implication: Arabizi and code-switching remain the thinnest area for token-cost evidence. The transliteration literature gives us baselines and a clear warning: the transform is lossy, dialect-dependent, reference-ambiguous and safety-relevant.

## 8. Sequence length, latency, memory and throughput

- Serving fundamentals (abs only): [Splitwise](https://arxiv.org/abs/2311.18677) characterises prompt computation as compute-intensive and token generation as memory-intensive with different latency and power profiles. [Sarathi-Serve](https://arxiv.org/abs/2403.02310) describes prefill as one parallel pass with high compute utilisation and decode as one token per step with low utilisation. [DistServe, OSDI 2024](https://arxiv.org/abs/2401.09670) frames service levels as time to first token (prefill) and time per output token (decode). [vLLM, SOSP 2023](https://arxiv.org/abs/2309.06180) shows key-value cache memory bounds the batch size and that gains grow with sequence length. Consequence for us: an input-side token reduction mainly lowers time to first token and cache memory (hence achievable batch size); an output-side reduction lowers the number of decode steps. Gist tokens are a cautionary example: 40% fewer FLOPs gave 4.2% wall-time gain.
- Measured effects of a vocabulary or tokenizer change (HTML):

| Source | Change | Measured |
|---|---|---|
| Herold et al. 2025 | +30K tokens, Llama-3.1 8B, vLLM, H100 | forward pass +1%; requests per second +20.7% (300 words), +29.2% (3,000 words) |
| Smith et al. 2026 | 65K to 128K, 8B MoE, on-device, batch 1 | decode per token -7.4 to -9.4%; prefill unchanged; Arabic per-character decode 1.27-1.30x (derived from the measured per-token cost and token counts) |
| Token Distillation, App. B.4 | 1,000 Arabic tokens, Mistral-7B, fineweb-2 `arb_Arab`, 8,192 documents | tokens -35%; compute -41.7% (H100) and -49.7% (B200); tokens per second +9.5% (H100, batch 1) and +24.6% (B200, batch 4) |
| zip2zip | LZW hypertokens, Phi-3.5-4B | prefill +102.6%, decode +46.6% tokens per second on H100 in the best setting; mixed, sometimes negative, on Apple M1 |
| Yamaguchi et al. 2026 | 50-5,000 tokens | generated tokens per second up to 4.58x; no gain beyond about 1K tokens |
| MrT5 | learned deletion | 44-45% runtime reduction at about 50-55% shorter sequences |
| Dagan et al. 2024 | vocabulary size sweep | normalised inference time vs vocabulary size (figure only); the time-optimal vocabulary grows with model size |

- Vocabulary size and quality (abs only): [Tao et al., NeurIPS 2024](https://arxiv.org/abs/2407.13623) argue that the compute-optimal vocabulary grows with model size (Llama2-70B "should" have had at least 216K entries).
- API pricing by language: nothing beyond Ahia et al. and Petrov et al. (part 1) and the token-count-derived estimates in Somide 2026. No study found reconciles a token-count estimate with an actual invoice for Arabic.

Unresolved: none of the measured studies reports energy, a prefill/decode split under concurrent load as a function of an Arabic token reduction, or a break-even volume at which adaptation cost is repaid. Liquid explicitly leaves the minimum training budget undetermined.

Implication: "nobody measures latency" (part 1, gap G4) is no longer true in general and is no longer true for Arabic: Token Distillation and Liquid both report Arabic numbers. What is still missing is narrower: energy, memory and batch-size effects, server-side concurrency, and amortised cost per task.

## 9. Verification status

| Citation | URL | What was verified |
|---|---|---|
| Purason et al. | https://arxiv.org/abs/2512.03989 | HTML v1 body and appendix via fetch tool; Arabic rows from Table 12; EACL Findings venue from search listing only; repository not opened |
| Smith et al. (Liquid) | https://arxiv.org/abs/2607.15232 | Abs page and HTML v1 (first 100K chars) |
| Herold et al. | https://arxiv.org/abs/2509.26124 | HTML v1 |
| Didenko | https://arxiv.org/abs/2608.00582 | Abs page only |
| AdaptiVocab | https://arxiv.org/abs/2503.19693 | Abs page and HTML v2 (first 100K chars); COLM 2025 from search listing |
| zip2zip | https://arxiv.org/abs/2506.01084 | HTML v2 (first 100K chars); v1 and v2 abstracts differ (20-60% vs 15-40%) |
| Feher et al. | https://arxiv.org/abs/2411.18553 | HTML v3; ACL 2025 from search listing; abstracts differ across versions |
| Token Distillation | https://arxiv.org/abs/2505.20133 | HTML v3 body and appendices; ICLR 2026 from search listing |
| Kaplan et al. | https://arxiv.org/abs/2410.05864 | HTML v1; ICLR 2025 from search listing |
| Mehta et al. | https://arxiv.org/abs/2604.16656 | Abs page and HTML v2 (first 100K chars); latency appendix not read |
| Parity-aware BPE | https://arxiv.org/abs/2508.04796 | HTML v2 (first 100K chars); ACL 2026 from search listing; model size unclear in the text |
| Arnett et al. 2025 (inequities) | https://arxiv.org/abs/2510.21909 | Abs page |
| Arnett and Bergen 2024 | https://arxiv.org/abs/2411.14198 | Abs page |
| Arnett, Hudspeth, O'Connor | https://arxiv.org/abs/2507.06378 | Abs page |
| Token Tax | https://arxiv.org/abs/2509.05486 | Abs page; Arabic not confirmed |
| Kanjirangat et al. | https://arxiv.org/abs/2509.20045 | Abs page; dataset list from search snippet |
| Somide | https://arxiv.org/abs/2606.24460 | Abs page; latency apparently derived |
| EfficientXLang | https://arxiv.org/abs/2507.00246 | Abs page and HTML; Arabic rows; duplicated table noted |
| Abagyan et al. | https://arxiv.org/abs/2506.10766 | Abs page |
| Jais 3 | https://arxiv.org/abs/2611.10224 | Abs page; PDF text extracted with pdftotext and searched; quoted sentences read |
| Abouzahir et al. | https://arxiv.org/abs/2602.05374 | Abs page; token numbers not verified |
| Kuwaiti tokenization study | https://doi.org/10.3390/bdcc10100356 | **Not verified** (HTTP 403); search snippet only |
| Farasa | https://aclanthology.org/N16-3003/ | Bibliographic data; licence not verified |
| MADAMIRA | https://aclanthology.org/L14-1479/ | Anthology abstract; licence label from Columbia listing, terms not read |
| CAMeL Tools packages | https://camel-tools.readthedocs.io/en/latest/reference/packages.html | Licence column read |
| MorphBPE | https://arxiv.org/abs/2502.00894 ; https://aclanthology.org/2026.findings-acl.2068/ | HTML v1; Anthology abstract of the published version |
| Fanar | https://arxiv.org/abs/2501.13944 | PDF sections 5.3-5.6 extracted and read |
| MYTE; SPLINTER; MorphPiece; Vemula et al. | https://arxiv.org/abs/2403.10691 ; https://arxiv.org/abs/2503.14433 ; https://arxiv.org/abs/2307.07262 ; https://arxiv.org/abs/2508.08424 | Abs pages |
| Multi-Word Tokenization; LBPE; Generation with Dynamic Vocabulary | https://arxiv.org/abs/2402.09949 ; https://arxiv.org/abs/2411.05504 ; https://arxiv.org/abs/2410.08481 | Abs pages |
| TokenAdapt/Supertokens | https://arxiv.org/abs/2505.09738 | Abs page; withdrawn by arXiv admin |
| Vocabulary trimming | https://arxiv.org/abs/2305.15020 | Abs page |
| Yamaguchi et al. 2024 | https://arxiv.org/abs/2402.10712 | HTML (first 100K chars); language list and speedup definition confirmed |
| Yamaguchi et al. 2026 | https://aclanthology.org/2026.cl-1.9/ | Anthology page; HTML of arXiv 2406.11477v3 (first 100K chars); Arabic speedup row not legible |
| EEVE; Csaki et al.; ReTok; Kuwain | https://arxiv.org/abs/2402.14714 ; https://arxiv.org/abs/2311.05741 ; https://arxiv.org/abs/2410.04335 ; https://arxiv.org/abs/2504.15120 | Abs pages |
| Pixel fallback; Chung et al. | https://arxiv.org/abs/2504.02122 ; https://arxiv.org/abs/2010.12821 | Abs pages |
| ZeTT | https://arxiv.org/abs/2405.07883 | HTML v2 (first 100K chars) |
| OMP; OFA; HyperOFA; MATT; ALM | https://arxiv.org/abs/2506.06607 ; https://arxiv.org/abs/2311.08849 ; https://arxiv.org/abs/2504.21018 ; https://arxiv.org/abs/2510.21954 ; https://arxiv.org/abs/2503.20083 | Abs pages |
| Artetxe et al. 2020 | https://aclanthology.org/2020.acl-main.421/ | Anthology abstract |
| de Vries and Nissim; Marchisio et al.; Chen et al. | https://arxiv.org/abs/2012.05628 ; https://arxiv.org/abs/2212.10503 ; https://arxiv.org/abs/2307.01163 | Abs pages |
| Dagan et al. | https://arxiv.org/abs/2402.01035 | Abs page and HTML; inference-time values are figure-only |
| MAD-X (Pfeiffer et al. 2020) | n/a | Not opened |
| CANINE; Charformer; MEGABYTE; MambaByte; SpaceByte; dynamic pooling; BLT; H-Net | https://arxiv.org/abs/2103.06874 ; https://arxiv.org/abs/2106.12672 ; https://arxiv.org/abs/2305.07185 ; https://arxiv.org/abs/2401.13660 ; https://arxiv.org/abs/2404.14408 ; https://arxiv.org/abs/2211.09761 ; https://arxiv.org/abs/2412.09871 ; https://arxiv.org/abs/2507.07955 | Abs pages |
| MrT5 | https://arxiv.org/abs/2410.20771 | HTML v3 (first 100K chars); per-language appendix not read |
| Gist; ICAE; 500xCompressor | https://arxiv.org/abs/2304.08467 ; https://arxiv.org/abs/2307.06945 ; https://arxiv.org/abs/2408.03094 | Abs pages |
| Lukauskas 2026 | https://arxiv.org/abs/2608.26175 | HTML; Arabic rows read |
| Darwish 2013 | https://arxiv.org/abs/1306.6755 | Abs page |
| 3arrib | https://aclanthology.org/W14-1604/ | Anthology page; PDF text extracted and read |
| Shazal et al. 2020 | https://aclanthology.org/2020.wanlp-1.15/ | Anthology abstract |
| Nile-Chat | https://arxiv.org/abs/2507.04569 | Abs page and HTML |
| Mahdi 2025 | https://arxiv.org/abs/2511.16683 | Abs page (HTML 404) |
| Al Almaoui et al. | https://arxiv.org/abs/2502.20973 | HTML v1; MT Summit venue from search listing |
| Al Ghanim et al. | https://arxiv.org/abs/2406.18725 | Abs page |
| Boisnard 2026 | https://arxiv.org/abs/2602.18468 | Not re-opened; ratios from search snippet, not verified |
| DialectalArabicMMLU; Palm; AL-QASIDA; Atlas-Chat; Casablanca | https://arxiv.org/abs/2510.27543 ; https://arxiv.org/abs/2503.00151 ; https://arxiv.org/abs/2412.04193 ; https://arxiv.org/abs/2409.17912 ; https://arxiv.org/abs/2410.04527 | Abs pages |
| NADI 2025 | https://arxiv.org/abs/2509.02038 | Search summary only; page not opened |
| Lost in the Mix | https://arxiv.org/abs/2506.14012 | HTML v1; Arabic confirmed; deltas computed from its tables by the fetch tool |
| CodeMixBench | https://arxiv.org/abs/2507.18791 | Abs page; Arabic not confirmed |
| Splitwise; Sarathi-Serve; DistServe; vLLM | https://arxiv.org/abs/2311.18677 ; https://arxiv.org/abs/2403.02310 ; https://arxiv.org/abs/2401.09670 ; https://arxiv.org/abs/2309.06180 | Abs pages |
| Tao et al. 2024 | https://arxiv.org/abs/2407.13623 | Abs page |
| CANDLE (used in the novelty matrix) | https://arxiv.org/abs/2606.24758 | HTML v2 |
| "AToken" | n/a | Not found |
| "Teaching a Language Model to Speak the Language of Tools" | https://www.arxiv.org/abs/2506.23394 | Search result only; appears unrelated |

Items from part 1's "could not verify" list that are now resolved: Yamaguchi 2024 language list (Arabic included; speedups are token-count ratios); Lukauskas 2026 Arabic coverage (yes); "Lost in the Mix" Arabic coverage (yes); Fanar tokenizer (MorphBPE, 76,800 entries). Still open: Farasa licence, ALLaM fertility numbers, Habash 2010.
