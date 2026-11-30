# Data acquisition: naturally authored text for tokenizer fitting and evaluation

Checked on 2026-11-30 from this machine, without a Hugging Face token. This document extends
an earlier internal source survey (2026-11-29, not included in this repository). Facts already verified there are cited as
"notes" and were not re-checked unless the row says so.

Two uses are kept apart throughout:

- **USE-T**: fitting tokenizers / vocabularies. This is training-type use, so it needs a licence
  that allows it, and volume (target 5 to 50 MB of raw text per variety).
- **USE-E**: evaluation, a few thousand sentences per condition.

A source assigned to one use is not reused for the other unless the split is by whole document
and recorded in the manifest. FLORES-200 and `MBZUAI/Dialectal-Arabic-MMLU` (see notes) are
translated evaluation sets and are **never** USE-T material.

"Natively authored" here means written (or spoken and then manually transcribed) by speakers for
their own purposes. Human translations, LLM output, machine translation, rule-based
transliteration and ASR output do not count.

I am not a lawyer. The licence columns report what the original authors state; whether a corpus
author can license text written by third parties (tweets, forum posts, lyrics) is flagged, not
resolved.

## How to read "verified how"

- **API**: `https://huggingface.co/api/datasets/<id>` (`gated`, `sha`, `cardData.license`) and
  `/tree/<sha>?recursive=true` for file sizes in bytes.
- **card**: the repo `README.md` at that sha, read.
- **viewer**: `datasets-server.huggingface.co` (`/rows`, `/first-rows`, `/size`, `/statistics`).
- **GitHub**: `gh api repos/<owner>/<repo>` (licence, tree, README, LICENSE, releases).
- **range**: a byte-range request for the start or middle of a file, or the central directory of
  a remote zip. No whole dataset was downloaded.
- **page**: the authors' own web page fetched and read.
- **paper**: the paper PDF or HTML fetched and the relevant passage read.
- **search**: a web search summary only. Treat as weak.
- **not verified**: I could not open a primary source for that fact.

---

## 1. USE-T candidates (tokenizer / vocabulary fitting)

| Variety | Dataset id / URL | Licence (original authors) | Gated? | Commit sha | Files and sizes | Natively authored? Evidence | Register | Dialect labelling | Caveats | Verified how | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MSA | `wikimedia/wikipedia`, config `20231101.ar` | CC BY-SA 3.0 + GFDL (card "Licensing Information"; Wikimedia is the publisher) | No | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | 7 parquet shards, 1,323,304,271 B total; smallest `20231101.ar/train-00004-of-00007.parquet` 65,094,867 B; 1,219,201 articles | Mostly yes: volunteer-written. Not all: Arabic Wikipedia has bot-created articles (the same research group publishes `SaiedAlshahrani/Arabic_Wikipedia_20230101_bots` and `_nobots` splits), and some articles are translated from English. Share not measured here. | Encyclopaedic | Wiki edition | Share-alike. Filter stubs and near-duplicate templated articles before fitting. | API, card, tree, viewer `/size` | **USE** |
| MSA | `SaiedAlshahrani/Arabic_Wikipedia_20230101_nobots` | MIT (uploader). This relabels CC BY-SA Wikipedia text; the MIT claim is **not backed by Wikimedia** | No | `836819c00aad6fe4c60a0779131335201bd1526b` | 6 parquet, 1,083,810,835 B; 846,832 rows | Bot-created articles removed (card) | Encyclopaedic | Wiki edition | Text is pre-processed (punctuation and digits stripped, sampled rows show broken words), so token statistics would be distorted. Use it as a reference for which articles are bot-made, not as fitting text. | API, card, viewer | FALLBACK (filter reference only) |
| MSA | Common Voice sentence text, `common-voice/common-voice` (GitHub), `server/data/ar/sentence-collector.txt` | CC0 for sentence text (repo README, "Licensing and content source"); repo code MPL-2.0 | No | `36b0858dcd53c51a61d7dff534b1b40927f3a1ea` | 3,885,343 B | Partly. User-submitted sentences; sampled lines are short, crafted, Tatoeba-style ("كانت ليلى ..." series) and some read like translated dialogue. | Short isolated sentences | none (all MSA) | Under 5 MB; not natural running text. | GitHub, range (two slices) | FALLBACK (small CC0 supplement) |
| MSA | `HuggingFaceFW/fineweb-2`, `arb_Arab` | ODC-By 1.0 for the compilation, plus CommonCrawl Terms of Use (card). Page authors did not license their text. | No | `af9c13333eb981300149d5ca60a8e9d659b276b9` | 25 parquet, 105,963,830,058 B | Yes (web pages), unfiltered for MT or generated content | Mixed web | Automatic language ID | Far over size target; stream only. Copyright of pages uncleared. | API, tree, card | FALLBACK |
| MSA | `Helsinki-NLP/un_pc`, `Helsinki-NLP/open_subtitles` | `other` / `unknown` (repo tags) | No | `99a0348ce711ec6b30d5f18d70c0d30c971011c7` / `6a1ddce6f2173f08c7d316736086d411fb155e65` | not listed | **No**: both are parallel translation corpora (cards define only `translation` pairs). Which side is the original was not verified. | Official documents / subtitles | n/a | Translated text; licence unclear | API, card | **REJECT** |
| MSA | `pain/MASC` transcripts | CC BY 4.0 (tag; uploader. IEEE Dataport original record not opened) | No | `99bfbcb394b70e43d6f4ff21a9f61496808b3574` | `transcript/train/train.csv` 137,182,699 B; `dev.csv` 3,091,793 B; `test.csv` 2,882,079 B (audio 87 GB, not needed) | Speech from 700+ YouTube channels (card). Whether transcripts are manual or channel captions: not verified. | Broadcast / spoken, multi-dialect | not verified | YouTube creators did not license their speech; card is a copy of the Common Voice template. | API, tree, card | FALLBACK |
| Egyptian | `wikimedia/wikipedia`, config `20231101.arz` | CC BY-SA 3.0 + GFDL | No | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.arz/train-00000-of-00003.parquet` 115,073,430 B; `-00001-` 99,044,779 B; `-00002-` 103,113,376 B; 1,620,194 articles | **Only partly.** 20 sampled rows at five offsets were almost all template stubs (galaxies, mountains, Moroccan villages, one-line biographies of 170 to 400 characters). English Wikipedia's article on the edition cites a study finding "a substantial proportion" of biographies and geography entries template-generated. | Encyclopaedic | Wiki edition | Must be filtered (next row). Unfiltered, the vocabulary would be fitted to a few sentence templates. | API, tree, viewer `/rows` and `/size`, Wikipedia API extract | **USE, only with the filter below** |
| Egyptian (filter labels) | `SaiedAlshahrani/Detect-Egyptian-Wikipedia-Articles` | MIT (dataset authors, for their labels and metadata; the page text itself stays CC BY-SA) | No | `9ebcd5c6cfa121145de68208a5fa198882f60112` | 7 parquet, 219,045,163 B; 755,665 rows; columns `page_title, creator_name, total_edits, total_editors, top_editors, bots_editors_percentage, total_chars, page_text, label` | Labels `Human-generated` 345,230 vs `Template-translated` 410,435 (54%). `balanced` and `unbalanced` configs are heuristic plus manual; `uncategorized` (569K) is XGBoost-predicted. | n/a | n/a | Built on the 2024-01-01 dump, so join on `page_title`; its own `page_text` is pre-processed and should not be the fitting text. Volume of the human-labelled subset in bytes not measured. | API, card, viewer `/statistics` (label counts summed over six splits) | **USE** (as filter) |
| Egyptian | `HuggingFaceFW/fineweb-2`, `arz_Arab` | ODC-By 1.0 + CommonCrawl ToU | No | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `data/arz_Arab/train/000_00000.parquet` 1,140,450,231 B, 853,290 docs; `test/` 7,578,704 B, 5,736 docs | Yes (web). 8 sampled docs: lyrics sites, forum posts, a colloquial tech blog, but also MSA sports news and one adult-video index page. | Mixed web | GlotLID automatic; `language_score` 0.39 to 0.98 in the sample | Noisy label, MSA contamination, unsafe content, uncleared page copyright. Needs `language_score` and content filtering. | API, tree, viewer | FALLBACK |
| Egyptian | `HeshamHaroon/ArzEn-MultiGenre` | CC BY 4.0, backed by the author's Mendeley record `6k97jty9xg` (now v5; HF copy is v3) | No | `fe839175aec5e99d301c4528441cc9dfb84af367` | `dataset.csv` 2,342,151 B (both languages) | Yes: Egyptian is the source side ("Egyptian Arabic song lyrics, novels, and subtitles, with English translations") | Lyrics, novels, TV subtitles | none (all Egyptian) | Too small for USE-T; underlying works are third-party copyright. Reserved for USE-E. | API, card, Mendeley public API, viewer | Reserved for USE-E |
| Egyptian | `Mo-Abdalkader/Egyptian-Arabic-English-Parallel-Corpus`, `Marwan101/modern-egyptian-arabic-corpora-50k` | CC BY 4.0 / MIT (uploaders) | No | `0c820cb7f2c1f418177cb757156f8a6e1c2648b5` / `833145ea14322d5f6b044e9d77be94a3ba15b963` | 160 MB / 67 MB | **No evidence of natural origin.** 1,800 topic files with uniform, polished sentences and DPO pairs (first set); anchor/positive/negative triplets with no card (second). Both look machine-generated; neither card says so. | n/a | n/a | Probable synthetic text | API, card, viewer | **REJECT** |
| Levantine (Syrian, Lebanese, Jordanian, Palestinian) | Shami corpus, `github.com/GU-CLASP/shami-corpus` | Apache-2.0 (repo `LICENSE`, original authors) | No | `897e088f3352bcf964d98ebc650a5a192fe2d1a5` | `Data/syrian.txt` 4,714,835 B; `Data/Palestinian.txt` 1,684,834 B; `Data/jordinian.txt` 1,100,656 B; `Data/Lebanees.txt` 993,592 B; total 8,493,917 B. Paper Table 2: Syrian 48,159 sentences, total 117,805. | Yes. Paper sec. 3.1: tweets and replies of public Levantine figures and geo-located tweets (Tweepy), plus manually collected "online dialectal blogs for public figures" and "discussions and stories from forums". Two 150 KB slices of `syrian.txt` are forum-novel narration and dialogue with character names; no handles, URLs, hashtags or Latin words in either slice. | Informal: forum fiction, blogs, tweets | One file per country; cleaned manually by the authors to remove MSA and non-Levantine text (paper sec. 3) | Syrian alone is just under 5 MB. The Apache licence is the collectors'; tweet and forum authors did not license their text. Pre-processed (elongation reduced). Repo README describes only the tweet collector. | GitHub, range (two slices), paper (PDF text) | **USE** |
| Levantine | `HuggingFaceFW/fineweb-2`, `apc_Arab` | ODC-By 1.0 + CommonCrawl ToU | No | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `data/apc_Arab/train/000_00000.parquet` 65,179,126 B, 69,740 docs; `test/` 915,961 B, 697 docs | Yes (web). 8 sampled docs: five lyrics pages (one Emirati, mislabelled), one colloquial TripAdvisor review, one MSA news item. | Mostly song lyrics | GlotLID automatic | Lyrics-heavy (third-party copyright), label errors. | API, tree, viewer | FALLBACK |
| Syrian | `RanaGaber/Syrian_Rewayat`, `RanaGaber/Unfiltered_Syrian_Rewayat` | **None stated**, no card | No | `a8892ff6b45a31748e8cdea388bf20243ab378e2` / `100c3f7f229e9da081a932984cd10f489af7b197` | 84,727,150 B (10,566 rows) / 28,834,214 B (10,601 rows, 57.6 MB text) | Looks natural: Syrian web-novel chapters (sampled rows) | Amateur fiction | none | No licence, no provenance, novels are their authors' copyright | API, viewer | **REJECT** (largest Syrian text seen; ask the uploader about source and rights) |
| Gulf (Emirati, Kuwaiti, Qatari, Bahraini, Saudi, Omani) | Gumar n-grams, `github.com/CAMeL-Lab/Gumar-Ngrams`, release `v1.0` | **CC BY 3.0 Unported** (README "License", original authors, NYU Abu Dhabi) | No | `778f63b0de7b8d60b57b1d89f5b79e38b225e42b` | Release assets: `KW.tar.xz` 111,364,732 B; `AE.tar.xz` 209,876,368 B; `QA.tar.xz` 19,876,232 B; `BA.tar.xz` 8,720,652 B; `OM.tar.xz` 25,576,228 B; `SA.tar.xz` 1,121,142,716 B; `ALL.tar.xz` 1,774,233,568 B. Each holds `1-grams_<TAG>.tsv` to `5-grams_<TAG>.tsv` (`ngram TAB frequency TAB documents`). | Yes: 100M+ words of Gulf internet forum novels (README; per-document author, title, dialect and source link in `Gumar_Info.tsv`). | Long-form conversational fiction | Per-document tag assigned by the corpus authors: SA 770 docs, AE 115, KW 87, OM 14, QA 10, BA 8, plus MSA and other tags | **Counts, not running text.** The 1-gram table is a word-frequency list, which is what BPE / WordPiece / Unigram trainers consume after whitespace pre-tokenisation, so it is sufficient for vocabulary fitting but not for USE-E. Punctuation was separated; anything crossing a whitespace boundary is lost. Saudi-dominated unless tags are balanced. Archives bundle all five orders. | GitHub (README, release asset list), HEAD on four assets (200) | **USE** |
| Gulf | Gumar full text, `camel.abudhabi.nyu.edu/gumar` | Not distributable: "Due to copyright restrictions, we are only legally allowed to share the n-grams representation of the Gumar corpus" | n/a | n/a | n/a | Yes | Forum novels | n/a | Raw text unavailable | page (download page) | **REJECT** (use the n-grams) |
| Gulf / Saudi | `HuggingFaceFW/fineweb-2`, `ars_Arab` | ODC-By 1.0 + CommonCrawl ToU | No | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `data/ars_Arab/train/000_00000.parquet` 815,493,355 B, 298,167 docs (5.9 GB of text in memory); `test/` 7,438,196 B, 2,774 docs | Yes. 20 sampled docs are Saudi and Gulf forum threads, forum novels, classifieds (one Kuwaiti), personal blogs; a few MSA or Levantine pages. | Forums, blogs | GlotLID automatic, config named Najdi; the content is broader Saudi/Gulf | Label is automatic and not per country; no Emirati/Qatari/Bahraini separation; page copyright uncleared; stream, do not download whole. No `afb_Arab` config exists. | API, tree, viewer (`/size`, 20 rows at four offsets) | FALLBACK (the only running Gulf text at volume) |
| Gulf | `AhmedSSabir/Gulf-Arabic-Tweets-2018-2020` | CC BY 4.0 (uploader; not backed by tweet authors) | No | notes | 26.8 MB | Tweets, much MSA (notes) | Tweets | none | See notes | notes | REJECT |
| Gulf (Saudi) | SADA, e.g. `MohamedRashad/SADA22` | CC BY-NC-SA 4.0 (mirror card; SDAIA original not opened) | No | `094fe2c0fe4b549a4f34349e6e0622e7c7273c2d` | audio-heavy | Yes: Saudi Broadcasting Authority TV content, manually transcribed (card) | Broadcast speech | Najdi / Hijazi / Khaliji per card | Non-commercial; third-party mirror | API, card | REJECT for USE-T (NC) |
| Maghrebi (Moroccan) | `wikimedia/wikipedia`, config `20231101.ary` | CC BY-SA 3.0 + GFDL | No | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.ary/train-00000-of-00001.parquet` 4,672,257 B; 8,087 articles; 14,963,368 B of text in memory | Mostly. 12 sampled rows: 6 real articles (people, places, history), 2 commune pages built on a census template, 4 identical decade stubs. The same study covers template generation in this edition. | Encyclopaedic Darija | Wiki edition | Filter stubs (length and exact-template duplicates). Share-alike. Moroccan only. | API, tree, viewer | **USE** |
| Maghrebi (Moroccan) | `SaiedAlshahrani/Moroccan_Arabic_Wikipedia_20230101_nobots` | MIT (uploader; relabel of CC BY-SA text) | No | `46faabf9b87fbf195a5dd1786000dc6f97daab89` | 2,883,783 B; 4,675 rows | Bot-created articles removed (card) | Encyclopaedic | Wiki edition | Pre-processed text; under 5 MB | API, card, viewer | FALLBACK (filter reference) |
| Maghrebi (Tunisian) | `linagora/Tunisian_Derja_Dataset` | CC BY-SA 4.0 (aggregator). Sub-sources include MADAR (no redistribution, see notes), QADI tweets and other third-party sets, so the claim is **not backed by the original authors** for every subset | No | `a6defa513c5a33d68be82a7baf6da4edd43866a5` | 17 files, 331,596,161 B; 2,226,151 rows | Mixed: social media, blogs, plus a 1.2M-line subset from `khaled123/Tunisian_Dialectic_English_Derja` of unknown origin and a MADAR (translated) subset | Mixed | Subset name | Pick subsets individually; exclude MADAR | API, card, viewer | FALLBACK |
| Maghrebi (Algerian) | `algerian-nlp/algerian-darja-corpus` | CC BY 4.0 (curator; "inherited from the source transcripts", not backed by the podcast owners) | No | `a572c1f2ac1135f28c6ea7144ef2513badc57927` | `algerian_darja_corpus.jsonl` 332,569,661 B; 11,151 documents | Speech is natural, but the text is **machine-transcribed** (card: "transcribed with Google Gemini speech-to-text") | Podcast conversation, heavy French/English switching | none | ASR output is model-generated text; orthography reflects the model | API, card, viewer | **REJECT** |
| Maghrebi (Algerian) | `touati-kamel/Algerian-Youtube-Comments` | MIT (uploader; not backed by commenters or YouTube terms) | No | `485112b274f1390a244abd6c87400271ed9da837` | 999 files, 63,532,953 B; 832,140 rows | Yes: YouTube comments, Arabic script and Arabizi | Comments | none | Comment IDs included (personal data); repo changes daily | API, card, viewer | REJECT (FALLBACK for analysis-only Algerian Arabizi) |
| Maghrebi | `HuggingFaceFW/fineweb-2`, `ary_Arab` | ODC-By 1.0 + CommonCrawl ToU | No | `af9c13333eb981300149d5ca60a8e9d659b276b9` | 2,868,739,922 B | 8 sampled docs are MSA news from Moroccan sites, one Sudanese page | News | GlotLID automatic | Label is wrong for dialect purposes | API, tree, viewer | **REJECT** |
| Maghrebi | `MBZUAI-Paris/Darija-SFT-Mixture` | ODC-By; card says some subsets are non-commercial | No | `c983523d0e494e8b9087ee1c24a703ce63364270` | 441,593,061 B | **No**: card lists translation by Claude 3.5 Sonnet, synthetic instructions, MADAR, FLORES+ | Instructions | n/a | Machine-translated and synthetic | API, card | **REJECT** |
| English | `wikimedia/wikipedia`, config `20231101.en` | CC BY-SA 3.0 + GFDL | No | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | 41 shards, 11,630,929,031 B; smallest `20231101.en/train-00028-of-00041.parquet` 188,376,392 B | Yes (volunteer-written; some bot-assisted stubs) | Encyclopaedic | Wiki edition | Same register as the MSA/arz/ary sources, which keeps the comparison fair | API, tree | **USE** |
| English | Common Voice `server/data/en/sentence-collector.txt` | CC0 (sentence text) | No | `36b0858dcd53c51a61d7dff534b1b40927f3a1ea` | 2,803,252 B | Partly (user-submitted and Wikipedia-extracted sentences) | Short sentences | n/a | Small | GitHub | FALLBACK |

---

## 2. USE-E candidates (evaluation)

| Variety / condition | Dataset id / URL | Licence (original authors) | Gated? | Commit sha | Files and sizes | Natively authored? Evidence | Register | Dialect labelling | Caveats | Verified how | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MSA | `wikimedia/wikipedia` `20231101.ar`, a shard disjoint from USE-T | CC BY-SA 3.0 + GFDL | No | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.ar/train-00003-of-00007.parquet` 130,751,823 B (read only the first row groups) | Mostly (see USE-T row) | Encyclopaedic | Wiki edition | Sample whole articles; drop stubs | API, tree | **USE** |
| MSA | Common Voice `server/data/ar/sentence-collector.txt` | CC0 | No | `36b0858dcd53c51a61d7dff534b1b40927f3a1ea` | 3,885,343 B | Partly (crafted, some translation-like) | Short conversational sentences | none | Useful as a second register | GitHub, range | FALLBACK |
| MSA | UD_Arabic-PADT (GitHub) | CC BY-NC-SA 3.0 (README) | No | not recorded | 7,664 sentences | Yes (newswire) | News | n/a | Non-commercial | GitHub README | FALLBACK |
| MSA | UD_Arabic-PUD / UD_Arabic-NYUAD | CC BY-SA / CC BY-SA 4.0 | No | not recorded | 1,000 / 19,738 sentences | PUD: **translated** (README: sentences "were translated to other languages via English"). NYUAD: "Includes text: no" | News | n/a | Translated / no text | GitHub README | **REJECT** |
| MSA | Tatoeba `ara` | CC BY 2.0 FR (downloads page; part also CC0) | No | n/a (weekly export) | `per_language/ara/ara_sentences.tsv.bz2` 772,945 B; 69,046 sentences | Mixed: Tatoeba is built around translating sentences; original vs translated is not marked in this export | Short sentences | Contributor's tag | Translation status unknown per sentence | page (stats, downloads), HEAD | FALLBACK |
| Syrian / Levantine | Shami `Data/syrian.txt`, held-out lines | Apache-2.0 (repo) | No | `897e088f3352bcf964d98ebc650a5a192fe2d1a5` | 4,714,835 B | Yes (see USE-T) | Forum fiction, blogs, tweets | Per-country file | Hold out a fixed block of lines **before** fitting (section 3) | as USE-T | **USE** |
| Syrian | Nabra (SinaLab, Birzeit), `sina.birzeit.edu/currasat` | Portal "About" page: "Download Nabra corpus (CC BY 4.0 License)". **Conflict:** the portal "Download" page says all data is "fully copyrighted to Birzeit University" and for "personal use only". | Google Form request | n/a | about 60K tokens, 10 Syrian sub-dialects | Yes: "social media posts, scripts of movies and series, lyrics of songs and local proverbs" | Mixed informal | Corpus authors, per sub-dialect | Not downloadable without the form; get the licence in writing with the files | page (about and download pages) | FALLBACK (best independent Syrian test set once obtained) |
| Levantine (Palestinian, Lebanese) | Curras v2, Baladi (same portal) | Same pages: "CC BY 4.0 License" on About, restrictive note on Download | Google Form | n/a | about 56K and 9.6K tokens | Yes (Facebook, Twitter, TV scripts, blogs, poems) | Informal | Corpus authors | Same conflict | page | FALLBACK |
| Levantine | `QCRI/arabic_pos_dialect`, config `lev` | Apache-2.0 (QCRI) | No | `897e2cecae33a242f5003922d3f1564f0c55c3dd` | `lev/train-00000-of-00001.parquet` 97,055 B; 350 tweets | Yes (tweets, see notes) | Tweets | Region label by QCRI | 350 items; pre-tokenised into word lists; tweets | notes, tree | FALLBACK |
| Levantine | `arbml/SADID` | none (mirror) | No | `8ee6710098eabd3e7746393c1029f4c4457d0759` | 958,415 B; 5,991 rows | **No**: English subtitle lines translated into Egyptian and Levantine (sampled rows) | Subtitles | column | Translated; no licence | API, viewer | **REJECT** |
| Levantine | Tatoeba `apc`, `ajp` | CC BY 2.0 FR | No | n/a | 160 and 274 sentences (2,567 B and 3,547 B) | Unknown per sentence | Short sentences | Contributor's tag | Far too small | page, HEAD | REJECT (size) |
| Egyptian | `HeshamHaroon/ArzEn-MultiGenre`, column `EGY` | CC BY 4.0 (author's Mendeley record) | No | `fe839175aec5e99d301c4528441cc9dfb84af367` | `dataset.csv` 2,342,151 B; 26,047 rows (card: 25,557 pairs: subtitles 17,265, novels 5,226, songs 3,066) | Yes: Egyptian originals, English is the translation | Dialogue, fiction, lyrics | none (all Egyptian) | Underlying works are third-party copyright: report statistics, do not re-host. The `ENG` column is a translation and is not a natural English sample. | API, card, Mendeley API, viewer | **USE** |
| Egyptian | `QCRI/arabic_pos_dialect`, config `egy` | Apache-2.0 | No | `897e2cecae33a242f5003922d3f1564f0c55c3dd` | `egy/train-00000-of-00001.parquet` 89,684 B; 350 tweets | Yes | Tweets | Region label | Small | notes, tree | FALLBACK |
| Egyptian | Tatoeba `arz` | CC BY 2.0 FR | No | n/a | 1,605 sentences, 19,451 B | Unknown per sentence | Short sentences | Contributor's tag | Small | page, HEAD | FALLBACK |
| Gulf (Saudi / mixed Gulf) | `HuggingFaceFW/fineweb-2`, `ars_Arab`, split `test` | ODC-By 1.0 + CommonCrawl ToU | No | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `data/ars_Arab/test/000_00000.parquet` 7,438,196 B; 2,774 docs | Yes (forums, blogs) | Informal web | GlotLID automatic | A native Gulf speaker must screen the sample (dialect and MSA); never label it Emirati/Kuwaiti/Qatari/Bahraini | API, tree, viewer | **USE** (after screening) |
| Gulf | `QCRI/arabic_pos_dialect`, config `glf` | Apache-2.0 | No | `897e2cecae33a242f5003922d3f1564f0c55c3dd` | `glf/train-00000-of-00001.parquet` 89,178 B; 350 tweets | Yes | Tweets | Region label by QCRI | Small; human-labelled anchor for the row above | notes, tree | **USE** (anchor) |
| Gulf (Emirati) | `eabayed/EmiratiDialictShowsAudioTranscription` | AFL-3.0 (uploader; not backed by the broadcasters) | No | `2392b20943d927b51ca9d9f7a0a6bc1824437be3` | `transcriptions.tsv` 110,587 B; 467 segments | Yes: transcripts of Emirati TV shows, podcasts, YouTube (card) | Broadcast speech | Uploader; card warns of other dialects | Small; rights of the shows uncleared; first rows are song lyrics | API, card, range | FALLBACK |
| Gulf (Emirati) | Mixat, Arabic-only utterances (see code-switching row) | CC BY-NC-SA 4.0 | No | see below | see below | Yes | Podcast speech | Emirati (authors) | Non-commercial | see below | FALLBACK |
| Gulf | Tatoeba `afb` | CC BY 2.0 FR | No | n/a | 126 sentences | Unknown | Short | Contributor | Too small | page | REJECT (size) |
| Maghrebi (Moroccan) | `wikimedia/wikipedia` `20231101.ary`, held-out articles | CC BY-SA 3.0 + GFDL | No | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | same single file as USE-T; split by article id | Mostly (see USE-T) | Encyclopaedic | Wiki edition | Same file as USE-T, so the article-level split must be fixed first | as USE-T | **USE** |
| Maghrebi | `QCRI/arabic_pos_dialect`, config `mgr` | Apache-2.0 | No | `897e2cecae33a242f5003922d3f1564f0c55c3dd` | `mgr/train-00000-of-00001.parquet` 90,503 B; 350 tweets | Yes | Tweets | Region label | Small | notes, tree | FALLBACK |
| Maghrebi (Algerian) | Tatoeba `arq`, `ary` | CC BY 2.0 FR | No | n/a | 2,470 and 117 sentences (31,311 B, 1,703 B) | Unknown per sentence | Short | Contributor | Small | page, HEAD | FALLBACK |
| Maghrebi (Tunisian) | UD_Tunisian_Arabic-NAxLAT | CC BY-SA 4.0 (README) | No | `1afcbf009e2a5f69da21ab736546b4587ff62e8d` | no `.conllu` files in the repo yet | n/a | n/a | n/a | Empty | GitHub tree | REJECT (empty) |
| Maghrebi | `arbml/PADIC`, UD_South_Levantine_Arabic-MADAR | none / CC BY-SA 4.0 | No | notes / not recorded | notes / 100 sentences | **No**: translated parallel corpora (PADIC per notes; MADAR README: BTEC travel phrases "translated into 25 dialects") | Travel phrases | column / city | Translated | notes, GitHub README | REJECT |
| Arabizi, Maghrebi (Algerian) | UD_Maghrebi_Arabic_French-Arabizi | CC BY-SA 4.0 | No | `5735bd2d65e587570cdd64e8bfa7d8373e35d0e6` (unchanged since notes) | train 1.58 MB, dev 0.23 MB, test 0.23 MB | Yes (forum comments, lyrics) | Informal | Authors | Algerian only, French mixing, filter PII (notes) | notes, GitHub (sha re-checked) | **USE** |
| Arabizi, Levantine (Lebanese) | Tobaili "Project RBZ" / SenZi, `tahatobaili.github.io/project-rbz/resources/senzi.zip` | **Conflict.** GitHub repo `TahaTobaili/project-rbz` carries a CC0-1.0 `LICENSE`, but `Disclaimer.txt` inside each zip says: "Making this data public is strictly under the condition of 'non-commercial use only'". Treat as **non-commercial, research only**. | No | `0b839404dd08a701a857c0486f1445b555fd5dd8` | `resources/senzi.zip` 60,905,631 B; inside: `SenZi/Facebook Corpus/corpus_filter.txt` 53,317,420 B (about 1M comments), `SenZi/Datasets/AI_dataset_4.4K-tweets_balanced.csv` 206,182 B | **Yes.** File header: "public comments extracted and shuffled from around 50 public Lebanese facebook pages"; sampled lines are free-spelling Lebanese Arabizi ("mech hayde hiyee", "allah yer7amo w yer7amna"). | Facebook comments | Source pages are Lebanese (list in `Facebook Pages.pdf`); no per-line label | Non-commercial; Facebook commenters did not consent; political and abusive content in the sample; "filter" version is pre-processed. Aggregate statistics only, no redistribution. The embeddings in the zip are not needed. | GitHub (licence, tree), range (zip directory, disclaimer, first 1.5 KB of three files), page | FALLBACK (best available Levantine Arabizi; fills the gap only for non-commercial analysis) |
| Arabizi, Egyptian and Lebanese (tweets) | same project, `resources/arabizi-identification.zip` | same disclaimer (non-commercial) | No | `0b839404dd08a701a857c0486f1445b555fd5dd8` | 312,629 B; `arabizi-twitter-egy.csv` 236,438 B, `arabizi-twitter-leb.csv` 247,391 B; about 5K tweets each with an `arabizi` 0/1 flag | Yes: tweets; rows flagged 1 are Egyptian or Lebanese Arabizi ("kan yom eswed yom ma 3reftk wlhi") | Tweets | Country of collection + manual Arabizi flag | Only a fraction of the 5K rows are Arabizi (count not measured); tweets; some @handles remain; non-commercial | range (zip directory, disclaimer, first rows) | FALLBACK (best available Egyptian Arabizi) |
| Arabizi, multi-country tweets | same project, `resources/thesis.zip` (`thesis/Misc/Tweets/{ksa,kuwait,uae,qatar,egypt,lebanon,jordan,algeria,morocco}.csv`) | non-commercial disclaimer | No | same | 95,082,061 B | Raw geo-collected tweets, any language | Tweets | Country of collection | **Contains usernames, user IDs, follower counts, mentions.** Not Arabizi-filtered (sampled Kuwait rows are Arabic script, English, Persian). | range (zip directory, `Columns.txt`, first rows) | **REJECT** (personal data) |
| Arabizi + code-switching (Egyptian, Lebanese; Reddit and Twitter) | `github.com/HaifaCLG/Arabizi` (Shehadi & Wintner, WANLP 2022) | **No licence file**; README only asks for citation | No | `0448c3f0ac0410a877bf829685f1db1972d1cbf4` | `sen_annotated.csv` 258,162 B (manually annotated sentences; columns `source,user_name,sen_id,sen_num,Text,Language`); `words_annotated.csv` 1,094,221 B; `arabizi-reddit_new.zip` 13,415,541 B; `arabizi_tweet_ids_auto.csv` 13,650,018 B (tweet IDs only) | Yes: real posts; first rows include Egyptian Arabizi with English ("danny phantom and fairly odd parents ahla haga") | Social media | Word-level language IDs (manual subset, classifier for the rest); no dialect label | No licence, so no right to reuse beyond reading; user names replaced by integers; text is pre-tokenised (spaces around punctuation) | GitHub (tree, README), range | FALLBACK (analysis-only; ask the authors for a licence) |
| Arabizi (LDC) | BOLT Egyptian Arabic SMS/Chat and Transliteration, LDC2017T07, and the related BOLT SMS/Chat sets | LDC User Agreement; **paid** / membership | LDC account | n/a | n/a | Yes: donated SMS and chat (catalog description) | SMS / chat | LDC | Not redistributable; fee not checked | search (catalog summary) | REJECT (paid, restricted) |
| Arabizi | `rabeeeehh/arabizi-kit-corpus`, `arbml/TUNIZI`, `akhanafer/arabic-to-arabizi`, `arbml/Arabizi_Transliteration`, `UBC-NLP/nilechat-arabizi-*` | see notes | see notes | notes | notes | see notes | | | | notes | as in notes (FALLBACK / REJECT) |
| Arabizi (Algerian) | `touati-kamel/Algerian-Youtube-Comments` | MIT (uploader only) | No | `485112b274f1390a244abd6c87400271ed9da837` | see USE-T | Yes | Comments | none | See USE-T row | API, card, viewer | FALLBACK |
| Code-switching, Gulf (Emirati–English) | Mixat, `github.com/Maryam-AlAli/Mixat-dataset` (linked from `mbzuai-nlp/mixat`) | CC BY-NC-SA 4.0 (README and `LICENSE`, original authors). README thanks the two podcast hosts "for allowing us to use their content". | No | `42cbb0ebd7afb42e941549e327ef8b3035fc259b` | `metadata.csv` 1,107,325 B (`audio_path,transcript`); audio zips are LFS pointers and are not needed | Yes: 15 hours of two Emirati podcasts, manually transcribed; English spans bracketed in the HF copy (`sqrk/mixat-tri`, 3,727 rows in `train`, `language` = `CS` for mixed rows) | Podcast conversation and narration | Emirati (authors) | **Non-commercial, share-alike.** Only two podcasts, few speakers. Transcribed speech, not typed text. | GitHub (README, LICENSE, tree, first rows), viewer for `sqrk/mixat-tri` | **USE** (if non-commercial terms are acceptable; otherwise this condition is a gap) |
| Code-switching, Saudi | `SDAIANCAI/Saudilang-Code-Switch-Corpus` | Conflict: tag `cc-by-sa-4.0`, card body CC BY-NC-SA 4.0 (notes); tag re-checked today, unchanged | No | `fb11862a6bb6e5067d54fcabeb13acbd37e6217f` | `scc_testset.csv` 1,219,516 B; 3,296 segments, 2.04 English words per sentence on average (card) | Yes: three Thmanyah podcast episodes transcribed by SDAIA | Podcast | `ar_SA` | Treat as NC-SA; podcast owner's permission not documented; text normalised and lower-cased | notes, API, tree, card | **USE** (second Gulf-region set, same NC condition) |
| Code-switching, Egyptian | `marioraafat10/arzen-clean` (ArzEn speech corpus transcripts) | CC BY-SA 4.0 per the mirror's LICENSE; original ArzEn / ArzEn-ST release is behind a request form and its licence was **not verified** (paper only says "publicly available") | No | `b0ae14b4b8fbd209bbadf2cb94dd56fe0b648d45` (notes) | 6,208 utterances, text 2.7 MB (notes) | Yes: interviews with bilingual speakers | Interview speech | Egyptian | Mirror licence unconfirmed | notes, paper (ar5iv), search | FALLBACK |
| Code-switching, Egyptian | `MagedSaeed/arabic-english-code-switching-text` | MIT over GPL upstream (notes) | No | `b5c3dbc63af694dc95fe5c993b1b893d3ee7075f` | `data/train-00000-of-00001.parquet` 800,279 B; 12,480 rows | Yes (YouTube speech transcripts) | Spoken | none | Licence relabel; upstream `MohamedRashad/arabic-english-code-switching` (`4a3bffc45219c35949470de32b8d4cb328b0ce11`) is GPL and built on scraped YouTube | notes, API, tree | FALLBACK |
| Code-switching, Egyptian | `taha-alnasser/ArzEn-CodeMixed` | AFL-3.0 | No | `f063117da71f46078f90cb4784a12b7864150828` | 2,281,013 B; 5,227 rows | **No**: card says GPT-4.1 generated the code-mixed variants (native speakers reviewed them) | n/a | n/a | Synthetic | API, card, viewer | **REJECT** |
| Code-switching, Egyptian | `Tarek737/MasriSwitch-Bench` | CC BY 4.0 | No | `f36ffe352f283d7395f7aea93f88f5f5ef2c048a` | 442,710 B; 1,200 prompts | **No**: "generated deterministically by this project's templates" | n/a | n/a | Template-generated | API, card | **REJECT** |
| Code-switching, Levantine | `mohammedaly22/lahgtna-levantine-tts` | CC BY 4.0 | No | `292ea120bdf4df514be545fb22b2c79757d9ffd1` | 10.8 GB | **No** for the code-switched part: "Synthetic code-switching templates" (card), TTS audio | n/a | n/a | Synthetic | API, card, viewer | **REJECT** |
| Code-switching, Syrian | `RoberButros/syrian-arabic-tech-speech-with-code-switching` | **None stated**, no card | No | `2b9a392d0ef8990659f57b6c778e7bd42913ca0d` | 958,760,588 B (audio); 1,173 segments, text about 0.9 MB | Looks natural: Syrian podcast speech with English terms (sampled rows) | Podcast | none | No licence, no provenance; transcription method unknown | API, viewer | REJECT (ask the uploader) |
| Code-switching, Gulf / mixed | ZAEBUC-Spoken (`zaebuc.org`, redirects to a Google Site) | Corpus licence **not verified** (the "CC BY 4.0" on arXiv is the paper's). The written ZAEBUC corpus is CC BY-NC-SA 4.0 according to the `UniversalCEFR/zaebuc_ar` mirror. | Google Form | n/a | 12 hours of Zoom meetings | Yes; paper: participants "gave explicit consent for the public release of audio files and transcriptions" | Role-played work meetings | Dialectness annotations | Role-play, not spontaneous private talk; licence to be read on download | paper (arXiv HTML), page (links only) | FALLBACK (best consent story; request it) |
| Code-switching | `QCRI/escwa`, `QCRI/QASR`, `UBC-NLP/Casablanca` | CC BY-NC 4.0 (gated) / CC BY-NC 2.0, "Non-Commercial Purpose ONLY" / CC BY-NC-ND 4.0 | ESCWA gated; others no | notes / `e15026c7e4a1fee8b677e0d0b716de7f5c90fdb2` / `8951b1b88e28c1107142ced57967b8d16350951d` | QASR repo has only a README (4,623 B); Casablanca 9.16 GB audio parquet | Yes (broadcast / YouTube speech) | Speech | Country configs (Casablanca) | NC or NC-ND; QASR text not in the repo; Casablanca transcripts are embedded in audio parquet | API, card, tree, viewer | REJECT |
| Code-switching | `lince-benchmark/lince`, `SDAIANCAI/Ar-En-Code-Switching-Textual-Dataset`, `TigreGotico/*` | see notes | | | | MSA–Egyptian only / synthetic / synthetic | | | | notes | REJECT |
| Tweet-ID sets | `bigIR/ar_cov19`, `arbml/QADI`, Haifa `arabizi_tweet_ids_auto.csv` | none stated / none | No | `447b2a5a20c9e8ffaee0f14b31697be7b0dec403` (ar_cov19) | IDs only | n/a | Tweets | n/a | Need paid X API access to hydrate; text may no longer exist | API (ar_cov19: no licence tag; card not conclusive), notes | REJECT |
| English | `wikimedia/wikipedia` `20231101.en`, a shard disjoint from USE-T | CC BY-SA 3.0 + GFDL | No | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.en/train-00019-of-00041.parquet` 195,276,969 B (read only the first row groups) | Yes | Encyclopaedic | n/a | Register-matched to the MSA sample | API, tree | **USE** |

Not re-verified here and left as in the notes: Habibi lyrics (CC BY 4.0 from the corpus author,
lyrics are third-party works: statistics only), DART and AOC (only licence-less `arbml/*`
mirrors found; DART's Qatar University record and the AOC repo `sjeblee/AOC`, which has no
licence, gave no terms: **not verified**), PADIC original terms (**not verified**), NADI
(**not verified**), `Abdelkareem/arabic_tweets_classification` (no licence, no card; rows are
news-agency tweets with account names and URLs: reject). `arbml/Gumar`, `arbml/QASR`,
`MBZUAI/ZAEBUC-Spoken`, `SaudiDataCommunity/SADA` and `community-datasets/tunizi` do not resolve
on the Hub.

---

## 3. Recommendation: one primary source per variety per use

All Hugging Face files resolve as
`https://huggingface.co/datasets/<id>/resolve/<sha>/<path>`; GitHub raw files as
`https://raw.githubusercontent.com/<owner>/<repo>/<sha>/<path>`.

### USE-T (fit tokenizers on these, and on nothing in the USE-E list)

| Variety | Primary | Licence | Sha / tag | Exact path | Size |
|---|---|---|---|---|---|
| MSA | `wikimedia/wikipedia` | CC BY-SA 3.0 + GFDL | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.ar/train-00004-of-00007.parquet` | 65,094,867 B |
| English | `wikimedia/wikipedia` | CC BY-SA 3.0 + GFDL | same | `20231101.en/train-00028-of-00041.parquet` | 188,376,392 B |
| Egyptian | `wikimedia/wikipedia`, filtered to human-written articles | CC BY-SA 3.0 + GFDL | same | `20231101.arz/train-00001-of-00003.parquet` | 99,044,779 B |
| Egyptian (filter) | `SaiedAlshahrani/Detect-Egyptian-Wikipedia-Articles` | MIT (labels) | `9ebcd5c6cfa121145de68208a5fa198882f60112` | `balanced/*.parquet`, `unbalanced/*.parquet`, `uncategorized/*.parquet`; keep `page_title` where `label == "Human-generated"` | 219,045,163 B |
| Levantine / Syrian | Shami corpus, `GU-CLASP/shami-corpus` | Apache-2.0 | `897e088f3352bcf964d98ebc650a5a192fe2d1a5` | `Data/syrian.txt` (plus `Data/Lebanees.txt`, `Data/Palestinian.txt`, `Data/jordinian.txt` for a pan-Levantine fit) | 4,714,835 B (8,493,917 B all four) |
| Gulf | Gumar n-grams, `CAMeL-Lab/Gumar-Ngrams` | CC BY 3.0 | release `v1.0` (repo `778f63b0de7b8d60b57b1d89f5b79e38b225e42b`) | `https://github.com/CAMeL-Lab/Gumar-Ngrams/releases/download/v1.0/KW.tar.xz`, then `QA.tar.xz`, `BA.tar.xz`, `AE.tar.xz`; use `1-grams_<TAG>.tsv` | 111,364,732 B; 19,876,232 B; 8,720,652 B; 209,876,368 B |
| Maghrebi (Moroccan) | `wikimedia/wikipedia` | CC BY-SA 3.0 + GFDL | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.ary/train-00000-of-00001.parquet` | 4,672,257 B (15.0 MB of text) |

Notes on these choices:

1. **Egyptian.** The Wikipedia edition is the only large Egyptian text with a clean licence, but
   more than half of the labelled articles are template output. Join the shard to the label set
   on title and keep human-labelled articles; as a second guard drop articles under 1,000
   characters and exact duplicates after digit masking. If the labels are judged too heavy to
   download, the length and duplicate guard alone removes every stub seen in the sample. The
   register is encyclopaedic, not conversational. If the surviving text is under 5 MB, add
   `HuggingFaceFW/fineweb-2` `data/arz_Arab/train/000_00000.parquet` (streamed, `language_score`
   at least 0.9, adult and lyrics domains excluded) and record it as a separate source.
2. **Gulf.** No running Gulf text with a licence from its authors exists at volume. The Gumar
   1-gram tables are licensed by the corpus owners, tagged per country, and are enough to fit
   BPE, WordPiece or Unigram vocabularies from word counts (SentencePiece accepts a
   word-frequency TSV; for `tokenizers`, feed each word repeated or use a count-aware trainer).
   Balance countries explicitly, since Saudi has 770 of about 1,100 Gulf documents. For anything
   that needs sentences (for example a normaliser that looks across spaces), the fallback is
   `HuggingFaceFW/fineweb-2` `data/ars_Arab/train/000_00000.parquet` (815,493,355 B; stream the
   first 50 MB of text), labelled "Saudi/Gulf web forums, automatic language ID" and never
   "Emirati" or "Kuwaiti".
3. **Levantine.** Shami is the only Levantine running text released by its collectors under a
   permissive licence. Syrian is 4.7 MB, slightly under the 5 MB floor; the four files together
   are 8.5 MB. Hold out the evaluation block before fitting (below).
4. **Maghrebi.** `ary` is Moroccan only. Algerian and Tunisian have no clean USE-T source (see
   gaps). Do not present the result as pan-Maghrebi.
5. **Register imbalance.** MSA, Egyptian, Moroccan and English are encyclopaedic; Levantine and
   Gulf are forum fiction. A tokenizer comparison across varieties is confounded by register and
   must say so.

### USE-E (evaluate on these; none may be seen during fitting)

| Condition | Primary | Licence | Sha | Exact path | Size / rows |
|---|---|---|---|---|---|
| MSA | `wikimedia/wikipedia` | CC BY-SA 3.0 + GFDL | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.ar/train-00003-of-00007.parquet` (first row groups; sample whole articles) | 130,751,823 B |
| English | `wikimedia/wikipedia` | CC BY-SA 3.0 + GFDL | same | `20231101.en/train-00019-of-00041.parquet` (first row groups) | 195,276,969 B |
| Syrian / Levantine | Shami, held-out block | Apache-2.0 | `897e088f3352bcf964d98ebc650a5a192fe2d1a5` | `Data/syrian.txt`: the last 10% of lines, fixed by line number and excluded from USE-T | about 4,000 to 4,800 lines (paper: 48,159 Syrian sentences; the sampled slices suggest about 39,000 lines in the file; count on download) |
| Egyptian | `HeshamHaroon/ArzEn-MultiGenre` | CC BY 4.0 | `fe839175aec5e99d301c4528441cc9dfb84af367` | `dataset.csv`, column `EGY` | 2,342,151 B, 26,047 rows |
| Gulf | `HuggingFaceFW/fineweb-2` + `QCRI/arabic_pos_dialect` as a human-labelled anchor | ODC-By 1.0 + CommonCrawl ToU; Apache-2.0 | `af9c13333eb981300149d5ca60a8e9d659b276b9`; `897e2cecae33a242f5003922d3f1564f0c55c3dd` | `data/ars_Arab/test/000_00000.parquet`; `glf/train-00000-of-00001.parquet` | 7,438,196 B, 2,774 docs; 89,178 B, 350 tweets |
| Maghrebi (Moroccan) | `wikimedia/wikipedia`, held-out articles | CC BY-SA 3.0 + GFDL | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.ary/train-00000-of-00001.parquet`: articles whose `id` hashes into the held-out 15% | about 1,200 articles |
| Arabizi, Maghrebi | UD_Maghrebi_Arabic_French-Arabizi | CC BY-SA 4.0 | `5735bd2d65e587570cdd64e8bfa7d8373e35d0e6` | `qaf_arabizi-ud-{train,dev,test}.conllu`, `# text =` lines | 1.58 + 0.23 + 0.23 MB |
| Arabizi, Levantine | Tobaili SenZi Facebook corpus (**non-commercial, partial substitute**) | "non-commercial use only" (disclaimer in zip) | `0b839404dd08a701a857c0486f1445b555fd5dd8` | `https://tahatobaili.github.io/project-rbz/resources/senzi.zip` → `SenZi/Facebook Corpus/corpus_filter.txt` | 60,905,631 B zip; 53,317,420 B text |
| Arabizi, Egyptian | Tobaili Arabizi identification set (**non-commercial, partial substitute**) | same disclaimer | same | `https://tahatobaili.github.io/project-rbz/resources/arabizi-identification.zip` → `Arabizi Identification/arabizi-twitter-egy.csv`, rows with `arabizi == 1` | 312,629 B zip |
| Arabizi, Gulf | none | | | | see gaps |
| Code-switching, Gulf (Emirati–English) | Mixat (**non-commercial**) | CC BY-NC-SA 4.0 | `42cbb0ebd7afb42e941549e327ef8b3035fc259b` | `metadata.csv` in `Maryam-AlAli/Mixat-dataset` (or the `transcript` and `language` columns of `sqrk/mixat-tri` through the viewer API, to select `language == "CS"`) | 1,107,325 B |
| Code-switching, Saudi | `SDAIANCAI/Saudilang-Code-Switch-Corpus` (**treat as non-commercial**) | tag CC BY-SA 4.0, card CC BY-NC-SA 4.0 | `fb11862a6bb6e5067d54fcabeb13acbd37e6217f` | `scc_testset.csv`; keep rows with at least one Latin-script word | 1,219,516 B, 3,296 rows |
| Code-switching, Egyptian / Levantine | none clean | | | | see gaps |

Split rules to implement before any fitting run:

- Shami: evaluation block = last 10% of lines of each file, by line number at sha `897e088`.
- `ary` and `arz` Wikipedia: split by article `id` (stable hash), never by sentence.
- MSA and English: different shards for USE-T and USE-E, as listed.
- ArzEn-MultiGenre, FineWeb2 `ars_Arab/test`, QCRI POS tweets, UD Arabizi, Mixat, Saudilang and
  the Tobaili sets are evaluation-only. If FineWeb2 `ars_Arab/train` is used as a USE-T fallback,
  de-duplicate the `test` documents against it by URL.
- Record every file's sha256 in `data/manifests/` with the fields above.

---

## 4. Remaining gaps

Conditions for which I found no naturally authored data that is both openly licensed by the
people entitled to license it and free of non-commercial terms.

| Condition | What exists | Best partial substitute | Why it is only partial |
|---|---|---|---|
| **Levantine Arabizi** | Tobaili's 1M Lebanese Facebook comments; Haifa Reddit/Twitter set | Tobaili `corpus_filter.txt` | Non-commercial only (and contradicted by a CC0 repo licence); Lebanese, not Syrian; commenters did not consent; cannot be redistributed. Haifa set has no licence at all. |
| **Egyptian Arabizi** | Tobaili Egyptian tweets (Arabizi flag), Haifa set, LDC BOLT (paid), `UBC-NLP/nilechat-arabizi-egy` (gated, NC) | Tobaili `arabizi-twitter-egy.csv` | Non-commercial, tweets, well under 5K Arabizi rows. |
| **Gulf Arabizi** | Nothing found. The Tobaili country tweet dumps are unfiltered and carry user data. | None | A real gap. Elicit (see `ANNOTATION_PROTOCOL.md`). |
| **Arabic–English code-switching, any dialect, permissive licence** | Mixat (NC-SA, hosts consented), Saudilang (NC-SA in card), ArzEn (form; mirror licence unconfirmed), ZAEBUC-Spoken (form; licence unverified; participant consent documented) | Mixat for Emirati; Saudilang for Saudi | All are transcribed speech, not typed text, and all are non-commercial or unconfirmed. |
| **Levantine / Syrian code-switching** | One licence-less Syrian podcast set; one synthetic TTS set | None | A real gap. Elicit. |
| **Typed (not spoken) code-switching** | Haifa `sen_annotated.csv` (no licence) | None | Every licensed set is speech. |
| **Gulf running text for USE-T, with author-granted licence** | Gumar n-grams (counts), FineWeb2 `ars_Arab` (crawl) | Gumar 1-grams for vocabulary fitting; FineWeb2 for running text | Counts lose context; the crawl has an automatic label and uncleared page copyright. |
| **Emirati / Kuwaiti / Qatari / Bahraini evaluation sentences** | Gumar country tags exist only as n-grams; Mixat is Emirati but NC; 467 Emirati TV segments | Mixat Arabic-only utterances; QCRI `glf` | Small, NC, or coarse "Gulf" label. |
| **Syrian (as opposed to Levantine) at volume** | Shami `syrian.txt` 4.7 MB; Nabra 60K tokens behind a form with conflicting terms; `RanaGaber/*` 57 MB without licence | Shami | Just under the 5 MB target; a single evaluation source of the same origin as the fitting data. |
| **Algerian / Tunisian (Maghrebi beyond Moroccan), USE-T** | Aggregations with unbacked licences; Gemini-transcribed podcasts; YouTube comments | Moroccan Wikipedia only | The clean source is one country and one register. |
| **Conversational MSA / Egyptian for USE-T** | Wikipedia only | none | Register mismatch with the dialect sets. |

Tatoeba does not fill any dialect gap: `apc` 160, `ajp` 274, `afb` 126, `ary` 117, `acm` 71,
`ayl` 3, `arz` 1,605, `arq` 2,470 sentences (statistics page, 2026-11-30).

---

## 5. Ethics notes

- **Licence from collectors is not consent from writers.** Shami (tweets, forum fiction), Gumar
  (forum novels), FineWeb2 (web pages), ArzEn-MultiGenre (lyrics, novels, subtitles), the Tobaili
  sets (Facebook comments, tweets) and all podcast transcripts were written or spoken by people
  who did not license them. Use them for measurement, publish token counts and aggregate
  statistics, and do not re-host sentences. For USE-T, release the fitted vocabulary and the
  manifest, not the text.
- **Tweets and platform terms.** X/Twitter and Facebook terms restrict redistribution of content;
  several rows above ship text anyway. Keep such text out of the public repo and out of examples
  in the paper unless paraphrased.
- **Personal data.** Reject files with user names or IDs (Tobaili `thesis.zip` tweets,
  `amgadhasan/*`, YouTube comment IDs). Before saving any processed output, strip @handles, URLs,
  emails and phone numbers; the UD Arabizi test file starts with an email address (notes).
- **Non-commercial and research-only clauses**: Tobaili sets, Mixat, Saudilang (card), SADA,
  QASR, ESCWA, Casablanca (also no-derivatives), ZAEBUC (written), UD_Arabic-PADT, and those
  listed in the notes. If the project or its outputs may be used commercially, every one of
  these drops out and the Arabizi and code-switching conditions become full gaps.
- **Share-alike**: Wikipedia text (CC BY-SA), UD Arabizi, FLORES. Derived text data must stay
  share-alike. Whether a tokenizer vocabulary is a derivative work is unsettled; attribute the
  sources in the model card either way.
- **Third-party mirrors with unbacked licence claims** found today: `SaiedAlshahrani/*Wikipedia*`
  (MIT over CC BY-SA text), `linagora/Tunisian_Derja_Dataset` (CC BY-SA over MADAR and tweets),
  `algerian-nlp/algerian-darja-corpus` and `touati-kamel/*` (CC BY / MIT over podcasts and
  comments), `eabayed/*` (AFL over TV shows), `marioraafat10/arzen-clean`, `MagedSaeed/*`, and
  the `arbml/*` mirrors (no licence).
- **Synthetic or machine-produced text that could be mistaken for natural data**:
  `taha-alnasser/ArzEn-CodeMixed` (GPT-4.1), `Tarek737/MasriSwitch-Bench` (templates),
  `mohammedaly22/lahgtna-levantine-tts` (templates and TTS), `MBZUAI-Paris/Darija-SFT-Mixture`
  (Claude translation), `algerian-nlp/algerian-darja-corpus` (Gemini transcription),
  `Mo-Abdalkader/*` and `Marwan101/*` (apparent generation, undeclared), template-generated
  Egyptian and Moroccan Wikipedia articles, and those in the notes.
- **Content.** Web-crawl and social samples contained adult, abusive and sectarian text. Screen
  evaluation samples before showing them to annotators and do not print raw examples.
- **Dialect labels.** Automatic language ID (FineWeb2) and country-of-collection labels are not
  dialect annotations. Report them as what they are, and have a native speaker screen every
  evaluation sample whose label was not assigned by a person.
- **Evaluation sets as training data.** FLORES, Dialectal-Arabic-MMLU, ArabicMMLU and the USE-E
  list above must not enter any fitting run. The split rules in section 3 exist to make that
  checkable.
