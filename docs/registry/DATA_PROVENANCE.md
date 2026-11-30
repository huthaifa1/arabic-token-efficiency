# Dataset provenance

One row per dataset the project has touched. "Authorship" separates text written natively
from translations and from machine-generated text; these categories are never merged
in a reported number. Machine-readable provenance (URLs, revisions, checksums, counts, leakage
reports) is in `data/manifests/`. Source research is in `docs/DATA_ACQUISITION.md`.

## Evaluation corpora (never used for fitting or training)

| Corpus (manifest) | Source, pinned | Licence | Authorship | Varieties | Dev / held-out samples | Known problems |
|---|---|---|---|---|---|---|
| `flores-core-v2` | FLORES-200 tarball, sha256 `b8b0b767...` | CC BY-SA 4.0 | Human translation from English | MSA, N/S Levantine, Egyptian, Najdi, Mesopotamian, Ta'izzi-Adeni, Tunisian, Moroccan, romanised MSA, English | 10,934 / 11,132 | Translationese. Najdi is 65% identical to MSA; Ta'izzi-Adeni and Mesopotamian are near-MSA. Sentences cluster in 281 dev articles. Romanised MSA is not natural Arabizi. |
| `dialect-ext-v2` (parallel part) | `MBZUAI/Dialectal-Arabic-MMLU` @ `d7ca5ac8`, file checksummed | CC BY 4.0 | Human translation from English | MSA, Syrian, Egyptian, Emirati, Saudi, Moroccan, English | 6,398 / 7,000 | Exam-question register with formulas and shared passages; 32 subjects are the real clusters; one translation team. |
| `dialect-ext-v2` (Arabizi part) | UD Maghrebi Arabic-French Arabizi @ `5735bd2d`, files checksummed | CC BY-SA 4.0 | Native, user-written | Algerian Arabizi | 998 / 144 | Unpaired; heavy French mixing; about 7% junk lines; Algerian only. |
| `levantine-native-v2` | Shami corpus @ `897e088f`, 10% of lines reserved by hash | Apache-2.0 | Native, user-written | Syrian, Lebanese, Palestinian, Jordanian | 2,263 / 2,356 | Same source as the Levantine fitting text (same-source advantage); punctuation stripped by the corpus authors; unpaired. |
| `seed-v1` (built locally by the demo) | `data/sample/seed_samples.jsonl` | CC0 | **Machine-generated** (written by an AI assistant), `validated=false` | MSA, Syrian, Egyptian, Gulf, Arabizi, code-switched, English | 18 / 7 | Tests only. Never reported as data. Awaiting native review (see `ANNOTATION_PROTOCOL.md` section 10). |

Version 1 of each corpus is superseded: v2 keeps the same held-out samples, adds a `cluster`
column, and removes further dev samples that share passages with held-out samples
(containment rule). Dev sizes changed from 10,945 to 10,934 (FLORES) and from 7,725 to 7,396
(dialect extension).

## Fitting corpora (tokenizer fitting only; never evaluated on)

`fit-native-v2`. Every sentence that also occurs in an evaluation corpus is dropped (none
was found), and reserved Shami lines are excluded.

| Variety | Source, pinned | Licence | Authorship | Characters | Known problems |
|---|---|---|---|---|---|
| MSA | Arabic Wikipedia 2023-11-01 shard 0 @ `b04c8d1c`, articles >= 1,500 chars | CC BY-SA 3.0 / GFDL | Native | 40.0M | Encyclopedic register only. |
| Egyptian | Egyptian Arabic Wikipedia, shard 0, articles >= 1,500 chars | CC BY-SA 3.0 / GFDL | Native with bot content | 4.0M | Most of this wiki is template-generated; the length filter is a weak proxy. A human-written label set exists (`SaiedAlshahrani/Detect-Egyptian-Wikipedia-Articles`) and is not yet applied. |
| Moroccan | Moroccan Arabic Wikipedia, articles >= 500 chars | CC BY-SA 3.0 / GFDL | Native with bot content | 4.0M | Small wiki; stub articles. |
| Levantine | Shami corpus, four country files, 90% of lines | Apache-2.0 | Native, user-written | 4.0M | Conversational web text without punctuation. |
| Syrian | Shami corpus, Syrian file, 90% of lines | Apache-2.0 | Native, user-written | 2.3M | Subset of the Levantine source. |
| English | English Wikipedia shard 0, articles >= 1,500 chars | CC BY-SA 3.0 / GFDL | Native | 4.0M | Control only. |

## Gaps (no legally clean, natively written data in the project)

| Condition | Status |
|---|---|
| Gulf, native running text | None. Gumar distributes n-gram counts only; FineWeb2 `ars_Arab` is automatically labelled. |
| Egyptian and Moroccan native dev text independent of Wikipedia | None yet; `HeshamHaroon/ArzEn-MultiGenre` is a candidate for Egyptian. |
| Levantine, Egyptian, Gulf Arabizi | None under a permissive licence. |
| Arabic-English code-switching, typed | None under a permissive licence. |
| Independent native Levantine source (not Shami) | None yet; needed to remove the same-source advantage. |

These are the targets of `docs/ANNOTATION_PROTOCOL.md`.

## Rules

1. A corpus has exactly one purpose: evaluation or fitting.
2. Machine-generated text carries `validated=false` and is used only in tests and demos.
3. Translated text is labelled as such wherever its numbers are reported.
4. Raw text is never committed or re-hosted; only manifests are.

## Independent and reserved native evaluation corpora

| Corpus (manifest) | Source, pinned | Licence | Authorship | Varieties | Dev / held-out samples | Known problems |
|---|---|---|---|---|---|---|
| `wiki-native-v1` | Wikipedia ar / arz / ary shards @ `b04c8d1c`, 10% of lines reserved by hash | CC BY-SA 3.0 / GFDL | Native (with bot content for arz, ary) | MSA, Egyptian, Moroccan | 2,544 / 2,940 | Same source as the fitting text; encyclopedic; boilerplate paragraphs. |
| `independent-native-v1` (ArzEn) | `HeshamHaroon/ArzEn-MultiGenre` @ `fe839175`, checksummed | CC BY 4.0 | Native Egyptian (subtitles, novels, lyrics) | Egyptian | 998 / 1,000 | Short lines; underlying works are third-party copyright, so statistics only. |
| `independent-native-v1` (tweets) | `QCRI/arabic_pos_dialect` @ `897e2cec`, checksummed | Apache-2.0 | Native tweets | Egyptian, Levantine, Gulf, Maghrebi | 175 / 175 each | Small; pre-tokenised by the authors; handles and links removed here; tweets are personal writing. |

The fitting corpus used for the allocation and independent-text studies is `fit-native-v3`
(same sources as v2 with 10% of Wikipedia lines also reserved, and 16M characters of MSA).
`independent-native-v1` shares no source with any fitting corpus. With it, the "Gulf, native
running text" gap is reduced to 350 tweets, and Egyptian has an independent source.
