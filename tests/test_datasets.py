import pandas as pd
import pytest

from arabic_token_efficiency.config import HubFileSource, load_corpus_config
from arabic_token_efficiency.datasets import (
    CorpusValidationError,
    build,
    hub,
    load_corpus,
    remove_cross_split_leakage,
    seed,
    validate_frame,
)
from arabic_token_efficiency.datasets.dedup import (
    dedup_key,
    exact_duplicate_mask,
    jaccard,
    near_duplicate_pairs,
    shingles,
)


def frame(rows):
    base = {
        "script": "Latn",
        "source": "t",
        "register": "r",
        "domain": "",
        "license": "CC0-1.0",
        "validated": True,
        "parallel_id": None,
        "document": None,
        "variety": "eng",
    }
    return pd.DataFrame([base | {"cluster": r["sample_id"]} | r for r in rows])


def test_dedup_key_ignores_case_punctuation_and_spacing():
    assert dedup_key("Hello,  World!") == dedup_key("hello world")


def test_near_duplicates_found_and_unrelated_text_ignored():
    a = "The quick brown fox jumps over the lazy dog near the river bank today."
    b = "The quick brown fox jumps over the lazy dog near the river bank today!!"
    c = "Completely different sentence about tokenizers and Arabic dialects."
    pairs = near_duplicate_pairs([a, c], [b], threshold=0.8)
    assert [(i, j) for i, j, _ in pairs] == [(0, 0)]
    assert jaccard(shingles(a), shingles(c)) < 0.2


def test_exact_duplicate_mask_marks_later_occurrences():
    assert exact_duplicate_mask(["a b", "A  B!", "c"]) == [False, True, False]


def test_leaking_dev_sample_removes_its_whole_parallel_group():
    text = "A sentence long enough to produce a useful number of character shingles."
    df = frame(
        [
            {"sample_id": "d1-en", "text": text, "split": "dev", "parallel_id": "g1"},
            {
                "sample_id": "d1-ar",
                "text": "unrelated parallel member text",
                "split": "dev",
                "parallel_id": "g1",
                "variety": "msa",
            },
            {
                "sample_id": "d2-en",
                "text": "An entirely different development sentence.",
                "split": "dev",
                "parallel_id": "g2",
            },
            {"sample_id": "h1-en", "text": text + " ", "split": "heldout", "parallel_id": "g3"},
        ]
    )
    kept, report = remove_cross_split_leakage(df, 0.8)
    assert set(kept["sample_id"]) == {"d2-en", "h1-en"}
    assert report["dev_samples_removed"] == 2


def test_shared_source_document_counts_as_leakage():
    df = frame(
        [
            {
                "sample_id": "d",
                "text": "first sentence of an article",
                "split": "dev",
                "document": "u1",
            },
            {
                "sample_id": "h",
                "text": "another sentence from that article",
                "split": "heldout",
                "document": "u1",
            },
        ]
    )
    kept, report = remove_cross_split_leakage(df, 0.8)
    assert list(kept["sample_id"]) == ["h"]
    assert report["dev_samples_sharing_documents_with_heldout"] == 1


def test_validation_rejects_parallel_group_spanning_splits():
    df = frame(
        [
            {"sample_id": "a", "text": "x", "split": "dev", "parallel_id": "g"},
            {
                "sample_id": "b",
                "text": "y",
                "split": "heldout",
                "parallel_id": "g",
                "variety": "msa",
            },
        ]
    )
    with pytest.raises(CorpusValidationError, match="spans both splits"):
        validate_frame(df)


def test_validation_rejects_duplicate_ids_and_empty_text():
    df = frame(
        [
            {"sample_id": "a", "text": "x", "split": "dev"},
            {"sample_id": "a", "text": " ", "split": "dev"},
        ]
    )
    with pytest.raises(CorpusValidationError) as err:
        validate_frame(df)
    assert "duplicate sample_id" in str(err.value) and "empty texts" in str(err.value)


def test_seed_sample_loads_and_is_flagged_unvalidated(root):
    df = seed.load(root / "data/sample/seed_samples.jsonl")
    assert not df["validated"].any()
    assert {
        "msa",
        "levantine_syrian",
        "egyptian",
        "gulf",
        "arabizi",
        "code_switched",
        "eng",
    } <= set(df["variety"])


def test_hub_selection_is_deterministic_filtered_and_deduplicated():
    table = pd.DataFrame(
        {
            "text": [f"sentence number {i} with enough characters" for i in range(40)]
            + ["sentence number 0 with enough characters", "short"],
            "label": ["keep"] * 30 + ["drop"] * 10 + ["keep", "keep"],
        }
    )
    source = HubFileSource(
        name="t",
        repo_id="x/y",
        revision="0" * 40,
        filename="f.parquet",
        sha256="0" * 64,
        license="CC0-1.0",
        text_column="text",
        variety="gulf",
        script="Arab",
        register="social",
        label_column="label",
        label_values=["keep"],
        max_samples=20,
        heldout_fraction=0.5,
    )
    first, second = hub.select(table, source, seed=1), hub.select(table, source, seed=1)
    assert first.equals(second)
    assert len(first) == 20 and first["text"].is_unique
    assert (first["split"] == "heldout").sum() == 10
    assert not first["text"].str.contains("short").any()


def test_build_writes_manifest_that_guards_the_corpus_file(root, tmp_path):
    (tmp_path / "data/sample").mkdir(parents=True)
    (tmp_path / "data/sample/seed_samples.jsonl").write_bytes(
        (root / "data/sample/seed_samples.jsonl").read_bytes()
    )
    manifest = build(load_corpus_config(root / "configs/corpus/seed.yaml"), root=tmp_path)
    manifest_path = tmp_path / manifest["manifest_path"]
    df = load_corpus(manifest_path, root=tmp_path)
    assert len(df) == manifest["n_samples"] == 25
    corpus_file = tmp_path / manifest["corpus_file"]
    corpus_file.write_bytes(corpus_file.read_bytes() + b"x")
    with pytest.raises(ValueError, match="does not match"):
        load_corpus(manifest_path, root=tmp_path)


def test_containment_catches_a_passage_quoted_inside_a_longer_item():
    passage = "The committee met on a rainy Tuesday to decide the fate of the old harbour bridge."
    longer = (
        passage + " Which of the following best describes the outcome of that meeting, and why?"
    )
    other = (
        "A wholly unrelated question about linear algebra, eigenvalues and orthogonal projections."
    )
    assert near_duplicate_pairs([passage], [longer], threshold=0.8) == []
    hits = near_duplicate_pairs([passage, other], [longer], threshold=0.8, containment=0.6)
    assert [(i, j) for i, j, _ in hits] == [(0, 0)]


def test_containment_ignores_short_texts():
    assert (
        near_duplicate_pairs(["short text"], ["short text plus a lot more"], 0.99, containment=0.5)
        == []
    )


def test_bucket_is_stable_and_shared_by_duplicates():
    from arabic_token_efficiency.datasets.dedup import bucket

    assert bucket("Hello, World!") == bucket("hello world") == bucket("Hello, World!")
    assert len({bucket(f"line {i}") for i in range(500)}) > 50


def test_reserved_lines_keep_only_reserved_buckets_and_split_them():
    from arabic_token_efficiency.config import ReservedLinesSource
    from arabic_token_efficiency.datasets import local
    from arabic_token_efficiency.datasets.dedup import bucket

    source = ReservedLinesSource(
        name="s",
        path="x.txt",
        sha256="0" * 64,
        license="CC0",
        variety="v",
        script="Arab",
        register="r",
        reserve_percent=20,
    )
    lines = [f"this is natural line number {i} of the file" for i in range(600)]
    df = local.select(lines, source, seed=3)
    assert len(df) > 50 and df["text"].map(bucket).max() < 20
    assert (df[df["split"] == "heldout"]["text"].map(bucket) < 10).all()
    assert (df[df["split"] == "dev"]["text"].map(bucket) >= 10).all()


def test_conllu_parser_reads_text_lines_and_filter_drops_contact_details():
    from arabic_token_efficiency.config import ConlluSource
    from arabic_token_efficiency.datasets import conllu

    content = (
        "# sent_id = a1\n# text = salam 3alikom ya jma3a kifach rakom\n1\tsalam\t_\n\n"
        "# sent_id = a2\n# text = contact me at someone@example.com please\n\n"
        "# text = wach rak dayer lyoum sahbi\n"
    )
    parsed = conllu.parse(content)
    assert [i for i, _ in parsed] == ["a1", "a2", "s2"]
    source = ConlluSource(
        name="t",
        license="CC0",
        variety="arabizi",
        script="Latn",
        register="r",
        files={},
    )
    df = conllu.select(parsed, source, "dev")
    assert list(df["sample_id"]) == ["t:dev:a1", "t:dev:s2"]


def test_parallel_selection_keeps_only_complete_groups_and_splits_whole_groups():
    from arabic_token_efficiency.config import ParallelHubSource

    rows = []
    for qid in range(40):
        for dialect in ("ENG", "MSA", "SYR"):
            if qid == 0 and dialect == "SYR":
                continue
            rows.append(
                {
                    "qid": qid,
                    "domain": f"d{qid % 4}",
                    "dialect": dialect,
                    "question": f"question {qid} in {dialect}",
                }
            )
    source = ParallelHubSource(
        name="p",
        repo_id="x/y",
        revision="0" * 40,
        filename="f.parquet",
        sha256="0" * 64,
        license="CC0",
        text_column="question",
        variety_column="dialect",
        varieties={"ENG": "eng", "MSA": "msa", "SYR": "syr"},
        group_columns=["domain", "qid"],
        register="exam",
        max_groups=30,
    )
    df = hub.select_parallel(pd.DataFrame(rows), source, seed=5)
    assert df["parallel_id"].nunique() == 30 and len(df) == 90
    assert "p:d0/0" not in set(df["parallel_id"])
    assert df.groupby("parallel_id")["split"].nunique().eq(1).all()
    assert set(df["cluster"]) <= {f"p:d{i}" for i in range(4)}


def test_token_lists_are_joined_and_handles_dropped():
    table = pd.DataFrame(
        {"words": [["@someone", "hello", "there", "friend", "https://x.y/z"], ["too", "short"]]}
    )
    source = HubFileSource(
        name="t",
        repo_id="x/y",
        revision="0" * 40,
        filename="f.parquet",
        sha256="0" * 64,
        license="Apache-2.0",
        text_column="words",
        variety="v",
        script="Arab",
        register="tweets",
        join_tokens=True,
        drop_tokens_matching=r"^@|^https?://",
        min_chars=12,
    )
    df = hub.select(table, source, seed=0)
    assert list(df["text"]) == ["hello there friend"]
