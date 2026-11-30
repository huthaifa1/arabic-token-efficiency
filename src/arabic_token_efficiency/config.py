"""Typed, validated experiment configuration loaded from YAML.

Every experiment is driven by one frozen config file. The resolved config is
written next to the results together with its hash, so a result can always be
traced back to the exact settings that produced it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class TokenizerSpec(StrictModel):
    name: str
    family: str
    backend: Literal["hf", "hf_tokenizers", "tiktoken", "builtin"] = Field(
        description="hf: transformers AutoTokenizer; hf_tokenizers: tokenizer.json loaded "
        "directly with the tokenizers library; tiktoken: OpenAI encodings; builtin: offline "
        "reference segmenters (utf8-bytes, characters, whitespace) that need no download"
    )
    source: str = Field(description="HF repo id or tiktoken encoding name")
    revision: str | None = Field(default=None, description="Pinned commit sha for HF repos")
    load_kwargs: dict[str, bool | int | str] = {}
    arabic_specific: bool = False
    license: str
    notes: str = ""

    @model_validator(mode="after")
    def _hf_requires_revision(self) -> TokenizerSpec:
        if self.backend in ("hf", "hf_tokenizers") and not self.revision:
            raise ValueError(f"tokenizer '{self.name}': HF tokenizers must pin a revision")
        return self


class FloresSource(StrictModel):
    kind: Literal["flores200"] = "flores200"
    url: str
    sha256: str
    varieties: dict[str, str] = Field(description="FLORES language code -> variety label")


class HubFileSource(StrictModel):
    """A single data file hosted on the Hugging Face Hub, pinned by revision."""

    kind: Literal["hub_file"] = "hub_file"
    name: str
    repo_id: str
    revision: str
    filename: str
    sha256: str
    license: str
    text_column: str
    variety: str
    script: Literal["Arab", "Latn", "Mixed"]
    register_: str = Field(alias="register")
    label_column: str | None = None
    label_values: list[str] | None = None
    join_tokens: bool = Field(
        default=False, description="text_column holds a list of tokens to join with spaces"
    )
    drop_tokens_matching: str | None = Field(
        default=None, description="regex; matching tokens are removed before joining (PII guard)"
    )
    max_samples: int = 1000
    min_chars: int = 10
    heldout_fraction: float = 0.5


class PinnedFile(StrictModel):
    url: str
    sha256: str


class ParallelHubSource(StrictModel):
    """A Hub table holding the same items in several varieties (one row per item and variety)."""

    kind: Literal["parallel_hub"] = "parallel_hub"
    name: str
    repo_id: str
    revision: str
    filename: str
    sha256: str
    license: str
    text_column: str
    variety_column: str
    cluster_column: str = Field(
        default="domain", description="column naming the unit that items are clustered in"
    )
    varieties: dict[str, str] = Field(description="value in variety_column -> variety label")
    group_columns: list[str] = Field(description="columns that identify a parallel item")
    register_: str = Field(alias="register")
    max_groups: int = 1000
    heldout_fraction: float = 0.5


class ConlluSource(StrictModel):
    """CoNLL-U files fetched from pinned URLs; sentence text comes from `# text =` lines."""

    kind: Literal["conllu"] = "conllu"
    name: str
    license: str
    variety: str
    script: Literal["Arab", "Latn", "Mixed"]
    register_: str = Field(alias="register")
    files: dict[Literal["dev", "heldout"], PinnedFile]
    min_chars: int = 10
    drop_if_matches: str = Field(
        default=r"@|https?://|www\.",
        description="regex; matching sentences are dropped (PII guard)",
    )


class ReservedLinesSource(StrictModel):
    """Evaluation slice of a local line-per-text file that is also used for tokenizer fitting.

    Lines whose hash bucket is below `reserve_percent` are evaluation data (lower half held
    out, upper half dev); the fitting-corpus builder skips exactly those lines.
    """

    kind: Literal["reserved_lines"] = "reserved_lines"
    name: str
    path: str = Field(description="path under data/raw")
    sha256: str
    license: str
    variety: str
    script: Literal["Arab", "Latn", "Mixed"]
    register_: str = Field(alias="register")
    reserve_percent: int = Field(ge=2, le=50)
    format: Literal["lines", "wikipedia_parquet"] = "lines"
    min_doc_chars: int = 0
    min_chars: int = 20
    max_chars: int = 100_000
    max_samples_per_split: int = 1000


class SeedSource(StrictModel):
    kind: Literal["seed"] = "seed"
    path: str = "data/sample/seed_samples.jsonl"


class CorpusConfig(StrictModel):
    name: str
    version: str
    seed: int = 20261129
    sources: list[
        FloresSource
        | HubFileSource
        | ParallelHubSource
        | ConlluSource
        | ReservedLinesSource
        | SeedSource
    ]
    near_duplicate_threshold: float = Field(default=0.8, gt=0, le=1)
    containment_threshold: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="also treat a dev sample as leaking when this share of the shorter text's "
        "character 5-grams occurs in a held-out sample (catches shared passages)",
    )
    containment_min_chars: int = 60
    output_dir: str = "data/processed"
    manifest_dir: str = "data/manifests"


class NormalizationProfile(StrictModel):
    name: str
    transforms: list[str]


class BootstrapConfig(StrictModel):
    n_resamples: int = 2000
    confidence: float = 0.95


class BenchmarkConfig(StrictModel):
    experiment: str
    kind: Literal["exploratory", "confirmatory"]
    hypothesis: str
    baseline: str
    seed: int = 20261129
    corpus_manifest: str
    split: Literal["dev", "heldout"]
    tokenizers: list[TokenizerSpec]
    reference_variety: str = "eng"
    normalization_profiles: list[NormalizationProfile] = []
    bootstrap: BootstrapConfig = BootstrapConfig()
    latency_repeats: int = 5
    output_dir: str

    @model_validator(mode="after")
    def _confirmatory_uses_heldout(self) -> BenchmarkConfig:
        if self.kind == "exploratory" and self.split == "heldout":
            raise ValueError("exploratory experiments must not read the held-out split")
        names = [t.name for t in self.tokenizers]
        if len(names) != len(set(names)):
            raise ValueError("duplicate tokenizer names")
        return self


class ModelSpec(StrictModel):
    name: str
    source: str
    revision: str
    license: str
    dtype: Literal["float16", "bfloat16", "float32"] = "float16"


class InferenceConfig(StrictModel):
    experiment: str
    kind: Literal["exploratory", "confirmatory"]
    hypothesis: str
    baseline: str
    seed: int = 20261129
    corpus_manifest: str
    split: Literal["dev", "heldout"]
    model: ModelSpec
    varieties: list[str]
    reference_variety: str = "eng"
    sentences_per_prompt: int = Field(default=1, ge=1)
    max_prompts: int = Field(default=100, ge=1)
    decode_tokens: int = Field(default=32, ge=1)
    repeats: int = Field(default=3, ge=1)
    normalization_profile: NormalizationProfile | None = None
    bootstrap: BootstrapConfig = BootstrapConfig()
    output_dir: str

    @model_validator(mode="after")
    def _exploratory_uses_dev(self) -> InferenceConfig:
        if self.kind == "exploratory" and self.split == "heldout":
            raise ValueError("exploratory experiments must not read the held-out split")
        return self


def load_inference_config(path: str | Path) -> InferenceConfig:
    return InferenceConfig.model_validate(load_yaml(path))


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_corpus_config(path: str | Path) -> CorpusConfig:
    return CorpusConfig.model_validate(load_yaml(path))


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(load_yaml(path))


def config_hash(cfg: BaseModel) -> str:
    payload = json.dumps(
        cfg.model_dump(mode="json", by_alias=True), sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
