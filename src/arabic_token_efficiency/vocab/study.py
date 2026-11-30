"""Vocabulary-ceiling study: token reduction available from a budget of new tokens.

Methods (all tokenizer-only; no model is involved):

  merge_ext   continue BPE merges over the base tokenizer's token ids
  morph_ext   the same, but merges may not cross heuristic clitic boundaries
  word_ext    add the whole words with the largest frequency x (base tokens - 1)
  route_bpe   send Arabic-script spans to a new character BPE of K symbols
              (R-BPE-style reuse); everything else stays with the base tokenizer

For the three extension methods the budget is the number of *added* tokens. For
route_bpe it is the total size of the Arabic vocabulary, i.e. the number of
base-token ids that would have to be reassigned.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from ..config import BootstrapConfig, StrictModel, TokenizerSpec, config_hash, load_yaml
from ..datasets import load_corpus
from ..evaluation.stats import paired_ratio_ci, stream
from ..utils import (
    git_revision,
    hardware_info,
    package_versions,
    repo_root,
    set_seed,
    utc_now,
    write_json,
)
from . import bpe, parity, segment

Method = Literal[
    "merge_ext", "morph_ext", "word_ext", "route_bpe", "parity_minimax", "parity_weighted"
]
SPACE = ord(" ")


class FitMix(StrictModel):
    name: str
    parts: dict[str, int] = Field(description="fit variety -> number of characters to use")


class Condition(StrictModel):
    method: Method
    fit: str


class VocabStudyConfig(StrictModel):
    experiment: str
    kind: Literal["exploratory", "confirmatory"]
    hypothesis: str
    baseline: str
    seed: int = 20261129
    fit_manifest: str
    eval_manifests: list[str]
    split: Literal["dev", "heldout"]
    bases: list[TokenizerSpec]
    budgets: list[int]
    route_budgets: list[int]
    fits: list[FitMix]
    conditions: list[Condition]
    min_word_count: int = 2
    workers: int = 6
    bootstrap: BootstrapConfig = BootstrapConfig()
    output_dir: str
    artifact_dir: str

    @model_validator(mode="after")
    def _checks(self) -> VocabStudyConfig:
        if self.kind == "exploratory" and self.split == "heldout":
            raise ValueError("exploratory experiments must not read the held-out split")
        if any(b.backend != "hf_tokenizers" for b in self.bases):
            raise ValueError("bases must use the hf_tokenizers backend (token offsets are needed)")
        known = {f.name for f in self.fits}
        missing = {c.fit for c in self.conditions} - known
        if missing:
            raise ValueError(f"conditions reference unknown fits: {sorted(missing)}")
        if sorted(self.budgets) != self.budgets or sorted(self.route_budgets) != self.route_budgets:
            raise ValueError("budgets must be ascending")
        return self


def load_config(path: str | Path) -> VocabStudyConfig:
    return VocabStudyConfig.model_validate(load_yaml(path))


# --------------------------------------------------------------------------- fitting data


def word_counts(root: Path, fit_manifest: str, mix: FitMix, min_count: int) -> Counter[str]:
    manifest = json.loads((root / fit_manifest).read_text(encoding="utf-8"))
    files = {v["variety"]: root / v["file"] for v in manifest["varieties"]}
    counts: Counter[str] = Counter()
    for variety, n_chars in mix.parts.items():
        text = files[variety].read_text(encoding="utf-8")[:n_chars]
        counts.update(text.split())
    return Counter({w: c for w, c in counts.items() if c >= min_count})


def word_counts_by_variety(
    root: Path, fit_manifest: str, mix: FitMix, min_count: int
) -> dict[str, Counter[str]]:
    """Per-variety word counts over the same text that `word_counts` pools."""
    return {
        variety: word_counts(
            root, fit_manifest, FitMix(name=variety, parts={variety: n}), min_count
        )
        for variety, n in mix.parts.items()
    }


def _raw_tokenizer(spec: TokenizerSpec):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained(spec.source, revision=spec.revision)
    tok.no_truncation()
    tok.no_padding()
    return tok


def _segments(ids: list[int], offsets: list[tuple[int, int]], cuts: set[int]) -> list[list[int]]:
    """Split a token sequence wherever a clitic boundary falls between two tokens."""
    out: list[list[int]] = [[]]
    for i, tok_id in enumerate(ids):
        if i > 0 and offsets[i][0] in cuts and offsets[i - 1][1] <= offsets[i][0]:
            out.append([])
        out[-1].append(tok_id)
    return out


# --------------------------------------------------------------------------- training


def _train_condition(args) -> dict:
    spec_dump, method, fit_name, counts, n_merges, artifact_path = args
    if method.startswith("parity_"):
        tok = _raw_tokenizer(TokenizerSpec.model_validate(spec_dump))
        first_new = tok.get_vocab_size(with_added_tokens=True)
        corpora = {}
        for variety, variety_counts in counts.items():
            items = list(variety_counts.items())
            encs = tok.encode_batch([" " + w for w, _ in items], add_special_tokens=False)
            corpora[variety] = [(e.ids, c) for (_, c), e in zip(items, encs, strict=True)]
        merges, served = parity.train_parity(
            corpora, n_merges, first_new, mode=method.removeprefix("parity_")
        )
        artifact = {"merges": merges, "first_new_id": first_new, "served": served}
        Path(artifact_path).parent.mkdir(parents=True, exist_ok=True)
        Path(artifact_path).write_text(json.dumps(artifact), encoding="utf-8")
        return {
            "artifact": artifact_path,
            "n_learned": len(merges),
            "merges_served": {v: served.count(v) for v in sorted(set(served))},
        }
    words = list(counts.items())
    if method == "route_bpe":
        seqs = [([SPACE, *map(ord, w)], c) for w, c in words if segment._ARABIC_WORD.fullmatch(w)]
        alphabet = sorted({s for seq, _ in seqs for s in seq})
        first_new = 0x110000
        merges = bpe.train(seqs, n_merges - len(alphabet), first_new)
        artifact = {"alphabet": alphabet, "merges": merges, "first_new_id": first_new}
    else:
        spec = TokenizerSpec.model_validate(spec_dump)
        tok = _raw_tokenizer(spec)
        first_new = tok.get_vocab_size(with_added_tokens=True)
        encs = tok.encode_batch([" " + w for w, _ in words], add_special_tokens=False)
        if method == "word_ext":
            scored = [
                (c * (len(e.ids) - 1), tuple(e.ids)) for (_, c), e in zip(words, encs, strict=True)
            ]
            scored = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))
            artifact = {"units": [list(u) for _, u in scored[:n_merges]], "first_new_id": first_new}
        else:
            seqs = []
            for (w, c), e in zip(words, encs, strict=True):
                if method == "morph_ext":
                    cuts = {1 + x for x in segment.clitic_boundaries(w)}
                    seqs.extend((seg, c) for seg in _segments(e.ids, e.offsets, cuts))
                else:
                    seqs.append((e.ids, c))
            merges = bpe.train(seqs, n_merges, first_new)
            artifact = {"merges": merges, "first_new_id": first_new}
    Path(artifact_path).parent.mkdir(parents=True, exist_ok=True)
    Path(artifact_path).write_text(json.dumps(artifact), encoding="utf-8")
    return {
        "artifact": artifact_path,
        "n_learned": len(artifact.get("merges", artifact.get("units"))),
    }


# --------------------------------------------------------------------------- evaluation


class WordUnits:
    """Greedy longest-match replacement of whole-word token sequences by single tokens."""

    def __init__(self, units: list[list[int]], first_new_id: int):
        self.units = [tuple(u) for u in units]
        self.first_new_id = first_new_id

    def apply(self, ids: list[int], budget: int) -> list[int]:
        by_first: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
        for rank, unit in enumerate(self.units[:budget]):
            by_first.setdefault(unit[0], []).append((rank, unit))
        for cands in by_first.values():
            cands.sort(key=lambda c: -len(c[1]))
        out: list[int] = []
        i, n = 0, len(ids)
        while i < n:
            for rank, unit in by_first.get(ids[i], ()):
                if tuple(ids[i : i + len(unit)]) == unit:
                    out.append(self.first_new_id + rank)
                    i += len(unit)
                    break
            else:
                out.append(ids[i])
                i += 1
        return out

    def expand(self, ids: list[int]) -> list[int]:
        out: list[int] = []
        for x in ids:
            out.extend(self.units[x - self.first_new_id] if x >= self.first_new_id else (x,))
        return out


def _evaluate_extension(args) -> dict:
    """Token counts per sample and budget for one base tokenizer and one extension condition."""
    spec_dump, method, artifact_path, texts, budgets = args
    tok = _raw_tokenizer(TokenizerSpec.model_validate(spec_dump))
    artifact = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    first_new = artifact["first_new_id"]
    encs = tok.encode_batch(texts, add_special_tokens=False)
    counts = np.zeros((len(budgets), len(texts)), dtype=np.int32)
    used: list[set[int]] = [set() for _ in budgets]
    new_tokens = np.zeros(len(budgets), dtype=np.int64)
    roundtrip_failures = 0

    if method == "word_ext":
        table = WordUnits(artifact["units"], first_new)
        for s, enc in enumerate(encs):
            for b, budget in enumerate(budgets):
                out = table.apply(enc.ids, budget)
                counts[b, s] = len(out)
                fresh = [x for x in out if x >= first_new]
                used[b].update(fresh)
                new_tokens[b] += len(fresh)
                if b == len(budgets) - 1 and table.expand(out) != enc.ids:
                    roundtrip_failures += 1
    else:
        table = bpe.MergeTable([tuple(m) for m in artifact["merges"]], first_new)
        for s, (text, enc) in enumerate(zip(texts, encs, strict=True)):
            if method == "morph_ext":
                segs = _segments(enc.ids, enc.offsets, segment.word_boundaries(text))
            else:
                segs = [enc.ids]
            for b, budget in enumerate(budgets):
                # Merges are nested by rank, so a larger budget continues from the smaller one.
                segs = [table.apply(seg, budget) for seg in segs]
                counts[b, s] = sum(len(seg) for seg in segs)
                fresh = [x for seg in segs for x in seg if x >= first_new]
                used[b].update(fresh)
                new_tokens[b] += len(fresh)
            if [x for seg in segs for x in table.expand(seg)] != enc.ids:
                roundtrip_failures += 1
    return {
        "counts": counts,
        "types_used": [len(u) for u in used],
        "new_tokens": new_tokens.tolist(),
        "roundtrip_failures": roundtrip_failures,
        "base_counts": np.array([len(e.ids) for e in encs], dtype=np.int32),
    }


def _evaluate_route(args) -> dict:
    """Arabic-script spans through the routed character BPE, the rest through the base."""
    spec_dump, artifact_path, texts, budgets = args
    tok = _raw_tokenizer(TokenizerSpec.model_validate(spec_dump))
    artifact = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    alphabet = set(artifact["alphabet"])
    first_new = artifact["first_new_id"]
    table = bpe.MergeTable([tuple(m) for m in artifact["merges"]], first_new)
    merge_budgets = [max(0, k - len(alphabet)) for k in budgets]

    counts = np.zeros((len(budgets), len(texts)), dtype=np.int32)
    used: list[set[int]] = [set() for _ in budgets]
    arabic_tokens = np.zeros(len(budgets), dtype=np.int64)
    fallback_words = 0
    roundtrip_failures = 0
    cache: dict[str, list[list[int]]] = {}

    for s, text in enumerate(texts):
        rest: list[str] = []
        pos = 0
        for start, end in segment.arabic_runs(text):
            rest.append(text[pos:start])
            pos = end
            run = text[start:end]
            words = run.split(" ")
            pieces = [words[0]] if words[0] else []
            pieces += [" " + w for w in words[1:]]
            for piece in pieces:
                symbols = [ord(ch) for ch in piece]
                if not alphabet.issuperset(symbols):
                    fallback_words += 1
                    counts[:, s] += len(tok.encode(piece, add_special_tokens=False).ids)
                    continue
                if piece not in cache:
                    seq, per_budget = symbols, []
                    for mb in merge_budgets:
                        seq = table.apply(seq, mb)
                        per_budget.append(seq)
                    if table.expand(seq) != symbols:
                        roundtrip_failures += 1
                    cache[piece] = per_budget
                for b, seq in enumerate(cache[piece]):
                    counts[b, s] += len(seq)
                    arabic_tokens[b] += len(seq)
                    used[b].update(seq)
        rest.append(text[pos:])
        other = sum(
            len(e.ids) for e in tok.encode_batch([r for r in rest if r], add_special_tokens=False)
        )
        counts[:, s] += other
    return {
        "counts": counts,
        "types_used": [len(u) for u in used],
        "new_tokens": arabic_tokens.tolist(),
        "roundtrip_failures": roundtrip_failures,
        "fallback_words": fallback_words,
        "alphabet_size": len(alphabet),
    }


# --------------------------------------------------------------------------- driver


def run(cfg: VocabStudyConfig, root: Path | None = None) -> dict:
    root = root or repo_root()
    code = git_revision()
    set_seed(cfg.seed)
    corpora = []
    for m in cfg.eval_manifests:
        df = load_corpus(root / m, root)
        df = df[df["split"] == cfg.split].copy()
        df["corpus"] = json.loads((root / m).read_text(encoding="utf-8"))["name"]
        corpora.append(df)
    corpus = pd.concat(corpora, ignore_index=True)
    texts = list(corpus["text"])

    fits = {f.name: word_counts(root, cfg.fit_manifest, f, cfg.min_word_count) for f in cfg.fits}
    by_variety = {
        f.name: word_counts_by_variety(root, cfg.fit_manifest, f, cfg.min_word_count)
        for f in cfg.fits
        if any(c.fit == f.name and c.method.startswith("parity_") for c in cfg.conditions)
    }
    artifact_dir = root / cfg.artifact_dir
    max_budget = max(cfg.budgets)

    train_jobs, eval_jobs, labels = [], [], []
    for cond in cfg.conditions:
        if cond.method == "route_bpe":
            path = str(artifact_dir / f"route_bpe__{cond.fit}.json")
            train_jobs.append(
                (None, "route_bpe", cond.fit, fits[cond.fit], max(cfg.route_budgets), path)
            )
            for spec in cfg.bases:
                eval_jobs.append(("route", (spec.model_dump(), path, texts, cfg.route_budgets)))
                labels.append((cond.method, cond.fit, spec.name, cfg.route_budgets))
        else:
            for spec in cfg.bases:
                path = str(artifact_dir / f"{cond.method}__{cond.fit}__{spec.name}.json")
                train_jobs.append(
                    (
                        spec.model_dump(),
                        cond.method,
                        cond.fit,
                        by_variety[cond.fit]
                        if cond.method.startswith("parity_")
                        else fits[cond.fit],
                        max_budget,
                        path,
                    )
                )
                eval_jobs.append(
                    ("ext", (spec.model_dump(), cond.method, path, texts, cfg.budgets))
                )
                labels.append((cond.method, cond.fit, spec.name, cfg.budgets))

    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        trained = list(pool.map(_train_condition, train_jobs))
        results = list(pool.map(_dispatch_eval, eval_jobs))

    base_counts: dict[str, np.ndarray] = {}
    for (method, _fit, base, _), res in zip(labels, results, strict=True):
        if method != "route_bpe":
            base_counts.setdefault(base, res["base_counts"])

    groups = corpus.groupby(["corpus", "variety"], sort=True).indices
    clusters = corpus["cluster"].to_numpy()
    b = cfg.bootstrap
    rows, long_frames, diagnostics = [], [], []
    for (method, fit, base, budgets), res in zip(labels, results, strict=True):
        raw = base_counts[base]
        diagnostics.append(
            {
                "method": method,
                "fit": fit,
                "base": base,
                "roundtrip_failures": int(res["roundtrip_failures"]),
                "fallback_words": int(res.get("fallback_words", 0)),
                "alphabet_size": res.get("alphabet_size"),
            }
        )
        for bi, budget in enumerate(budgets):
            new = res["counts"][bi]
            long_frames.append(
                pd.DataFrame(
                    {
                        "sample_id": corpus["sample_id"],
                        "method": method,
                        "fit": fit,
                        "base": base,
                        "budget": budget,
                        "n_tokens": new,
                        "n_tokens_base": raw,
                    }
                )
            )
            for (corp, variety), idx in groups.items():
                ci = paired_ratio_ci(
                    new[idx],
                    raw[idx],
                    stream(cfg.seed, "vocab", method, fit, base, budget, corp, variety),
                    b.n_resamples,
                    b.confidence,
                    clusters=clusters[idx],
                )
                rows.append(
                    {
                        "method": method,
                        "fit": fit,
                        "base": base,
                        "budget": budget,
                        "corpus": corp,
                        "variety": variety,
                        "n_samples": ci.n,
                        "n_clusters": ci.n_clusters,
                        "tokens_base": int(raw[idx].sum()),
                        "tokens_new": int(new[idx].sum()),
                        "reduction": 1 - ci.estimate,
                        "ci_low": 1 - ci.high,
                        "ci_high": 1 - ci.low,
                        "types_used_all_dev": res["types_used"][bi],
                        "new_token_share_all_dev": res["new_tokens"][bi] / int(new.sum()),
                    }
                )
    summary = pd.DataFrame(rows)

    out = root / cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(long_frames, ignore_index=True).to_parquet(out / "per_sample.parquet", index=False)
    corpus[["sample_id", "corpus", "variety", "parallel_id"]].to_csv(
        out / "samples.csv", index=False
    )
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "diagnostics.csv", index=False)
    pd.DataFrame(
        [
            {
                "fit": f.name,
                "word_types": len(fits[f.name]),
                "word_tokens": sum(fits[f.name].values()),
            }
            for f in cfg.fits
        ]
    ).to_csv(out / "fits.csv", index=False)
    write_json(
        out / "run.json",
        {
            "experiment": cfg.experiment,
            "kind": cfg.kind,
            "hypothesis": cfg.hypothesis,
            "baseline": cfg.baseline,
            "created_utc": utc_now(),
            "config_hash": config_hash(cfg),
            "config": cfg.model_dump(mode="json"),
            "code": code,
            "hardware": hardware_info(),
            "packages": package_versions(("tokenizers", "transformers", "numpy", "pandas")),
            "n_samples": int(len(corpus)),
            "trained": trained,
            "artifacts": ["summary.csv", "diagnostics.csv", "fits.csv", "samples.csv", "run.json"],
        },
    )
    return {"output_dir": str(out), "summary": summary, "diagnostics": pd.DataFrame(diagnostics)}


def _dispatch_eval(job) -> dict:
    kind, args = job
    return _evaluate_route(args) if kind == "route" else _evaluate_extension(args)
