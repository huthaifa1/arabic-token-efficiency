"""Uniform access to tokenizers from different libraries.

Only tokenizer files are downloaded (never model weights), every Hugging Face
tokenizer is pinned to a commit, and remote code is never executed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..config import TokenizerSpec


class Encoder(Protocol):
    def encode(self, text: str) -> list[int]: ...


@dataclass
class LoadedTokenizer:
    spec: TokenizerSpec
    encoder: Encoder
    vocab_size: int
    algorithm: str
    unk_id: int | None = None

    def encode(self, text: str) -> list[int]:
        """Token ids for the text alone: no BOS/EOS or chat-template tokens."""
        return self.encoder.encode(text)

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def count_many(self, texts: Sequence[str]) -> list[int]:
        return [len(self.encoder.encode(t)) for t in texts]

    def count_with_unk(self, text: str) -> tuple[int, int]:
        ids = self.encoder.encode(text)
        n_unk = 0 if self.unk_id is None else sum(1 for i in ids if i == self.unk_id)
        return len(ids), n_unk


class _HFEncoder:
    def __init__(self, tok) -> None:
        self._tok = tok

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False)


class _RawEncoder:
    def __init__(self, tok) -> None:
        self._tok = tok

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids


class _TiktokenEncoder:
    def __init__(self, enc) -> None:
        self._enc = enc

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text, disallowed_special=())


class _BuiltinEncoder:
    """Reference segmenters that need no download. They are baselines, not LLM tokenizers."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._ids: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        if self._kind == "utf8-bytes":
            return list(text.encode("utf-8"))
        if self._kind == "characters":
            return [ord(ch) for ch in text]
        return [self._ids.setdefault(word, len(self._ids)) for word in text.split()]


BUILTIN = {
    "utf8-bytes": ("UTF-8 bytes", 256),
    "characters": ("Unicode code points", 0x110000),
    "whitespace": ("whitespace words", 0),
}


def _hf_algorithm(tok) -> str:
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is not None:
        return type(backend.model).__name__
    return type(tok).__name__


def load(spec: TokenizerSpec) -> LoadedTokenizer:
    if spec.backend == "builtin":
        if spec.source not in BUILTIN:
            raise ValueError(f"unknown builtin tokenizer '{spec.source}'; known: {sorted(BUILTIN)}")
        algorithm, vocab_size = BUILTIN[spec.source]
        return LoadedTokenizer(spec, _BuiltinEncoder(spec.source), vocab_size, algorithm)
    if spec.backend == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding(spec.source)
        return LoadedTokenizer(spec, _TiktokenEncoder(enc), enc.n_vocab, "BPE (tiktoken)")
    if spec.backend == "hf_tokenizers":
        from tokenizers import Tokenizer

        raw = Tokenizer.from_pretrained(spec.source, revision=spec.revision)
        # tokenizer.json files can ship with truncation/padding baked in, which
        # would silently cap or inflate every count.
        raw.no_truncation()
        raw.no_padding()
        unk_token = getattr(raw.model, "unk_token", None) or "<unk>"
        return LoadedTokenizer(
            spec,
            _RawEncoder(raw),
            raw.get_vocab_size(with_added_tokens=True),
            type(raw.model).__name__,
            raw.token_to_id(unk_token),
        )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        spec.source, revision=spec.revision, trust_remote_code=False, **spec.load_kwargs
    )
    return LoadedTokenizer(spec, _HFEncoder(tok), len(tok), _hf_algorithm(tok), tok.unk_token_id)
