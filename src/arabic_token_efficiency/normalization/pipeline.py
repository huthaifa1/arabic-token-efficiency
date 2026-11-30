"""Compose transforms into a pipeline that records what each step changed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .transforms import REGISTRY, Risk, Transform, get

_RISK_ORDER: dict[str, int] = {"none": 0, "low": 1, "medium": 2, "high": 3}

CONSERVATIVE = ("nfc", "presentation_forms", "strip_tatweel", "strip_invisible", "whitespace")


@dataclass(frozen=True)
class NormalizationResult:
    text: str
    applied: tuple[str, ...] = field(default_factory=tuple)

    @property
    def changed(self) -> bool:
        return bool(self.applied)


class Pipeline:
    def __init__(self, transforms: Sequence[str], name: str | None = None):
        self.transforms: tuple[Transform, ...] = tuple(get(t) for t in transforms)
        self.name = name or "+".join(transforms) or "identity"

    @property
    def max_risk(self) -> Risk:
        if not self.transforms:
            return "none"
        return max((t.risk for t in self.transforms), key=_RISK_ORDER.__getitem__)

    @property
    def canonical_only(self) -> bool:
        return all(t.reversibility == "canonical" for t in self.transforms)

    def apply(self, text: str) -> NormalizationResult:
        applied: list[str] = []
        for t in self.transforms:
            out = t(text)
            if out != text:
                applied.append(t.name)
                text = out
        return NormalizationResult(text, tuple(applied))

    def __call__(self, text: str) -> str:
        return self.apply(text).text


def conservative() -> Pipeline:
    return Pipeline(CONSERVATIVE, name="conservative")


def describe_registry() -> list[dict[str, str]]:
    return [
        {
            "transform": t.name,
            "reversibility": t.reversibility,
            "risk": t.risk,
            "description": t.description,
            "cautions": t.cautions,
        }
        for t in REGISTRY.values()
    ]
