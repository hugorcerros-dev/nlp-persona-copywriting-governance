"""Neutral, GDPR-safe linguistic feature extraction for buyer-persona classification.

Avoids sensitive psychological labels in favor of transparent, auditable text signals:
- tone_signals: understated/calm craftsmanship phrasing
- intent_markers: verification/evidence requests and budget/practicality focus
- verification_density: technical/audit/proof token ratio
- value_focus: durability, household utility, and cost-per-use token ratio
"""

from __future__ import annotations

import re
from typing import Iterable

from sklearn.base import BaseEstimator, TransformerMixin

VERIFICATION_TERMS = {
    "audit", "benchmark", "certificering", "certification", "compliance", "data",
    "documentation", "evidence", "facts", "independent", "iso", "lab", "measurable",
    "metrics", "proof", "report", "specification", "specifications", "statistics",
    "study", "supply", "technical", "test", "testresultaten", "transparent", "verifiable",
    "verify",
}

TONE_CRAFT_TERMS = {
    "afwerking", "balanced", "calm", "clean", "comfortable", "craftsmanship", "detail",
    "effortless", "elegance", "finish", "finished", "gewoon", "intentionally", "quiet",
    "refined", "reliability", "rustige", "simple", "simply", "stitching", "subtle",
    "subtiel", "tactile", "thoughtful", "tijdloos", "understated",
}

VALUE_PRACTICAL_TERMS = {
    "budget", "cheaper", "cost", "daily", "dependable", "durability", "durable", "euro",
    "everyday", "fair", "fairly", "family", "heavy", "household", "lasts", "long-term",
    "maintain", "maintenance", "practical", "price", "priced", "replacements", "return",
    "saves", "savings", "sensible", "smart", "utility", "value", "warranty", "weekdays",
    "weekly",
}

TOKEN_RE = re.compile(r"[a-zA-Z0-9\-]+")


def extract_neutral_signals(text: str) -> list[float]:
    """Return 5 neutral numeric features for a single review string."""
    tokens = TOKEN_RE.findall((text or "").lower())
    n = max(len(tokens), 1)

    verification_hits = sum(1 for t in tokens if t in VERIFICATION_TERMS)
    tone_hits = sum(1 for t in tokens if t in TONE_CRAFT_TERMS)
    value_hits = sum(1 for t in tokens if t in VALUE_PRACTICAL_TERMS)
    question_marker = 1.0 if "?" in (text or "") else 0.0

    return [
        verification_hits / n,  # verification_density (intent_marker)
        tone_hits / n,          # tone_signals (craftsmanship/understated ratio)
        value_hits / n,         # value_focus (intent_marker: budget/practicality)
        question_marker,        # inquiry_marker
        float(len(tokens)),     # word_count
    ]


class NeutralLinguisticFeatures(BaseEstimator, TransformerMixin):
    """scikit-learn compatible transformer outputting strictly neutral linguistic signals."""

    feature_names_ = [
        "verification_density",
        "tone_signals",
        "value_focus",
        "inquiry_marker",
        "word_count",
    ]

    def fit(self, X: Iterable[str], y=None) -> "NeutralLinguisticFeatures":
        return self

    def transform(self, X: Iterable[str]) -> list[list[float]]:
        return [extract_neutral_signals(str(row)) for row in X]
