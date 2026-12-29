"""Leak-free supervised NLP training and per-language Go/No-Go production gating."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from persona_features import NeutralLinguisticFeatures


@dataclass(frozen=True)
class GatePolicy:
    min_samples_per_language: int = 12
    min_samples_per_class: int = 4
    min_macro_f1: float = 0.70
    min_per_class_f1: float = 0.50
    max_overfit_gap: float = 0.15


@dataclass(frozen=True)
class GateDecision:
    language: str
    status: str  # "GO" | "NO-GO"
    reasons: list[str]
    sample_count: int
    class_distribution: dict[str, int]
    weighted_f1: float | None = None
    macro_f1: float | None = None
    test_accuracy: float | None = None
    overfit_gap: float | None = None
    per_class_f1: dict[str, float] | None = None


def load_reviews(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_classifier_pipeline() -> Pipeline:
    """Leak-free pipeline combining TF-IDF n-grams with neutral linguistic signals."""
    features = FeatureUnion(
        transformer_list=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "neutral_signals",
                Pipeline(
                    steps=[
                        ("extract", NeutralLinguisticFeatures()),
                        ("scale", StandardScaler()),
                    ]
                ),
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("features", features),
            ("clf", LinearSVC(C=0.5, class_weight="balanced", random_state=42)),
        ]
    )


def evaluate_language_gate(
    language: str,
    rows: list[dict[str, str]],
    policy: GatePolicy | None = None,
) -> tuple[GateDecision, Pipeline | None]:
    policy = policy or GatePolicy()
    texts = [r["review_text"] for r in rows]
    labels = [r["persona_cluster"] for r in rows]
    counts = dict(sorted(Counter(labels).items()))
    reasons: list[str] = []

    # Gate 1: Minimum sample mass & per-class support
    if len(rows) < policy.min_samples_per_language:
        reasons.append(
            f"insufficient_sample_mass: {len(rows)} < {policy.min_samples_per_language}"
        )

    low_classes = {cls: cnt for cls, cnt in counts.items() if cnt < policy.min_samples_per_class}
    if len(counts) < 2 or low_classes:
        reasons.append(
            f"insufficient_per_class_support: {low_classes or counts} (min {policy.min_samples_per_class}/class)"
        )

    if reasons:
        return (
            GateDecision(
                language=language,
                status="NO-GO",
                reasons=reasons,
                sample_count=len(rows),
                class_distribution=counts,
            ),
            None,
        )

    # Leak-free stratified split (fit strictly on training fold)
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.33,
        random_state=42,
        stratify=labels,
    )

    pipeline = build_classifier_pipeline()
    pipeline.fit(X_train, y_train)

    train_acc = float(accuracy_score(y_train, pipeline.predict(X_train)))
    y_pred = pipeline.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    overfit_gap = round(train_acc - test_acc, 4)

    sorted_labels = sorted(counts.keys())
    per_class_scores = f1_score(y_test, y_pred, labels=sorted_labels, average=None, zero_division=0)
    per_class_f1 = {lbl: round(float(score), 4) for lbl, score in zip(sorted_labels, per_class_scores)}
    weighted_f1 = round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4)
    macro_f1 = round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4)

    # Gate 2: Overfitting ceiling
    if overfit_gap > policy.max_overfit_gap:
        reasons.append(f"overfit_gap_exceeded: {overfit_gap:.4f} > {policy.max_overfit_gap:.4f}")

    # Gate 3: Macro F1 & Per-class floor (prevents silent minority-class recall collapse)
    if macro_f1 < policy.min_macro_f1:
        reasons.append(f"macro_f1_below_threshold: {macro_f1:.4f} < {policy.min_macro_f1:.4f}")

    weak_classes = {lbl: sc for lbl, sc in per_class_f1.items() if sc < policy.min_per_class_f1}
    if weak_classes:
        reasons.append(f"per_class_f1_collapse: {weak_classes} (< {policy.min_per_class_f1:.2f})")

    status = "GO" if not reasons else "NO-GO"
    decision = GateDecision(
        language=language,
        status=status,
        reasons=reasons or ["all_gates_passed"],
        sample_count=len(rows),
        class_distribution=counts,
        weighted_f1=weighted_f1,
        macro_f1=macro_f1,
        test_accuracy=round(test_acc, 4),
        overfit_gap=overfit_gap,
        per_class_f1=per_class_f1,
    )
    return decision, (pipeline if status == "GO" else None)


def evaluate_all_languages(csv_path: Path, policy: GatePolicy | None = None) -> dict[str, Any]:
    rows = load_reviews(csv_path)
    by_lang: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_lang.setdefault(row["language"].strip().lower(), []).append(row)

    report: dict[str, Any] = {}
    for lang, lang_rows in sorted(by_lang.items()):
        decision, _ = evaluate_language_gate(lang, lang_rows, policy=policy)
        report[lang] = asdict(decision)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train persona classifier and enforce Go/No-Go gate.")
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_reviews.csv"))
    args = parser.parse_args()

    report = evaluate_all_languages(args.data)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
