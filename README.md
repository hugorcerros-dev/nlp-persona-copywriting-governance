# NLP Buyer-Persona Classification & LLM Copywriting Governance

A **Model Evaluation & Go/No-Go Production Gating** showcase demonstrating how to govern supervised multilingual NLP classifiers before they feed an automated LLM product-copywriting workflow.

Built from lessons learned training and auditing multilingual buyer-persona models across **30,000+ comments/reviews (EN / ES / NL)**—where the hardest Product Owner AI decisions were **what NOT to ship**:
- Disabling pre-split oversampling (SMOTE) to eliminate TF-IDF data leakage.
- Cutting train/test overfitting by **32%** (`0.046 -> 0.031`) via tree regularization before graduating to multilingual sentence embeddings + `LinearSVC` (`0.7185` Weighted F1, `0.0015` overfitting gap).
- **Rejecting candidate versions that harmed minority-class recall** (e.g., aggressive class-weight shifts that dropped one segment's F1 from `0.632` to `0.406`).
- **Blocking the Dutch (`nl`) specialized model from production** due to insufficient labeled sample mass (`N = 40`, severe class imbalance) instead of shipping a brittle classifier.

> **Privacy & Reproducibility Notice:** No real user comments, scraped social media data, or commercial brand assets are included in this repository. All experiments can be reproduced locally using the included **synthetic dataset** (`data/synthetic_reviews.csv`, 21 invented product reviews across EN, ES, and NL).

---

## End-to-End Pipeline & Quality Gate Architecture

```mermaid
graph LR
    R["Multilingual Product Reviews<br/>(EN / ES / NL)"] --> F["Neutral Linguistic Features<br/>(tone_signals · intent_markers)"]
    F --> C["Supervised NLP Classifier<br/>(TF-IDF + LinearSVC / RF)"]
    C --> G{"Go / No-Go Quality Gate<br/>(Min Support · Macro/Class F1 · Overfit <= 0.15)"}
    G -->|PASS / GO| S["Buyer Persona Segmentation<br/>(persona_cluster)"]
    G -->|FAIL / NO-GO| B["Blocked from Production<br/>(Fallback to Human / Baseline)"]
    S --> L["LLM Copywriting Brief<br/>(HITL dry_run=true)"]
    L --> H["Human Reviewer Sign-Off"]
```

---

## Repository Structure

| Path | Description |
|---|---|
| [`MODEL_CARD.md`](MODEL_CARD.md) | Full governance record: benchmark table across model generations, per-language Go/No-Go decisions, rejected experiments, and Human-in-the-Loop audit thresholds. |
| [`src/persona_features.py`](src/persona_features.py) | Neutral, GDPR-safe linguistic feature extractor (`tone_signals`, `intent_markers`, `verification_density`, `value_focus`, `word_count`). |
| [`src/train_and_gate.py`](src/train_and_gate.py) | Leak-free `scikit-learn` `ColumnTransformer` training pipeline + deterministic per-language Go/No-Go gate emitting JSON decisions. |
| [`src/copy_pipeline.py`](src/copy_pipeline.py) | Downstream persona-to-copy brief builder enforcing gate verification (`status == "GO"`) and `human_approval_required = True`. |
| [`data/synthetic_reviews.csv`](data/synthetic_reviews.csv) | 100% synthetic example dataset (EN / ES / NL) designed to demonstrate both a passing gate and an automatic low-data `NO-GO` block on `nl`. |
| [`tests/test_gating.py`](tests/test_gating.py) | Unit tests verifying feature extraction, leak-free training, low-data `NO-GO` blocking, recall-regression rejection, and HITL copy gating. |

---

## Quick Start

```bash
git clone https://github.com/hugorcerros-dev/nlp-persona-copywriting-governance.git
cd nlp-persona-copywriting-governance
pip install -r requirements.txt

# 1. Run training & per-language Go/No-Go gate on the synthetic dataset
python src/train_and_gate.py --data data/synthetic_reviews.csv

# 2. Run the full governance test suite
python -m unittest discover -s tests -v
```

---

## License

MIT © 2026 Hugo Cerros
