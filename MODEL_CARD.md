# Model Card — Multilingual Buyer-Persona Classifier & Go/No-Go Governance

## 1. Model Purpose & Intended Use

- **Task:** 3-class supervised NLP classification assigning customer reviews/comments to neutral buyer-persona clusters (`evidence_seeker`, `quiet_quality_buyer`, `value_focused_buyer`).
- **Downstream Consumer:** Feeds structured persona + sentiment context into a Human-in-the-Loop (HITL) LLM product-copywriting workflow (`dry_run = true`, human sign-off required prior to publication).
- **Out-of-Scope Uses:** Individual user profiling, automated ad targeting on personal identifiers, or unsupervised copy publishing without human review.

---

## 2. Production Acceptance Criteria (Go / No-Go Gate)

A candidate model version is promoted to production **only if all five gates pass**:

| Gate | Metric / Rule | Threshold | Action on Failure |
|---|---|---|---|
| **G1. Sample Mass** | Total labeled rows per language cluster & minimum per class | `>= 300` rows/language and `>= 30` rows/class | **HARD NO-GO** — Block language-specific model; route to human review or baseline fallback |
| **G2. Generalization (Overfitting)** | `train_accuracy - test_accuracy` | `<= 0.15` (target `<= 0.05`) | **NO-GO** — Increase regularization or reduce feature dimensionality |
| **G3. Per-Class Recall / F1** | Per-class F1 on held-out 25% stratified split | `>= 0.70` (`>= 0.85` target; no single class `< 0.50`) | **NO-GO / CONDITIONAL** — Reject candidates that inflate accuracy while collapsing a minority class |
| **G4. Leakage Hygiene** | Preprocessing fit strictly inside `Pipeline` on training fold only | Zero pre-split resampling (`SMOTE` disabled before split) | **HARD NO-GO** — Invalidate run and retrain |
| **G5. Human Validation Audit** | Stratified manual review sample (up to 100 predictions) | Precision `>= 90%` = **GO**; `80–89%` = Conditional; `< 80%` = **NO-GO** | Halt rollout and recalibrate labeling rubric |

---

## 3. Historical Evaluation Summary (30,775-Comment Multilingual Corpus)

Benchmark outcomes from offline experiments across EN/DE (`N = 22,127`), ES/IT/PT (`N = 487`), and NL/BE (`N = 40`):

| Candidate Version | Language Scope | Weighted F1 | Macro F1 | Test Acc | Overfit Gap (`train - test`) | Per-Class F1 (`evidence` / `quality` / `value`) | Governance Decision |
|---|---|---:|---:|---:|---:|---|---|
| **Multilingual MiniLM (`paraphrase-multilingual-MiniLM-L12-v2`) + LinearSVC** | EN/DE (25% test, `n = 5,532`) | **0.7185** | **0.6751** | **0.7162** | **0.0015** | `0.759 / 0.752 / 0.514` | **GO (Primary Production Candidate)** — Strongest generalization, near-zero overfitting |
| Multilingual MiniLM + LogisticRegression | EN/DE (`n = 5,532`) | 0.6957 | 0.6567 | 0.6862 | -0.0004 | `0.742 / 0.718 / 0.510` | **SHADOW / BACKUP** — Clean calibration, slightly lower F1 than LinearSVC |
| TF-IDF + Regularized RandomForest (Baseline EN) | EN/DE (`n = 5,532`) | 0.6306 | 0.6217 | 0.6294 | **0.0309** | `0.632 / 0.644 / 0.590` | **PASS (Lightweight CPU Baseline)** — Cut overfitting **32%** vs. unregularized baseline (`0.046 -> 0.031`) |
| TF-IDF + RandomForest (All Languages Baseline) | All (`N = 30,775`) | 0.6130 | — | 0.6130 | 0.0460 | — | **SUPERSEDED** — Replaced by regularized & embedding pipelines |
| TF-IDF + RandomForest (Aggressive Class Weights) | EN/DE (`n = 5,532`) | 0.5537 | 0.5526 | 0.5927 | 0.0310 | `0.406 / 0.680 / 0.572` | **REJECTED (NO-GO)** — Damaged `evidence_seeker` recall/F1 (`0.632 -> 0.406`) |
| TF-IDF + RandomForest (ES/IT/PT Specialized) | ES/IT/PT (`N = 487`) | 0.5900 | — | 0.5920 | 0.0310 | `0.645 / — / 0.590` | **CONDITIONAL (HITL Only)** — Acceptable for assisted drafting; requires human review |
| TF-IDF + RandomForest (NL/BE Specialized) | NL/BE (`N = 40`) | N/A | N/A | N/A | N/A | Blocked (`85%` single class, `1` minority row) | **HARD NO-GO (Blocked)** — Insufficient sample mass for safe generalization |

---

## 4. Key Governance Lessons & Bug Post-Mortems

1. **Pre-split resampling silently inflates metrics:** Disabling SMOTE prior to train/test splitting prevented synthetic nearest neighbors from leaking across folds and exposed true generalization performance.
2. **Audit `ColumnTransformer` feature drop-through:** Setting `remainder="drop"` silently excluded newly engineered domain columns until explicitly registered in the transformer schema—proving that automated schema tests must accompany every feature change.
3. **Neutral, non-sensitive feature design:** Replacing ad-hoc psychological labels with neutral linguistic signals (`tone_signals`, `intent_markers`, `verification_density`, `value_focus`) preserves predictive power while keeping model explanations auditable and GDPR-appropriate.
4. **Operational drift alerts:** Automated labeling queues trigger review when class distribution shifts by `> 15%` or low-confidence rejections exceed `30%`.
