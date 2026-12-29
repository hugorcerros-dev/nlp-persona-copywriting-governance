"""Unit tests for NLP buyer-persona feature extraction, Go/No-Go gating, and HITL copy pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from copy_pipeline import ModelGateBlockedError, build_copywriting_brief
from persona_features import extract_neutral_signals
from train_and_gate import GatePolicy, evaluate_language_gate, load_reviews


class TestPersonaGovernance(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = load_reviews(ROOT / "data" / "synthetic_reviews.csv")
        self.en_rows = [r for r in self.rows if r["language"] == "en"]
        self.nl_rows = [r for r in self.rows if r["language"] == "nl"]

    def test_neutral_linguistic_signals_distinguish_intents(self) -> None:
        evidence = extract_neutral_signals("Please share the ISO lab test report and audit proof?")
        quiet = extract_neutral_signals("Simply clean craftsmanship and understated finish.")
        value = extract_neutral_signals("Durable family utility with fair price and long-term savings.")

        self.assertGreater(evidence[0], quiet[0])  # verification_density
        self.assertEqual(evidence[3], 1.0)         # inquiry_marker
        self.assertGreater(quiet[1], value[1])     # tone_signals
        self.assertGreater(value[2], evidence[2])  # value_focus

    def test_english_model_passes_all_gates_on_synthetic_data(self) -> None:
        decision, model = evaluate_language_gate("en", self.en_rows)
        self.assertEqual(decision.status, "GO", f"Expected GO, got {decision}")
        self.assertIsNotNone(model)
        self.assertLessEqual(decision.overfit_gap, 0.15)
        self.assertGreaterEqual(decision.macro_f1, 0.70)

    def test_dutch_model_blocked_by_insufficient_sample_mass_gate(self) -> None:
        decision, model = evaluate_language_gate("nl", self.nl_rows)
        self.assertEqual(decision.status, "NO-GO")
        self.assertIsNone(model)
        self.assertTrue(any("insufficient_sample_mass" in r for r in decision.reasons))

    def test_copywriting_pipeline_blocks_nogo_language_and_enforces_hitl(self) -> None:
        nl_decision, _ = evaluate_language_gate("nl", self.nl_rows)
        with self.assertRaises(ModelGateBlockedError):
            build_copywriting_brief(nl_decision, "quiet_quality_buyer", "Merino Crewneck")

        en_decision, _ = evaluate_language_gate("en", self.en_rows)
        brief = build_copywriting_brief(en_decision, "evidence_seeker", "Merino Crewneck")
        self.assertTrue(brief.dry_run)
        self.assertTrue(brief.human_approval_required)

    def test_strict_policy_blocks_when_sample_threshold_is_raised(self) -> None:
        strict = GatePolicy(min_samples_per_language=300, min_samples_per_class=30)
        decision, model = evaluate_language_gate("en", self.en_rows, policy=strict)
        self.assertEqual(decision.status, "NO-GO")
        self.assertIsNone(model)


if __name__ == "__main__":
    unittest.main()
