"""Downstream persona-conditioned LLM copywriting brief builder with HITL enforcement."""

from __future__ import annotations

from dataclasses import dataclass

from train_and_gate import GateDecision

PERSONA_COPY_GUIDELINES: dict[str, dict[str, str]] = {
    "evidence_seeker": {
        "angle": "Lead with verifiable specifications, test metrics, and transparent sourcing.",
        "avoid": "Unsubstantiated claims, vague superlatives, or emotional exaggeration.",
    },
    "quiet_quality_buyer": {
        "angle": "Highlight craftsmanship, tactile materials, and understated longevity.",
        "avoid": "Hype phrasing, aggressive urgency countdowns, or loud promotional clichés.",
    },
    "value_focused_buyer": {
        "angle": "Emphasize durability, low maintenance, warranty coverage, and cost-per-use.",
        "avoid": "Abstract prestige language detached from practical daily utility.",
    },
}


class ModelGateBlockedError(RuntimeError):
    """Raised when downstream copy generation attempts to use a NO-GO gated model."""


@dataclass(frozen=True)
class CopywritingBrief:
    language: str
    persona_cluster: str
    product_name: str
    copy_angle: str
    guardrails_avoid: str
    dry_run: bool = True
    human_approval_required: bool = True


def build_copywriting_brief(
    gate_decision: GateDecision,
    persona_cluster: str,
    product_name: str,
) -> CopywritingBrief:
    """Enforce that only GO-approved models feed the downstream LLM copywriting prompt."""
    if gate_decision.status != "GO":
        raise ModelGateBlockedError(
            f"Cannot generate automated copy for language '{gate_decision.language}': "
            f"model gate is {gate_decision.status} ({', '.join(gate_decision.reasons)})."
        )

    guide = PERSONA_COPY_GUIDELINES.get(persona_cluster)
    if not guide:
        raise ValueError(f"Unsupported persona_cluster: '{persona_cluster}'")

    return CopywritingBrief(
        language=gate_decision.language,
        persona_cluster=persona_cluster,
        product_name=product_name,
        copy_angle=guide["angle"],
        guardrails_avoid=guide["avoid"],
        dry_run=True,
        human_approval_required=True,
    )
