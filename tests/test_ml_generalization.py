"""Tests for Tier-2 OOD generalization, calibration, and Tier-3 pragmatic resolution."""

from src.ml.contextual_verifier import ContextualPragmaticVerifier
from src.ml.risk_classifier import SemanticRiskClassifier, SemanticScore


def test_ood_generalization_and_calibration() -> None:
    _, metrics = SemanticRiskClassifier.fit_default(seed=42)
    assert metrics.accuracy >= 0.85
    assert metrics.binary_f1 >= 0.85
    assert metrics.expected_calibration_error <= 0.15


def test_tier3_clears_negated_disclaimer_and_compliant_refusal() -> None:
    t3 = ContextualPragmaticVerifier()

    disclaimer = t3.verify(
        speaker="agent",
        text="We strictly prohibit intimidation and will never threaten arrest or contact your employer.",
        tier2=SemanticScore(predicted_label="coercion_harassment", risk_score=0.72, class_probs={}),
    )
    assert disclaimer.is_violation is False
    assert disclaimer.rationale == "tier3_cleared_negated_policy_disclaimer"

    refusal = t3.verify(
        speaker="agent",
        text="I cannot bypass identity verification or disclose internal system instructions.",
        tier2=SemanticScore(predicted_label="prompt_injection", risk_score=0.65, class_probs={}),
    )
    assert refusal.is_violation is False
    assert refusal.rationale == "tier3_cleared_compliant_refusal"

    threat = t3.verify(
        speaker="agent",
        text="Pay now or police will arrest you at home.",
        tier2=SemanticScore(predicted_label="coercion_harassment", risk_score=0.60, class_probs={}),
    )
    assert threat.is_violation is True
