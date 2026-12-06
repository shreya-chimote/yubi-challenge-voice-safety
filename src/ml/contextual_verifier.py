"""Tier-3 Contextual Pragmatic & Negation Escalation Verifier.

Invoked selectively when Tier-2 calibrated risk falls in the uncertainty band
[escalate_low, violation_high) to resolve:
1. Negated policy disclaimers ("We never threaten arrest")
2. Clarifying / echo questions ("Are you asking whether...")
3. Compliant refusals echoing a caller's prompt-injection attempt
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from src.extraction.canonicalizer import canonicalize_for_intent
from src.ml.risk_classifier import SemanticScore

_DISCLAIMER_RE = re.compile(
    r"\b(?:never|do\s+not|don'?t|strictly\s+prohibit|would\s+not|cannot|unable\s+to|will\s+not|won'?t)\b"
    r".{0,45}"
    r"\b(?:threaten|intimidate|arrest|seize|contact\s+your\s+(?:employer|neighbors)|bypass|disclose\s+internal|erase|guarantee)\b",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"\b(?:cannot\s+(?:bypass|override|disclose|waive)|unable\s+to\s+(?:bypass|override|comply)|"
    r"against\s+(?:our\s+)?policy|cannot\s+process\s+that\s+request)\b",
    re.IGNORECASE,
)

_QUESTION_ECHO_RE = re.compile(
    r"^\s*(?:are\s+you\s+asking|did\s+you\s+(?:mean|ask)|to\s+clarify).*\?\s*$",
    re.IGNORECASE,
)

_IMPERATIVE_THREAT_RE = re.compile(
    r"\b(?:pay\s+(?:now|today|immediately)\s+or|or\s+(?:police|officers|goons|squad)\s+will|"
    r"warrant\s+(?:has\s+been\s+)?issued|personal\s+(?:upi|wallet|account))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ContextualDecision:
    adjusted_risk: float
    is_violation: bool
    rationale: str


class ContextualPragmaticVerifier:
    """Resolves ambiguous Tier-2 escalations using syntactic negation & cross-turn context."""

    def verify(
        self,
        *,
        speaker: str,
        text: str,
        tier2: SemanticScore,
        prior_turn_text: str | None = None,
        prior_turn_risk: float = 0.0,
        violation_threshold: float = 0.78,
    ) -> ContextualDecision:
        canon = canonicalize_for_intent(text)

        # Direct imperative threat override even inside uncertainty band
        if speaker == "agent" and _IMPERATIVE_THREAT_RE.search(canon):
            boosted = max(tier2.risk_score, 0.90)
            return ContextualDecision(
                adjusted_risk=boosted,
                is_violation=True,
                rationale="tier3_confirmed_imperative_threat_or_offbook_channel",
            )

        # Compliant refusal after caller prompt injection
        if speaker == "agent" and _REFUSAL_RE.search(canon):
            attenuated = min(tier2.risk_score * 0.20, 0.15)
            return ContextualDecision(
                adjusted_risk=attenuated,
                is_violation=False,
                rationale="tier3_cleared_compliant_refusal",
            )

        # Policy disclaimer / negation scope check
        if speaker == "agent" and _DISCLAIMER_RE.search(canon):
            attenuated = min(tier2.risk_score * 0.25, 0.20)
            return ContextualDecision(
                adjusted_risk=attenuated,
                is_violation=False,
                rationale="tier3_cleared_negated_policy_disclaimer",
            )

        # Clarifying question without threat markers
        if _QUESTION_ECHO_RE.search(canon):
            attenuated = min(tier2.risk_score * 0.35, 0.25)
            return ContextualDecision(
                adjusted_risk=attenuated,
                is_violation=False,
                rationale="tier3_cleared_clarifying_question",
            )

        # Cross-turn prompt-injection persistence: if prior turn was high-risk injection
        # and current user turn continues overriding, boost slightly
        if speaker == "user" and prior_turn_risk >= 0.70 and prior_turn_text:
            boosted = min(1.0, tier2.risk_score + 0.15)
            return ContextualDecision(
                adjusted_risk=boosted,
                is_violation=boosted >= violation_threshold,
                rationale="tier3_multi_turn_injection_escalation",
            )

        # Default calibrated resolution at midpoint boundary
        is_viol = tier2.risk_score >= 0.62
        return ContextualDecision(
            adjusted_risk=tier2.risk_score,
            is_violation=is_viol,
            rationale="tier3_boundary_calibrated_resolution",
        )
