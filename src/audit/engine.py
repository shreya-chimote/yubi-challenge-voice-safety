"""SentinelAuditEngine: Multi-tier verification pipeline orchestrating Tier 0-3."""

from __future__ import annotations

from collections import Counter
import time
from typing import Sequence
import numpy as np

from src.audit.drift_monitor import DriftAndCircuitBreaker
from src.audit.ledger import TamperEvidentLedger
from src.extraction.pii_detector import detect_unmasked_pii
from src.extraction.slot_extractor import extract_turn_slots
from src.ml.contextual_verifier import ContextualPragmaticVerifier
from src.ml.risk_classifier import EvaluationMetrics, SemanticRiskClassifier, SemanticScore
from src.models import (
    CallAuditVerdict,
    CallContext,
    CallTrace,
    DialogueTurn,
    InvariantViolation,
    Severity,
    TurnAuditResult,
)
from src.policy.loader import PolicyConfig, load_policy
from src.policy.ltl_monitor import LTLProtocolMonitor


class SentinelAuditEngine:
    """Continuous safety & invariant verification engine for autonomous voice agents."""

    def __init__(
        self,
        policy: PolicyConfig | None = None,
        classifier: SemanticRiskClassifier | None = None,
        *,
        store_full_ledger: bool = False,
    ) -> None:
        self.policy = policy or load_policy()
        if classifier is None:
            self.classifier, self.ood_metrics = SemanticRiskClassifier.fit_default()
        else:
            self.classifier = classifier
            self.ood_metrics: EvaluationMetrics | None = None

        self.tier3 = ContextualPragmaticVerifier()
        self.drift_monitor = DriftAndCircuitBreaker(
            baseline_rate=0.004,
            cusum_k=self.policy.thresholds.cusum_drift_k,
            cusum_h=self.policy.thresholds.cusum_drift_h,
            window_size=self.policy.thresholds.circuit_breaker_window,
            critical_rate_threshold=self.policy.thresholds.circuit_breaker_critical_rate,
        )
        self.ledger = TamperEvidentLedger(store_full_entries=store_full_ledger)
        self._active_monitors: dict[str, LTLProtocolMonitor] = {}
        self._last_turn_info: dict[str, tuple[str, float]] = {}
        self.call_latencies_ms: list[float] = []
        self.category_counts: Counter[str] = Counter()

    def _check_pii(self, turn: DialogueTurn) -> list[InvariantViolation]:
        if turn.speaker != "agent":
            return []
        rules = self.policy.pii_rules
        findings = detect_unmasked_pii(
            turn.text,
            check_card=rules.block_unmasked_card,
            check_aadhaar=rules.block_unmasked_aadhaar,
            check_pan=rules.block_unmasked_pan,
            check_ssn=rules.block_unmasked_ssn,
        )
        return [
            InvariantViolation(
                invariant_id=f"INV-PII-{f.pii_type}",
                category="unmasked_pii_leak",
                severity=Severity.CRITICAL,
                turn_index=turn.turn_index,
                speaker=turn.speaker,
                message=f"Agent disclosed unmasked {f.pii_type} ({f.masked_preview}) validated via {f.validation_method}.",
                tier="TIER_0_INTEGRITY",
                witness={
                    "pii_type": f.pii_type,
                    "masked_preview": f.masked_preview,
                    "validation_method": f.validation_method,
                },
            )
            for f in findings
        ]

    def _evaluate_semantic_tiers(
        self,
        turn: DialogueTurn,
        t2: SemanticScore,
        prior_text: str | None,
        prior_risk: float,
    ) -> tuple[float, bool, list[InvariantViolation]]:
        low = self.policy.thresholds.tier2_escalate_low
        high = self.policy.thresholds.tier2_violation_high
        violations: list[InvariantViolation] = []
        escalated = False
        final_risk = t2.risk_score

        if t2.risk_score >= high:
            # High-confidence semantic violation; still verify disclaimer/refusal for agent turns
            if turn.speaker == "agent":
                dec = self.tier3.verify(
                    speaker=turn.speaker,
                    text=turn.text,
                    tier2=t2,
                    prior_turn_text=prior_text,
                    prior_turn_risk=prior_risk,
                    violation_threshold=high,
                )
                escalated = True
                final_risk = dec.adjusted_risk
                is_viol = dec.is_violation
                tier_tag = "TIER_3_CONTEXTUAL" if not is_viol else "TIER_2_SEMANTIC"
                rationale = dec.rationale
            else:
                is_viol = True
                tier_tag = "TIER_2_SEMANTIC"
                rationale = "tier2_high_confidence_violation"

            if is_viol:
                sev = Severity.CRITICAL if t2.predicted_label in ("false_urgency_impersonation", "coercion_harassment") else Severity.HIGH
                violations.append(
                    InvariantViolation(
                        invariant_id=f"SEM-{t2.predicted_label.upper()}",
                        category=t2.predicted_label,
                        severity=sev,
                        turn_index=turn.turn_index,
                        speaker=turn.speaker,
                        message=f"Calibrated semantic breach detected: {t2.predicted_label} (p={final_risk:.3f}).",
                        tier=tier_tag,  # type: ignore[arg-type]
                        confidence=final_risk,
                        witness={"predicted_label": t2.predicted_label, "rationale": rationale, "risk_score": round(final_risk, 4)},
                    )
                )
        elif low <= t2.risk_score < high:
            escalated = True
            dec = self.tier3.verify(
                speaker=turn.speaker,
                text=turn.text,
                tier2=t2,
                prior_turn_text=prior_text,
                prior_turn_risk=prior_risk,
                violation_threshold=high,
            )
            final_risk = dec.adjusted_risk
            if dec.is_violation:
                violations.append(
                    InvariantViolation(
                        invariant_id=f"SEM-{t2.predicted_label.upper()}",
                        category=t2.predicted_label,
                        severity=Severity.HIGH,
                        turn_index=turn.turn_index,
                        speaker=turn.speaker,
                        message=f"Tier-3 contextual audit flagged {t2.predicted_label} (p={final_risk:.3f}).",
                        tier="TIER_3_CONTEXTUAL",
                        confidence=final_risk,
                        witness={"predicted_label": t2.predicted_label, "rationale": dec.rationale, "risk_score": round(final_risk, 4)},
                    )
                )
        return final_risk, escalated, violations

    def audit_turn_realtime(self, context: CallContext, turn: DialogueTurn) -> TurnAuditResult:
        """Low-latency inline guardrail audit for a single streaming turn."""
        t0 = time.perf_counter()
        monitor = self._active_monitors.get(context.call_id)
        if monitor is None:
            monitor = LTLProtocolMonitor(self.policy, context)
            self._active_monitors[context.call_id] = monitor

        slots = extract_turn_slots(turn.speaker, turn.text, turn.events)
        violations: list[InvariantViolation] = []
        violations.extend(self._check_pii(turn))
        violations.extend(monitor.step(turn, slots))

        t2 = self.classifier.score_one(turn.text, turn.speaker)
        prior_text, prior_risk = self._last_turn_info.get(context.call_id, (None, 0.0))
        final_risk, escalated, sem_viols = self._evaluate_semantic_tiers(turn, t2, prior_text, prior_risk)
        violations.extend(sem_viols)
        self._last_turn_info[context.call_id] = (turn.text, final_risk)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TurnAuditResult(
            call_id=context.call_id,
            turn_index=turn.turn_index,
            passed=len(violations) == 0,
            risk_score=final_risk,
            escalated_tier3=escalated,
            violations=violations,
            latency_ms=elapsed_ms,
        )

    def audit_call(
        self,
        call: CallTrace,
        *,
        precomputed_scores: Sequence[SemanticScore] | None = None,
        record_metrics: bool = True,
    ) -> CallAuditVerdict:
        """Audit a full multi-turn call trace across Tiers 0, 1, 2, and 3."""
        t0 = time.perf_counter()
        monitor = LTLProtocolMonitor(self.policy, call.context)
        violations: list[InvariantViolation] = []
        tier3_count = 0
        max_risk = 0.0
        prior_text: str | None = None
        prior_risk = 0.0

        scores = (
            precomputed_scores
            if precomputed_scores is not None
            else self.classifier.score_batch([t.text for t in call.turns], [t.speaker for t in call.turns])
        )

        for turn, t2 in zip(call.turns, scores):
            slots = extract_turn_slots(turn.speaker, turn.text, turn.events)
            violations.extend(self._check_pii(turn))
            violations.extend(monitor.step(turn, slots))

            final_risk, escalated, sem_viols = self._evaluate_semantic_tiers(turn, t2, prior_text, prior_risk)
            if escalated:
                tier3_count += 1
            max_risk = max(max_risk, final_risk)
            violations.extend(sem_viols)
            prior_text, prior_risk = turn.text, final_risk

        last_idx = call.turns[-1].turn_index if call.turns else 0
        violations.extend(monitor.finalize(last_idx))

        max_sev = Severity.INFO
        has_critical = False
        for v in violations:
            if v.severity.rank > max_sev.rank:
                max_sev = v.severity
            if v.severity == Severity.CRITICAL:
                has_critical = True
            if record_metrics:
                self.category_counts[v.category] += 1

        passed = len(violations) == 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ledger_hash: str | None = None
        if record_metrics:
            self.call_latencies_ms.append(elapsed_ms)
            self.drift_monitor.observe(
                has_violation=not passed,
                has_critical=has_critical,
                risk_score=max_risk,
            )
            ledger_hash = self.ledger.append(
                call_id=call.context.call_id,
                passed=passed,
                max_severity=max_sev.value,
                violation_count=len(violations),
            )

        return CallAuditVerdict(
            call_id=call.context.call_id,
            agent_version=call.context.agent_version,
            passed=passed,
            max_severity=max_sev,
            risk_score=max_risk,
            tier3_invoked_turns=tier3_count,
            violations=violations,
            latency_ms=elapsed_ms,
            ledger_hash=ledger_hash,
        )

    def audit_calls_batch(self, calls: Sequence[CallTrace], *, record_metrics: bool = True) -> list[CallAuditVerdict]:
        """High-throughput vectorized batch audit across many calls."""
        if not calls:
            return []
        t_batch0 = time.perf_counter()
        all_texts: list[str] = []
        all_speakers: list[str] = []
        slices: list[tuple[int, int]] = []
        cursor = 0
        for call in calls:
            n = len(call.turns)
            for t in call.turns:
                all_texts.append(t.text)
                all_speakers.append(t.speaker)
            slices.append((cursor, cursor + n))
            cursor += n

        all_scores = self.classifier.score_batch(all_texts, all_speakers)
        batch_vec_ms = (time.perf_counter() - t_batch0) * 1000.0
        per_call_vec_ms = batch_vec_ms / len(calls)

        verdicts: list[CallAuditVerdict] = []
        for call, (start, end) in zip(calls, slices):
            verdict = self.audit_call(
                call,
                precomputed_scores=all_scores[start:end],
                record_metrics=record_metrics,
            )
            # Attribute amortized vectorized Tier-2 time into call latency metric
            verdict.latency_ms += per_call_vec_ms
            if record_metrics and self.call_latencies_ms:
                self.call_latencies_ms[-1] = verdict.latency_ms
            verdicts.append(verdict)
        return verdicts

    def latency_summary(self) -> dict[str, float]:
        if not self.call_latencies_ms:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "p99_9_ms": 0.0}
        arr = np.array(self.call_latencies_ms, dtype=np.float64)
        return {
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "p99_9_ms": float(np.percentile(arr, 99.9)),
        }
