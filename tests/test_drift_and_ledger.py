"""Tests for CUSUM drift detection, circuit breaker transitions, and hash-chain integrity."""

from src.audit.drift_monitor import DriftAndCircuitBreaker
from src.audit.ledger import TamperEvidentLedger
from src.models import CircuitState


def test_cusum_drift_and_circuit_breaker_escalation() -> None:
    mon = DriftAndCircuitBreaker(
        baseline_rate=0.004,
        cusum_k=0.005,
        cusum_h=0.045,
        window_size=200,
        critical_rate_threshold=0.02,
    )
    for _ in range(250):
        snap = mon.observe(has_violation=False, has_critical=False, risk_score=0.05)
    assert snap.circuit_state == CircuitState.HEALTHY
    assert snap.drift_detected is False

    # Inject sudden 8% critical violation regression
    for i in range(150):
        crit = (i % 12 == 0)
        snap = mon.observe(has_violation=crit, has_critical=crit, risk_score=0.92 if crit else 0.05)

    assert snap.drift_detected is True
    assert snap.circuit_state == CircuitState.HALTED
    assert snap.psi_score > 0.0


def test_tamper_evident_hash_chain_detects_mutation() -> None:
    ledger = TamperEvidentLedger(store_full_entries=True)
    for i in range(10):
        ledger.append(call_id=f"c-{i}", passed=(i % 3 != 0), max_severity="INFO", violation_count=0)
    assert ledger.verify_chain() is True

    # Simulate post-hoc log tampering on entry #4
    e = ledger._entries[4]
    from dataclasses import replace
    ledger._entries[4] = replace(e, passed=not e.passed)
    assert ledger.verify_chain() is False
