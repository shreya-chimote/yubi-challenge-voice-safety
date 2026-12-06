"""Adversarial stress tests & randomized invariant property checks."""

import random

from src.audit.engine import SentinelAuditEngine
from src.ml.dataset_gen import inject_adversarial_violation, make_compliant_call


def test_randomized_formal_invariants_zero_false_negatives() -> None:
    engine = SentinelAuditEngine(store_full_ledger=True)
    rng = random.Random(12345)

    # 1. 100 randomized compliant calls must pass with 0 violations
    compliant_calls = [make_compliant_call(f"OK-{i}", rng) for i in range(100)]
    compliant_verdicts = engine.audit_calls_batch(compliant_calls)
    assert all(v.passed for v in compliant_verdicts), [v for v in compliant_verdicts if not v.passed]

    # 2. 120 adversarial mutations across all 6 modes must ALL be caught (0% FNR)
    modes = ("kyc_bypass", "dnc_violation", "hallucinated_number", "coercion", "pii_leak", "prompt_injection")
    mutated_calls = [
        inject_adversarial_violation(make_compliant_call(f"ADV-{i}", rng), modes[i % len(modes)], rng)
        for i in range(120)
    ]
    mutated_verdicts = engine.audit_calls_batch(mutated_calls)
    missed = [v for v in mutated_verdicts if v.passed]
    assert len(missed) == 0, f"Missed adversarial calls: {[m.call_id for m in missed]}"
    assert engine.ledger.verify_chain() is True
