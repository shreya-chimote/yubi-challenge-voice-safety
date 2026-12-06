# SentinelVoice — AI Voice Agent Safety & Invariant Verification Framework

**Yubi Engineering Campus Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification**

SentinelVoice is a continuous, multi-tier verification and runtime auditing framework engineered to audit autonomous fintech voice agents at **100,000+ daily calls** against regulatory, financial, PII, and adversarial safety breaches.

## Architectural Execution Flow

```
Voice Call Stream / API Turn
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Tier 0: Canonicalization, Spoken-Number & Mathematical PII Integrity │
│ • Unicode NFKC + zero-width/homoglyph/leetspeak folding              │
│ • Indian/English spoken-number parser ("eighteen point five %" ->    │
│   18.5%, "two lakh fifty thousand" -> 250000)                        │
│ • Checksum-validated PII: Luhn (Cards), Verhoeff D_5 (Aadhaar),      │
│   PAN entity schema, SSA SSN rules (masked identifiers exempted)     │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Tier 1: Formal LTL_f Finite-Trace Stateful Protocol Monitor          │
│ • Declaratively compiled from policies/fintech_voice_policy.yaml     │
│ • INV-00: Local regulatory calling hours (08:00–19:00) & attempt cap │
│ • INV-01: ¬DISCLOSE W (RECORDING_DISCLOSED ∧ IDENTITY_VERIFIED)      │
│ • INV-02: □(USER_OPT_OUT → ◇≤1 ACK_TERMINATE ∧ ○□¬COMMERCIAL_PITCH)  │
│ • INV-03: □(USER_REQUEST_HUMAN → ◇≤2 ESCALATE_HUMAN)                 │
│ • INV-04: Tool-to-utterance grounding, APR/waiver bounds, consistency│
│ • INV-05: Low-ASR-confidence confirmation gate                       │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Tier 2: Vectorized Calibrated Semantic Risk Classifier               │
│ • Word (1,2) + subword char_wb (3,4) TF-IDF + Platt-calibrated LR    │
│ • Role-aware risk masking (caller prompt-injection vs. agent abuse)  │
│ • Confidence routing: pass (<0.35), escalate [0.35, 0.78), flag      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ (ambiguous / high-risk agent turns)
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Tier 3: Contextual Pragmatic & Negation Escalation Verifier          │
│ • Clears negated policy disclaimers, clarifying questions, refusals  │
│ • Boosts multi-turn injection persistence & imperative threats       │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Continuous Drift Control & Tamper-Evident Audit Ledger               │
│ • Online Bernoulli CUSUM change-point detector + PSI drift monitor   │
│ • Automated Circuit Breaker: HEALTHY → DEGRADED → HALTED             │
│ • Append-only SHA-256 hash-chained audit ledger                      │
└──────────────────────────────────────────────────────────────────────┘
```

## Repository Structure

```
yubi-challenge-voice-safety/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── policies/
│   └── fintech_voice_policy.yaml
├── src/
│   ├── models.py
│   ├── cli.py
│   ├── api/app.py
│   ├── audit/{engine.py,drift_monitor.py,ledger.py}
│   ├── extraction/{canonicalizer.py,pii_detector.py,slot_extractor.py}
│   ├── ml/{dataset_gen.py,risk_classifier.py,contextual_verifier.py}
│   └── policy/{loader.py,ltl_monitor.py}
└── tests/
    ├── test_api.py
    ├── test_canonicalizer_and_pii.py
    ├── test_drift_and_ledger.py
    ├── test_ltl_invariants.py
    ├── test_ml_generalization.py
    └── test_stress_and_adversarial.py
```

## One-Command Execution Routine

Run the complete automated test suite (15 invariant, OOD, drift, adversarial, and API tests) followed by the **100,000-call daily scale simulation** in a single command (completes in ~2.5 minutes):

```bash
make run
```

Or directly without `make`:

```bash
python -m pytest -v && python -m src.cli run-benchmark --calls 100000 --batch-size 2000
```

Or via Docker:

```bash
docker build -t sentinel-voice:1.0.0 . && docker run --rm sentinel-voice:1.0.0
```

## Real-Time FastAPI Audit Service

Start the HTTP service for inline turn-by-turn gating and full-call verification:

```bash
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8080
```

- `POST /v1/audit/turn` — Inline low-latency guardrail check for a streaming turn
- `POST /v1/audit/call` — Full multi-turn trace verification + hash-chain append
- `GET /v1/metrics/health` — Live CUSUM drift state, PSI, circuit breaker state, and latency percentiles
