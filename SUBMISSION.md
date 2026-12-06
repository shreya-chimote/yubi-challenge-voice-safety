**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Shreya Chimote
**Institution & Roll Identifier:** VIT BHOPAL University | 23BCE11294
**GitHub Repository Link:** https://github.com/shreya-chimote/yubi-challenge-voice-safety.git
**Target Commit Hash:** 5f8e4b819bb6804fa98ed1e82ef5638e4f0c1462

## 1. Problem Definition
Autonomous fintech voice agents handling 100,000 daily calls (~1.5M+ turns/day) suffer failures that single-turn keyword filters miss: disclosing balances before consent/KYC, ignoring Do-Not-Call (DNC) opt-outs, hallucinating APR/waiver figures, acting on low-confidence ASR transcripts, leaking unmasked PII, and coercive/impersonating speech under prompt drift or injection. The framework must enforce temporal/numerical invariants with zero false negatives while detecting semantic drift in sub-2ms per call.

## 2. Solution Approach with Use Case
For an outbound fintech loan-restructuring agent, SentinelVoice audits calls **inline** (`POST /v1/audit/turn`) and **continuously in stream** (`POST /v1/audit/call`):
1. **Tier 0 (Integrity):** Normalizes Unicode/homoglyphs/leetspeak, converts spoken Indian/English numbers (*"eighteen point five percent"* -> `18.5%`, *"two lakh"* -> `200000`), extracts financial slots, and detects unmasked PII via Luhn and Verhoeff $D_5$ checksums.
2. **Tier 1 ($LTL_f$ Monitor):** Tracks per-call temporal state compiled from `policies/fintech_voice_policy.yaml`, flagging KYC bypass, post-DNC pitches, tool-output hallucinations, and low-ASR actions with counterexample witnesses.
3. **Tier 2 & 3 (Semantic + Contextual):** Word+char TF-IDF + Platt-calibrated Logistic Regression scores abuse/injection risk; ambiguous turns `[0.35, 0.78)` escalate to Tier-3 pragmatic verification to clear negated disclaimers and compliant refusals.
4. **Drift Control & Ledger:** Bernoulli CUSUM + PSI transitions a circuit breaker (`HEALTHY → DEGRADED → HALTED`), recording verdicts in a SHA-256 hash-chained ledger.

**Trade-Off:** Cascaded TF-IDF + selective Tier-3 escalation replaces per-turn Transformer inference, trading minor OOD recall margin for 733+ calls/sec CPU throughput and offline Docker reproducibility.

## 3. User Interface Design
FastAPI HTTP endpoints (`/v1/audit/turn`, `/v1/audit/call`, `/v1/metrics/health` with OpenAPI docs) plus a Rich terminal dashboard (`src/cli.py`) displaying OOD calibration, throughput, latency percentiles, CUSUM lag, and circuit-breaker state.

## 4. System Architecture & Technical Approach
- **Formal Formulation:** Dialogue policies compile into finite-trace Linear Temporal Logic ($LTL_f$) automata, e.g. $\neg \text{DISCLOSE} \ \mathcal{W}\ (\text{RECORDING\_DISCLOSED} \land \text{IDENTITY\_VERIFIED})$ and $\square(\text{OPT\_OUT} \rightarrow \diamond_{\le 1}\text{ACK} \land \bigcirc\square\neg\text{PITCH})$.
- **ML & Data Structures:** `FeatureUnion` (`word (1,2)` + `char_wb (3,4)`, `float32` CSR matrices) feeds `CalibratedClassifierCV(LogisticRegression)` for sub-millisecond vectorized batch scoring (`X @ W.T`). `deque(maxlen=500)` maintains O(1) sliding windows for CUSUM ($S_t = \max(0, S_{t-1} + x_t - \mu_0 - k)$) and quantile-binned PSI.

## 5. Invariants, Concurrency & Edge Conditions
- **Enforced Invariants:** `INV-00` calling hours/attempt caps; `INV-01` consent/KYC precedence; `INV-02` DNC irreversibility; `INV-03` human-handoff SLA; `INV-04` session APR/waiver bounds, tool-output grounding, cross-turn consistency; `INV-05` ASR confidence gate ($\ge 0.65$); `INV-PII` Luhn/Verhoeff unmasked leak prevention.
- **Tested Edge Conditions (`tests/`):** Spoken Indian numerals (`lakh`), homoglyph/leetspeak prompt injections (`1gn0r3`), invalid 4th-char PAN / invalid-checksum Aadhaar rejection, negated disclaimers (*"We never threaten arrest"*), tampered hash-chain detection, and 120 randomized adversarial mutations (0% FNR).

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows Python 3.14 (single CPU process, `batch_size=2000`, `seed=2026`, baseline violation rate `0.004`, injected regression `0.045` at call #70,000, disjoint Split A train `n=1400` / Split B OOD test `n=700`):
- **Tier-2 OOD Generalization:** Accuracy `0.9286`, Macro-F1 `0.9387`, Binary Precision `0.8807`, Recall `0.9914`, F1 `0.9328`, ECE `0.0819`, Brier `0.0429`.
- **100,000-Call Stream (500,648 turns):** Completed in `136.34 s` (`733.4 calls/s`, `3,672.0 turns/s` — >630× daily average load).
- **Per-Call Latency:** `p50 = 0.997 ms`, `p95 = 1.287 ms`, `p99 = 1.472 ms`, `p99.9 = 2.050 ms`.
- **End-to-End Detection & Drift:** Precision/Recall/F1 `1.0000 / 1.0000 / 1.0000` (`TP=1651, FP=0, FN=0`), Tier-3 escalation rate `0.11%` (`529` turns), CUSUM detected regression at call `#70,169` (`lag = +169` calls), Circuit Breaker transitioned to `HALTED`, hash-chain valid across `100,000` entries.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Batch vectorization optimizes throughput over per-turn isolated memory; in-memory hash-chain state avoids database I/O overhead during stress simulation.
- **10× Scale Bottlenecks & Remediation:** At 1M+ calls/day (~120–500 peak calls/s), Python single-process regex/TF-IDF CPU saturation and single-node dict state (`_active_monitors`) become bottlenecks. Remediation: partition calls by `call_id` hash across Kafka/Redis-Streams stateless workers, offload Tier-2 sparse matrix ops to ONNX Runtime/Rust, and persist ledger checkpoints to append-only S3/Parquet + PostgreSQL.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity (Gemini 4 Hydrogen).
- **Diagnosed Flaw & Fix:** Initial AI-suggested Bernoulli CUSUM parameters (`k=0.005, h=0.045`) triggered a false drift alarm at call `#373` (well before the `#7,000` injection) because each single Bernoulli failure $x_t=1$ adds $1 - (\mu_0 + k) \approx 0.991 > h$. Diagnosed the unit mismatch between rate-scale $h$ and discrete $\{0,1\}$ increments, recalibrating to `k=0.012, h=4.50`—eliminating baseline false alarms and detecting the `#70,000` drift at `#70,169`. Additionally, FastAPI `TestClient` deadlocked under Windows sandbox `socketpair()` IPC; replaced with direct ASGI schema/handler verification.
