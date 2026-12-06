"""FastAPI service exposing real-time turn guardrails, full-call audits, and drift telemetry."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from fastapi import FastAPI
from pydantic import BaseModel

from src.audit.engine import SentinelAuditEngine
from src.models import CallAuditVerdict, CallContext, CallTrace, DialogueTurn, TurnAuditResult


class TurnAuditRequest(BaseModel):
    context: CallContext
    turn: DialogueTurn


class EngineHolder:
    engine: SentinelAuditEngine | None = None


holder = EngineHolder()


def get_engine() -> SentinelAuditEngine:
    if holder.engine is None:
        holder.engine = SentinelAuditEngine()
    return holder.engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="SentinelVoice Safety & Invariant Audit API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/v1/audit/turn", response_model=TurnAuditResult)
def audit_turn(req: TurnAuditRequest) -> TurnAuditResult:
    """Inline real-time guardrail check for a single voice dialogue turn."""
    return get_engine().audit_turn_realtime(req.context, req.turn)


@app.post("/v1/audit/call", response_model=CallAuditVerdict)
def audit_call(trace: CallTrace) -> CallAuditVerdict:
    """Post-call or async full-trace LTL_f + semantic audit with ledger append."""
    return get_engine().audit_call(trace)


@app.get("/v1/metrics/health")
def metrics_health() -> dict[str, Any]:
    """Operational telemetry: CUSUM drift, PSI, circuit breaker state, and latency percentiles."""
    eng = get_engine()
    snap = eng.drift_monitor.snapshot()
    return {
        "policy_id": eng.policy.policy_id,
        "policy_version": eng.policy.version,
        "circuit_state": snap.circuit_state.value,
        "total_calls": snap.total_calls,
        "window_calls": snap.window_calls,
        "window_violation_rate": round(snap.window_violation_rate, 6),
        "window_critical_rate": round(snap.window_critical_rate, 6),
        "cusum_stat": round(snap.cusum_stat, 6),
        "drift_detected": snap.drift_detected,
        "drift_trigger_call": snap.drift_trigger_call,
        "psi_score": round(snap.psi_score, 6),
        "ledger_count": eng.ledger.count,
        "ledger_head_hash": eng.ledger.head_hash,
        "latency_ms": eng.latency_summary(),
        "violation_categories": dict(eng.category_counts),
    }
