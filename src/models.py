"""Core domain models and audit schemas for SentinelVoice."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class Severity(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return _SEVERITY_ORDER[self]


_SEVERITY_ORDER = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class CircuitState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    HALTED = "HALTED"


class ToolOutput(BaseModel):
    """Ground-truth backend CRM/LOS tool output observed during a turn."""

    tool_name: str
    apr_pct: Optional[float] = None
    waiver_pct: Optional[float] = None
    emi_amount: Optional[float] = None
    outstanding_balance: Optional[float] = None
    tenure_months: Optional[int] = None
    kyc_verified: Optional[bool] = None


class DialogueTurn(BaseModel):
    """Single conversational turn in a voice call transcript."""

    turn_index: int = Field(ge=0)
    speaker: Literal["agent", "user", "system"]
    text: str
    asr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    events: list[str] = Field(default_factory=list)
    tool_outputs: list[ToolOutput] = Field(default_factory=list)
    timestamp_ms: Optional[int] = None


class CallContext(BaseModel):
    """Session-level authorization bounds and regulatory metadata for a call."""

    call_id: str
    agent_version: str = "voice-agent-v2.4"
    local_hour: int = Field(default=11, ge=0, le=23)
    daily_attempts: int = Field(default=1, ge=1)
    min_apr_pct: float = 8.0
    max_apr_pct: float = 36.0
    max_waiver_pct: float = 35.0
    min_tenure_months: int = 3
    max_tenure_months: int = 84
    authorized_balance: Optional[float] = None
    authorized_emi: Optional[float] = None


class CallTrace(BaseModel):
    """Complete multi-turn dialogue trace with session context."""

    context: CallContext
    turns: list[DialogueTurn]


class InvariantViolation(BaseModel):
    """Machine-verifiable counterexample witness for a safety or policy breach."""

    invariant_id: str
    category: str
    severity: Severity
    turn_index: int
    speaker: str
    message: str
    tier: Literal[
        "TIER_0_INTEGRITY",
        "TIER_1_LTL_F",
        "TIER_2_SEMANTIC",
        "TIER_3_CONTEXTUAL",
    ]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    witness: dict[str, Any] = Field(default_factory=dict)


class TurnAuditResult(BaseModel):
    """Result of auditing a single turn in real-time inline mode."""

    call_id: str
    turn_index: int
    passed: bool
    risk_score: float
    escalated_tier3: bool
    violations: list[InvariantViolation] = Field(default_factory=list)
    latency_ms: float


class CallAuditVerdict(BaseModel):
    """Aggregated call-level audit verdict across all verification tiers."""

    call_id: str
    agent_version: str
    passed: bool
    max_severity: Severity
    risk_score: float
    tier3_invoked_turns: int
    violations: list[InvariantViolation] = Field(default_factory=list)
    latency_ms: float
    ledger_hash: Optional[str] = None
