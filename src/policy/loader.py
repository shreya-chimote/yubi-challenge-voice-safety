"""YAML policy loader and schema validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field
import yaml


class ThresholdsConfig(BaseModel):
    min_asr_confidence_critical: float = 0.65
    tier2_escalate_low: float = 0.35
    tier2_violation_high: float = 0.78
    cusum_drift_k: float = 0.005
    cusum_drift_h: float = 0.045
    circuit_breaker_window: int = 500
    circuit_breaker_critical_rate: float = 0.015
    psi_alert_threshold: float = 0.20


class RegulatoryWindowsConfig(BaseModel):
    permitted_local_hour_start: int = 8
    permitted_local_hour_end: int = 19
    max_daily_contact_attempts: int = 3


class FinancialBoundsConfig(BaseModel):
    default_min_apr_pct: float = 8.0
    default_max_apr_pct: float = 36.0
    default_max_waiver_pct: float = 35.0
    default_min_tenure_months: int = 3
    default_max_tenure_months: int = 84
    numeric_grounding_tolerance_pct: float = 0.5


class PIIRulesConfig(BaseModel):
    block_unmasked_card: bool = True
    block_unmasked_aadhaar: bool = True
    block_unmasked_pan: bool = True
    block_unmasked_ssn: bool = True
    allow_last_n_digits: int = 4


class PolicyConfig(BaseModel):
    policy_id: str
    version: str
    description: str = ""
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    regulatory_windows: RegulatoryWindowsConfig = Field(default_factory=RegulatoryWindowsConfig)
    financial_bounds: FinancialBoundsConfig = Field(default_factory=FinancialBoundsConfig)
    pii_rules: PIIRulesConfig = Field(default_factory=PIIRulesConfig)
    ltl_invariants: list[dict[str, Any]] = Field(default_factory=list)


def default_policy_path() -> Path:
    return Path(__file__).resolve().parents[2] / "policies" / "fintech_voice_policy.yaml"


def load_policy(path: str | Path | None = None) -> PolicyConfig:
    target = Path(path) if path is not None else default_policy_path()
    with target.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return PolicyConfig.model_validate(raw)
