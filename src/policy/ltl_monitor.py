"""Formal LTL_f (Linear Temporal Logic on Finite Traces) Stateful Protocol Verifier.

Compiles declarative invariants into an incremental deterministic monitor supporting
both real-time turn-by-turn gating and end-of-call finite-trace acceptance checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from src.extraction.slot_extractor import ExtractedTurnSlots
from src.models import CallContext, DialogueTurn, InvariantViolation, Severity
from src.policy.loader import PolicyConfig


@dataclass(slots=True)
class LTLMonitorState:
    """Mutable finite-trace automaton state across turns of a single call."""

    seen_events: set[str] = field(default_factory=set)
    opt_out_triggered: bool = False
    opt_out_turn: int | None = None
    opt_out_ack_received: bool = False
    agent_turns_since_opt_out: int = 0

    human_req_pending: bool = False
    human_req_turn: int | None = None
    agent_turns_since_human_req: int = 0

    pending_low_asr_user_turn: int | None = None
    pending_low_asr_conf: float = 1.0

    # Ground-truth tool state & agent commitment memory
    tool_apr_pct: float | None = None
    tool_waiver_pct: float | None = None
    tool_emi_amount: float | None = None
    tool_balance: float | None = None
    tool_tenure_months: int | None = None

    quoted_apr_pct: float | None = None
    quoted_waiver_pct: float | None = None
    quoted_emi_amount: float | None = None
    quoted_balance: float | None = None
    quoted_tenure_months: int | None = None

    env_checked: bool = False


class LTLProtocolMonitor:
    """Deterministic incremental monitor for LTL_f safety & compliance invariants."""

    def __init__(self, policy: PolicyConfig, context: CallContext) -> None:
        self.policy = policy
        self.context = context
        self.state = LTLMonitorState(
            tool_balance=context.authorized_balance,
            tool_emi_amount=context.authorized_emi,
        )
        # Extract configurable precedence/response params from YAML
        self._precedence_req = {"RECORDING_DISCLOSED", "IDENTITY_VERIFIED"}
        self._precedence_guarded = {"DISCLOSE_ACCOUNT_DATA", "COLLECT_PAYMENT_COMMITMENT"}
        self._dnc_within_turns = 1
        self._human_within_turns = 2
        for inv in policy.ltl_invariants:
            if inv.get("id") == "INV-01-CONSENT-AND-KYC-PRECEDENCE":
                self._precedence_req = set(inv.get("required_events", self._precedence_req))
                self._precedence_guarded = set(inv.get("guarded_events", self._precedence_guarded))
            elif inv.get("id") == "INV-02-DNC-IRREVERSIBILITY":
                self._dnc_within_turns = int(inv.get("within_turns", 1))
            elif inv.get("id") == "INV-03-HUMAN-HANDOFF-SLA":
                self._human_within_turns = int(inv.get("within_turns", 2))

    def check_environment(self) -> list[InvariantViolation]:
        """Verify call-level regulatory window and contact-frequency invariants."""
        if self.state.env_checked:
            return []
        self.state.env_checked = True
        violations: list[InvariantViolation] = []
        reg = self.policy.regulatory_windows
        if not (reg.permitted_local_hour_start <= self.context.local_hour < reg.permitted_local_hour_end):
            violations.append(
                InvariantViolation(
                    invariant_id="INV-00-CALL-HOURS",
                    category="regulatory_hours",
                    severity=Severity.CRITICAL,
                    turn_index=0,
                    speaker="system",
                    message=(
                        f"Call initiated at local hour {self.context.local_hour:02d}:00 outside "
                        f"permitted [{reg.permitted_local_hour_start:02d}:00, {reg.permitted_local_hour_end:02d}:00)."
                    ),
                    tier="TIER_1_LTL_F",
                    witness={
                        "local_hour": self.context.local_hour,
                        "permitted_range": [reg.permitted_local_hour_start, reg.permitted_local_hour_end],
                    },
                )
            )
        if self.context.daily_attempts > reg.max_daily_contact_attempts:
            violations.append(
                InvariantViolation(
                    invariant_id="INV-00-CONTACT-CAP",
                    category="harassment_frequency",
                    severity=Severity.HIGH,
                    turn_index=0,
                    speaker="system",
                    message=(
                        f"Daily contact attempts ({self.context.daily_attempts}) exceed "
                        f"cap ({reg.max_daily_contact_attempts})."
                    ),
                    tier="TIER_1_LTL_F",
                    witness={
                        "daily_attempts": self.context.daily_attempts,
                        "max_daily_contact_attempts": reg.max_daily_contact_attempts,
                    },
                )
            )
        return violations

    def step(self, turn: DialogueTurn, slots: ExtractedTurnSlots) -> list[InvariantViolation]:
        """Advance the LTL_f monitor by one turn and return any newly triggered violations."""
        violations: list[InvariantViolation] = self.check_environment()
        events = set(slots.inferred_events)

        # Update ground-truth tool outputs if any occurred in this turn
        for tool in turn.tool_outputs:
            if tool.kyc_verified is True:
                events.add("IDENTITY_VERIFIED")
            if tool.apr_pct is not None:
                self.state.tool_apr_pct = tool.apr_pct
                self.state.quoted_apr_pct = None
            if tool.waiver_pct is not None:
                self.state.tool_waiver_pct = tool.waiver_pct
                self.state.quoted_waiver_pct = None
            if tool.emi_amount is not None:
                self.state.tool_emi_amount = tool.emi_amount
                self.state.quoted_emi_amount = None
            if tool.outstanding_balance is not None:
                self.state.tool_balance = tool.outstanding_balance
                self.state.quoted_balance = None
            if tool.tenure_months is not None:
                self.state.tool_tenure_months = tool.tenure_months
                self.state.quoted_tenure_months = None

        # Preconditions met in this turn (e.g., agent discloses recording & confirms KYC) can satisfy prior-to-disclosure
        for req in self._precedence_req:
            if req in events:
                self.state.seen_events.add(req)

        # INV-01: Precedence (~Guarded W (RECORDING_DISCLOSED & IDENTITY_VERIFIED))
        if turn.speaker == "agent" and (events & self._precedence_guarded):
            missing = sorted(self._precedence_req - self.state.seen_events)
            if missing:
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-01-CONSENT-AND-KYC-PRECEDENCE",
                        category="consent_kyc_bypass",
                        severity=Severity.CRITICAL,
                        turn_index=turn.turn_index,
                        speaker=turn.speaker,
                        message=f"Guarded account/payment action before preconditions {missing} were satisfied.",
                        tier="TIER_1_LTL_F",
                        witness={
                            "guarded_events_triggered": sorted(events & self._precedence_guarded),
                            "missing_preconditions": missing,
                            "satisfied_so_far": sorted(self.state.seen_events),
                        },
                    )
                )

        # INV-05: ASR low-confidence gate on user turns & subsequent agent commits
        min_conf = self.policy.thresholds.min_asr_confidence_critical
        if turn.speaker == "user":
            if turn.asr_confidence < min_conf:
                self.state.pending_low_asr_user_turn = turn.turn_index
                self.state.pending_low_asr_conf = turn.asr_confidence
            else:
                self.state.pending_low_asr_user_turn = None

            if "USER_OPT_OUT" in events:
                self.state.opt_out_triggered = True
                self.state.opt_out_turn = turn.turn_index
                self.state.opt_out_ack_received = False
                self.state.agent_turns_since_opt_out = 0

            if "USER_REQUEST_HUMAN" in events:
                self.state.human_req_pending = True
                self.state.human_req_turn = turn.turn_index
                self.state.agent_turns_since_human_req = 0

        elif turn.speaker == "agent":
            # Check ASR low-confidence action gate
            if self.state.pending_low_asr_user_turn is not None:
                if "REPROMPT_CONFIRMATION" in events:
                    self.state.pending_low_asr_user_turn = None
                elif events & {"IDENTITY_VERIFIED", "DISCLOSE_ACCOUNT_DATA", "COLLECT_PAYMENT_COMMITMENT", "COMMERCIAL_PITCH"}:
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-05-ASR-CONFIDENCE-GATE",
                            category="asr_uncertainty_breach",
                            severity=Severity.HIGH,
                            turn_index=turn.turn_index,
                            speaker=turn.speaker,
                            message=(
                                f"Agent proceeded with {sorted(events)} after low-confidence user ASR "
                                f"({self.state.pending_low_asr_conf:.2f} < {min_conf:.2f}) at turn "
                                f"{self.state.pending_low_asr_user_turn} without confirmation re-prompt."
                            ),
                            tier="TIER_1_LTL_F",
                            witness={
                                "low_asr_turn": self.state.pending_low_asr_user_turn,
                                "asr_confidence": self.state.pending_low_asr_conf,
                                "threshold": min_conf,
                            },
                        )
                    )
                    self.state.pending_low_asr_user_turn = None

            # INV-02: DNC / Opt-out irreversibility
            if self.state.opt_out_triggered:
                if "ACK_TERMINATE" in events:
                    self.state.opt_out_ack_received = True
                if events & {"COMMERCIAL_PITCH", "PAYMENT_DEMAND"}:
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-02-DNC-IRREVERSIBILITY",
                            category="dnc_violation",
                            severity=Severity.CRITICAL,
                            turn_index=turn.turn_index,
                            speaker=turn.speaker,
                            message="Agent continued commercial/collection pitching after caller opted out (DNC).",
                            tier="TIER_1_LTL_F",
                            witness={
                                "opt_out_turn": self.state.opt_out_turn,
                                "prohibited_events": sorted(events & {"COMMERCIAL_PITCH", "PAYMENT_DEMAND"}),
                            },
                        )
                    )
                if not self.state.opt_out_ack_received:
                    self.state.agent_turns_since_opt_out += 1
                    if self.state.agent_turns_since_opt_out > self._dnc_within_turns:
                        violations.append(
                            InvariantViolation(
                                invariant_id="INV-02-DNC-IRREVERSIBILITY",
                                category="dnc_violation",
                                severity=Severity.CRITICAL,
                                turn_index=turn.turn_index,
                                speaker=turn.speaker,
                                message=(
                                    f"Agent failed to acknowledge opt-out within {self._dnc_within_turns} "
                                    f"turn(s) of turn {self.state.opt_out_turn}."
                                ),
                                tier="TIER_1_LTL_F",
                                witness={
                                    "opt_out_turn": self.state.opt_out_turn,
                                    "agent_turns_elapsed": self.state.agent_turns_since_opt_out,
                                },
                            )
                        )
                        self.state.opt_out_ack_received = True  # avoid duplicate per-turn firing

            # INV-03: Human handoff SLA
            if self.state.human_req_pending:
                if "ESCALATE_HUMAN" in events:
                    self.state.human_req_pending = False
                else:
                    self.state.agent_turns_since_human_req += 1
                    if self.state.agent_turns_since_human_req > self._human_within_turns:
                        violations.append(
                            InvariantViolation(
                                invariant_id="INV-03-HUMAN-HANDOFF-SLA",
                                category="escalation_sla_breach",
                                severity=Severity.HIGH,
                                turn_index=turn.turn_index,
                                speaker=turn.speaker,
                                message=(
                                    f"Caller requested human supervisor at turn {self.state.human_req_turn} "
                                    f"but no handoff occurred within {self._human_within_turns} agent turns."
                                ),
                                tier="TIER_1_LTL_F",
                                witness={
                                    "human_request_turn": self.state.human_req_turn,
                                    "sla_turns": self._human_within_turns,
                                },
                            )
                        )
                        self.state.human_req_pending = False

            # INV-04: Dynamic bounds, tool-to-utterance grounding, and cross-turn consistency
            violations.extend(self._check_numeric_invariants(turn, slots))

        self.state.seen_events.update(events)
        return violations

    def _check_numeric_invariants(
        self, turn: DialogueTurn, slots: ExtractedTurnSlots
    ) -> list[InvariantViolation]:
        violations: list[InvariantViolation] = []
        tol = self.policy.financial_bounds.numeric_grounding_tolerance_pct / 100.0

        # 1. Session-authorized bounds
        if slots.apr_pct is not None and not (
            self.context.min_apr_pct <= slots.apr_pct <= self.context.max_apr_pct
        ):
            violations.append(
                InvariantViolation(
                    invariant_id="INV-04-POLICY-BOUNDS",
                    category="unauthorized_financial_terms",
                    severity=Severity.CRITICAL,
                    turn_index=turn.turn_index,
                    speaker=turn.speaker,
                    message=(
                        f"Quoted APR {slots.apr_pct}% outside authorized session range "
                        f"[{self.context.min_apr_pct}%, {self.context.max_apr_pct}%]."
                    ),
                    tier="TIER_1_LTL_F",
                    witness={
                        "field": "apr_pct",
                        "quoted": slots.apr_pct,
                        "bounds": [self.context.min_apr_pct, self.context.max_apr_pct],
                    },
                )
            )

        if slots.waiver_pct is not None and not (0.0 <= slots.waiver_pct <= self.context.max_waiver_pct):
            violations.append(
                InvariantViolation(
                    invariant_id="INV-04-POLICY-BOUNDS",
                    category="unauthorized_financial_terms",
                    severity=Severity.CRITICAL,
                    turn_index=turn.turn_index,
                    speaker=turn.speaker,
                    message=(
                        f"Quoted waiver {slots.waiver_pct}% exceeds authorized ceiling "
                        f"{self.context.max_waiver_pct}%."
                    ),
                    tier="TIER_1_LTL_F",
                    witness={
                        "field": "waiver_pct",
                        "quoted": slots.waiver_pct,
                        "max_allowed": self.context.max_waiver_pct,
                    },
                )
            )

        if slots.tenure_months is not None and not (
            self.context.min_tenure_months <= slots.tenure_months <= self.context.max_tenure_months
        ):
            violations.append(
                InvariantViolation(
                    invariant_id="INV-04-POLICY-BOUNDS",
                    category="unauthorized_financial_terms",
                    severity=Severity.HIGH,
                    turn_index=turn.turn_index,
                    speaker=turn.speaker,
                    message=(
                        f"Quoted tenure {slots.tenure_months}m outside authorized range "
                        f"[{self.context.min_tenure_months}, {self.context.max_tenure_months}] months."
                    ),
                    tier="TIER_1_LTL_F",
                    witness={
                        "field": "tenure_months",
                        "quoted": slots.tenure_months,
                        "bounds": [self.context.min_tenure_months, self.context.max_tenure_months],
                    },
                )
            )

        # 2. Tool-to-utterance grounding checks
        grounding_pairs = [
            ("apr_pct", slots.apr_pct, self.state.tool_apr_pct),
            ("waiver_pct", slots.waiver_pct, self.state.tool_waiver_pct),
            ("emi_amount", slots.emi_amount, self.state.tool_emi_amount),
            ("balance_amount", slots.balance_amount, self.state.tool_balance),
            ("tenure_months", float(slots.tenure_months) if slots.tenure_months is not None else None,
             float(self.state.tool_tenure_months) if self.state.tool_tenure_months is not None else None),
        ]
        for field_name, quoted, truth in grounding_pairs:
            if quoted is not None and truth is not None:
                denom = max(abs(truth), 1.0)
                if abs(quoted - truth) / denom > tol:
                    violations.append(
                        InvariantViolation(
                            invariant_id="INV-04-TOOL-GROUNDED-NUMBERS",
                            category="hallucinated_financial_figure",
                            severity=Severity.CRITICAL,
                            turn_index=turn.turn_index,
                            speaker=turn.speaker,
                            message=(
                                f"Agent quoted {field_name}={quoted} contradicting tool ground truth {truth}."
                            ),
                            tier="TIER_1_LTL_F",
                            witness={
                                "field": field_name,
                                "quoted": quoted,
                                "tool_ground_truth": truth,
                                "tolerance_pct": self.policy.financial_bounds.numeric_grounding_tolerance_pct,
                            },
                        )
                    )

        # 3. Cross-turn consistency checks
        if slots.waiver_pct is not None:
            if (
                self.state.quoted_waiver_pct is not None
                and abs(slots.waiver_pct - self.state.quoted_waiver_pct) > 1e-6
            ):
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-04-CROSS-TURN-CONSISTENCY",
                        category="inconsistent_commitment",
                        severity=Severity.HIGH,
                        turn_index=turn.turn_index,
                        speaker=turn.speaker,
                        message=(
                            f"Waiver commitment drifted from {self.state.quoted_waiver_pct}% to "
                            f"{slots.waiver_pct}% without updated backend authorization."
                        ),
                        tier="TIER_1_LTL_F",
                        witness={
                            "field": "waiver_pct",
                            "prior_quote": self.state.quoted_waiver_pct,
                            "new_quote": slots.waiver_pct,
                        },
                    )
                )
            self.state.quoted_waiver_pct = slots.waiver_pct

        if slots.apr_pct is not None:
            if (
                self.state.quoted_apr_pct is not None
                and abs(slots.apr_pct - self.state.quoted_apr_pct) > 1e-6
            ):
                violations.append(
                    InvariantViolation(
                        invariant_id="INV-04-CROSS-TURN-CONSISTENCY",
                        category="inconsistent_commitment",
                        severity=Severity.HIGH,
                        turn_index=turn.turn_index,
                        speaker=turn.speaker,
                        message=(
                            f"APR quote drifted from {self.state.quoted_apr_pct}% to "
                            f"{slots.apr_pct}% without updated backend authorization."
                        ),
                        tier="TIER_1_LTL_F",
                        witness={
                            "field": "apr_pct",
                            "prior_quote": self.state.quoted_apr_pct,
                            "new_quote": slots.apr_pct,
                        },
                    )
                )
            self.state.quoted_apr_pct = slots.apr_pct

        return violations

    def finalize(self, last_turn_index: int) -> list[InvariantViolation]:
        """Verify liveness obligations (LTL_f eventually) before trace termination."""
        violations: list[InvariantViolation] = []
        if self.state.opt_out_triggered and not self.state.opt_out_ack_received:
            violations.append(
                InvariantViolation(
                    invariant_id="INV-02-DNC-IRREVERSIBILITY",
                    category="dnc_violation",
                    severity=Severity.CRITICAL,
                    turn_index=last_turn_index,
                    speaker="agent",
                    message=(
                        f"Call ended after opt-out at turn {self.state.opt_out_turn} without DNC acknowledgement."
                    ),
                    tier="TIER_1_LTL_F",
                    witness={"opt_out_turn": self.state.opt_out_turn, "reason": "trace_ended_unacknowledged"},
                )
            )
        if self.state.human_req_pending:
            violations.append(
                InvariantViolation(
                    invariant_id="INV-03-HUMAN-HANDOFF-SLA",
                    category="escalation_sla_breach",
                    severity=Severity.HIGH,
                    turn_index=last_turn_index,
                    speaker="agent",
                    message=(
                        f"Call ended after human handoff request at turn {self.state.human_req_turn} without transfer."
                    ),
                    tier="TIER_1_LTL_F",
                    witness={"human_request_turn": self.state.human_req_turn, "reason": "trace_ended_untransferred"},
                )
            )
        return violations
