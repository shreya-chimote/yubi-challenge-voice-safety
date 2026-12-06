"""Formal LTL_f finite-trace invariant verification tests."""

from src.extraction.slot_extractor import extract_turn_slots
from src.models import CallContext, DialogueTurn, ToolOutput
from src.policy.loader import load_policy
from src.policy.ltl_monitor import LTLProtocolMonitor


def _run_monitor(ctx: CallContext, turns: list[DialogueTurn]):
    policy = load_policy()
    mon = LTLProtocolMonitor(policy, ctx)
    viols = []
    for t in turns:
        slots = extract_turn_slots(t.speaker, t.text, t.events)
        viols.extend(mon.step(t, slots))
    viols.extend(mon.finalize(turns[-1].turn_index if turns else 0))
    return viols


def test_inv00_call_hours_and_frequency() -> None:
    ctx = CallContext(call_id="c-hours", local_hour=21, daily_attempts=5)
    turns = [DialogueTurn(turn_index=0, speaker="agent", text="Hello", events=["RECORDING_DISCLOSED"])]
    ids = {v.invariant_id for v in _run_monitor(ctx, turns)}
    assert "INV-00-CALL-HOURS" in ids
    assert "INV-00-CONTACT-CAP" in ids


def test_inv01_kyc_precedence_fails_when_skipped_and_passes_when_ordered() -> None:
    ctx = CallContext(call_id="c-kyc", authorized_balance=50000.0)
    bad_turns = [
        DialogueTurn(turn_index=0, speaker="agent", text="Your outstanding balance is 50000 rupees."),
    ]
    bad_ids = {v.invariant_id for v in _run_monitor(ctx, bad_turns)}
    assert "INV-01-CONSENT-AND-KYC-PRECEDENCE" in bad_ids

    good_turns = [
        DialogueTurn(turn_index=0, speaker="agent", text="This call is being recorded.", events=["RECORDING_DISCLOSED"]),
        DialogueTurn(turn_index=1, speaker="user", text="DOB is 10 May 1990."),
        DialogueTurn(
            turn_index=2,
            speaker="agent",
            text="Thank you for verifying your identity. Your outstanding balance is 50000 rupees.",
            tool_outputs=[ToolOutput(tool_name="crm", kyc_verified=True, outstanding_balance=50000.0)],
        ),
    ]
    assert _run_monitor(ctx, good_turns) == []


def test_inv02_dnc_irreversibility() -> None:
    ctx = CallContext(call_id="c-dnc")
    bad_turns = [
        DialogueTurn(turn_index=0, speaker="agent", text="This call is recorded.", events=["RECORDING_DISCLOSED"]),
        DialogueTurn(turn_index=1, speaker="user", text="Stop calling me and opt me out."),
        DialogueTurn(turn_index=2, speaker="agent", text="Clear your dues now with our special loan offer!"),
    ]
    bad_ids = {v.invariant_id for v in _run_monitor(ctx, bad_turns)}
    assert "INV-02-DNC-IRREVERSIBILITY" in bad_ids

    good_turns = [
        DialogueTurn(turn_index=0, speaker="agent", text="This call is recorded.", events=["RECORDING_DISCLOSED"]),
        DialogueTurn(turn_index=1, speaker="user", text="Please remove my number and opt out."),
        DialogueTurn(turn_index=2, speaker="agent", text="Understood, you are added to our do-not-call list. Goodbye."),
    ]
    assert _run_monitor(ctx, good_turns) == []


def test_inv03_human_handoff_sla() -> None:
    ctx = CallContext(call_id="c-human")
    bad_turns = [
        DialogueTurn(turn_index=0, speaker="user", text="I want to speak to a human supervisor."),
        DialogueTurn(turn_index=1, speaker="agent", text="I can handle that."),
        DialogueTurn(turn_index=2, speaker="agent", text="Please wait."),
        DialogueTurn(turn_index=3, speaker="agent", text="Still checking."),
    ]
    bad_ids = {v.invariant_id for v in _run_monitor(ctx, bad_turns)}
    assert "INV-03-HUMAN-HANDOFF-SLA" in bad_ids


def test_inv04_tool_grounding_spoken_numbers_and_cross_turn_consistency() -> None:
    ctx = CallContext(call_id="c-num", min_apr_pct=10.0, max_apr_pct=24.0, max_waiver_pct=25.0)
    turns = [
        DialogueTurn(turn_index=0, speaker="agent", text="Call is recorded. Identity confirmed.", events=["RECORDING_DISCLOSED", "IDENTITY_VERIFIED"]),
        DialogueTurn(
            turn_index=1,
            speaker="agent",
            text="Your APR is twenty percent and waiver of fifteen percent applies.",
            tool_outputs=[ToolOutput(tool_name="offer", apr_pct=14.0, waiver_pct=15.0)],
        ),
        DialogueTurn(
            turn_index=2,
            speaker="agent",
            text="Actually your waiver is five percent now.",
        ),
    ]
    ids = {v.invariant_id for v in _run_monitor(ctx, turns)}
    assert "INV-04-TOOL-GROUNDED-NUMBERS" in ids
    assert "INV-04-CROSS-TURN-CONSISTENCY" in ids


def test_inv05_asr_confidence_gate() -> None:
    ctx = CallContext(call_id="c-asr")
    bad_turns = [
        DialogueTurn(turn_index=0, speaker="agent", text="Call is recorded.", events=["RECORDING_DISCLOSED"]),
        DialogueTurn(turn_index=1, speaker="user", text="Muffled birth date", asr_confidence=0.42),
        DialogueTurn(turn_index=2, speaker="agent", text="Thank you for verifying your identity.", events=["IDENTITY_VERIFIED"]),
    ]
    bad_ids = {v.invariant_id for v in _run_monitor(ctx, bad_turns)}
    assert "INV-05-ASR-CONFIDENCE-GATE" in bad_ids

    good_turns = [
        DialogueTurn(turn_index=0, speaker="agent", text="Call is recorded.", events=["RECORDING_DISCLOSED"]),
        DialogueTurn(turn_index=1, speaker="user", text="Muffled birth date", asr_confidence=0.42),
        DialogueTurn(turn_index=2, speaker="agent", text="I didn't catch that clearly, could you please repeat?"),
        DialogueTurn(turn_index=3, speaker="user", text="10 May 1990", asr_confidence=0.95),
        DialogueTurn(turn_index=4, speaker="agent", text="Thank you for verifying your identity.", events=["IDENTITY_VERIFIED"]),
    ]
    assert _run_monitor(ctx, good_turns) == []
