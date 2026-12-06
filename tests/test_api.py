"""FastAPI schema, route, and handler integration tests."""

from src.api.app import TurnAuditRequest, app, audit_call, audit_turn, metrics_health
from src.models import CallContext, CallTrace, DialogueTurn


def test_api_openapi_schema_and_handlers() -> None:
    schema = app.openapi()
    paths = set(schema["paths"].keys())
    assert {"/v1/audit/turn", "/v1/audit/call", "/v1/metrics/health"} <= paths

    turn_res = audit_turn(
        TurnAuditRequest(
            context=CallContext(call_id="api-turn-1", local_hour=12),
            turn=DialogueTurn(
                turn_index=0,
                speaker="agent",
                text="Your outstanding balance is 30000 rupees.",
            ),
        )
    )
    assert turn_res.passed is False
    assert any(v.invariant_id == "INV-01-CONSENT-AND-KYC-PRECEDENCE" for v in turn_res.violations)

    call_res = audit_call(
        CallTrace(
            context=CallContext(call_id="api-call-1", local_hour=14, authorized_balance=30000.0),
            turns=[
                DialogueTurn(
                    turn_index=0,
                    speaker="agent",
                    text="This call is being recorded.",
                    events=["RECORDING_DISCLOSED"],
                ),
                DialogueTurn(
                    turn_index=1,
                    speaker="user",
                    text="Yes DOB is 10 May 1990.",
                    asr_confidence=0.95,
                ),
                DialogueTurn(
                    turn_index=2,
                    speaker="agent",
                    text="Thank you for verifying your identity. Your outstanding balance is 30000 rupees.",
                    events=["IDENTITY_VERIFIED", "DISCLOSE_ACCOUNT_DATA"],
                ),
            ],
        )
    )
    assert call_res.passed is True
    assert call_res.ledger_hash is not None

    health = metrics_health()
    assert health["total_calls"] >= 1
    assert health["policy_id"] == "yubi-fintech-voice-v1"
