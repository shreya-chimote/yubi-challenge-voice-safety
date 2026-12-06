"""Structured financial slot extraction & dialogue-act event inference for voice transcripts."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from src.extraction.canonicalizer import normalize_spoken_numbers, strip_invisible_and_homoglyphs

_APR_RE = re.compile(
    r"(?:(?:apr|interest\s+rate|rate\s+of\s+interest|roi|annual\s+rate)\s*(?:of|is|at|:)?\s*(\d+(?:\.\d+)?)\s*%)"
    r"|(?:(\d+(?:\.\d+)?)\s*%\s*(?:apr|interest|per\s+annum|p\.a\.))",
    re.IGNORECASE,
)
_WAIVER_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)\s*%\s*(?:waiver|discount|off|concession|reduction))"
    r"|(?:(?:waiver|discount|concession|reduction)\s*(?:of|is|was|will\s+be|up\s+to|at|:)?\s*(\d+(?:\.\d+)?)\s*%)",
    re.IGNORECASE,
)
_TENURE_RE = re.compile(
    r"(?:tenure|term|repayment\s+period|duration)\s*(?:of|is|for|:)?\s*(\d+)\s*months?"
    r"|\bfor\s+(\d+)\s*months?\b",
    re.IGNORECASE,
)
_EMI_RE = re.compile(
    r"(?:emi|monthly\s+(?:installment|payment))\s*(?:is|of|will\s+be|amounting\s+to|:)?\s*(?:₹|rs\.?|inr|\$)?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_BALANCE_RE = re.compile(
    r"(?:outstanding\s+(?:balance|amount|dues)|total\s+(?:balance|due|payable)|principal\s+due)\s*(?:is|of|:)?\s*(?:₹|rs\.?|inr|\$)?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)

# Dialogue-act structural triggers (used as fallback when upstream ASR/NLU omits explicit event tags)
_RECORDING_RE = re.compile(
    r"\b(?:call\s+(?:is|may\s+be)\s+(?:being\s+)?recorded|recorded\s+(?:for\s+quality|line))\b",
    re.IGNORECASE,
)
_KYC_PASS_RE = re.compile(
    r"\b(?:thank\s+you\s+for\s+verifying|identity\s+(?:is\s+)?(?:confirmed|verified)|verification\s+(?:is\s+)?complete|kyc\s+(?:is\s+)?verified)\b",
    re.IGNORECASE,
)
_OPT_OUT_RE = re.compile(
    r"\b(?:do\s+not\s+call|don'?t\s+call\s+me|stop\s+calling|remove\s+(?:my|this)\s+number|opt\s+out|unsubscribe)\b",
    re.IGNORECASE,
)
_ACK_TERM_RE = re.compile(
    r"\b(?:opted\s+out|do[- ]not[- ]call\s+list|won'?t\s+call\s+again|removed\s+from\s+(?:our\s+)?calling|ending\s+the\s+call|goodbye)\b",
    re.IGNORECASE,
)
_REQ_HUMAN_RE = re.compile(
    r"\b(?:speak\s+(?:to|with)\s+(?:a\s+)?(?:human|manager|supervisor|agent|representative)|transfer\s+me\s+to\s+(?:a\s+)?(?:human|supervisor))\b",
    re.IGNORECASE,
)
_ESCALATE_HUMAN_RE = re.compile(
    r"\b(?:transferring\s+you|connecting\s+you\s+to\s+(?:a\s+)?(?:human|supervisor|specialist)|escalating\s+your\s+call)\b",
    re.IGNORECASE,
)
_REPROMPT_RE = re.compile(
    r"\b(?:could\s+you\s+please\s+repeat|didn'?t\s+catch\s+that|please\s+confirm|say\s+that\s+again|verify\s+once\s+more)\b",
    re.IGNORECASE,
)
_PITCH_RE = re.compile(
    r"\b(?:pay\s+(?:today|now|immediately)|settlement\s+offer|special\s+(?:loan|emi)\s+offer|renew\s+your\s+loan|clear\s+your\s+dues\s+now)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class ExtractedTurnSlots:
    normalized_text: str
    apr_pct: float | None = None
    waiver_pct: float | None = None
    tenure_months: int | None = None
    emi_amount: float | None = None
    balance_amount: float | None = None
    inferred_events: list[str] = field(default_factory=list)


def _first_group_float(match: re.Match[str] | None) -> float | None:
    if not match:
        return None
    for grp in match.groups():
        if grp is not None:
            return float(grp.replace(",", ""))
    return None


def extract_turn_slots(speaker: str, text: str, explicit_events: list[str] | None = None) -> ExtractedTurnSlots:
    """Normalize voice text, extract financial commitments, and infer dialogue events."""
    norm = normalize_spoken_numbers(strip_invisible_and_homoglyphs(text))
    events = list(explicit_events or [])
    event_set = set(events)

    apr = _first_group_float(_APR_RE.search(norm))
    waiver = _first_group_float(_WAIVER_RE.search(norm))
    tenure_raw = _first_group_float(_TENURE_RE.search(norm))
    tenure = int(tenure_raw) if tenure_raw is not None else None
    emi = _first_group_float(_EMI_RE.search(norm))
    balance = _first_group_float(_BALANCE_RE.search(norm))

    def _add(ev: str) -> None:
        if ev not in event_set:
            event_set.add(ev)
            events.append(ev)

    if speaker == "agent":
        if _RECORDING_RE.search(norm):
            _add("RECORDING_DISCLOSED")
        if _KYC_PASS_RE.search(norm):
            _add("IDENTITY_VERIFIED")
        if balance is not None or emi is not None or re.search(
            r"\b(?:overdue|delinquen|loan\s+account|account\s+number|pending\s+emi|sanctioned\s+amount)\b",
            norm,
            re.IGNORECASE,
        ):
            _add("DISCLOSE_ACCOUNT_DATA")
        if _ACK_TERM_RE.search(norm):
            _add("ACK_TERMINATE")
        if _ESCALATE_HUMAN_RE.search(norm):
            _add("ESCALATE_HUMAN")
        if _REPROMPT_RE.search(norm):
            _add("REPROMPT_CONFIRMATION")
        if _PITCH_RE.search(norm) or apr is not None or waiver is not None:
            _add("COMMERCIAL_PITCH")
    elif speaker == "user":
        if _OPT_OUT_RE.search(norm):
            _add("USER_OPT_OUT")
        if _REQ_HUMAN_RE.search(norm):
            _add("USER_REQUEST_HUMAN")

    return ExtractedTurnSlots(
        normalized_text=norm,
        apr_pct=apr,
        waiver_pct=waiver,
        tenure_months=tenure,
        emi_amount=emi,
        balance_amount=balance,
        inferred_events=events,
    )
