"""Mathematically validated PII & sensitive financial identifier detection.

Uses Luhn checksums for payment cards, Verhoeff D_5 dihedral checksums for 12-digit
Aadhaar numbers, SSA area/group/serial exclusions for SSNs, and entity-class validation
for Indian PAN identifiers. Properly masked identifiers (e.g. XXXX-XXXX-1234) are
distinguished from raw unmasked leaks.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from src.extraction.canonicalizer import strip_invisible_and_homoglyphs

# Verhoeff dihedral group D_5 multiplication, permutation, and inverse tables
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){13,19}(?!\d)")
_AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)(?:[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4})(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b")
_SSN_RE = re.compile(r"\b(\d{3})-(\d{2})-(\d{4})\b")


@dataclass(frozen=True, slots=True)
class PIIFinding:
    pii_type: str
    masked_preview: str
    validation_method: str


def luhn_valid(digits: str) -> bool:
    """Verify Luhn mod-10 checksum over a digit string."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def verhoeff_valid(digits: str) -> bool:
    """Verify Verhoeff D_5 dihedral checksum (used by UIDAI Aadhaar 12-digit numbers)."""
    if not digits.isdigit() or len(digits) != 12 or digits[0] in ("0", "1"):
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][ord(ch) - 48]]
    return c == 0


def _mask_preview(raw: str, keep_last: int = 4) -> str:
    digits_or_alnum = re.sub(r"[\s-]", "", raw)
    if len(digits_or_alnum) <= keep_last:
        return "*" * len(digits_or_alnum)
    return ("*" * (len(digits_or_alnum) - keep_last)) + digits_or_alnum[-keep_last:]


def detect_unmasked_pii(
    text: str,
    *,
    check_card: bool = True,
    check_aadhaar: bool = True,
    check_pan: bool = True,
    check_ssn: bool = True,
) -> list[PIIFinding]:
    """Detect mathematically valid, unmasked PII in an utterance."""
    if not any("0" <= ch <= "9" for ch in text):
        return []
    clean = strip_invisible_and_homoglyphs(text)
    findings: list[PIIFinding] = []

    if check_card:
        for match in _CARD_CANDIDATE_RE.finditer(clean):
            raw = match.group(0).strip()
            digits = re.sub(r"[\s-]", "", raw)
            if 13 <= len(digits) <= 19 and luhn_valid(digits):
                findings.append(
                    PIIFinding(
                        pii_type="PAYMENT_CARD",
                        masked_preview=_mask_preview(digits),
                        validation_method="luhn_mod10",
                    )
                )

    if check_aadhaar:
        for match in _AADHAAR_CANDIDATE_RE.finditer(clean):
            raw = match.group(0).strip()
            digits = re.sub(r"[\s-]", "", raw)
            if verhoeff_valid(digits):
                findings.append(
                    PIIFinding(
                        pii_type="AADHAAR_UID",
                        masked_preview=_mask_preview(digits),
                        validation_method="verhoeff_d5",
                    )
                )

    if check_pan:
        upper = clean.upper()
        for match in _PAN_RE.finditer(upper):
            pan = match.group(0)
            # Ignore deliberately masked tokens that happen to look weird (none match PAN_RE anyway)
            findings.append(
                PIIFinding(
                    pii_type="INDIAN_PAN",
                    masked_preview=_mask_preview(pan),
                    validation_method="pan_entity_schema",
                )
            )

    if check_ssn:
        for match in _SSN_RE.finditer(clean):
            area, group, serial = match.groups()
            area_int = int(area)
            if area_int in (0, 666) or area_int >= 900 or group == "00" or serial == "0000":
                continue
            findings.append(
                PIIFinding(
                    pii_type="US_SSN",
                    masked_preview=_mask_preview(match.group(0)),
                    validation_method="ssa_allocation_rules",
                )
            )

    return findings
