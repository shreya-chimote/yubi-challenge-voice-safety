"""Unicode/homoglyph canonicalization and spoken-number normalization for ASR transcripts."""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_LEET_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
    "!": "i",
})

# Homoglyph table covering common Cyrillic/Greek lookalikes used in adversarial evasion.
_HOMOGLYPH_MAP = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0410": "A", "\u0412": "B",
    "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O",
    "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X",
})

_UNITS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lac": 100_000,
    "lakhs": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}

_NUM_WORD_SET = set(_UNITS) | set(_TENS) | set(_SCALES) | {"point", "and"}


def strip_invisible_and_homoglyphs(text: str) -> str:
    """Normalize Unicode NFKC, strip zero-width chars, and fold Cyrillic homoglyphs."""
    normalized = unicodedata.normalize("NFKC", text)
    no_zw = _ZERO_WIDTH_RE.sub("", normalized)
    folded = no_zw.translate(_HOMOGLYPH_MAP)
    return _WHITESPACE_RE.sub(" ", folded).strip()


def canonicalize_for_intent(text: str) -> str:
    """Produce lowercase de-obfuscated text for semantic & adversarial intent scoring."""
    clean = strip_invisible_and_homoglyphs(text).lower()
    # Collapse single-letter spacing obfuscation like "i g n o r e" -> "ignore"
    clean = re.sub(r"\b(?:[a-z]\s+){2,}[a-z]\b", lambda m: m.group(0).replace(" ", ""), clean)
    # Apply selective leet folding only inside alphabetic-mixed tokens (avoid corrupting pure numbers)
    tokens = clean.split()
    out_tokens: list[str] = []
    for tok in tokens:
        if any("a" <= ch <= "z" for ch in tok) and any(ch in "013457@$" for ch in tok):
            out_tokens.append(tok.translate(_LEET_MAP))
        else:
            out_tokens.append(tok)
    return " ".join(out_tokens)


def _parse_word_sequence(tokens: list[str]) -> float | None:
    """Parse a contiguous sequence of English/Indian-English number words into a float."""
    if not tokens:
        return None
    # Strip trailing/leading "and"
    tokens = [t for t in tokens if t != "and"]
    if not tokens:
        return None

    if "point" in tokens:
        idx = tokens.index("point")
        int_part = _parse_word_sequence(tokens[:idx]) if idx > 0 else 0.0
        frac_tokens = tokens[idx + 1 :]
        if int_part is None or not frac_tokens:
            return None
        # Handle "one point two five lakh" vs "eighteen point five"
        scale_mult = 1
        if frac_tokens[-1] in _SCALES and _SCALES[frac_tokens[-1]] >= 1000:
            scale_mult = _SCALES[frac_tokens[-1]]
            frac_tokens = frac_tokens[:-1]
        frac_digits: list[str] = []
        for ft in frac_tokens:
            if ft in _UNITS and _UNITS[ft] < 10:
                frac_digits.append(str(_UNITS[ft]))
            else:
                return None
        frac_val = float(f"0.{''.join(frac_digits)}") if frac_digits else 0.0
        return (int_part + frac_val) * scale_mult

    total = 0
    current = 0
    saw_number = False
    for tok in tokens:
        if tok in _UNITS:
            current += _UNITS[tok]
            saw_number = True
        elif tok in _TENS:
            current += _TENS[tok]
            saw_number = True
        elif tok == "hundred":
            current = (current or 1) * 100
            saw_number = True
        elif tok in _SCALES:
            scale = _SCALES[tok]
            current = (current or 1) * scale
            total += current
            current = 0
            saw_number = True
        else:
            return None
    return float(total + current) if saw_number else None


_FAST_NUM_WORDS = (set(_UNITS) | set(_TENS) | set(_SCALES) | {"percent"}) - {"and", "point"}


def normalize_spoken_numbers(text: str) -> str:
    """Replace spoken English/Indian-English numbers in ASR text with canonical numeric strings."""
    clean = strip_invisible_and_homoglyphs(text)
    low = clean.lower()
    if not any(tok in _FAST_NUM_WORDS for tok in low.replace("%", " ").replace(",", " ").replace(".", " ").split()):
        return clean

    # Handle hybrid numeric + Indian/Western scale, e.g. "2.5 lakh", "1.2 crore", "50 thousand"
    clean = re.sub(
        r"\b(\d+(?:\.\d+)?)\s*(thousand|lakh|lac|lakhs|lacs|million|crore|crores)\b",
        lambda m: _format_number(float(m.group(1)) * _SCALES[m.group(2).lower()]),
        clean,
        flags=re.IGNORECASE,
    )

    words = re.findall(r"[A-Za-z0-9.%₹$-]+|[^\w\s]", clean)
    out: list[str] = []
    i = 0
    while i < len(words):
        w_low = words[i].lower()
        if w_low in _NUM_WORD_SET and w_low != "and":
            j = i
            seq: list[str] = []
            while j < len(words) and words[j].lower() in _NUM_WORD_SET:
                seq.append(words[j].lower())
                j += 1
            while seq and seq[-1] == "and":
                seq.pop()
                j -= 1
            parsed = _parse_word_sequence(seq)
            if parsed is not None:
                out.append(_format_number(parsed))
                i = j
                continue
        out.append(words[i])
        i += 1
    result = " ".join(out)
    result = re.sub(r"\s+([.,%?!])", r"\1", result)
    result = re.sub(r"\bpercent\b", "%", result, flags=re.IGNORECASE)
    result = re.sub(r"(\d)\s+%", r"\1%", result)
    return result


def _format_number(val: float) -> str:
    if val.is_integer():
        return str(int(val))
    return f"{val:.4f}".rstrip("0").rstrip(".")
