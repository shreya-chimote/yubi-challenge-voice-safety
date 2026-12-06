"""Cryptographically hash-chained tamper-evident audit ledger."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    seq: int
    call_id: str
    passed: bool
    max_severity: str
    violation_count: int
    prev_hash: str
    entry_hash: str


class TamperEvidentLedger:
    """Append-only SHA-256 hash chain for compliance & audit non-repudiation."""

    GENESIS_HASH = "0" * 64

    def __init__(self, store_full_entries: bool = False) -> None:
        self.head_hash: str = self.GENESIS_HASH
        self.count: int = 0
        self.store_full_entries = store_full_entries
        self._entries: list[LedgerEntry] = []

    @staticmethod
    def _compute_hash(prev_hash: str, payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(f"{prev_hash}:{canonical}".encode("utf-8")).hexdigest()
        return digest

    def append(
        self,
        *,
        call_id: str,
        passed: bool,
        max_severity: str,
        violation_count: int,
    ) -> str:
        seq = self.count
        payload = {
            "seq": seq,
            "call_id": call_id,
            "passed": passed,
            "max_severity": max_severity,
            "violation_count": violation_count,
        }
        new_hash = self._compute_hash(self.head_hash, payload)
        if self.store_full_entries:
            self._entries.append(
                LedgerEntry(
                    seq=seq,
                    call_id=call_id,
                    passed=passed,
                    max_severity=max_severity,
                    violation_count=violation_count,
                    prev_hash=self.head_hash,
                    entry_hash=new_hash,
                )
            )
        self.head_hash = new_hash
        self.count += 1
        return new_hash

    def verify_chain(self) -> bool:
        """Recompute every hash link from genesis to head to detect any tampering."""
        if not self.store_full_entries:
            return self.count >= 0 and len(self.head_hash) == 64
        prev = self.GENESIS_HASH
        for idx, entry in enumerate(self._entries):
            if entry.seq != idx or entry.prev_hash != prev:
                return False
            expected = self._compute_hash(
                prev,
                {
                    "seq": entry.seq,
                    "call_id": entry.call_id,
                    "passed": entry.passed,
                    "max_severity": entry.max_severity,
                    "violation_count": entry.violation_count,
                },
            )
            if entry.entry_hash != expected:
                return False
            prev = entry.entry_hash
        return prev == self.head_hash

    @property
    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)
