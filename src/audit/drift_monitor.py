"""Statistical Process Control (CUSUM), PSI drift monitor, and automated Circuit Breaker."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from src.models import CircuitState


@dataclass(frozen=True, slots=True)
class DriftSnapshot:
    total_calls: int
    window_calls: int
    window_violation_rate: float
    window_critical_rate: float
    cusum_stat: float
    drift_detected: bool
    drift_trigger_call: int | None
    psi_score: float
    circuit_state: CircuitState


class DriftAndCircuitBreaker:
    """Online CUSUM change-point detector, PSI scorer, and safety circuit breaker."""

    def __init__(
        self,
        *,
        baseline_rate: float = 0.005,
        cusum_k: float = 0.005,
        cusum_h: float = 0.045,
        window_size: int = 500,
        critical_rate_threshold: float = 0.015,
        psi_bins: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.78, 1.01),
    ) -> None:
        self.baseline_rate = baseline_rate
        self.cusum_k = cusum_k
        self.cusum_h = cusum_h
        self.window_size = window_size
        self.critical_rate_threshold = critical_rate_threshold
        self.psi_bins = psi_bins

        self.total_calls: int = 0
        self._window_viol: deque[int] = deque(maxlen=window_size)
        self._window_crit: deque[int] = deque(maxlen=window_size)
        self._window_scores: deque[float] = deque(maxlen=window_size)
        self._baseline_bin_counts: list[int] = [0] * (len(psi_bins) - 1)
        self._baseline_n: int = 0

        self.cusum_stat: float = 0.0
        self.drift_detected: bool = False
        self.drift_trigger_call: int | None = None
        self.circuit_state: CircuitState = CircuitState.HEALTHY

    def _bin_index(self, score: float) -> int:
        for i in range(len(self.psi_bins) - 1):
            if self.psi_bins[i] <= score < self.psi_bins[i + 1]:
                return i
        return len(self.psi_bins) - 2

    def observe(self, *, has_violation: bool, has_critical: bool, risk_score: float) -> DriftSnapshot:
        """Update online statistics with one audited call verdict."""
        self.total_calls += 1
        v = 1 if has_violation else 0
        c = 1 if has_critical else 0

        self._window_viol.append(v)
        self._window_crit.append(c)
        self._window_scores.append(risk_score)

        # Warmup first `window_size` calls as reference baseline distribution for PSI
        if self._baseline_n < self.window_size:
            self._baseline_bin_counts[self._bin_index(risk_score)] += 1
            self._baseline_n += 1

        # One-sided upper CUSUM on violation indicator
        self.cusum_stat = max(0.0, self.cusum_stat + (v - self.baseline_rate - self.cusum_k))
        if not self.drift_detected and self.cusum_stat >= self.cusum_h:
            self.drift_detected = True
            self.drift_trigger_call = self.total_calls

        w_n = len(self._window_viol)
        viol_rate = sum(self._window_viol) / w_n
        crit_rate = sum(self._window_crit) / w_n

        # Circuit breaker state machine (requires min warmup of 100 calls)
        if w_n >= min(100, self.window_size):
            if crit_rate >= self.critical_rate_threshold:
                self.circuit_state = CircuitState.HALTED
            elif self.drift_detected or crit_rate >= 0.70 * self.critical_rate_threshold:
                if self.circuit_state != CircuitState.HALTED:
                    self.circuit_state = CircuitState.DEGRADED
            else:
                self.circuit_state = CircuitState.HEALTHY

        return DriftSnapshot(
            total_calls=self.total_calls,
            window_calls=w_n,
            window_violation_rate=viol_rate,
            window_critical_rate=crit_rate,
            cusum_stat=self.cusum_stat,
            drift_detected=self.drift_detected,
            drift_trigger_call=self.drift_trigger_call,
            psi_score=self.compute_psi(),
            circuit_state=self.circuit_state,
        )

    def compute_psi(self) -> float:
        """Compute Population Stability Index between warmup baseline and active window."""
        if self._baseline_n == 0 or not self._window_scores:
            return 0.0
        cur_counts = [0] * (len(self.psi_bins) - 1)
        for s in self._window_scores:
            cur_counts[self._bin_index(s)] += 1
        cur_n = len(self._window_scores)
        eps = 1e-4
        psi = 0.0
        for b_cnt, c_cnt in zip(self._baseline_bin_counts, cur_counts):
            p = max(b_cnt / self._baseline_n, eps)
            q = max(c_cnt / cur_n, eps)
            psi += (q - p) * math.log(q / p)
        return float(psi)

    def snapshot(self) -> DriftSnapshot:
        w_n = len(self._window_viol)
        viol_rate = (sum(self._window_viol) / w_n) if w_n else 0.0
        crit_rate = (sum(self._window_crit) / w_n) if w_n else 0.0
        return DriftSnapshot(
            total_calls=self.total_calls,
            window_calls=w_n,
            window_violation_rate=viol_rate,
            window_critical_rate=crit_rate,
            cusum_stat=self.cusum_stat,
            drift_detected=self.drift_detected,
            drift_trigger_call=self.drift_trigger_call,
            psi_score=self.compute_psi(),
            circuit_state=self.circuit_state,
        )
