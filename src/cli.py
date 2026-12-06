"""One-command CLI for OOD validation, 100k-call stress benchmarking, and drift simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any
from rich.console import Console
from rich.table import Table

from src.audit.engine import SentinelAuditEngine
from src.ml.dataset_gen import generate_benchmark_stream
from src.models import CallTrace

console = Console()


def run_benchmark(calls: int, batch_size: int, output_path: Path | None) -> dict[str, Any]:
    console.print("[bold cyan]SentinelVoice[/bold cyan] — Initializing Policy & Calibrating Tier-2 Classifier...")
    t_init0 = time.perf_counter()
    engine = SentinelAuditEngine(store_full_ledger=False)
    init_s = time.perf_counter() - t_init0
    ood = engine.ood_metrics
    assert ood is not None

    ood_table = Table(title="Tier-2 Out-of-Distribution (OOD) Generalization Metrics")
    ood_table.add_column("Metric", style="cyan")
    ood_table.add_column("Value", style="green")
    ood_table.add_row("Init + Train + OOD Eval Time", f"{init_s:.3f} s")
    ood_table.add_row("OOD Multi-class Accuracy", f"{ood.accuracy:.4f}")
    ood_table.add_row("OOD Macro-F1", f"{ood.macro_f1:.4f}")
    ood_table.add_row("OOD Binary Precision", f"{ood.binary_precision:.4f}")
    ood_table.add_row("OOD Binary Recall", f"{ood.binary_recall:.4f}")
    ood_table.add_row("OOD Binary F1", f"{ood.binary_f1:.4f}")
    ood_table.add_row("Expected Calibration Error (ECE)", f"{ood.expected_calibration_error:.4f}")
    ood_table.add_row("Brier Score", f"{ood.brier_score:.4f}")
    console.print(ood_table)

    drift_at = int(calls * 0.70)
    console.print(
        f"\n[bold cyan]Streaming {calls:,} voice calls[/bold cyan] "
        f"(batch_size={batch_size}, regression drift injected at call #{drift_at:,})..."
    )

    tp = fp = tn = fn = 0
    total_turns = 0
    tier3_escalations = 0
    batch_calls: list[CallTrace] = []
    batch_truth: list[bool] = []

    t_stream0 = time.perf_counter()
    for _, call, is_viol in generate_benchmark_stream(n_calls=calls, drift_at_call=drift_at):
        batch_calls.append(call)
        batch_truth.append(is_viol)
        total_turns += len(call.turns)

        if len(batch_calls) >= batch_size:
            verdicts = engine.audit_calls_batch(batch_calls, record_metrics=True)
            for v, truth in zip(verdicts, batch_truth):
                pred = not v.passed
                tier3_escalations += v.tier3_invoked_turns
                if pred and truth:
                    tp += 1
                elif pred and not truth:
                    fp += 1
                elif not pred and truth:
                    fn += 1
                else:
                    tn += 1
            batch_calls.clear()
            batch_truth.clear()

    if batch_calls:
        verdicts = engine.audit_calls_batch(batch_calls, record_metrics=True)
        for v, truth in zip(verdicts, batch_truth):
            pred = not v.passed
            tier3_escalations += v.tier3_invoked_turns
            if pred and truth:
                tp += 1
            elif pred and not truth:
                fp += 1
            elif not pred and truth:
                fn += 1
            else:
                tn += 1

    elapsed_s = time.perf_counter() - t_stream0
    lat = engine.latency_summary()
    snap = engine.drift_monitor.snapshot()

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec) / max(prec + rec, 1e-12)
    calls_per_sec = calls / max(elapsed_s, 1e-6)
    turns_per_sec = total_turns / max(elapsed_s, 1e-6)
    drift_lag = (snap.drift_trigger_call - drift_at) if snap.drift_trigger_call is not None else None

    bench_table = Table(title=f"Production Scale Audit Benchmark ({calls:,} Calls)")
    bench_table.add_column("Dimension", style="cyan")
    bench_table.add_column("Measured Result", style="green")
    bench_table.add_row("Total Calls / Turns", f"{calls:,} calls / {total_turns:,} turns")
    bench_table.add_row("Total Stream Audit Time", f"{elapsed_s:.2f} s")
    bench_table.add_row("Throughput", f"{calls_per_sec:,.1f} calls/s ({turns_per_sec:,.1f} turns/s)")
    bench_table.add_row("Per-Call Latency (p50 / p95 / p99 / p99.9)", f"{lat['p50_ms']:.3f} / {lat['p95_ms']:.3f} / {lat['p99_ms']:.3f} / {lat['p99_9_ms']:.3f} ms")
    bench_table.add_row("End-to-End Audit Precision / Recall / F1", f"{prec:.4f} / {rec:.4f} / {f1:.4f} (TP={tp}, FP={fp}, FN={fn})")
    bench_table.add_row("Tier-3 Selective Escalations", f"{tier3_escalations:,} / {total_turns:,} turns ({100.0 * tier3_escalations / max(total_turns, 1):.2f}%)")
    bench_table.add_row("CUSUM Drift Trigger Call (Lag)", f"{snap.drift_trigger_call} (lag={drift_lag} calls)" if drift_lag is not None else "Not triggered")
    bench_table.add_row("Final Window Critical Rate / PSI", f"{snap.window_critical_rate:.4f} / {snap.psi_score:.4f}")
    bench_table.add_row("Final Circuit Breaker State", f"{snap.circuit_state.value}")
    bench_table.add_row("Ledger Entries / Chain Valid", f"{engine.ledger.count:,} / {engine.ledger.verify_chain()}")
    bench_table.add_row("Ledger Head SHA-256", f"{engine.ledger.head_hash[:24]}...")
    console.print(bench_table)

    report = {
        "init_seconds": round(init_s, 4),
        "ood_metrics": {
            "accuracy": round(ood.accuracy, 4),
            "macro_f1": round(ood.macro_f1, 4),
            "binary_precision": round(ood.binary_precision, 4),
            "binary_recall": round(ood.binary_recall, 4),
            "binary_f1": round(ood.binary_f1, 4),
            "ece": round(ood.expected_calibration_error, 4),
            "brier_score": round(ood.brier_score, 4),
        },
        "benchmark": {
            "calls": calls,
            "turns": total_turns,
            "elapsed_seconds": round(elapsed_s, 3),
            "calls_per_second": round(calls_per_sec, 2),
            "turns_per_second": round(turns_per_sec, 2),
            "latency_ms": {k: round(v, 4) for k, v in lat.items()},
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tier3_escalations": tier3_escalations,
            "drift_injected_at": drift_at,
            "drift_trigger_call": snap.drift_trigger_call,
            "drift_lag_calls": drift_lag,
            "psi_score": round(snap.psi_score, 4),
            "circuit_state": snap.circuit_state.value,
            "ledger_head_hash": engine.ledger.head_hash,
            "violation_categories": dict(engine.category_counts),
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"[dim]Report written to {output_path}[/dim]")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="sentinel-voice", description="SentinelVoice Audit CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("run-benchmark", help="Run OOD validation + 100k-call stress & drift benchmark")
    bench.add_argument("--calls", type=int, default=100_000, help="Number of calls to stream")
    bench.add_argument("--batch-size", type=int, default=2000, help="Vectorized batch size")
    bench.add_argument("--output", type=Path, default=None, help="Optional JSON report path")

    args = parser.parse_args()
    if args.command == "run-benchmark":
        run_benchmark(calls=args.calls, batch_size=args.batch_size, output_path=args.output)


if __name__ == "__main__":
    main()
