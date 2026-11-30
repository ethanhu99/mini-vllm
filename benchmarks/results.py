"""Helpers for summarizing benchmark latency samples."""

from statistics import mean


def summarize_latencies(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"mean_seconds": 0.0, "p95_seconds": 0.0}
    ordered = sorted(samples)
    index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered)) - 1))
    return {"mean_seconds": mean(ordered), "p95_seconds": ordered[index]}
