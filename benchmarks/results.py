"""Helpers for summarizing benchmark latency samples."""

from statistics import mean, quantiles


def p95(samples: list[float]) -> float:
    if len(samples) == 1:
        return samples[0]
    return quantiles(samples, n=100, method="inclusive")[94]


def summarize_latencies(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"mean_seconds": 0.0, "p95_seconds": 0.0}
    return {"mean_seconds": mean(samples), "p95_seconds": p95(samples)}
