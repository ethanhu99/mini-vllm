"""Per-request benchmark records and summaries for measured trials."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean, median, quantiles

from benchmarks.gpu_memory import summarize_gpu_memory


@dataclass(slots=True)
class RequestResult:
    request_id: str
    scheduled_offset_seconds: float | None
    started_offset_seconds: float
    latency_seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    text: str | None = None
    output_token_ids: list[int] | None = None
    http_status: int | None = None
    server_request_id: str | None = None
    server_latency_seconds: float | None = None
    error: str | None = None


@dataclass(slots=True)
class Trial:
    wall_seconds: float
    requests: list[RequestResult]
    gpu_memory: dict[str, int] = field(default_factory=dict)
    fixed_batch_sizes: list[int] | None = None

    @property
    def completed(self) -> list[RequestResult]:
        return [request for request in self.requests if request.error is None]

    def rates(self) -> dict[str, float]:
        completed = self.completed
        return {
            "output_tokens_per_second": sum(row.output_tokens or 0 for row in completed)
            / self.wall_seconds,
            "completed_requests_per_second": len(completed) / self.wall_seconds,
        }


def p95(samples: list[float]) -> float:
    if len(samples) == 1:
        return samples[0]
    return quantiles(samples, n=100, method="inclusive")[94]


def summarize_latencies(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"mean_seconds": 0.0, "p95_seconds": 0.0}
    return {"mean_seconds": mean(samples), "p95_seconds": p95(samples)}


def summarize_trials(trials: list[Trial]) -> dict:
    completed = [row for trial in trials for row in trial.completed]
    total = sum(len(trial.requests) for trial in trials)
    latencies = [row.latency_seconds for row in completed]
    rates = [trial.rates() for trial in trials]
    return {
        "requests": total,
        "completed": len(completed),
        "failures": total - len(completed),
        "p50_latency_seconds": median(latencies) if latencies else None,
        "p95_latency_seconds": p95(latencies) if latencies else None,
        "median_output_tokens_per_second": median(row["output_tokens_per_second"] for row in rates),
        "median_completed_requests_per_second": median(
            row["completed_requests_per_second"] for row in rates
        ),
        "gpu_memory": summarize_gpu_memory(trial.gpu_memory for trial in trials),
    }


def summarize_arrivals(trials: list[Trial]) -> dict:
    launch_rates = []
    delays = []
    for trial in trials:
        scheduled = [row for row in trial.requests if row.scheduled_offset_seconds is not None]
        starts = [row.started_offset_seconds for row in scheduled]
        if len(starts) > 1 and max(starts) > min(starts):
            launch_rates.append((len(starts) - 1) / (max(starts) - min(starts)))
        delays.extend(
            row.started_offset_seconds - row.scheduled_offset_seconds for row in scheduled
        )
    return {
        "median_client_launch_rate_requests_per_second": median(launch_rates)
        if launch_rates
        else None,
        "p95_client_launch_delay_seconds": p95(delays) if delays else None,
        "max_client_launch_delay_seconds": max(delays) if delays else None,
    }


def write_report(path: Path, report: dict) -> None:
    def encode_trial(trial):
        return {**asdict(trial), **trial.rates()}

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, default=encode_trial, indent=2) + "\n", encoding="utf-8")
