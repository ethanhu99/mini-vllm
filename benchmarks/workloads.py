"""Define shared serving scenarios and read saved workload manifests."""

import json
from dataclasses import dataclass, replace
from itertools import pairwise, product
from math import isfinite
from pathlib import Path

from benchmarks.load_test import MAX_REPLAY_CLIENTS, WorkloadRequest

SCALING_REFERENCE = Path(__file__).with_name("qwen-rtx4080-scaling-baseline.json")


@dataclass(slots=True)
class Scenario:
    name: str
    requests: list[WorkloadRequest]
    client_concurrency: int | None = None
    offered_requests_per_second: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("scenario name must be a nonempty string")
        if self.client_concurrency is not None and (
            type(self.client_concurrency) is not int
            or not 1 <= self.client_concurrency <= MAX_REPLAY_CLIENTS
        ):
            raise ValueError(
                f"client_concurrency must be an integer from 1 to {MAX_REPLAY_CLIENTS}"
            )
        rate = self.offered_requests_per_second
        if rate is not None and (type(rate) not in (float, int) or not isfinite(rate) or rate <= 0):
            raise ValueError("offered_requests_per_second must be finite and positive")


def parse_requests(rows) -> list[WorkloadRequest]:
    if not isinstance(rows, list):
        raise TypeError("expected a workload object with a requests array")
    requests = [WorkloadRequest(**row) for row in rows]
    if not requests:
        raise ValueError("the workload must contain at least one request")
    if len({row.request_id for row in requests}) != len(requests):
        raise ValueError("workload request IDs must be unique")
    if any(left.offset_seconds > right.offset_seconds for left, right in pairwise(requests)):
        raise ValueError("workload requests must be ordered by offset_seconds")
    return requests


def read_manifest(path: Path) -> tuple[dict, dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TypeError("expected a workload object")
    workload = document.get("workload", document)
    settings = document.get("run_config", {})
    if not isinstance(workload, dict) or not isinstance(settings, dict):
        raise TypeError("expected workload and run_config objects")
    return workload, settings


def parse_scenarios(workload: dict) -> list[Scenario]:
    rows = workload["scenarios"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("scenarios must be a nonempty array")
    scenarios = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("expected a scenario object")
        scenarios.append(Scenario(**{**row, "requests": parse_requests(row.get("requests"))}))
    if len({scenario.name for scenario in scenarios}) != len(scenarios):
        raise ValueError("scenario names must be unique")
    return scenarios


def load_suite() -> list[Scenario]:
    prompts = json.loads(SCALING_REFERENCE.read_text(encoding="utf-8"))["prompts"]
    mixed = [
        WorkloadRequest(f"{length}-{cap}", prompts[str(length)], 0, cap)
        for cap, length in product((12, 32), (32, 256, 1024, 1792))
    ]
    scenarios = [
        Scenario(f"concurrency-{clients}", mixed, client_concurrency=clients)
        for clients in (1, 2, 4, 8)
    ]
    for rate in (4, 12):
        scheduled = [
            replace(
                mixed[index % len(mixed)],
                request_id=f"request-{index + 1}",
                offset_seconds=index / rate,
            )
            for index in range(48)
        ]
        scenarios.append(Scenario(f"arrivals-{rate}", scheduled, offered_requests_per_second=rate))
    return scenarios
