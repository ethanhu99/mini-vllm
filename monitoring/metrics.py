"""Small in-process request metric accumulator."""

from threading import Lock


class Metrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self.requests = 0
        self.failures = 0
        self.total_latency_seconds = 0.0

    def record(self, latency_seconds: float, *, failed: bool = False) -> None:
        with self._lock:
            self.requests += 1
            self.failures += int(failed)
            self.total_latency_seconds += latency_seconds

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "requests": self.requests,
                "failures": self.failures,
                "mean_latency_seconds": (
                    self.total_latency_seconds / self.requests if self.requests else 0.0
                ),
            }
