"""Small in-process request metric accumulator."""

from threading import Lock
from time import perf_counter


class Metrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self.requests = 0
        self.failures = 0
        self.cancellations = 0
        self.total_latency_seconds = 0.0
        self.input_tokens = 0
        self.output_tokens = 0

    def record(
        self,
        latency_seconds: float,
        *,
        failed: bool = False,
        cancelled: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        with self._lock:
            self.requests += 1
            self.failures += int(failed or cancelled)
            self.cancellations += int(cancelled)
            self.total_latency_seconds += latency_seconds
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "requests": self.requests,
                "failures": self.failures,
                "cancellations": self.cancellations,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "mean_latency_seconds": (
                    self.total_latency_seconds / self.requests if self.requests else 0.0
                ),
            }


class RequestMetrics:
    """Let the streaming response and its event generator share one outcome."""

    def __init__(self, metrics: Metrics, started: float) -> None:
        self._metrics = metrics
        self._started = started
        self._recorded = False

    def record(self, *, failed=False, cancelled=False, input_tokens=0, output_tokens=0) -> None:
        if self._recorded:
            return
        self._recorded = True
        self._metrics.record(
            perf_counter() - self._started,
            failed=failed,
            cancelled=cancelled,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
