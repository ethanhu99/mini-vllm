"""High-level interface for the initial single-request inference path."""

import logging
from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import Future
from threading import Condition, Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from engine.config import EngineConfig
from engine.model_runner import GenerationResult, GenerationUsage, ModelRunner
from engine.request import InferenceRequest
from engine.scheduler import Scheduler

logger = logging.getLogger(__name__)


# Temporary: this queue item serves only the fixed JSON microbatch worker.
class _PendingGeneration:
    def __init__(self, request: InferenceRequest, cancellation_event: Event | None) -> None:
        self.request = request
        self.cancellation_event = cancellation_event
        self.future: Future[GenerationResult] = Future()


class InferenceEngine:
    """Owns the model runner and exposes prompt-to-completion generation."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.model_runner = ModelRunner(self.config)
        # Temporary: serialize fixed batches and the separate streaming path on the model.
        self._execution_lock = Lock()
        self._queue_condition = Condition()
        self._closing = Event()
        self._pending: deque[_PendingGeneration] = deque()
        self.scheduler = Scheduler(self.config.max_num_seqs)
        # Temporary: the shared worker will advance the active requests one token at a time.
        self._batch_thread = Thread(target=self._batch_loop, name="mini-vllm-batcher", daemon=True)
        self._batch_thread.start()

    @property
    def model_load_time_seconds(self) -> float:
        return self.model_runner.model_load_time_seconds

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        cancellation_event: Event | None = None,
    ) -> GenerationResult:
        """Queue a request and wait for its scheduler-admitted batch result."""
        # Temporary: JSON creates its own queue item and scheduler ID here.
        # Both API routes will submit through the shared queue with the API request ID.
        request = InferenceRequest(
            request_id=str(uuid4()),
            prompt=prompt,
            max_tokens=max_new_tokens,
            temperature=temperature,
        )
        pending = _PendingGeneration(request, cancellation_event)
        with self._queue_condition:
            if self._closing.is_set():
                raise RuntimeError("microbatch worker closed")
            self._pending.append(pending)
            self._queue_condition.notify()
        return pending.future.result()

    def close(self) -> None:
        """Reject queued work and wait for any running fixed batch to finish."""
        with self._queue_condition:
            self._closing.set()
            while self._pending:
                item = self._pending.popleft()
                item.request.fail()
                item.future.set_exception(RuntimeError("microbatch worker closed"))
            self._queue_condition.notify_all()
        self._batch_thread.join()

    # Temporary: group compatible arrivals and run each group to completion.
    # Continuous batching admits queued requests between decode steps.
    def _batch_loop(self) -> None:
        while True:
            with self._queue_condition:
                self._queue_condition.wait_for(lambda: self._pending or self._closing.is_set())
                if self._closing.is_set():
                    return
                first = self._pending[0]
                key = (first.request.max_tokens, first.request.temperature)
                deadline = monotonic() + self.config.batch_wait_seconds
                while len(self._pending) < self.config.max_num_seqs and not self._closing.is_set():
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        break
                    self._queue_condition.wait(remaining)
                if self._closing.is_set():
                    return
                batch: list[_PendingGeneration] = []
                deferred: deque[_PendingGeneration] = deque()
                while self._pending and len(batch) < self.config.max_num_seqs:
                    item = self._pending.popleft()
                    item_key = (item.request.max_tokens, item.request.temperature)
                    if item_key == key:
                        batch.append(item)
                    else:
                        deferred.append(item)
                self._pending.extendleft(reversed(deferred))

            active = [
                item for item in batch
                if item.cancellation_event is None or not item.cancellation_event.is_set()
            ]
            for item in batch:
                if item not in active:
                    item.request.fail()
                    item.future.set_result(GenerationResult("", 0, 0, 0.0, "cancelled"))
            if not active:
                continue

            try:
                for item in active:
                    self.scheduler.add_request(item.request)
                admitted = self.scheduler.schedule()
                if len(admitted) == 1:
                    item = active[0]
                    with self._execution_lock:
                        result = self.model_runner.generate(
                            item.request.prompt,
                            max_new_tokens=item.request.max_tokens,
                            temperature=item.request.temperature,
                            cancellation_event=item.cancellation_event,
                        )
                    results = [result]
                else:
                    with self._execution_lock:
                        try:
                            results = self.model_runner.generate_batch(
                                [item.request.prompt for item in active],
                                max_new_tokens=active[0].request.max_tokens,
                                temperature=active[0].request.temperature,
                                cancellation_events=[item.cancellation_event for item in active],
                            )
                        except ValueError:
                            # Temporary: the shared worker will validate context before admission.
                            # A bad prompt (for example, one beyond the context limit)
                            # must not fail its otherwise valid batch peers.
                            results = []
                            for item in active:
                                try:
                                    results.append(self.model_runner.generate(
                                        item.request.prompt,
                                        max_new_tokens=item.request.max_tokens,
                                        temperature=item.request.temperature,
                                        cancellation_event=item.cancellation_event,
                                    ))
                                except ValueError as exc:
                                    results.append(exc)
                if len(results) != len(active):
                    raise RuntimeError("fixed generation batch returned the wrong number of results")
                for item, result in zip(active, results, strict=True):
                    if isinstance(result, BaseException):
                        self.scheduler.fail(item.request.request_id)
                        if not item.future.done():
                            item.future.set_exception(result)
                    else:
                        self.scheduler.complete(item.request.request_id)
                        if not item.future.cancelled():
                            item.future.set_result(result)
            except BaseException as exc:
                logger.exception("Fixed generation batch failed")
                for item in active:
                    if item.request.status.name == "RUNNING":
                        self.scheduler.fail(item.request.request_id)
                    if not item.future.done():
                        item.future.set_exception(exc)

    def stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        cancellation_event: Event | None = None,
        token_callback: Callable[[int], None] | None = None,
        input_token_callback: Callable[[int], None] | None = None,
    ) -> Generator[str, None, GenerationUsage]:
        """Yield text fragments while holding the single model execution slot."""
        # Temporary: streaming bypasses batch admission and holds the model for the entire stream.
        if cancellation_event is None:
            self._execution_lock.acquire()
        else:
            while not cancellation_event.is_set():
                if self._execution_lock.acquire(timeout=0.05):
                    break
            else:
                return GenerationUsage(0, 0, "cancelled")
        try:
            if self._closing.is_set():
                raise RuntimeError("microbatch worker closed")
            return (
                yield from self.model_runner.stream(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    cancellation_event=cancellation_event,
                    token_callback=token_callback,
                    input_token_callback=input_token_callback,
                )
            )
        finally:
            self._execution_lock.release()


LLMEngine = InferenceEngine
