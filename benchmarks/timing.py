"""Collect request and KV timings in the in-process benchmark server."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from time import monotonic
from unittest.mock import patch

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from benchmarks.results import RequestResult, Trial
from engine.continuous_engine import ContinuousInferenceEngine, GenerationHandle


@dataclass(slots=True)
class RequestTiming:
    submitted_at: float
    prefill_at: float | None = None
    tokens: list[float] = field(default_factory=list)

    def annotate(self, row: RequestResult, origin: float) -> None:
        row.engine_submitted_offset_seconds = self.submitted_at - origin
        if self.prefill_at is not None:
            row.prefill_started_offset_seconds = self.prefill_at - origin
        count = row.output_tokens if row.output_tokens is not None else len(self.tokens)
        row.sampled_token_offsets_seconds = [when - origin for when in self.tokens[:count]]
        if row.error is None and (self.prefill_at is None or len(self.tokens) < count):
            row.error = "engine timing trace is incomplete"


class _TokenClock(StoppingCriteria):
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.events: list[torch.cuda.Event] = []
        self.cpu_times: list[float] = []
        self.anchor = None
        if device.type == "cuda":
            self.anchor = self.record_event()
            self.anchor.synchronize()
        self.origin = monotonic()

    def record_event(self) -> torch.cuda.Event:
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if self.anchor is None:
            self.cpu_times.append(monotonic())
        else:
            # Record after selection on the model stream without synchronizing each step.
            self.events.append(self.record_event())
        return False

    def times(self) -> list[float]:
        if self.anchor is None:
            return self.cpu_times
        if self.events:
            self.events[-1].synchronize()
        return [self.origin + self.anchor.elapsed_time(event) / 1000 for event in self.events]


@contextmanager
def trace_transformers(runner, traces: list[RequestTiming]):
    if not traces:
        yield
        return

    generate = runner.model.generate

    def observe(*args, **kwargs):
        clock = _TokenClock(runner.device)
        for trace in traces:
            trace.prefill_at = clock.origin
        criteria = kwargs.get("stopping_criteria") or ()
        kwargs["stopping_criteria"] = StoppingCriteriaList([*criteria, clock])
        result = generate(*args, **kwargs)
        times = clock.times()
        for trace in traces:
            trace.tokens = times
        return result

    with patch.object(runner.model, "generate", new=observe):
        yield


class ServerTiming:
    def __init__(self, engine) -> None:
        self.engine = engine
        self.pool = getattr(engine, "kv_cache", None)
        self.traces: dict[str, RequestTiming] = {}
        self.peak_live = self.peak_reserved = self.start_stalls = 0

    def start_trial(self) -> None:
        self.traces.clear()
        if self.pool is not None:
            self.peak_live = self.pool.live_tokens
            self.peak_reserved = self.pool.reserved_blocks
            self.start_stalls = self.engine.cache_capacity_stalls

    def annotate(self, rows: list[RequestResult], origin: float) -> None:
        for row in rows:
            trace = self.traces.get(row.server_request_id)
            if trace is not None:
                trace.annotate(row, origin)
            elif row.error is None:
                row.error = "engine timing trace is missing"

    def finish_trial(self, trial: Trial) -> None:
        if self.pool is not None:
            trial.kv_cache = {
                "peak_live_tokens": self.peak_live,
                "peak_reserved_blocks": self.peak_reserved,
                "min_free_blocks": self.pool.free_blocks
                + self.pool.reserved_blocks
                - self.peak_reserved,
                "capacity_stalls": self.engine.cache_capacity_stalls - self.start_stalls,
                "end_free_blocks": self.pool.free_blocks,
            }

    @contextmanager
    def observe(self):
        with ExitStack() as stack:
            if isinstance(self.engine, ContinuousInferenceEngine):
                self._observe_continuous(stack)
            else:
                self._observe_fixed(stack)
            if self.pool is not None:
                reserve, commit = self.pool.reserve, self.pool.commit

                def observe_reserve(*args, **kwargs):
                    reserve(*args, **kwargs)
                    self.peak_reserved = max(self.peak_reserved, self.pool.reserved_blocks)

                def observe_commit(*args, **kwargs):
                    commit(*args, **kwargs)
                    self.peak_live = max(self.peak_live, self.pool.live_tokens)

                stack.enter_context(patch.object(self.pool, "reserve", new=observe_reserve))
                stack.enter_context(patch.object(self.pool, "commit", new=observe_commit))
            yield

    def _observe_continuous(self, stack: ExitStack) -> None:
        submit, publish = self.engine.submit, GenerationHandle.publish

        def observe_submit(request, *args, **kwargs):
            self.traces[request.request_id] = RequestTiming(monotonic())
            return submit(request, *args, **kwargs)

        def observe_publish(handle, token_id):
            trace = self.traces.get(handle.request.request_id)
            if trace is not None:
                trace.prefill_at = handle.started_at
                trace.tokens.append(monotonic() if trace.tokens else handle.first_token_at)
            return publish(handle, token_id)

        stack.enter_context(patch.object(self.engine, "submit", new=observe_submit))
        stack.enter_context(patch.object(GenerationHandle, "publish", new=observe_publish))

    def _observe_fixed(self, stack: ExitStack) -> None:
        runner = self.engine.model_runner
        generate, single, batch = self.engine.generate, runner.generate, runner.generate_batch
        pending = {}

        def observe_submit(prompt, *, request_id, cancellation_event, **kwargs):
            trace = RequestTiming(monotonic())
            self.traces[request_id] = pending[cancellation_event] = trace
            try:
                return generate(
                    prompt, request_id=request_id, cancellation_event=cancellation_event, **kwargs
                )
            finally:
                pending.pop(cancellation_event, None)

        def observe_single(prompt, *, cancellation_event, **kwargs):
            traces = [pending[cancellation_event]] if cancellation_event in pending else []
            with trace_transformers(runner, traces):
                return single(prompt, cancellation_event=cancellation_event, **kwargs)

        def observe_batch(prompts, *, cancellation_events, **kwargs):
            traces = [pending[event] for event in cancellation_events if event in pending]
            with trace_transformers(runner, traces):
                return batch(prompts, cancellation_events=cancellation_events, **kwargs)

        stack.enter_context(patch.object(self.engine, "generate", new=observe_submit))
        stack.enter_context(patch.object(runner, "generate", new=observe_single))
        stack.enter_context(patch.object(runner, "generate_batch", new=observe_batch))
