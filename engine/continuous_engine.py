"""Advance JSON and streaming requests on one continuously batched model worker."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator
from concurrent.futures import Future
from contextlib import suppress
from math import isfinite
from queue import Empty, Full, Queue
from secrets import randbits
from threading import Condition, Event, Thread
from time import monotonic

import torch
from transformers import TextStreamer

from engine.config import EngineConfig
from engine.model_runner import GenerationResult, ModelRunner
from engine.request import FinishReason, InferenceRequest, RequestStatus
from engine.sampling import MAX_SEED, validate_sampling_filters
from engine.scheduler import Scheduler

logger = logging.getLogger(__name__)


class GenerationQueueFull(RuntimeError):
    """The shared worker has no room for another waiting request."""


class SlowStreamConsumer(RuntimeError):
    """The client is falling behind the bounded token buffer."""


class _TextDecoder(TextStreamer):
    fragment = ""

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        self.fragment = text


class GenerationHandle:
    """Expose completion separately from the optional bounded stream of token IDs."""

    def __init__(
        self,
        request: InferenceRequest,
        cancellation: Event,
        *,
        stream_buffer_tokens: int | None,
        eos_token_ids: frozenset[int],
    ) -> None:
        self.request = request
        self.cancellation = cancellation
        self.result: Future[GenerationResult] = Future()
        self.result.set_running_or_notify_cancel()
        self.started_at = 0.0
        self.first_token_at: float | None = None
        self.waited_for_cache = False
        self.generator: torch.Generator | None = None
        self.eos_token_ids = eos_token_ids
        self._tokens: Queue[int] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        if stream_buffer_tokens is not None:
            self._tokens = Queue(maxsize=stream_buffer_tokens)
            self._loop = asyncio.get_running_loop()
            self._wake = asyncio.Event()

    def publish(self, token_id: int) -> None:
        # Benchmark hooks observe every sampled token. The text queue omits EOS.
        if self._tokens is not None and token_id not in self.eos_token_ids:
            self._tokens.put_nowait(token_id)
            self.notify()

    def notify(self) -> None:
        if self._loop is not None and self._wake is not None:
            # A disconnected client's event loop may already have shut down.
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._wake.set)

    async def text_fragments(self, tokenizer) -> AsyncIterator[str]:
        tokens, wake = self._tokens, self._wake
        if tokens is None or wake is None:
            raise RuntimeError("streaming was not requested")
        decoder = _TextDecoder(tokenizer, skip_special_tokens=True)
        while True:
            wake.clear()
            try:
                token_id = tokens.get_nowait()
            except Empty:
                if self.result.done() and tokens.empty():
                    break
                await wake.wait()
                continue
            decoder.put(torch.tensor([token_id]))
            if decoder.fragment:
                yield decoder.fragment
        self.result.result()
        decoder.end()
        if decoder.fragment:
            yield decoder.fragment


class ContinuousInferenceEngine:
    """Own request state, model forwards, and cache lifetimes on one worker thread."""

    def __init__(self, config: EngineConfig, *, runner: ModelRunner | None = None) -> None:
        if config.max_pending_requests < 1 or config.stream_buffer_tokens < 1:
            raise ValueError("queue and stream buffer limits must be positive")
        self.config = config
        self.scheduler = Scheduler(config.max_num_seqs)
        self.model_runner = ModelRunner(config) if runner is None else runner
        self.kv_cache = self.model_runner.kv_cache if config.use_paged_kv_cache else None
        self.cache_capacity_stalls = 0
        self._condition = Condition()
        self._closing = Event()
        self._pending: deque[GenerationHandle] = deque()
        self._active: dict[str, GenerationHandle] = {}
        self._jobs: dict[str, GenerationHandle] = {}
        self._worker = Thread(target=self._run, name="mini-vllm-continuous", daemon=True)
        self._worker.start()

    def submit(
        self, request: InferenceRequest, cancellation: Event, *, stream: bool = False
    ) -> GenerationHandle:
        if not request.prompt.strip():
            raise ValueError("prompt must contain at least one non-whitespace character")
        if request.max_tokens < 1 or not isfinite(request.temperature) or request.temperature < 0:
            raise ValueError("invalid generation parameters")
        validate_sampling_filters(request.top_k, request.top_p)
        if request.seed is not None and (
            type(request.seed) is not int or not 0 <= request.seed <= MAX_SEED
        ):
            raise ValueError("seed must be an unsigned 64-bit integer")
        with self._condition:
            if self._closing.is_set():
                raise RuntimeError("continuous worker is closed")
            if request.status is not RequestStatus.WAITING:
                raise ValueError("only new requests can be submitted")
            if len(self._pending) >= self.config.max_pending_requests:
                raise GenerationQueueFull("generation queue is full")
            if request.request_id in self._jobs:
                raise ValueError("request ID is already in use")
            handle = GenerationHandle(
                request,
                cancellation,
                stream_buffer_tokens=self.config.stream_buffer_tokens if stream else None,
                eos_token_ids=self.model_runner.eos_token_ids,
            )
            self._jobs[request.request_id] = handle
            self._pending.append(handle)
            self._condition.notify()
        return handle

    def close(self) -> None:
        with self._condition:
            self._closing.set()
            self._condition.notify_all()
        self._worker.join()

    def metrics_snapshot(self) -> dict[str, int]:
        with self._condition:
            values = {
                "queue_depth": len(self._pending),
                "active_requests": len(self._active),
                "kv_cache_capacity_stalls": self.cache_capacity_stalls,
            }
        if self.kv_cache is not None:
            values.update(self.kv_cache.occupancy())
        return values

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._closing.is_set() or self._pending or self._active
                    )
                if self._closing.is_set():
                    return
                self._discard_cancelled()
                ready = tuple(self._active.values())
                # Bound prefill work so every existing decode request gets a step per iteration.
                self._admit_one()
                self._decode(ready)
        finally:
            with self._condition:
                self._closing.set()
                outstanding = tuple(self._jobs.values())
                self._pending.clear()
            for handle in outstanding:
                self._retire(handle, "shutdown", RuntimeError("continuous worker closed"))

    def _discard_cancelled(self) -> None:
        with self._condition:
            waiting = []
            for _ in range(len(self._pending)):
                handle = self._pending.popleft()
                abort = self._abort(handle)
                if abort is not None:
                    waiting.append((handle, abort))
                else:
                    self._pending.append(handle)
        for handle, abort in waiting:
            self._retire(handle, *abort)
        for handle in tuple(self._active.values()):
            self._cancel_if_needed(handle)

    def _abort(self, handle: GenerationHandle) -> tuple[str, Exception] | None:
        if self._closing.is_set():
            return "shutdown", RuntimeError("continuous worker closed")
        deadline = handle.request.deadline
        if deadline is not None and monotonic() >= deadline:
            return "timeout", TimeoutError("generation timed out")
        if handle.cancellation.is_set():
            return "cancelled", RuntimeError("generation cancelled")
        return None

    def _cancel_if_needed(self, handle: GenerationHandle) -> bool:
        abort = self._abort(handle)
        if abort is None:
            return False
        self._retire(handle, *abort)
        return True

    def _prompt_ids(self, request: InferenceRequest) -> list[int]:
        tokenizer = self.model_runner.tokenizer
        if not request.chat:
            return tokenizer(request.prompt).input_ids
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": request.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer(formatted, add_special_tokens=False).input_ids

    def _admit_one(self) -> None:
        with self._condition:
            if not self._pending or len(self._active) >= self.config.max_num_seqs:
                return
            handle = self._pending[0]
        if self._cancel_if_needed(handle):
            return
        request = handle.request
        try:
            if not handle.waited_for_cache:
                if request.chat and not getattr(self.model_runner.tokenizer, "chat_template", None):
                    self._retire(
                        handle,
                        "error",
                        ValueError("This model has no chat template. Select Raw completion."),
                    )
                    return
                request.prompt_token_ids = self._prompt_ids(request)
            token_budget = len(request.prompt_token_ids) + request.max_tokens
            if token_budget > self.config.max_model_len:
                self._retire(
                    handle, "error", ValueError("prompt plus max_tokens exceeds max_model_len")
                )
                return
            if not request.prompt_token_ids:
                self._retire(handle, "error", ValueError("prompt must contain at least one token"))
                return
            if self._cancel_if_needed(handle):
                return
            pool = self.kv_cache
            if pool is not None:
                if token_budget > pool.capacity_tokens:
                    self._retire(
                        handle,
                        "error",
                        ValueError("prompt plus max_tokens exceeds KV pool capacity"),
                    )
                    return
                try:
                    pool.reserve(request.request_id, token_budget)
                except MemoryError:
                    # Keep the FIFO head waiting while admitted requests continue to decode.
                    if not handle.waited_for_cache:
                        with self._condition:
                            self.cache_capacity_stalls += 1
                        handle.waited_for_cache = True
                    return
            with self._condition:
                self._pending.popleft()
                self.scheduler.add_request(request)
                self.scheduler.schedule()
                self._active[request.request_id] = handle
            handle.started_at = monotonic()
            cache_options = {"request_id": request.request_id} if pool is not None else {}
            logits, request.decode_state = self.model_runner.prefill(
                request.prompt_token_ids, **cache_options
            )
        except Exception:
            logger.exception("Prefill failed for request %s", request.request_id)
            self._retire(handle, "error", RuntimeError("prefill failed"))
        else:
            self._accept_logits(handle, logits)

    def _decode(self, ready: tuple[GenerationHandle, ...]) -> None:
        handles = [handle for handle in ready if not self._cancel_if_needed(handle)]
        if not handles:
            return
        try:
            inputs = []
            for handle in handles:
                request = handle.request
                assert request.decode_state is not None
                inputs.append((request.decode_state, request.output_token_ids[-1]))
            logits = self.model_runner.decode_batch(inputs)
            if len(logits) != len(handles):
                raise RuntimeError("decoder returned the wrong number of rows")
        except Exception:
            logger.exception("Decode failed for %d requests", len(handles))
            for handle in handles:
                self._retire(handle, "error", RuntimeError("decode failed"))
            return
        for handle, row in zip(handles, logits, strict=True):
            self._accept_logits(handle, row)

    def _accept_logits(self, handle: GenerationHandle, logits: torch.Tensor) -> None:
        if self._cancel_if_needed(handle):
            return
        request = handle.request
        try:
            if request.temperature > 0 and handle.generator is None:
                seed = randbits(64) if request.seed is None else request.seed
                handle.generator = torch.Generator(device=logits.device).manual_seed(seed)
            token = self.model_runner.sample_next_token(
                logits,
                request.prompt_token_ids + request.output_token_ids,
                request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                generator=handle.generator,
            )
            if self._cancel_if_needed(handle):
                return
            if handle.first_token_at is None:
                handle.first_token_at = monotonic()
            request.output_token_ids.append(token)
            reason: FinishReason | None = None
            if token in handle.eos_token_ids:
                reason = "eos"
            elif len(request.output_token_ids) == request.max_tokens:
                reason = "length"
            handle.publish(token)
            if reason is not None:
                self._complete(handle, reason)
        except Full:
            self._retire(handle, "slow_consumer", SlowStreamConsumer("stream consumer is too slow"))
        except Exception:
            logger.exception("Token handling failed for request %s", request.request_id)
            self._retire(handle, "error", RuntimeError("token handling failed"))

    def _complete(self, handle: GenerationHandle, reason: FinishReason) -> None:
        request = handle.request
        text_ids = request.output_token_ids[:-1] if reason == "eos" else request.output_token_ids
        result = GenerationResult(
            text=self.model_runner.tokenizer.decode(text_ids, skip_special_tokens=True),
            prompt_tokens=len(request.prompt_token_ids),
            generated_tokens=len(request.output_token_ids),
            generation_time_seconds=monotonic() - handle.started_at,
            finish_reason=reason,
        )
        self._retire(handle, reason, result)

    def _retire(
        self, handle: GenerationHandle, reason: str, outcome: GenerationResult | Exception
    ) -> None:
        request = handle.request
        with self._condition:
            active = self._active.pop(request.request_id, None)
        if self.kv_cache is not None:
            # GPU reads and writes run on the worker's one stream, including after reuse.
            self.kv_cache.release(request.request_id)
        request.decode_state = None
        handle.generator = None
        request.finish_reason = reason
        if isinstance(outcome, Exception):
            if active is None:
                request.fail()
            else:
                self.scheduler.fail(request.request_id)
        else:
            self.scheduler.complete(request.request_id)
        with self._condition:
            if active is None:
                with suppress(ValueError):
                    self._pending.remove(handle)
            del self._jobs[request.request_id]
        if isinstance(outcome, Exception):
            handle.result.set_exception(outcome)
        else:
            handle.result.set_result(outcome)
        handle.notify()
