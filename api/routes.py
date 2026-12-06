"""HTTP routes for generation, streaming, health, and process metrics."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Awaitable
from functools import partial
from os import getenv
from threading import Event, Lock
from time import monotonic, perf_counter
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Response
from fastapi import Request as FastAPIRequest
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from api.demo_access import limit_generation
from api.schemas import GenerateRequest, GenerateResponse
from engine.config import EngineConfig
from engine.continuous_engine import (
    ContinuousInferenceEngine,
    GenerationHandle,
    GenerationQueueFull,
    SlowStreamConsumer,
)
from engine.inference_engine import InferenceEngine
from engine.model_runner import GenerationResult, GenerationUsage
from engine.request import InferenceRequest
from monitoring.metrics import Metrics, RequestMetrics

router = APIRouter()
_engine_lock = Lock()
_metrics_lock = Lock()
logger = logging.getLogger(__name__)
_DEFAULT_BACKEND = "continuous-paged"
_BACKENDS = {
    "microbatch": InferenceEngine,
    "continuous": ContinuousInferenceEngine,
    "continuous-paged": ContinuousInferenceEngine,
}
_IDLE_ENGINE_METRICS = dict.fromkeys(
    (
        "queue_depth",
        "active_requests",
        "kv_cache_total_blocks",
        "kv_cache_reserved_blocks",
        "kv_cache_free_blocks",
        "kv_cache_live_tokens",
        "kv_cache_capacity_stalls",
    ),
    0,
)


async def _run_in_thread(func, *args, **kwargs):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(func, *args, **kwargs))


def _get_engine(app) -> InferenceEngine | ContinuousInferenceEngine:
    """Load the configured model once, on the first inference request."""
    engine = app.state.engine
    if engine is not None:
        return engine
    with _engine_lock:
        if getattr(app.state, "closing", False):
            raise RuntimeError("application is shutting down")
        if app.state.engine is None:
            backend = getenv("MINI_VLLM_BACKEND", _DEFAULT_BACKEND)
            config = EngineConfig(use_paged_kv_cache=backend == "continuous-paged")
            config.model_name = getenv("MINI_VLLM_MODEL", config.model_name)
            app.state.engine = _BACKENDS[backend](config)
        return app.state.engine


def close_engine(app) -> None:
    # An in-flight lazy load can outlive the HTTP task that started it.
    with _engine_lock:
        engine = app.state.engine
        app.state.engine = None
    if engine is not None:
        engine.close()


def _get_metrics(app) -> Metrics:
    if not hasattr(app.state, "metrics"):
        with _metrics_lock:
            if not hasattr(app.state, "metrics"):
                app.state.metrics = Metrics()
    return app.state.metrics


def _record_failure(app, started: float, *, cancelled=False) -> None:
    _get_metrics(app).record(perf_counter() - started, failed=True, cancelled=cancelled)


def _stream_usage(outcome: RequestMetrics, usage: GenerationUsage) -> str:
    outcome.record(
        cancelled=usage.finish_reason == "cancelled",
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.generated_tokens,
    )
    data = {
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.generated_tokens,
        "finish_reason": usage.finish_reason,
    }
    return f"event: usage\ndata: {json.dumps(data)}\n\n"


def _validate_generation_backend(app, payload: GenerateRequest) -> None:
    if not payload.chat and payload.top_k is None and payload.top_p is None and payload.seed is None:
        return
    engine = app.state.engine
    if engine is None:
        backend = _BACKENDS.get(getenv("MINI_VLLM_BACKEND", _DEFAULT_BACKEND))
        continuous = backend is ContinuousInferenceEngine
    else:
        continuous = isinstance(engine, ContinuousInferenceEngine)
    if not continuous:
        detail = (
            "Chat prompts require a continuous backend. Select Raw completion to use this backend."
            if payload.chat
            else "top_k, top_p, and seed require a continuous backend"
        )
        raise HTTPException(status_code=400, detail=detail)


def _submit_continuous(
    engine: ContinuousInferenceEngine,
    payload: GenerateRequest,
    request_id: str,
    cancellation: Event,
    *,
    stream: bool = False,
) -> GenerationHandle:
    timeout = payload.timeout_seconds
    request = InferenceRequest(
        request_id=request_id,
        prompt=payload.prompt,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
        deadline=None if timeout is None else monotonic() + timeout,
        top_k=payload.top_k,
        top_p=payload.top_p,
        seed=payload.seed,
        chat=payload.chat,
    )
    return engine.submit(request, cancellation, stream=stream)


async def _await_completion(
    generation: Awaitable[GenerationResult], request: FastAPIRequest
) -> GenerationResult:
    async def wait_for_disconnect() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    result = asyncio.ensure_future(generation)
    disconnected = asyncio.create_task(wait_for_disconnect())
    try:
        done, _ = await asyncio.wait((result, disconnected), return_when=asyncio.FIRST_COMPLETED)
        if result in done:
            return result.result()
        disconnected.result()
        raise asyncio.CancelledError
    finally:
        disconnected.cancel()
        if not result.cancel() and not result.cancelled():
            result.exception()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/metrics")
def metrics(request: FastAPIRequest, response: Response) -> dict[str, int | float]:
    response.headers["Cache-Control"] = "no-store"
    values = _get_metrics(request.app).snapshot()
    engine = request.app.state.engine
    values["model_loaded"] = int(engine is not None)
    values.update(_IDLE_ENGINE_METRICS)
    if isinstance(engine, (InferenceEngine, ContinuousInferenceEngine)):
        values.update(engine.metrics_snapshot())
    try:
        import torch

        if torch.cuda.is_available():
            values["gpu_memory_allocated_mb"] = torch.cuda.memory_allocated() / (1024 * 1024)
            values["gpu_memory_peak_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
        else:
            values["gpu_memory_allocated_mb"] = 0.0
            values["gpu_memory_peak_mb"] = 0.0
    except (ImportError, RuntimeError) as exc:
        logger.warning("Unable to read CUDA allocator metrics: %s", exc)
        values["gpu_memory_allocated_mb"] = 0.0
        values["gpu_memory_peak_mb"] = 0.0
    return values


@router.post("/generate", response_model=GenerateResponse)
async def generate(payload: GenerateRequest, request: FastAPIRequest) -> GenerateResponse:
    if getattr(request.app.state, "demo_limits", False):
        payload = limit_generation(payload)
    if not payload.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="prompt must contain at least one non-whitespace character",
        )
    _validate_generation_backend(request.app, payload)
    started = perf_counter()
    try:
        engine = await _run_in_thread(_get_engine, request.app)
    except asyncio.CancelledError:
        _record_failure(request.app, started, cancelled=True)
        raise
    except Exception as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=503, detail="model is unavailable") from exc

    request_id = str(uuid4())
    cancellation_event = Event()
    try:
        if isinstance(engine, ContinuousInferenceEngine):
            handle = _submit_continuous(engine, payload, request_id, cancellation_event)
            generation = asyncio.wrap_future(handle.result)
        else:
            # Baseline only: dispatch JSON through the blocking fixed-batch interface.
            generation = _run_in_thread(
                engine.generate,
                payload.prompt,
                max_new_tokens=payload.max_tokens,
                temperature=payload.temperature,
                cancellation_event=cancellation_event,
                request_id=request_id,
            )
        completion = _await_completion(generation, request)
        if payload.timeout_seconds is None:
            result = await completion
        else:
            result = await asyncio.wait_for(completion, timeout=payload.timeout_seconds)
    except asyncio.CancelledError:
        _record_failure(request.app, started, cancelled=True)
        raise
    except TimeoutError as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=504, detail="generation timed out") from exc
    except GenerationQueueFull as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ValueError as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=500, detail="inference failed") from exc
    finally:
        cancellation_event.set()

    latency = perf_counter() - started
    _get_metrics(request.app).record(
        latency,
        cancelled=result.finish_reason == "cancelled",
        input_tokens=result.prompt_tokens,
        output_tokens=result.generated_tokens,
    )
    return GenerateResponse(
        request_id=request_id,
        text=result.text,
        input_tokens=result.prompt_tokens,
        output_tokens=result.generated_tokens,
        finish_reason=result.finish_reason,
        latency_ms=latency * 1000,
        tokens_per_second=result.tokens_per_second,
    )


@router.post("/generate/stream")
async def generate_stream(
    payload: GenerateRequest,
    request: FastAPIRequest,
) -> StreamingResponse:
    if getattr(request.app.state, "demo_limits", False):
        payload = limit_generation(payload)
    if not payload.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="prompt must contain at least one non-whitespace character",
        )
    _validate_generation_backend(request.app, payload)
    started = perf_counter()
    try:
        engine = await _run_in_thread(_get_engine, request.app)
    except asyncio.CancelledError:
        _record_failure(request.app, started, cancelled=True)
        raise
    except Exception as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=503, detail="model is unavailable") from exc

    request_id = str(uuid4())
    cancellation_event = Event()
    outcome = RequestMetrics(_get_metrics(request.app), started)
    if isinstance(engine, ContinuousInferenceEngine):
        try:
            handle = _submit_continuous(
                engine, payload, request_id, cancellation_event, stream=True
            )
        except GenerationQueueFull as exc:
            outcome.record(failed=True)
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ValueError as exc:
            outcome.record(failed=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _continuous_stream(engine, handle, outcome)

    # Baseline uses thread-pool iteration to adapt the Transformers streamer to SSE.
    iterator = engine.stream(
        payload.prompt,
        max_new_tokens=payload.max_tokens,
        temperature=payload.temperature,
        cancellation_event=cancellation_event,
    )

    def next_fragment() -> str | GenerationUsage:
        try:
            return next(iterator)
        except StopIteration as exc:
            return exc.value

    async def events():
        loop = asyncio.get_running_loop()
        deadline = (
            loop.time() + payload.timeout_seconds if payload.timeout_seconds is not None else None
        )
        pending: asyncio.Task[str | GenerationUsage] | None = None
        try:
            yield f"event: request\ndata: {json.dumps({'request_id': request_id})}\n\n"
            while True:
                remaining = None if deadline is None else deadline - loop.time()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError
                pending = asyncio.create_task(_run_in_thread(next_fragment))
                if remaining is None:
                    fragment = await asyncio.shield(pending)
                else:
                    fragment = await asyncio.wait_for(asyncio.shield(pending), timeout=remaining)
                pending = None
                if isinstance(fragment, GenerationUsage):
                    usage = fragment
                    break
                if fragment:
                    yield f"event: token\ndata: {json.dumps({'text': fragment})}\n\n"
        except TimeoutError:
            cancellation_event.set()
            outcome.record(failed=True)
            yield 'event: error\ndata: {"detail":"generation timed out"}\n\n'
            return
        except ValueError as exc:
            outcome.record(failed=True)
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
            return
        except Exception:
            outcome.record(failed=True)
            logger.exception("Microbatch stream failed for request %s", request_id)
            yield 'event: error\ndata: {"detail":"inference failed"}\n\n'
            return
        finally:
            cancellation_event.set()
            # The executor can still be advancing the generator after the HTTP task is cancelled.
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)
            await _run_in_thread(iterator.close)

        yield _stream_usage(outcome, usage)
        yield "event: done\ndata: [DONE]\n\n"

    return _GenerationStreamingResponse(events(), cancellation_event, outcome)


class _GenerationStreamingResponse(StreamingResponse):
    def __init__(
        self, content: AsyncGenerator[str, None], cancellation: Event, outcome: RequestMetrics
    ) -> None:
        super().__init__(
            content,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )
        self._events = content
        self.cancellation = cancellation
        self._outcome = outcome

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Listen even when the ASGI server would only signal a disconnect on the next write.
        tasks = (
            asyncio.create_task(self.stream_response(send)),
            asyncio.create_task(self.listen_for_disconnect(receive)),
        )
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except OSError:
            pass  # The socket can also close before the receive task reports the disconnect.
        finally:
            self._outcome.record(cancelled=True)
            self.cancellation.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._events.aclose()


def _continuous_stream(
    engine: ContinuousInferenceEngine,
    handle: GenerationHandle,
    outcome: RequestMetrics,
) -> StreamingResponse:
    async def events():
        fragments = handle.text_fragments(engine.model_runner.tokenizer)
        deadline = handle.request.deadline
        try:
            yield f"event: request\ndata: {json.dumps({'request_id': handle.request.request_id})}\n\n"
            while True:
                next_fragment = anext(fragments, None)
                if deadline is None or handle.result.done():
                    fragment = await next_fragment
                else:
                    fragment = await asyncio.wait_for(next_fragment, deadline - monotonic())
                if fragment is None:
                    break
                yield f"event: token\ndata: {json.dumps({'text': fragment})}\n\n"
            result = handle.result.result()
            yield _stream_usage(
                outcome,
                GenerationUsage(
                    result.prompt_tokens, result.generated_tokens, result.finish_reason
                ),
            )
            yield "event: done\ndata: [DONE]\n\n"
        except Exception as exc:
            outcome.record(failed=True)
            if isinstance(exc, (ValueError, SlowStreamConsumer)):
                detail = str(exc)
            elif isinstance(exc, TimeoutError):
                detail = "generation timed out"
            else:
                logger.exception("Stream failed for request %s", handle.request.request_id)
                detail = "inference failed"
            yield f"event: error\ndata: {json.dumps({'detail': detail})}\n\n"
        finally:
            await fragments.aclose()

    return _GenerationStreamingResponse(events(), handle.cancellation, outcome)
