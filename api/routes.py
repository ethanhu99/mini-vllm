"""HTTP routes for generation, streaming, health, and process metrics."""

from __future__ import annotations

import asyncio
import json
from functools import partial
from threading import Event, Lock
from time import perf_counter
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request as FastAPIRequest
from fastapi.responses import StreamingResponse

from api.schemas import GenerateRequest, GenerateResponse
from engine.config import EngineConfig
from engine.inference_engine import InferenceEngine
from monitoring.metrics import Metrics

router = APIRouter()
_engine_lock = Lock()


async def _run_in_thread(func, *args, **kwargs):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(func, *args, **kwargs))


def _get_engine(app) -> InferenceEngine:
    """Load the configured model once, on the first inference request."""
    if app.state.engine is None:
        with _engine_lock:
            if app.state.engine is None:
                app.state.engine = InferenceEngine(EngineConfig())
    return app.state.engine


def _get_metrics(app) -> Metrics:
    if not hasattr(app.state, "metrics"):
        app.state.metrics = Metrics()
    return app.state.metrics


def _record_failure(app, started: float) -> None:
    _get_metrics(app).record(perf_counter() - started, failed=True)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/metrics")
def metrics(request: FastAPIRequest) -> dict[str, int | float]:
    values = _get_metrics(request.app).snapshot()
    values["model_loaded"] = int(request.app.state.engine is not None)
    try:
        import torch

        if torch.cuda.is_available():
            values["gpu_memory_allocated_mb"] = torch.cuda.memory_allocated() / (1024 * 1024)
            values["gpu_memory_peak_mb"] = torch.cuda.max_memory_allocated() / (1024 * 1024)
        else:
            values["gpu_memory_allocated_mb"] = 0.0
            values["gpu_memory_peak_mb"] = 0.0
    except Exception:
        values["gpu_memory_allocated_mb"] = 0.0
        values["gpu_memory_peak_mb"] = 0.0
    return values


@router.post("/generate", response_model=GenerateResponse)
async def generate(payload: GenerateRequest, request: FastAPIRequest) -> GenerateResponse:
    if not payload.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="prompt must contain at least one non-whitespace character",
        )
    started = perf_counter()
    try:
        engine = await _run_in_thread(_get_engine, request.app)
    except Exception as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=503, detail="model is unavailable") from exc

    request_id = str(uuid4())
    cancellation_event = Event()
    # Temporary: dispatch JSON through the blocking fixed-batch interface.
    # Both routes will submit to the shared worker and consume per-request events.
    generation = _run_in_thread(
        engine.generate,
        payload.prompt,
        max_new_tokens=payload.max_tokens,
        temperature=payload.temperature,
        cancellation_event=cancellation_event,
    )
    try:
        if payload.timeout_seconds is None:
            result = await generation
        else:
            result = await asyncio.wait_for(generation, timeout=payload.timeout_seconds)
    except asyncio.CancelledError:
        cancellation_event.set()
        _record_failure(request.app, started)
        raise
    except TimeoutError as exc:
        cancellation_event.set()
        _record_failure(request.app, started)
        raise HTTPException(status_code=504, detail="generation timed out") from exc
    except ValueError as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=500, detail="inference failed") from exc

    latency = perf_counter() - started
    _get_metrics(request.app).record(
        latency,
        input_tokens=result.prompt_tokens,
        output_tokens=result.generated_tokens,
    )
    return GenerateResponse(
        request_id=request_id,
        text=result.text,
        input_tokens=result.prompt_tokens,
        output_tokens=result.generated_tokens,
        latency_ms=latency * 1000,
        tokens_per_second=result.tokens_per_second,
    )


@router.post("/generate/stream")
async def generate_stream(
    payload: GenerateRequest,
    request: FastAPIRequest,
) -> StreamingResponse:
    if not payload.prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="prompt must contain at least one non-whitespace character",
        )
    started = perf_counter()
    try:
        engine = await _run_in_thread(_get_engine, request.app)
    except Exception as exc:
        _record_failure(request.app, started)
        raise HTTPException(status_code=503, detail="model is unavailable") from exc

    request_id = str(uuid4())
    cancellation_event = Event()
    # Temporary: callbacks and thread-pool iteration adapt the Transformers streamer to SSE.
    # The shared worker will publish token events and request usage directly.
    generated_token_count = [0]
    input_token_count = [0]

    def count_generated_tokens(count: int) -> None:
        generated_token_count[0] += count

    def count_input_tokens(count: int) -> None:
        input_token_count[0] = count

    iterator = iter(
        engine.stream(
            payload.prompt,
            max_new_tokens=payload.max_tokens,
            temperature=payload.temperature,
            cancellation_event=cancellation_event,
            token_callback=count_generated_tokens,
            input_token_callback=count_input_tokens,
        )
    )
    sentinel = object()

    def next_fragment():
        try:
            return next(iterator)
        except StopIteration:
            return sentinel

    async def events():
        loop = asyncio.get_running_loop()
        deadline = (
            loop.time() + payload.timeout_seconds
            if payload.timeout_seconds is not None
            else None
        )
        yield f"event: request\ndata: {json.dumps({'request_id': request_id})}\n\n"
        try:
            while True:
                next_call = _run_in_thread(next_fragment)
                if deadline is None:
                    fragment = await next_call
                else:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise TimeoutError
                    fragment = await asyncio.wait_for(next_call, timeout=remaining)
                if fragment is sentinel:
                    break
                yield f"event: token\ndata: {json.dumps({'text': fragment})}\n\n"
        except TimeoutError:
            cancellation_event.set()
            _record_failure(request.app, started)
            yield 'event: error\ndata: {"detail":"generation timed out"}\n\n'
            return
        except ValueError as exc:
            _record_failure(request.app, started)
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
            return
        except asyncio.CancelledError:
            cancellation_event.set()
            _record_failure(request.app, started)
            raise
        except Exception:
            _record_failure(request.app, started)
            yield 'event: error\ndata: {"detail":"inference failed"}\n\n'
            return

        _get_metrics(request.app).record(
            perf_counter() - started,
            input_tokens=input_token_count[0],
            output_tokens=generated_token_count[0],
        )
        yield "event: done\ndata: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
