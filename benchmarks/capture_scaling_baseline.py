"""Measure long contexts, open-loop SSE arrivals, and prefill with dense or paged KV."""

import argparse
import hashlib
import json
import platform
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from statistics import median
from threading import Barrier
from time import monotonic, sleep
from unittest.mock import patch
from urllib.error import URLError

import torch
from huggingface_hub import snapshot_download

from api.server import app
from benchmarks.capture_baseline import serve_api
from benchmarks.capture_continuous_baseline import REFERENCE, post
from benchmarks.gpu_memory import measure_gpu_memory, summarize_gpu_memory
from benchmarks.results import p95
from engine.config import EngineConfig
from engine.continuous_engine import ContinuousInferenceEngine, GenerationHandle
from engine.model_runner import ModelRunner
from engine.sampling import validate_model_scores

LENGTHS = (32, 256, 1024, 1792)
CONCURRENCIES = (1, 2, 4, 8)
SWEEP_WARMUPS = 1
SWEEP_ROUNDS = 3
SWEEP_OUTPUT_CAP = 16
ARRIVAL_RATES = (4, 12)
ARRIVAL_REQUESTS = 48
ARRIVAL_WARMUP_REQUESTS = 8
PREFILL_WARMUPS = 2
PREFILL_ROUNDS = 7


def exact_prompt(tokenizer, seed, length):
    history = "\n\n".join([seed] * (length // 32 + 2))
    suffix = "\n\nSummarize these notes about inference in one paragraph."
    ids = tokenizer(history, add_special_tokens=False).input_ids
    tail_length = len(tokenizer(suffix, add_special_tokens=False).input_ids)
    for offset in (0, -1, 1, -2, 2):
        prompt = tokenizer.decode(ids[: length - tail_length + offset]) + suffix
        actual = tokenizer(prompt).input_ids
        if len(actual) == length:
            return prompt, actual
    raise RuntimeError(f"could not build a prompt with exactly {length} tokens")


def read_stream(url, prompt, max_tokens, submitted, published):
    started = monotonic()
    request_id = None
    first_text = None
    usage = None
    try:
        with post(url, prompt, max_tokens) as response:
            event = None
            for line in response:
                line = line.decode().rstrip("\r\n")
                if line.startswith("event: "):
                    event = line.removeprefix("event: ")
                elif line.startswith("data: "):
                    data = line.removeprefix("data: ")
                    if event == "request":
                        request_id = json.loads(data)["request_id"]
                    elif event == "token" and first_text is None and json.loads(data)["text"]:
                        first_text = monotonic()
                    elif event == "usage":
                        usage = json.loads(data)
                    elif event == "error":
                        raise RuntimeError(json.loads(data)["detail"])
                    elif event == "done" and data == "[DONE]":
                        break
            else:
                raise RuntimeError("SSE closed without a done event")
        finished = monotonic()
        enqueued_at, handle = submitted.pop(request_id)
        times = published.pop(request_id)
        result = handle.result.result()
        expected_usage = {
            "input_tokens": result.prompt_tokens,
            "output_tokens": result.generated_tokens,
            "finish_reason": result.finish_reason,
        }
        if (
            usage != expected_usage
            or len(times) != result.generated_tokens
            or handle.first_token_at is None
        ):
            raise RuntimeError("token trace and generation result disagree")
    except (URLError, OSError, RuntimeError) as exc:
        return {"started_at": started, "error": str(exc)}

    return {
        "started_at": started,
        **expected_usage,
        "output_token_ids_sha256": hashlib.sha256(
            json.dumps(handle.request.output_token_ids).encode()
        ).hexdigest(),
        "queue_admission_ms": round((handle.started_at - enqueued_at) * 1_000, 3),
        "time_to_first_token_ms": round((handle.first_token_at - enqueued_at) * 1_000, 3),
        "time_to_first_text_ms": None
        if first_text is None
        else round((first_text - started) * 1_000, 3),
        "end_to_end_ms": round((finished - started) * 1_000, 3),
        "inter_token_ms": [round((b - a) * 1_000, 3) for a, b in pairwise(times)],
    }


def timed_requests(device, clients, request, plan, *, burst):
    barrier = Barrier(len(plan) + 1, timeout=10) if burst else None

    def client(prompt, cap):
        if barrier:
            barrier.wait()
        return request(prompt, cap)

    with measure_gpu_memory(device) as memory:
        started = monotonic()
        jobs = []
        for offset, prompt, cap in plan:
            if not burst:
                sleep(max(0.0, started + offset - monotonic()))
            jobs.append(clients.submit(client, prompt, cap))
        if barrier:
            barrier.wait()
        samples = [job.result() for job in jobs]
        wall_seconds = monotonic() - started
    for row, (offset, _, cap) in zip(samples, plan, strict=True):
        row["actual_arrival_ms"] = round((row.pop("started_at") - started) * 1_000, 3)
        row["scheduled_arrival_ms"] = round(offset * 1_000, 3)
        row["max_new_tokens"] = cap
    return {
        "wall_ms": round(wall_seconds * 1_000, 3),
        "output_tokens_per_second": round(
            sum(row.get("output_tokens", 0) for row in samples) / wall_seconds, 3
        ),
        "gpu_memory": memory,
        "requests": samples,
    }


def summarize_rounds(rounds, *, tail=False):
    rows = [row for sample in rounds for row in sample["requests"]]
    good = [row for row in rows if "error" not in row]
    if not good:
        raise RuntimeError(f"all requests failed: {rows[0]['error']}")
    summary = {
        "requests": len(rows),
        "failures": len(rows) - len(good),
        "median_output_tokens_per_second": median(
            row["output_tokens_per_second"] for row in rounds
        ),
        "gpu_memory": summarize_gpu_memory(row["gpu_memory"] for row in rounds),
    }
    metrics = {
        key: [row[key] for row in good if row[key] is not None]
        for key in (
            "queue_admission_ms",
            "time_to_first_token_ms",
            "time_to_first_text_ms",
            "end_to_end_ms",
        )
    }
    metrics["inter_token_ms"] = [value for row in good for value in row["inter_token_ms"]]
    cache = [row["kv_cache"] for row in rounds if "kv_cache" in row]
    if cache:
        summary["kv_cache"] = {
            "peak_live_tokens": max(row["peak_live_tokens"] for row in cache),
            "peak_reserved_blocks": max(row["peak_reserved_blocks"] for row in cache),
            "min_free_blocks": min(row["min_free_blocks"] for row in cache),
            "capacity_stalls": sum(row["capacity_stalls"] for row in cache),
        }
    for name, values in metrics.items():
        if values:
            summary[f"median_{name}"] = round(median(values), 3)
        if tail and len(values) > 1:
            summary[f"p95_{name}"] = round(p95(values), 3)
    return summary


def run_http(engine, prompts):
    submitted = {}
    published = defaultdict(list)
    submit, publish = engine.submit, GenerationHandle.publish
    pool = engine.kv_cache
    peak_live_tokens = peak_reserved_blocks = 0

    def observe_submit(request, *args, **kwargs):
        started = monotonic()
        handle = submit(request, *args, **kwargs)
        submitted[request.request_id] = started, handle
        return handle

    def observe_publish(handle, token_id):
        nonlocal peak_live_tokens, peak_reserved_blocks
        published[handle.request.request_id].append(monotonic())
        if pool is not None:
            peak_live_tokens = max(peak_live_tokens, pool.live_tokens)
            peak_reserved_blocks = max(peak_reserved_blocks, pool.reserved_blocks)
        publish(handle, token_id)

    app.state.engine = engine
    sweep, sustained = [], []
    with (
        serve_api() as base_url,
        ThreadPoolExecutor(max_workers=ARRIVAL_REQUESTS) as clients,
        patch.object(engine, "submit", new=observe_submit),
        patch.object(GenerationHandle, "publish", new=observe_publish),
    ):
        runner = engine.model_runner
        device = runner.device
        sample_token = runner.sample_next_token

        def check_then_sample(logits, *args, **kwargs):
            validate_model_scores(logits)
            return sample_token(logits, *args, **kwargs)

        def request(prompt, cap):
            return read_stream(base_url + "/stream", prompt, cap, submitted, published)

        def run(plan, *, burst, warmup=False):
            nonlocal peak_live_tokens, peak_reserved_blocks
            peak_live_tokens = peak_reserved_blocks = 0
            start_stalls = engine.cache_capacity_stalls
            start_free = pool.free_blocks if pool is not None else 0
            check = (
                patch.object(runner, "sample_next_token", check_then_sample)
                if warmup
                else nullcontext()
            )
            with check:
                sample = timed_requests(device, clients, request, plan, burst=burst)
            if warmup:
                for row in sample["requests"]:
                    if "error" in row:
                        raise RuntimeError(f"scaling warmup failed: {row['error']}")
            if pool is not None:
                if pool.live_tokens or pool.reserved_blocks or pool.free_blocks != start_free:
                    raise RuntimeError("KV pool did not return to its starting occupancy")
                sample["kv_cache"] = {
                    "peak_live_tokens": peak_live_tokens,
                    "peak_reserved_blocks": peak_reserved_blocks,
                    "min_free_blocks": start_free - peak_reserved_blocks,
                    "capacity_stalls": engine.cache_capacity_stalls - start_stalls,
                    "end_free_blocks": pool.free_blocks,
                }
            return sample

        for length in LENGTHS:
            for concurrency in CONCURRENCIES:
                plan = [(0.0, prompts[length], SWEEP_OUTPUT_CAP)] * concurrency
                for _ in range(SWEEP_WARMUPS):
                    run(plan, burst=True, warmup=True)
                rounds = [run(plan, burst=True) for _ in range(SWEEP_ROUNDS)]
                for row in (r for round_ in rounds for r in round_["requests"] if "error" not in r):
                    if row["input_tokens"] != length:
                        raise RuntimeError("server prompt length differs from sweep workload")
                sweep.append(
                    {
                        "prompt_tokens": length,
                        "concurrency": concurrency,
                        "rounds": rounds,
                        "summary": summarize_rounds(rounds, tail=True),
                    }
                )
                print(f"Sweep {length} tokens x {concurrency} requests complete", flush=True)

        for rate in ARRIVAL_RATES:
            workload = [
                (index / rate, prompts[LENGTHS[index % len(LENGTHS)]], 12 if index % 2 == 0 else 32)
                for index in range(ARRIVAL_REQUESTS)
            ]
            run(workload[:ARRIVAL_WARMUP_REQUESTS], burst=False, warmup=True)
            sample = run(workload, burst=False)
            sustained.append(
                {
                    "requests_per_second": rate,
                    "run": sample,
                    "summary": summarize_rounds([sample], tail=True),
                }
            )
            print(f"Sustained {rate} requests/s complete", flush=True)
    return sweep, sustained


def run_prefill(runner, prompt_ids):
    results = []
    pool = runner.kv_cache
    for length, ids in prompt_ids.items():
        samples = []
        for index in range(PREFILL_WARMUPS + PREFILL_ROUNDS):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with measure_gpu_memory(runner.device) as memory:
                started = monotonic()
                start.record()
                if pool is None:
                    result = runner.prefill(ids)
                else:
                    pool.reserve("prefill-benchmark", length)
                    try:
                        result = runner.prefill(ids, request_id="prefill-benchmark")
                    finally:
                        pool.release("prefill-benchmark")
                end.record()
                end.synchronize()
                wall_ms = (monotonic() - started) * 1_000
                if result[1].num_cached_tokens != length:
                    raise RuntimeError("prefill cache length differs from prompt length")
            del result
            if index >= PREFILL_WARMUPS:
                samples.append(
                    {
                        "wall_ms": round(wall_ms, 3),
                        "cuda_elapsed_ms": round(start.elapsed_time(end), 3),
                        "gpu_memory": memory,
                    }
                )
        results.append(
            {
                "prompt_tokens": length,
                "samples": samples,
                "summary": {
                    "median_wall_ms": median(row["wall_ms"] for row in samples),
                    "median_cuda_elapsed_ms": median(row["cuda_elapsed_ms"] for row in samples),
                    "gpu_memory": summarize_gpu_memory(row["gpu_memory"] for row in samples),
                },
            }
        )
        print(f"Prefill {length} tokens complete", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("dense", "paged"), default="dense")
    args = parser.parse_args()
    reference_bytes = REFERENCE.read_bytes()
    reference = json.loads(reference_bytes)
    metadata = reference["metadata"]
    config = EngineConfig(**metadata["engine"])
    config.use_paged_kv_cache = args.backend == "paged"
    revision = metadata["model_and_tokenizer_revision"]
    model_id = config.model_name
    config.model_name = snapshot_download(model_id, revision=revision, local_files_only=True)
    runner = ModelRunner(config)
    seeds = reference["fixtures"]["long"]["prompt"]
    workload = {length: exact_prompt(runner.tokenizer, seeds, length) for length in LENGTHS}
    prompts = {length: prompt for length, (prompt, _) in workload.items()}
    prefill = run_prefill(runner, {length: ids for length, (_, ids) in workload.items()})
    with patch("engine.continuous_engine.ModelRunner", return_value=runner):
        engine = ContinuousInferenceEngine(config)
    try:
        sweep, sustained = run_http(engine, prompts)
    finally:
        engine.close()
        app.state.engine = None

    capture = {
        "metadata": {
            "captured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "backend": "continuous-paged" if config.use_paged_kv_cache else "continuous",
            "kv_cache_pool_bytes": runner.kv_cache.storage_bytes if runner.kv_cache else None,
            "kv_cache_pool_blocks": runner.kv_cache.free_blocks if runner.kv_cache else None,
            "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
            "gpu": torch.cuda.get_device_name(runner.device),
            "torch": torch.__version__,
            "transformers": version("transformers"),
            "kernel": platform.release(),
            "model": model_id,
            "model_revision": revision,
            "dtype": config.dtype,
            "max_num_seqs": config.max_num_seqs,
            "max_model_len": config.max_model_len,
            "temperature": 0,
            "sweep_warmups_per_case": SWEEP_WARMUPS,
            "sweep_timed_rounds_per_case": SWEEP_ROUNDS,
            "sustained_warmup_requests_per_rate": ARRIVAL_WARMUP_REQUESTS,
            "prefill_warmups_per_length": PREFILL_WARMUPS,
            "prefill_timed_rounds_per_length": PREFILL_ROUNDS,
        },
        "prompts": prompts,
        "sweep": sweep,
        "sustained": sustained,
        "prefill": prefill,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(capture, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
