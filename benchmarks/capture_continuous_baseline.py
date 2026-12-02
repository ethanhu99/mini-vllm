"""Compare fixed and continuous batching over the same loopback HTTP API."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter, sleep
from unittest.mock import patch
from urllib.request import Request, urlopen

import torch
from huggingface_hub import snapshot_download

from api.server import app
from benchmarks.capture_baseline import serve_api, summarize
from benchmarks.gpu_memory import measure_gpu_memory, summarize_gpu_memory
from engine.config import EngineConfig
from engine.continuous_engine import ContinuousInferenceEngine
from engine.inference_engine import InferenceEngine
from engine.model_runner import ModelRunner

REFERENCE = Path(__file__).with_name("qwen-rtx4080-baseline.json")
LATE_DELAY_SECONDS = 0.15
LONG_MAX_TOKENS = 64


def post(url, prompt, max_tokens):
    payload = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    return urlopen(request, timeout=60)


def generate(url, prompt, max_tokens):
    with post(url, prompt, max_tokens) as response:
        return json.load(response)


def stream(url, prompt, max_tokens):
    started = perf_counter()
    first_text_at = None
    usage = None
    fragments = []
    events = []
    done = False
    with post(url, prompt, max_tokens) as response:
        for line in response:
            line = line.decode().rstrip("\r\n")
            if line.startswith("event: "):
                events.append(line.removeprefix("event: "))
            elif line.startswith("data: ") and events and events[-1] == "token":
                text = json.loads(line.removeprefix("data: "))["text"]
                if text:
                    if first_text_at is None:
                        first_text_at = perf_counter()
                    fragments.append(text)
            elif line.startswith("data: ") and events and events[-1] == "usage":
                usage = json.loads(line.removeprefix("data: "))
            elif line == "data: [DONE]" and events and events[-1] == "done":
                done = True
    if (
        events[:1] != ["request"]
        or events[-2:] != ["usage", "done"]
        or not done
        or "error" in events
        or usage is None
    ):
        raise RuntimeError(f"incomplete SSE response: {events}")
    return started, first_text_at, "".join(fragments), usage


def simultaneous(url, clients, fixtures, max_tokens):
    barrier = Barrier(len(fixtures) + 1, timeout=10)

    def request(fixture):
        barrier.wait()
        return generate(url, fixture["prompt"], max_tokens)

    jobs = {name: clients.submit(request, fixture) for name, fixture in fixtures.items()}
    started = perf_counter()
    barrier.wait()
    responses = {name: job.result() for name, job in jobs.items()}
    elapsed = perf_counter() - started
    for name, response in responses.items():
        expected = fixtures[name]["sequential"]
        if response["text"] != expected["text"] or response["output_tokens"] != max_tokens:
            raise RuntimeError(f"JSON response differed from the reference for {name}")
    return {
        "workload_ms": round(elapsed * 1_000, 3),
        "request_latency_ms": {
            name: round(response["latency_ms"], 3) for name, response in responses.items()
        },
        "output_tokens_per_second": round(
            sum(response["output_tokens"] for response in responses.values()) / elapsed, 3
        ),
    }


def staggered(url, clients, fixtures, max_tokens, long_reference):
    barrier = Barrier(2, timeout=10)

    def long_request():
        barrier.wait()
        started = perf_counter()
        response = generate(url, fixtures["long"]["prompt"], LONG_MAX_TOKENS)
        return started, perf_counter(), response

    job = clients.submit(long_request)
    barrier.wait()
    sleep(LATE_DELAY_SECONDS)
    late_started, first_text_at, text, late_usage = stream(
        url + "/stream", fixtures["short"]["prompt"], max_tokens
    )
    long_started, long_done, response = job.result()
    if text != fixtures["short"]["sequential"]["text"] or response["text"] != long_reference.text:
        raise RuntimeError("staggered response differed from its reference")
    if (
        late_usage["output_tokens"] != max_tokens
        or response["output_tokens"] != long_reference.generated_tokens
        or response["finish_reason"] != long_reference.finish_reason
        or late_started >= long_done
    ):
        raise RuntimeError("long request did not have the expected token count and overlap")
    return {
        "late_arrival_ms": round((late_started - long_started) * 1_000, 3),
        "late_first_text_ms": (
            None if first_text_at is None else round((first_text_at - late_started) * 1_000, 3)
        ),
        "long_request_ms": round((long_done - long_started) * 1_000, 3),
        "late_text_before_long_response": first_text_at is not None and first_text_at < long_done,
        "late_usage": late_usage,
        "long_finish_reason": response["finish_reason"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON output file")
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    reference = json.loads(REFERENCE.read_text())
    fixtures, metadata = reference["fixtures"], reference["metadata"]
    max_tokens = metadata["max_new_tokens"]
    config = EngineConfig(**metadata["engine"])
    model_id = config.model_name
    revision = metadata["model_and_tokenizer_revision"]
    config.model_name = snapshot_download(model_id, revision=revision, local_files_only=True)
    runner = ModelRunner(config)
    long_reference = runner.generate(fixtures["long"]["prompt"], max_new_tokens=LONG_MAX_TOKENS)

    # Reuse one model and alternate cases to reduce the effects of GPU clock and temperature drift.
    with (
        patch("engine.inference_engine.ModelRunner", return_value=runner),
        patch("engine.continuous_engine.ModelRunner", return_value=runner),
    ):
        engines = {
            "microbatch": InferenceEngine(config),
            "continuous": ContinuousInferenceEngine(config),
        }
    fixed_sizes, continuous_sizes = [], []
    fixed_decode, continuous_decode = runner.generate_batch, runner.decode_batch

    def observe_fixed(prompts, **options):
        fixed_sizes.append(len(prompts))
        return fixed_decode(prompts, **options)

    def observe_continuous(requests):
        continuous_sizes.append(len(requests))
        return continuous_decode(requests)

    warmup = metadata["warmup_rounds_per_mode"]
    runs = {mode: {"simultaneous": [], "staggered": []} for mode in engines}
    try:
        with (
            serve_api() as url,
            ThreadPoolExecutor(max_workers=len(fixtures)) as clients,
            patch.object(runner, "generate_batch", new=observe_fixed),
            patch.object(runner, "decode_batch", new=observe_continuous),
        ):
            for index in range(warmup + args.rounds):
                order = engines if index % 2 == 0 else reversed(engines)
                for mode in order:
                    app.state.engine = engines[mode]
                    fixed_sizes.clear()
                    continuous_sizes.clear()
                    with measure_gpu_memory(runner.device) as simultaneous_memory:
                        group = simultaneous(url, clients, fixtures, max_tokens)
                    group["max_observed_batch_size"] = max(
                        fixed_sizes + continuous_sizes, default=1
                    )
                    with measure_gpu_memory(runner.device) as staggered_memory:
                        late = staggered(url, clients, fixtures, max_tokens, long_reference)
                    if index >= warmup:
                        group["gpu_memory"] = simultaneous_memory
                        late["gpu_memory"] = staggered_memory
                        runs[mode]["simultaneous"].append(group)
                        runs[mode]["staggered"].append(late)
    finally:
        for engine in engines.values():
            engine.close()
        app.state.engine = None

    summary = summarize({mode: samples["simultaneous"] for mode, samples in runs.items()})
    for mode, samples in runs.items():
        late = samples["staggered"]
        for key in ("late_arrival_ms", "late_first_text_ms", "long_request_ms"):
            values = [sample[key] for sample in late if sample[key] is not None]
            summary[mode][f"median_{key}"] = round(median(values), 3) if values else None
        summary[mode]["late_text_before_long_response_count"] = sum(
            sample["late_text_before_long_response"] for sample in late
        )
        summary[mode]["staggered_gpu_memory"] = summarize_gpu_memory(
            sample["gpu_memory"] for sample in late
        )
    capture = {
        "captured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "reference_capture": REFERENCE.name,
        "reference_sha256": hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(runner.device),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "model": model_id,
        "model_revision": revision,
        "dtype": config.dtype,
        "max_num_seqs": config.max_num_seqs,
        "microbatch_wait_seconds": config.batch_wait_seconds,
        "warmup_rounds_per_mode": warmup,
        "timed_rounds_per_mode": args.rounds,
        "simultaneous_prompt_token_counts": {
            name: len(f["prompt_token_ids"]) for name, f in fixtures.items()
        },
        "simultaneous_max_new_tokens": max_tokens,
        "staggered_long_max_new_tokens": LONG_MAX_TOKENS,
        "staggered_long_output_tokens": long_reference.generated_tokens,
        "staggered_late_max_new_tokens": max_tokens,
        "staggered_target_delay_seconds": LATE_DELAY_SECONDS,
        "summary": summary,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(capture, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
