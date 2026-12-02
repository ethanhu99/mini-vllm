"""Capture the original Qwen greedy outputs and warmed /generate timings."""

import argparse
import json
import platform
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from threading import Thread
from time import perf_counter, sleep
from unittest.mock import patch
from urllib.request import Request, urlopen

import torch
import uvicorn
from huggingface_hub import snapshot_download
from transformers import LogitsProcessorList

from api.server import app
from benchmarks.gpu_memory import measure_gpu_memory, summarize_gpu_memory
from engine.config import EngineConfig
from engine.inference_engine import InferenceEngine
from engine.model_runner import ModelRunner
from engine.sampling import validate_model_scores

MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MAX_NEW_TOKENS = 32
TEMPERATURE = 0.0
WARMUP_ROUNDS = 2
PROMPTS = {
    "short": "Explain KV caching briefly.",
    "medium": (
        "A language model server handles multiple requests that arrive at different times. "
        "Explain how continuous batching lets a new request join while another finishes."
    ),
    "long": (
        "An inference server runs a decoder-only model on one GPU. The tokenizer converts "
        "incoming text into token IDs. The server processes each prompt during prefill and "
        "stores its keys and values. During decode, each active request uses that cache to "
        "generate one more token. Some requests have long prompts and short completions, "
        "while others have short prompts and long completions. Memory capacity limits how "
        "many requests can run together. Describe what the scheduler should measure to "
        "balance throughput against latency."
    ),
    "punctuation": "Continue this numbered list of colors:\n1. Red\n2. Green\n3. Blue\n4.",
}


def capture_fixtures(runner: ModelRunner) -> dict:
    def output_ids(results):
        width = latest_call["input_ids"].shape[-1]
        return [
            latest_call["output"][row, width : width + result.generated_tokens].tolist()
            for row, result in enumerate(results)
        ]

    # Observe the actual generated tensors on a separate, untimed pass.
    def check_scores(input_ids, scores):
        validate_model_scores(scores)
        return scores

    def observe_generate(**inputs):
        output = original_generate(**inputs, logits_processor=LogitsProcessorList([check_scores]))
        latest_call.update(input_ids=inputs["input_ids"], output=output)
        return output

    latest_call = {}
    original_generate = runner.model.generate
    options = {"max_new_tokens": MAX_NEW_TOKENS, "temperature": TEMPERATURE}
    fixtures = {}
    with patch.object(runner.model, "generate", new=observe_generate):
        for name, prompt in PROMPTS.items():
            result = runner.generate(prompt, **options)
            (generated_ids,) = output_ids([result])
            fixtures[name] = {
                "prompt": prompt,
                "prompt_token_ids": latest_call["input_ids"][0].tolist(),
                "sequential": {"generated_token_ids": generated_ids, "text": result.text},
            }

        results = runner.generate_batch(list(PROMPTS.values()), **options)
        batch_ids = output_ids(results)
        for fixture, result, generated_ids in zip(
            fixtures.values(), results, batch_ids, strict=True
        ):
            fixture["microbatch"] = {"generated_token_ids": generated_ids, "text": result.text}
    return fixtures


@contextmanager
def serve_api(application=app):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(application, access_log=False, log_level="warning")
        )
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = perf_counter() + 10
            while not server.started:
                if not worker.is_alive() or perf_counter() >= deadline:
                    raise RuntimeError("Benchmark API did not start")
                sleep(0.01)
            yield f"http://127.0.0.1:{port}/generate"
        finally:
            server.should_exit = True
            worker.join(timeout=10)
            if worker.is_alive():
                raise RuntimeError("Benchmark API did not shut down")


def measure_api(engine: InferenceEngine, fixtures: dict, rounds: int) -> dict:
    runner = engine.model_runner
    observed_batches = []
    generate_batch = runner.generate_batch

    def observe_batch(prompts, **options):
        observed_batches.append(tuple(prompts))
        return generate_batch(prompts, **options)

    with serve_api() as url, ThreadPoolExecutor(max_workers=len(PROMPTS)) as clients:

        def request(item):
            name, prompt = item
            payload = {"prompt": prompt, "max_tokens": MAX_NEW_TOKENS, "temperature": TEMPERATURE}
            req = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
            with urlopen(req, timeout=60) as response:
                return name, json.load(response)

        def run_round(mode):
            observed_batches.clear()
            started = perf_counter()
            if mode == "sequential":
                responses = [request(item) for item in PROMPTS.items()]
            else:
                responses = list(clients.map(request, PROMPTS.items()))
            makespan_ms = (perf_counter() - started) * 1_000
            expected_batches = [] if mode == "sequential" else [sorted(PROMPTS.values())]
            batch_sizes = [len(batch) for batch in observed_batches]
            if [sorted(batch) for batch in observed_batches] != expected_batches:
                raise RuntimeError(f"{mode} round used unexpected batches of sizes {batch_sizes}")
            for name, response in responses:
                fixture = fixtures[name]
                expected = fixture[mode]
                if (
                    response["input_tokens"] != len(fixture["prompt_token_ids"])
                    or response["output_tokens"] != len(expected["generated_token_ids"])
                    or response["text"] != expected["text"]
                ):
                    raise RuntimeError(f"{mode} response differed from the fixture for {name}")
            return {
                "workload_ms": round(makespan_ms, 3),
                "request_latency_ms": {
                    name: round(response["latency_ms"], 3) for name, response in responses
                },
                "microbatch_sizes": batch_sizes,
                "output_tokens_per_second": round(
                    sum(response["output_tokens"] for _, response in responses)
                    / (makespan_ms / 1_000),
                    3,
                ),
            }

        modes = ("sequential", "microbatch")
        runs = {mode: [] for mode in modes}
        with patch.object(runner, "generate_batch", new=observe_batch):
            for index in range(WARMUP_ROUNDS + rounds):
                for mode in modes if index % 2 == 0 else reversed(modes):
                    with measure_gpu_memory(runner.device) as memory:
                        sample = run_round(mode)
                    if index >= WARMUP_ROUNDS:
                        sample["gpu_memory"] = memory
                        runs[mode].append(sample)
        return runs


def summarize(runs: dict) -> dict:
    return {
        mode: {
            "median_workload_ms": round(median(run["workload_ms"] for run in samples), 3),
            "median_request_latency_ms": round(
                median(
                    latency for run in samples for latency in run["request_latency_ms"].values()
                ),
                3,
            ),
            "median_output_tokens_per_second": round(
                median(run["output_tokens_per_second"] for run in samples), 3
            ),
            "gpu_memory": summarize_gpu_memory(run.get("gpu_memory", {}) for run in samples),
        }
        for mode, samples in runs.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON output file")
    parser.add_argument("--rounds", type=int, default=7, help="timed rounds per mode")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    config = EngineConfig()
    model_id = config.model_name
    config.model_name = snapshot_download(model_id, revision=MODEL_REVISION, local_files_only=True)
    engine = InferenceEngine(config)
    app.state.engine = engine
    fixtures = capture_fixtures(engine.model_runner)
    runs = measure_api(engine, fixtures, args.rounds)
    metadata = {
        "captured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gpu": torch.cuda.get_device_name(config.device),
        "nvidia_driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        )
        .splitlines()[0]
        .strip(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "torch_cuda": torch.version.cuda,
        "packages": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "tokenizers",
                "huggingface-hub",
                "uvicorn",
                "fastapi",
            )
        },
        "engine": {**asdict(config), "model_name": model_id},
        "model_and_tokenizer_revision": MODEL_REVISION,
        "model_load_ms": round(engine.model_load_time_seconds * 1_000, 3),
        "generation_eos_token_ids": engine.model_runner.model.generation_config.eos_token_id,
        "tokenizer_eos_token_id": engine.model_runner.tokenizer.eos_token_id,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "warmup_rounds_per_mode": WARMUP_ROUNDS,
        "timed_rounds_per_mode": args.rounds,
        "transport": "Uvicorn loopback HTTP POST /generate",
    }
    result = {
        "metadata": metadata,
        "summary": summarize(runs),
        "matching_greedy_token_ids": {
            name: fixture["sequential"]["generated_token_ids"]
            == fixture["microbatch"]["generated_token_ids"]
            for name, fixture in fixtures.items()
        },
        "fixtures": fixtures,
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
