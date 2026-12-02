"""Replay a shared Qwen workload across MiniVLLM serving modes and direct Transformers."""

import argparse
import gc
import json
import platform
import subprocess
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from importlib.util import find_spec
from itertools import pairwise
from pathlib import Path
from time import monotonic, perf_counter
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from api.routes import close_engine
from api.server import create_app
from benchmarks.capture_baseline import serve_api
from benchmarks.capture_quantization import load_runner
from benchmarks.capture_transformers_baseline import REFERENCE, generate_greedy
from benchmarks.gpu_memory import measure_gpu_memory
from benchmarks.load_test import MAX_REPLAY_CLIENTS, WorkloadRequest, replay_http
from benchmarks.results import RequestResult, Trial, summarize_trials, write_report
from engine.config import EngineConfig
from engine.continuous_engine import ContinuousInferenceEngine
from engine.inference_engine import InferenceEngine
from engine.model_runner import ModelRunner

MODES = (
    "direct",
    "serialized",
    "microbatch",
    "continuous",
    "continuous-paged",
    "paged-bf16",
    "paged-int8",
    "paged-int4",
)
QUANTIZED = {"paged-int8": "int8", "paged-int4": "int4"}
FIXED = ("serialized", "microbatch")


def benchmark(engine: InferenceEngine, prompt: str, iterations: int = 3) -> list[float]:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    samples = []
    for _ in range(iterations):
        started = perf_counter()
        engine.generate(prompt)
        samples.append(perf_counter() - started)
    return samples


def load_workload(path: Path | None, reference: dict) -> list[WorkloadRequest]:
    if path is None:
        return [
            WorkloadRequest(name, fixture["prompt"], 0, reference["metadata"]["max_new_tokens"])
            for name, fixture in reference["fixtures"].items()
        ]
    document = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(document, dict) and "workload" in document:
        document = document["workload"]
    if not isinstance(document, dict) or not isinstance(document.get("requests"), list):
        raise TypeError("expected a workload object with a requests array")
    workload = [WorkloadRequest(**row) for row in document["requests"]]
    if not workload:
        raise ValueError("the workload must contain at least one request")
    if len({row.request_id for row in workload}) != len(workload):
        raise ValueError("workload request IDs must be unique")
    if any(left.offset_seconds > right.offset_seconds for left, right in pairwise(workload)):
        raise ValueError("workload requests must be ordered by offset_seconds")
    return workload


def replay_direct(runner: ModelRunner, workload: list[WorkloadRequest]) -> Trial:
    rows = []
    eos_ids = runner.eos_token_ids
    origin = monotonic()
    for item in workload:
        started = monotonic()
        row = RequestResult(item.request_id, None, started - origin, 0.0)
        try:
            prompt_ids, output_ids, row.text = generate_greedy(
                runner.model,
                runner.tokenizer,
                item.prompt,
                item.max_tokens,
                max_model_len=runner.config.max_model_len,
            )
            row.input_tokens = prompt_ids.numel()
            row.output_tokens = len(output_ids)
            row.output_token_ids = output_ids
            row.finish_reason = "eos" if output_ids and output_ids[-1] in eos_ids else "length"
            if row.finish_reason == "length" and len(output_ids) != item.max_tokens:
                row.error = "generation ended before EOS or the output cap"
        except (RuntimeError, ValueError) as exc:
            row.error = f"{type(exc).__name__}: {exc}"
        row.latency_seconds = monotonic() - started
        rows.append(row)
    return Trial(monotonic() - origin, rows)


def measure_trials(run: Callable[[], Trial], device: torch.device, warmups: int, rounds: int):
    warmup_failures = []
    for index in range(warmups):
        warmup_failures.extend(
            {"warmup": index + 1, **asdict(row)} for row in run().requests if row.error is not None
        )
    trials = []
    for _ in range(rounds):
        with measure_gpu_memory(device) as memory:
            trial = run()
        trial.gpu_memory = memory
        trials.append(trial)
    return trials, warmup_failures


def check_fixtures(mode, reference, workload, trials):
    cap = reference["metadata"]["max_new_tokens"]
    eos = reference["metadata"]["generation_eos_token_ids"]
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    by_prompt = {fixture["prompt"]: fixture for fixture in reference["fixtures"].values()}
    expected = {
        item.request_id: by_prompt[item.prompt]
        for item in workload
        if item.max_tokens == cap and item.prompt in by_prompt
    }
    checked = 0
    mismatches = []
    for index, trial in enumerate(trials, 1):
        for row in trial.completed:
            fixture = expected.get(row.request_id)
            if fixture is None:
                continue
            checked += 1
            fixture_output = fixture["microbatch" if mode == "microbatch" else "sequential"]
            ids = fixture_output["generated_token_ids"]
            if (
                row.input_tokens != len(fixture["prompt_token_ids"])
                or row.output_tokens != len(ids)
                or row.finish_reason != ("eos" if ids and ids[-1] in eos_ids else "length")
                or row.text != fixture_output["text"]
                or (mode == "direct" and row.output_token_ids != ids)
            ):
                mismatches.append({"trial": index, "request_id": row.request_id})
    return {"checked_requests": checked, "mismatches": mismatches}


def run_serving(mode, config, workload, warmups, rounds, startup):
    origin = monotonic()
    application = create_app()
    if mode in FIXED:
        engine = InferenceEngine(config)
    elif mode in QUANTIZED:
        runner, conversion = load_runner(config, QUANTIZED[mode])
        startup["quantization"] = conversion
        engine = ContinuousInferenceEngine(config, runner=runner)
    else:
        engine = ContinuousInferenceEngine(config)
    application.state.engine = engine
    try:
        runner = engine.model_runner
        startup["model_load_seconds"] = runner.model_load_time_seconds
        startup["attention_backend"] = runner.model.config._attn_implementation
        if runner.kv_cache is not None:
            startup["kv_cache_bytes"] = runner.kv_cache.storage_bytes
        batch_sizes = []
        generate_batch = runner.generate_batch

        def observe_batch(prompts, **options):
            batch_sizes.append(len(prompts))
            return generate_batch(prompts, **options)

        def run():
            batch_sizes.clear()
            trial = replay_http(url, workload)
            if mode in FIXED:
                trial.fixed_batch_sizes = batch_sizes.copy()
            return trial

        observe = (
            patch.object(runner, "generate_batch", new=observe_batch)
            if mode in FIXED
            else nullcontext()
        )
        with serve_api(application) as url, observe:
            startup["wall_seconds"] = monotonic() - origin
            return measure_trials(run, runner.device, warmups, rounds)
    finally:
        close_engine(application)


def run_mode(mode, snapshot, workload, args, reference):
    if mode in QUANTIZED:
        if args.device != "cuda":
            return {"status": "skipped", "reason": "TorchAO benchmark modes require CUDA"}
        if find_spec("torchao") is None:
            return {"status": "skipped", "reason": "TorchAO is not installed"}
    dtype = "float16" if args.device == "cuda" else "float32"
    if mode in QUANTIZED or mode == "paged-bf16":
        dtype = "bfloat16"
    config = EngineConfig(
        model_name=snapshot,
        device=args.device,
        dtype=dtype,
        use_paged_kv_cache=mode == "continuous-paged" or mode.startswith("paged-"),
    )
    if mode == "serialized":
        config.max_num_seqs = 1
        config.batch_wait_seconds = 0
    startup = {}
    result = {
        "status": "failed",
        "transport": "in-process" if mode == "direct" else "loopback HTTP POST /generate",
        "engine_config": {
            **asdict(config),
            "model_name": reference["metadata"]["engine"]["model_name"],
        },
        "startup": startup,
    }
    try:
        if mode == "direct":
            runner = ModelRunner(config)
            startup.update(
                wall_seconds=runner.model_load_time_seconds,
                model_load_seconds=runner.model_load_time_seconds,
                attention_backend=runner.model.config._attn_implementation,
            )
            trials, warmup_failures = measure_trials(
                lambda: replay_direct(runner, workload), runner.device, args.warmups, args.rounds
            )
        else:
            trials, warmup_failures = run_serving(
                mode, config, workload, args.warmups, args.rounds, startup
            )
    except Exception as exc:  # noqa: BLE001 - preserve other modes when a backend fails
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    summary = summarize_trials(trials)
    failed = bool(warmup_failures or summary["failures"])
    if dtype == "float16":
        fixture_check = check_fixtures(mode, reference, workload, trials)
        result["fixture_check"] = fixture_check
        failed |= bool(fixture_check["mismatches"])
    if mode == "serialized" and any(trial.fixed_batch_sizes for trial in trials):
        result["error"] = "serialized serving formed a fixed batch"
        failed = True
    if (
        mode == "microbatch"
        and args.workload is None
        and not failed
        and not any(size > 1 for trial in trials for size in trial.fixed_batch_sizes or ())
    ):
        result["error"] = "the reference burst did not form a fixed batch"
        failed = True
    result.update(
        status="failed" if failed else "complete",
        trials=trials,
        summary=summary,
        warmup_failures=warmup_failures,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON report path")
    parser.add_argument(
        "--workload", type=Path, help="workload JSON or a previous report to replay"
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, help="default: try every mode")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--warmups", type=int, default=2, help="warmup trials per mode")
    parser.add_argument("--rounds", type=int, default=3, help="measured trials per mode")
    args = parser.parse_args()
    if args.warmups < 0 or args.rounds < 1:
        parser.error("--warmups must be nonnegative and --rounds must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a functional smoke run.")
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    try:
        workload = load_workload(args.workload, reference)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(f"invalid workload: {exc}")
    model_id = reference["metadata"]["engine"]["model_name"]
    revision = reference["metadata"]["model_and_tokenizer_revision"]
    try:
        snapshot = snapshot_download(model_id, revision=revision, local_files_only=True)
    except LocalEntryNotFoundError:
        parser.error(f"cache {model_id} at revision {revision} before running this benchmark")

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REFERENCE.parent,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    worktree = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain"],
        cwd=REFERENCE.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    report = {
        "format_version": 1,
        "metadata": {
            "captured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "commit": commit or None,
            "worktree_dirty": bool(worktree.stdout) if worktree.returncode == 0 else None,
            "model": model_id,
            "model_and_tokenizer_revision": revision,
            "device": args.device,
            "hardware": torch.cuda.get_device_name()
            if args.device == "cuda"
            else platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {
                name: version(name)
                for name in ("torch", "transformers", "tokenizers", "uvicorn", "fastapi")
            },
            "torch_cuda": torch.version.cuda,
            "torchao": version("torchao") if find_spec("torchao") is not None else None,
            "warmups_per_mode": args.warmups,
            "trials_per_mode": args.rounds,
            "max_http_clients": MAX_REPLAY_CLIENTS,
        },
        "workload": {"requests": [asdict(item) for item in workload]},
        "serving": {},
    }
    failed = False
    for mode in dict.fromkeys(args.modes or MODES):
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        result = run_mode(mode, snapshot, workload, args, reference)
        if mode == "direct":
            report["direct_transformers"] = result
        else:
            report["serving"][mode] = result
        print(f"{mode}: {result['status']}", flush=True)
        failed |= result["status"] == "failed" or (
            result["status"] == "skipped" and args.modes is not None
        )
    write_report(args.output, report)
    print(f"Wrote {args.output}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
