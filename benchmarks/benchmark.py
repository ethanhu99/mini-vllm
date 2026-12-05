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
from functools import partial
from importlib.metadata import version
from importlib.util import find_spec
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
from benchmarks.gpu_utilization import SAMPLE_INTERVAL_MS, sample_gpu_utilization
from benchmarks.load_test import MAX_REPLAY_CLIENTS, WorkloadRequest, replay_http
from benchmarks.results import (
    RequestResult,
    Trial,
    summarize_arrivals,
    summarize_trials,
    write_report,
)
from benchmarks.timing import RequestTiming, ServerTiming, trace_transformers
from benchmarks.workloads import (
    Scenario,
    load_suite,
    parse_requests,
    parse_scenarios,
    read_manifest,
)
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
STREAMING = MODES[3:]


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
    workload, _ = read_manifest(path)
    return parse_requests(workload.get("requests"))


def replay_direct(runner: ModelRunner, workload: list[WorkloadRequest]) -> Trial:
    rows = []
    eos_ids = runner.eos_token_ids
    origin = monotonic()
    for item in workload:
        started = monotonic()
        row = RequestResult(item.request_id, None, started - origin, 0.0)
        timing = RequestTiming(started)
        try:
            with trace_transformers(runner, [timing]):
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
        timing.annotate(row, origin)
        rows.append(row)
    return Trial(monotonic() - origin, rows)


def measure_trials(run: Callable[[], Trial], device: torch.device, warmups: int, rounds: int):
    warmup_failures = []
    trials = []
    with sample_gpu_utilization(device) as utilization:
        for index in range(warmups):
            warmup_failures.extend(
                {"warmup": index + 1, **asdict(row)}
                for row in run().requests
                if row.error is not None
            )
        for _ in range(rounds):
            with measure_gpu_memory(device) as memory:
                started = monotonic()
                trial = run()
                finished = monotonic()
            trial.gpu_memory = memory
            trial.gpu_utilization = utilization(started, finished)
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


def measure_scenarios(mode, run, device, scenarios, args, reference, *, check_parity):
    results = {}
    for scenario in scenarios:
        trials, warmup_failures = measure_trials(
            partial(run, scenario), device, args.warmups, args.rounds
        )
        summary = summarize_trials(trials)
        failed = bool(warmup_failures or summary["failures"])
        if mode != "direct" and scenario.offered_requests_per_second is not None:
            summary.update(summarize_arrivals(trials))
        result = {"trials": trials, "summary": summary, "warmup_failures": warmup_failures}
        if check_parity:
            fixture_check = check_fixtures(mode, reference, scenario.requests, trials)
            result["fixture_check"] = fixture_check
            failed |= bool(fixture_check["mismatches"])
        if mode == "serialized" and any(trial.fixed_batch_sizes for trial in trials):
            result["error"] = "serialized serving formed a fixed batch"
            failed = True
        if (
            mode == "microbatch"
            and args.reference_burst
            and not failed
            and not any(size > 1 for trial in trials for size in trial.fixed_batch_sizes or ())
        ):
            result["error"] = "the reference burst did not form a fixed batch"
            failed = True
        result["status"] = "failed" if failed else "complete"
        results[scenario.name] = result
        if args.multi_case:
            print(f"{mode}/{scenario.name}: {result['status']}", flush=True)
    return results


def run_serving(mode, config, scenarios, args, reference, startup, *, check_parity):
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
        timing = ServerTiming(engine)
        batch_sizes = []
        generate_batch = runner.generate_batch

        def observe_batch(prompts, **options):
            batch_sizes.append(len(prompts))
            return generate_batch(prompts, **options)

        def run(scenario):
            batch_sizes.clear()
            timing.start_trial()
            trial = replay_http(
                url,
                scenario.requests,
                client_concurrency=scenario.client_concurrency or MAX_REPLAY_CLIENTS,
                stream=args.protocol == "sse",
                annotate=timing.annotate,
            )
            timing.finish_trial(trial)
            if mode in FIXED:
                trial.fixed_batch_sizes = batch_sizes.copy()
            return trial

        observe = (
            patch.object(runner, "generate_batch", new=observe_batch)
            if mode in FIXED
            else nullcontext()
        )
        with serve_api(application) as url, observe, timing.observe():
            startup["wall_seconds"] = monotonic() - origin
            return measure_scenarios(
                mode,
                run,
                runner.device,
                scenarios,
                args,
                reference,
                check_parity=check_parity,
            )
    finally:
        close_engine(application)


def run_mode(mode, snapshot, scenarios, args, reference):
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
        "transport": (
            "in-process"
            if mode == "direct"
            else f"loopback HTTP POST {'/generate/stream' if args.protocol == 'sse' else '/generate'}"
        ),
        "startup": startup,
    }
    try:
        saved = args.engine_configs.get(mode, {})
        if saved:
            config = EngineConfig(
                **{
                    **saved,
                    "model_name": snapshot,
                    "device": args.device,
                    "dtype": saved["dtype"] if saved["device"] == args.device else dtype,
                }
            )
        result["engine_config"] = {**asdict(config), "model_name": args.model_id}
        check_parity = (
            config.dtype == "float16"
            and args.revision == reference["metadata"]["model_and_tokenizer_revision"]
        )
        if mode == "direct":
            runner = ModelRunner(config)
            startup.update(
                wall_seconds=runner.model_load_time_seconds,
                model_load_seconds=runner.model_load_time_seconds,
                attention_backend=runner.model.config._attn_implementation,
            )
            scenario_results = measure_scenarios(
                mode,
                lambda scenario: replay_direct(runner, scenario.requests),
                runner.device,
                scenarios,
                args,
                reference,
                check_parity=check_parity,
            )
        else:
            scenario_results = run_serving(
                mode,
                config,
                scenarios,
                args,
                reference,
                startup,
                check_parity=check_parity,
            )
    except Exception as exc:  # noqa: BLE001 - preserve other modes when a backend fails
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    if args.multi_case:
        result["scenarios"] = scenario_results
        complete = all(case["status"] == "complete" for case in scenario_results.values())
        result["status"] = "complete" if complete else "failed"
    else:
        result.update(scenario_results[scenarios[0].name])
    return result


def git_metadata(path: Path) -> dict[str, str | bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=False
        )
        worktree = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain"],
            cwd=path,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {"commit": None, "worktree_dirty": None}
    return {
        "commit": commit.stdout.strip() or None,
        "worktree_dirty": bool(worktree.stdout) if worktree.returncode == 0 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON report path")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--suite", choices=("load",), help="run the concurrency and arrival sweep")
    source.add_argument(
        "--workload", type=Path, help="workload JSON or a previous report to replay"
    )
    parser.add_argument("--cases", nargs="+", help="select named cases from a load suite")
    parser.add_argument("--modes", nargs="+", choices=MODES, help="select benchmark modes")
    parser.add_argument("--protocol", choices=("json", "sse"), help="HTTP response protocol")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--warmups", type=int, help="warmup trials per case and mode")
    parser.add_argument("--rounds", type=int, help="measured trials per case and mode")
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    args.reference_burst = args.workload is None and args.suite is None
    settings = {}
    try:
        if args.reference_burst:
            scenarios = [Scenario("burst", load_workload(None, reference))]
            args.multi_case = False
        elif args.suite:
            scenarios = load_suite()
            args.multi_case = True
        else:
            workload, settings = read_manifest(args.workload)
            args.multi_case = "scenarios" in workload
            scenarios = (
                parse_scenarios(workload)
                if args.multi_case
                else [Scenario("workload", parse_requests(workload.get("requests")))]
            )
    except (OSError, ValueError, TypeError) as exc:
        parser.error(f"invalid workload: {exc}")
    if args.cases:
        unknown_cases = set(args.cases) - {scenario.name for scenario in scenarios}
        if unknown_cases or not args.multi_case:
            parser.error(
                f"--cases must select available suite cases: {', '.join(s.name for s in scenarios)}"
            )
        scenarios = [scenario for scenario in scenarios if scenario.name in args.cases]

    args.device = args.device or settings.get("device", "cuda")
    if args.device not in ("cuda", "cpu"):
        parser.error("device must be cuda or cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a functional smoke run.")
    args.protocol = args.protocol or settings.get("http_protocol", "json")
    if args.protocol not in ("json", "sse"):
        parser.error("HTTP protocol must be json or sse")
    if args.warmups is None:
        args.warmups = settings.get("warmups", 1 if args.multi_case else 2)
    if args.rounds is None:
        args.rounds = settings.get("rounds", 3)
    if (
        type(args.warmups) is not int
        or type(args.rounds) is not int
        or args.warmups < 0
        or args.rounds < 1
    ):
        parser.error("warmups must be a nonnegative integer and rounds must be positive")
    strict_modes = args.modes is not None or settings.get("require_modes", False)
    defaults = MODES[1:] if args.multi_case else MODES
    modes = args.modes or settings.get("modes", defaults)
    if (
        not isinstance(modes, (tuple, list))
        or not modes
        or any(mode not in MODES for mode in modes)
    ):
        parser.error("expected a nonempty list of supported modes")
    modes = list(dict.fromkeys(modes))
    if args.protocol == "sse":
        if args.modes is None:
            modes = [mode for mode in modes if mode in STREAMING]
        if not modes or any(mode not in STREAMING for mode in modes):
            parser.error("SSE comparisons use continuous modes; select them with --modes")
    args.engine_configs = settings.get("engine_configs", {})
    if not isinstance(args.engine_configs, dict):
        parser.error("engine_configs must be an object keyed by mode")
    args.model_id = settings.get("model", reference["metadata"]["engine"]["model_name"])
    args.revision = settings.get(
        "model_revision", reference["metadata"]["model_and_tokenizer_revision"]
    )
    try:
        snapshot = snapshot_download(args.model_id, revision=args.revision, local_files_only=True)
    except LocalEntryNotFoundError:
        parser.error(
            f"cache {args.model_id} at revision {args.revision} before running this benchmark"
        )

    report = {
        "format_version": 3,
        "metadata": {
            "captured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            **git_metadata(REFERENCE.parent),
            "model": args.model_id,
            "model_and_tokenizer_revision": args.revision,
            "device": args.device,
            "hardware": torch.cuda.get_device_name()
            if args.device == "cuda"
            else platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "packages": {
                "torch": torch.__version__,
                **{
                    name: version(name)
                    for name in (
                        "transformers",
                        "tokenizers",
                        "huggingface-hub",
                        "uvicorn",
                        "fastapi",
                    )
                },
            },
            "torch_cuda": torch.version.cuda,
            "torchao": version("torchao") if find_spec("torchao") is not None else None,
            "warmups_per_mode": args.warmups,
            "trials_per_mode": args.rounds,
            "max_http_clients": MAX_REPLAY_CLIENTS,
            "gpu_utilization_sample_interval_ms": SAMPLE_INTERVAL_MS,
        },
        "run_config": {
            "http_protocol": args.protocol,
            "device": args.device,
            "modes": modes,
            "require_modes": strict_modes,
            "model": args.model_id,
            "model_revision": args.revision,
            "warmups": args.warmups,
            "rounds": args.rounds,
            "engine_configs": {},
        },
        "workload": (
            {"scenarios": [asdict(scenario) for scenario in scenarios]}
            if args.multi_case
            else {"requests": [asdict(item) for item in scenarios[0].requests]}
        ),
        "serving": {},
    }
    failed = False
    for mode in modes:
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
        result = run_mode(mode, snapshot, scenarios, args, reference)
        if "engine_config" in result:
            report["run_config"]["engine_configs"][mode] = result["engine_config"]
        if mode == "direct":
            report["direct_transformers"] = result
        else:
            report["serving"][mode] = result
        print(f"{mode}: {result['status']}", flush=True)
        failed |= result["status"] == "failed" or (result["status"] == "skipped" and strict_modes)
    write_report(args.output, report)
    print(f"Wrote {args.output}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
