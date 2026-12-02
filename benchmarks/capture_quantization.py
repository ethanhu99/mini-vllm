"""Evaluate TorchAO weight-only quantization on the paged Qwen worker."""

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import takewhile
from pathlib import Path
from statistics import median
from threading import Event
from time import monotonic
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download
from torch.profiler import ProfilerActivity, profile

from benchmarks.capture_continuous_baseline import REFERENCE
from benchmarks.gpu_memory import measure_gpu_memory, summarize_gpu_memory
from engine.config import EngineConfig
from engine.continuous_engine import ContinuousInferenceEngine
from engine.model_runner import ModelRunner
from engine.request import InferenceRequest

DTYPES = {
    "fp16": "float16",
    "bf16": "bfloat16",
    "int8": "bfloat16",
    "int4": "bfloat16",
    "int8-fp16": "float16",
}
WARMUPS = 2
MAX_TOKENS = 16
INT4_GROUP_SIZE = 128
TASKS = {
    "addition": ("What is 37 plus 58? Reply with only the number.", "95"),
    "units": ("Convert 2.5 kilograms to grams. Reply with only the number.", "2500"),
    "sort": (
        "Sort these numbers ascending: 4, 9, 1, 6. Reply as comma-separated numbers.",
        "1,4,6,9",
    ),
    "extraction": ("Record: name=Sam; code=AX-409; total=17. Reply with only the code.", "AX-409"),
    "classification": (
        "Classify 'The battery died after an hour' as positive or negative. Reply with one label.",
        "negative",
    ),
    "logic": (
        "Ava is taller than Bo, and Bo is taller than Mei. Who is shortest? Reply with only the name.",
        "Mei",
    ),
    "translation": ("Translate 'cat' into Spanish. Reply with one word.", "gato"),
    "string": ("Reverse the order of characters in WXYZ. Reply with only the result.", "ZYXW"),
    "evidence": (
        (
            "The museum opens at 09:00 on weekdays and 11:00 on Saturday. "
            "What time does it open on Saturday? Reply in HH:MM format."
        ),
        "11:00",
    ),
    "inference": (
        (
            "A train leaves at 14:20 and arrives at 15:05. "
            "How many minutes does the ride take? Reply with only the number."
        ),
        "45",
    ),
}


def quantizer_for(mode):
    if mode in ("fp16", "bf16"):
        return None, None
    from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_

    if mode in ("int8", "int8-fp16"):
        return quantize_, Int8WeightOnlyConfig(set_inductor_config=False)
    return quantize_, Int4WeightOnlyConfig(
        group_size=INT4_GROUP_SIZE,
        int4_packing_format="tile_packed_to_4d",
        int4_choose_qparams_algorithm="hqq",
        set_inductor_config=False,
    )


def load_runner(config, mode):
    quantize, quant_config = quantizer_for(mode)
    device = torch.device(config.device)
    with measure_gpu_memory(device) as memory:
        started = monotonic()
        runner = ModelRunner(config)
        loaded = monotonic()
        linear_layers = {
            name
            for name, module in runner.model.named_modules()
            if isinstance(module, torch.nn.Linear) and name != "lm_head"
        }
        if quant_config is not None:
            quantize(runner.model, quant_config, filter_fn=lambda _, name: name in linear_layers)
        torch.cuda.synchronize(device)
        converted = monotonic()
        weight_types = {
            type(module.weight).__name__
            for name, module in runner.model.named_modules()
            if isinstance(module, torch.nn.Linear) and name != "lm_head"
        }
        expected_type = {"int4": "Int4TilePackedTo4dTensor"}.get(mode)
        if mode in ("int8", "int8-fp16"):
            expected_type = "Int8Tensor"
        if expected_type is not None and weight_types != {expected_type}:
            raise RuntimeError(f"Expected only {expected_type}, found {sorted(weight_types)}")
        if runner.model.config._attn_implementation != "sdpa":
            raise RuntimeError("Expected Transformers SDPA attention")
        resident_bytes = torch.cuda.memory_allocated(device)
    return runner, {
        "load_ms": (loaded - started) * 1000,
        "conversion_ms": (converted - loaded) * 1000 if quant_config is not None else 0.0,
        "ready_ms": (converted - started) * 1000,
        "resident_allocated_bytes": resident_bytes,
        "memory": memory,
        "transformer_linears": len(linear_layers),
        "weight_types": sorted(weight_types),
        "quantization": None if quant_config is None else repr(quant_config),
    }


def measure_workload(engine, prompts):
    device = engine.model_runner.device
    pool = engine.kv_cache
    start_free = pool.free_blocks
    with measure_gpu_memory(device) as memory:
        started = monotonic()
        with engine._condition:
            handles = [
                engine.submit(
                    InferenceRequest(request_id=str(index), prompt=prompt, max_tokens=MAX_TOKENS),
                    Event(),
                )
                for index, prompt in enumerate(prompts)
            ]
        results = [handle.result.result(timeout=120) for handle in handles]
        elapsed = monotonic() - started
    if pool.free_blocks != start_free or pool.live_tokens or pool.reserved_blocks:
        raise RuntimeError("KV pool did not return to its starting occupancy")
    return {
        "elapsed_ms": elapsed * 1000,
        "output_tokens_per_second": sum(result.generated_tokens for result in results) / elapsed,
        "first_token_ms": [(handle.first_token_at - started) * 1000 for handle in handles],
        "input_tokens": [result.prompt_tokens for result in results],
        "output_tokens": [result.generated_tokens for result in results],
        "memory": memory,
    }


def measure_quality(runner, fixtures):
    tokenizer = runner.tokenizer
    saved = {}
    for name, fixture in fixtures.items():
        expected = fixture["sequential"]["generated_token_ids"]
        actual = runner.generate_greedy_token_ids(
            fixture["prompt_token_ids"], max_new_tokens=len(expected)
        )
        saved[name] = {
            "expected_tokens": len(expected),
            "matching_prefix_tokens": sum(
                1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(expected, actual))
            ),
            "exact_token_match": actual == expected,
            "token_ids": actual,
            "text": tokenizer.decode(actual, skip_special_tokens=True),
        }

    tasks = {}
    for name, (prompt, answer) in TASKS.items():
        messages = [{"role": "user", "content": prompt}]
        ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        actual = runner.generate_greedy_token_ids(ids, max_new_tokens=MAX_TOKENS)
        text = tokenizer.decode(actual, skip_special_tokens=True).strip()
        passed = text.casefold() == answer.casefold()
        if name == "sort":
            passed = "".join(text.split()) == answer
        tasks[name] = {"prompt": prompt, "expected": answer, "text": text, "passed": passed}
    return {
        "saved_fixtures": saved,
        "tasks": tasks,
        "passed_tasks": sum(row["passed"] for row in tasks.values()),
    }


def observe_linear_ops(runner, prompt_ids):
    request_id = "profile"
    pool = runner.kv_cache
    pool.reserve(request_id, len(prompt_ids) + 1)
    try:
        logits, state = runner.prefill(prompt_ids, request_id=request_id)
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite logits during prefill of the short saved fixture")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            logits = runner.decode_step(state, logits.argmax().item())
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite logits during decode of the short saved fixture")
        return {
            event.key: event.count
            for event in trace.key_averages()
            if event.key
            in {"aten::mm", "aten::_int_mm", "aten::addmm", "aten::_weight_int4pack_mm"}
        }
    finally:
        pool.release(request_id)


def check_quality(runner, fixtures):
    sample = runner.sample_next_token

    def sample_finite(logits, *args, **kwargs):
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite logits during the fixed quality tasks")
        return sample(logits, *args, **kwargs)

    with patch.object(runner, "sample_next_token", side_effect=sample_finite):
        return measure_quality(runner, fixtures)


def run_benchmarks(runner, scaling, num_rounds):
    cases = {
        "single_short": (32,),
        "single_long": (1792,),
        "mixed_eight": (32, 256, 1024, 1792) * 2,
    }
    benchmarks = {}
    with patch("engine.continuous_engine.ModelRunner", return_value=runner):
        engine = ContinuousInferenceEngine(runner.config)
    try:
        for name, lengths in cases.items():
            prompts = [scaling[str(length)] for length in lengths]
            for _ in range(WARMUPS):
                measure_workload(engine, prompts)
            rounds = [measure_workload(engine, prompts) for _ in range(num_rounds)]
            if any(tuple(row["input_tokens"]) != lengths for row in rounds):
                raise RuntimeError("Scaling fixture prompt lengths changed")
            benchmarks[name] = {
                "prompt_lengths": lengths,
                "median_output_tokens_per_second": median(
                    row["output_tokens_per_second"] for row in rounds
                ),
                "median_first_token_ms": median(
                    ms for row in rounds for ms in row["first_token_ms"]
                ),
                "gpu_memory": summarize_gpu_memory(row["memory"] for row in rounds),
                "rounds": rounds,
            }
            print(f"{name} complete", flush=True)
    finally:
        engine.close()
    return benchmarks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=DTYPES, required=True)
    parser.add_argument("--rounds", default=5, type=int)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    reference = json.loads(REFERENCE.read_bytes())
    scaling_path = REFERENCE.with_name("qwen-rtx4080-scaling-baseline.json")
    scaling = json.loads(scaling_path.read_bytes())["prompts"]
    metadata = reference["metadata"]
    revision = metadata["model_and_tokenizer_revision"]
    config = EngineConfig(**metadata["engine"], use_paged_kv_cache=True)
    config.dtype = DTYPES[args.mode]
    model_id = config.model_name
    config.model_name = snapshot_download(model_id, revision=revision, local_files_only=True)
    runner, load = load_runner(config, args.mode)
    capture = {
        "captured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixture_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (REFERENCE, scaling_path)
        },
        "model": model_id,
        "model_revision": revision,
        "mode": args.mode,
        "activation_and_kv_dtype": config.dtype,
        "attention": runner.model.config._attn_implementation,
        "kv_cache_bytes": runner.kv_cache.storage_bytes,
        "gpu": torch.cuda.get_device_name(runner.device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": version("transformers"),
        "torchao": version("torchao") if load["quantization"] is not None else None,
        "warmups": WARMUPS,
        "max_output_tokens": MAX_TOKENS,
        "startup": load,
    }
    fixtures = reference["fixtures"]
    try:
        capture["single_decode_profile_ops"] = observe_linear_ops(
            runner, fixtures["short"]["prompt_token_ids"]
        )
        capture["quality"] = check_quality(runner, fixtures)
    except FloatingPointError as exc:
        capture.update(status="invalid", error=str(exc))
        print(f"{args.mode}: {exc}", flush=True)
    else:
        if args.mode == "int4" and not capture["single_decode_profile_ops"].get(
            "aten::_weight_int4pack_mm"
        ):
            raise RuntimeError("Profiler did not see the packed INT4 operator")
        capture["benchmarks"] = run_benchmarks(runner, scaling, args.rounds)
        capture["status"] = "complete"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(capture, indent=2) + "\n", encoding="utf-8")
    if capture["status"] == "invalid" and args.mode != "int8-fp16":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
