"""Compare math and automatic SDPA on equal- and mixed-length Qwen decode batches."""

import argparse
import hashlib
import json
import subprocess
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import transformers
from huggingface_hub import snapshot_download
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

from benchmarks.capture_decode_baseline import BASELINE
from benchmarks.gpu_memory import measure_gpu_memory, summarize_gpu_memory
from cache import kv_cache
from engine import qwen_cache
from engine.config import EngineConfig
from engine.model_runner import ModelRunner

WARMUPS = 2
STEPS = 15
ATTENTION = ("math", "sdpa")


def attention_context(mode):
    return sdpa_kernel(SDPBackend.MATH) if mode == "math" else nullcontext()


@contextmanager
def prefilled(runner, prompts, steps):
    pool = runner.kv_cache
    start_free = pool.free_blocks if pool is not None else 0
    reserved = []
    try:
        initial = []
        for row, prompt in enumerate(prompts):
            options = {}
            if pool is not None:
                request_id = str(row)
                pool.reserve(request_id, len(prompt) + steps)
                reserved.append(request_id)
                options["request_id"] = request_id
            initial.append(runner.prefill(prompt, **options))
        yield initial
    finally:
        if pool is not None:
            for request_id in reserved:
                pool.release(request_id)
            if pool.free_blocks != start_free or pool.live_tokens or pool.reserved_blocks:
                raise RuntimeError("KV pool did not return to its starting occupancy")


def check_parity(runner, fixtures):
    expected = [fixture["sequential"]["generated_token_ids"] for fixture in fixtures]
    prompts = [fixture["prompt_token_ids"] for fixture in fixtures]
    max_tokens = max(map(len, expected))
    generated = [[] for _ in fixtures]
    matched = 0
    with prefilled(runner, prompts, max_tokens - 1) as initial:
        for step in range(max_tokens):
            active = [row for row, tokens in enumerate(expected) if step < len(tokens)]
            if step == 0:
                logits = [initial[row][0] for row in active]
            else:
                logits = runner.decode_batch(
                    [(initial[row][1], generated[row][-1]) for row in active]
                )
            for row, scores in zip(active, logits, strict=True):
                if not torch.isfinite(scores).all().item():
                    return {
                        "matched": matched,
                        "error": f"Fixture {row} token {step}: non-finite logits",
                    }
                token = runner.sample_next_token(scores, prompts[row] + generated[row], 0.0)
                target = expected[row][step]
                if token != target:
                    return {
                        "matched": matched,
                        "error": f"Fixture {row} token {step}: expected {target}, got {token}",
                    }
                generated[row].append(token)
                matched += 1
    return {"matched": matched}


def decode(runner, initial, steps):
    states = [state for _, state in initial]
    for tokens in steps:
        runner.decode_batch(list(zip(states, tokens, strict=True)))


def timed_round(runner, prompts, steps):
    with (
        prefilled(runner, prompts, len(steps)) as initial,
        measure_gpu_memory(runner.device) as memory,
    ):
        started = perf_counter()
        decode(runner, initial, steps)
        torch.cuda.synchronize(runner.device)
        step_ms = (perf_counter() - started) * 1000 / len(steps)
    return step_ms, memory


def profile_decode(runner, prompts, steps):
    with prefilled(runner, prompts, len(steps)) as initial:
        torch.cuda.synchronize(runner.device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            decode(runner, initial, steps)
    events = {}
    for event in trace.key_averages():
        if event.key.startswith(("paged_kv.", "decode_batch.", "aten::scaled_dot_product")) or (
            event.key.startswith("aten::_scaled_dot_product")
            or event.key in {"aten::softmax", "aten::matmul", "aten::index_select"}
        ):
            events[event.key] = {
                "calls": event.count,
                "device_ms_per_step": event.device_time_total / (1000 * len(steps)),
            }
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--cache", choices=("dense", "paged"), required=True)
    parser.add_argument(
        "--probe-eager", action="store_true", help="also record the legacy eager FP16 parity check"
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")

    baseline_bytes = BASELINE.read_bytes()
    reference = json.loads(baseline_bytes)
    metadata = reference["metadata"]
    fixtures = list(reference["fixtures"].values())
    scaling = json.loads(BASELINE.with_name("qwen-rtx4080-scaling-baseline.json").read_bytes())
    revision = metadata["model_and_tokenizer_revision"]
    config = EngineConfig(**metadata["engine"], use_paged_kv_cache=args.cache == "paged")
    config.model_name = snapshot_download(
        config.model_name, revision=revision, local_files_only=True
    )
    runner = ModelRunner(config)
    prompts = {
        int(n): runner.tokenizer(prompt).input_ids for n, prompt in scaling["prompts"].items()
    }
    if any(len(ids) != length for length, ids in prompts.items()):
        raise RuntimeError("Scaling fixture prompt lengths changed")
    # Replay the same valid vocabulary IDs in every mode and keep sampling outside timed rounds.
    replay = [fixture["sequential"]["generated_token_ids"][:STEPS] for fixture in fixtures]
    steps = list(zip(*(replay * 2), strict=True))
    cases = {
        "equal_short": (32,) * 8,
        "equal_long": (1792,) * 8,
        "mixed": (32, 256, 1024, 1792) * 2,
    }
    result = {
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {
            Path(module.__file__).name: hashlib.sha256(
                Path(module.__file__).read_bytes()
            ).hexdigest()
            for module in (kv_cache, qwen_cache)
        },
        "reference_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
        "model_revision": revision,
        "dtype": config.dtype,
        "gpu": torch.cuda.get_device_name(runner.device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "cache": args.cache,
        "warmups": WARMUPS,
        "steps_per_round": len(steps),
        "profiled_steps": 2,
        "saved_fixture_parity": {},
        "cases": {},
    }
    parity_modes = ("eager", *ATTENTION) if args.probe_eager else ATTENTION
    for attention in parity_modes:
        implementation = "eager" if attention == "eager" else "sdpa"
        runner.model.set_attn_implementation(implementation)
        if runner.model.config._attn_implementation != implementation:
            raise RuntimeError(f"Model did not select {implementation} attention")
        with attention_context(attention):
            parity = check_parity(runner, fixtures)
        result["saved_fixture_parity"][attention] = parity
        print(attention, parity, flush=True)
        if attention in ATTENTION and "error" in parity:
            raise RuntimeError(f"{attention}: {parity['error']}")

    for name, lengths in cases.items():
        batch = [prompts[length] for length in lengths]
        samples = {mode: [] for mode in ATTENTION}
        memory = {mode: [] for mode in ATTENTION}
        for index in range(WARMUPS + args.rounds):
            order = ATTENTION if index % 2 == 0 else ATTENTION[::-1]
            for attention in order:
                with attention_context(attention):
                    step_ms, peak = timed_round(runner, batch, steps)
                if index >= WARMUPS:
                    samples[attention].append(step_ms)
                    memory[attention].append(peak)
        modes = {}
        for attention in ATTENTION:
            with attention_context(attention):
                events = profile_decode(runner, batch, steps[:2])
            modes[attention] = {
                "samples_ms_per_step": samples[attention],
                "median_ms_per_step": median(samples[attention]),
                "gpu_memory": summarize_gpu_memory(memory[attention]),
                "profile": events,
            }
        result["cases"][name] = {"prompt_lengths": lengths, "attention": modes}
        print(
            name,
            {mode: round(row["median_ms_per_step"], 2) for mode, row in modes.items()},
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
