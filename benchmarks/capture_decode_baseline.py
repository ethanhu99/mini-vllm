"""Compare independent decode steps with one mixed-length batch on the same token history."""

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from huggingface_hub import snapshot_download

from benchmarks.gpu_memory import measure_gpu_memory, summarize_gpu_memory
from engine import model_runner
from engine.config import EngineConfig
from engine.model_runner import ModelRunner

BASELINE = Path(__file__).with_name("qwen-rtx4080-baseline.json")
WARMUP_ROUNDS = 2
MODES = ("independent", "mixed_length_batch")


def measure_round(runner, prompts, steps, mode):
    states = [runner.prefill(prompt)[1] for prompt in prompts]
    with measure_gpu_memory(runner.device) as memory:
        started = perf_counter()
        for token_ids in steps:
            requests = zip(states, token_ids, strict=True)
            if mode == "mixed_length_batch":
                runner.decode_batch(list(requests))
            else:
                for state, token_id in requests:
                    runner.decode_step(state, token_id)
        torch.cuda.synchronize(runner.device)
        elapsed_ms = 1_000 * (perf_counter() - started)
    return elapsed_ms, memory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON output file")
    parser.add_argument("--rounds", type=int, default=7, help="timed rounds per mode")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    baseline_bytes = BASELINE.read_bytes()
    reference = json.loads(baseline_bytes)
    fixtures = reference["fixtures"]
    metadata = reference["metadata"]
    prompts = [fixture["prompt_token_ids"] for fixture in fixtures.values()]
    # Prefill already predicts the first token. Feed earlier output IDs to predict the rest.
    steps = list(
        zip(
            *(fixture["sequential"]["generated_token_ids"][:-1] for fixture in fixtures.values()),
            strict=True,
        )
    )

    config = EngineConfig(**metadata["engine"])
    config.model_name = snapshot_download(
        config.model_name, revision=metadata["model_and_tokenizer_revision"], local_files_only=True
    )
    runner = ModelRunner(config)
    samples = {mode: [] for mode in MODES}
    memory_samples = {mode: [] for mode in MODES}
    for index in range(WARMUP_ROUNDS + args.rounds):
        order = MODES if index % 2 == 0 else reversed(MODES)
        for mode in order:
            elapsed_ms, memory = measure_round(runner, prompts, steps, mode)
            if index >= WARMUP_ROUNDS:
                samples[mode].append(round(elapsed_ms, 3))
                memory_samples[mode].append(memory)

    token_positions = len(prompts) * len(steps)
    summary = {}
    for mode, timings in samples.items():
        median_ms = median(timings)
        summary[mode] = {
            "median_round_ms": round(median_ms, 3),
            "median_ms_per_four_request_step": round(median_ms / len(steps), 3),
            "decode_positions_per_second": round(1_000 * token_positions / median_ms, 2),
            "gpu_memory": summarize_gpu_memory(memory_samples[mode]),
        }

    result = {
        "captured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "model_runner_sha256": hashlib.sha256(Path(model_runner.__file__).read_bytes()).hexdigest(),
        "reference_capture": BASELINE.name,
        "reference_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
        "model": metadata["engine"]["model_name"],
        "model_revision": metadata["model_and_tokenizer_revision"],
        "dtype": config.dtype,
        "gpu": torch.cuda.get_device_name(runner.device),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        )
        .splitlines()[0]
        .strip(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": version("transformers"),
        "attention_backend": runner.model.config._attn_implementation,
        "prompt_token_counts": dict(zip(fixtures, map(len, prompts), strict=True)),
        "warmup_rounds_per_mode": WARMUP_ROUNDS,
        "decode_steps_per_request": len(steps),
        "decode_positions_per_round": token_positions,
        "measurement": "CPU wall time bracketed by CUDA synchronization; prefill excluded",
        "samples_ms": samples,
        "gpu_memory_samples": memory_samples,
        "summary": summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
