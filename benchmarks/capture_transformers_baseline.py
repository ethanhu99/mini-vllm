"""Time direct Transformers generation on the MiniVLLM HTTP baseline fixtures."""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.gpu_memory import measure_gpu_memory, summarize_gpu_memory

REFERENCE = Path(__file__).with_name("qwen-rtx4080-baseline.json")


@torch.inference_mode()
def generate_greedy(model, tokenizer, prompt, max_new_tokens, *, max_model_len=None):
    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_ids = inputs.input_ids[0]
    if max_model_len is not None and prompt_ids.numel() + max_new_tokens > max_model_len:
        raise ValueError("prompt plus max_tokens exceeds max_model_len")
    generated = model.generate(
        **inputs.to(model.device),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    output_ids = generated[0, prompt_ids.numel() :].tolist()
    return prompt_ids, output_ids, tokenizer.decode(output_ids, skip_special_tokens=True)


@torch.inference_mode()
def measure_round(model, tokenizer, fixtures, max_new_tokens):
    latencies = {}
    outputs = {}
    torch.cuda.synchronize(model.device)
    started = perf_counter()
    for name, fixture in fixtures.items():
        request_started = perf_counter()
        output = generate_greedy(model, tokenizer, fixture["prompt"], max_new_tokens)
        latencies[name] = (perf_counter() - request_started) * 1_000
        outputs[name] = output
    workload_ms = (perf_counter() - started) * 1_000

    for name, (prompt_ids, output_ids, text) in outputs.items():
        fixture = fixtures[name]
        expected = fixture["sequential"]
        if (
            prompt_ids.tolist() != fixture["prompt_token_ids"]
            or output_ids != expected["generated_token_ids"]
            or text != expected["text"]
        ):
            raise RuntimeError(f"Direct Transformers output differed from the fixture for {name}")

    token_count = sum(len(output_ids) for _, output_ids, _ in outputs.values())
    return {
        "workload_ms": round(workload_ms, 3),
        "request_latency_ms": {name: round(ms, 3) for name, ms in latencies.items()},
        "output_tokens_per_second": round(token_count * 1_000 / workload_ms, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="JSON output file")
    parser.add_argument("--rounds", type=int, help="timed rounds (default: match the HTTP capture)")
    args = parser.parse_args()

    reference_bytes = REFERENCE.read_bytes()
    reference = json.loads(reference_bytes)
    metadata = reference["metadata"]
    fixtures = reference["fixtures"]
    engine = metadata["engine"]
    rounds = metadata["timed_rounds_per_mode"] if args.rounds is None else args.rounds
    if rounds < 1:
        parser.error("--rounds must be at least 1")
    warmup = metadata["warmup_rounds_per_mode"]

    revision = metadata["model_and_tokenizer_revision"]
    snapshot = snapshot_download(engine["model_name"], revision=revision, local_files_only=True)
    load_start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=getattr(torch, engine["dtype"]))
    model.to(engine["device"]).eval()
    torch.cuda.synchronize(model.device)
    load_ms = (perf_counter() - load_start) * 1_000

    max_new_tokens = metadata["max_new_tokens"]
    for _ in range(warmup):
        measure_round(model, tokenizer, fixtures, max_new_tokens)
    runs = []
    for _ in range(rounds):
        with measure_gpu_memory(model.device) as memory:
            run = measure_round(model, tokenizer, fixtures, max_new_tokens)
        run["gpu_memory"] = memory
        runs.append(run)
    summary = {
        "median_workload_ms": round(median(run["workload_ms"] for run in runs), 3),
        "median_request_latency_ms": round(
            median(ms for run in runs for ms in run["request_latency_ms"].values()), 3
        ),
        "median_output_tokens_per_second": round(
            median(run["output_tokens_per_second"] for run in runs), 3
        ),
        "gpu_memory": summarize_gpu_memory(run["gpu_memory"] for run in runs),
    }
    result = {
        "metadata": {
            "captured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "reference_capture": REFERENCE.name,
            "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
            "model": engine["model_name"],
            "model_and_tokenizer_revision": revision,
            "dtype": engine["dtype"],
            "gpu": torch.cuda.get_device_name(model.device),
            "nvidia_driver": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            )
            .splitlines()[0]
            .strip(),
            "kernel": platform.release(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": version("transformers"),
            "tokenizers": version("tokenizers"),
            "attention_backend": model.config._attn_implementation,
            "model_load_ms": round(load_ms, 3),
            "max_new_tokens": max_new_tokens,
            "temperature": 0.0,
            "concurrency": 1,
            "warmup_rounds": warmup,
            "timed_rounds": rounds,
            "prompt_token_counts": {
                name: len(fixture["prompt_token_ids"]) for name, fixture in fixtures.items()
            },
            "measurement": "Direct model.generate() with tokenization, device transfer, and decoding",
        },
        "summary": summary,
        "matching_greedy_token_ids": dict.fromkeys(fixtures, True),
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
