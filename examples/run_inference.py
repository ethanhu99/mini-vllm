"""Run a prompt through the local MiniVLLM single-request baseline."""

from __future__ import annotations

import argparse

from engine.config import EngineConfig
from engine.inference_engine import InferenceEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Prompt text to send to the model")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", default="cuda", help="Inference device, such as cuda or cpu")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = InferenceEngine(
        EngineConfig(model_name=args.model, device=args.device, dtype=args.dtype)
    )
    result = engine.generate(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    print("\nCompletion:\n")
    print(result.text)
    print("\nMeasurements:")
    print(f"Model load:       {engine.model_load_time_seconds:.2f} s")
    print(f"Generation:       {result.generation_time_seconds:.2f} s")
    print(f"Prompt tokens:    {result.prompt_tokens}")
    print(f"Generated tokens: {result.generated_tokens}")
    print(f"Generation rate:  {result.tokens_per_second:.2f} tokens/s")


if __name__ == "__main__":
    main()
