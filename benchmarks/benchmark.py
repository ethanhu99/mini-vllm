"""Measure local single-prompt generation latency."""

from time import perf_counter

from engine.inference_engine import InferenceEngine


def benchmark(engine: InferenceEngine, prompt: str, iterations: int = 3) -> list[float]:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    samples = []
    for _ in range(iterations):
        started = perf_counter()
        engine.generate(prompt)
        samples.append(perf_counter() - started)
    return samples
