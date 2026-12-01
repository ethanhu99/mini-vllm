"""Sample PyTorch CUDA allocator usage around one benchmark workload."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch


@contextmanager
def measure_gpu_memory(device: torch.device) -> Iterator[dict[str, int]]:
    if device.type != "cuda":
        yield {}
        return
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    sample = {
        "start_allocated_bytes": torch.cuda.memory_allocated(device),
        "start_reserved_bytes": torch.cuda.memory_reserved(device),
    }
    yield sample
    torch.cuda.synchronize(device)
    sample.update(
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
    )


def summarize_gpu_memory(samples: Iterable[dict[str, int]]) -> dict[str, int]:
    samples = [sample for sample in samples if sample]
    if not samples:
        return {}
    return {
        "max_allocated_bytes": max(sample["peak_allocated_bytes"] for sample in samples),
        "max_reserved_bytes": max(sample["peak_reserved_bytes"] for sample in samples),
        "max_additional_allocated_bytes": max(
            sample["peak_allocated_bytes"] - sample["start_allocated_bytes"] for sample in samples
        ),
    }
