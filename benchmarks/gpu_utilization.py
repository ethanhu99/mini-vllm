"""Sample device-wide GPU utilization when NVIDIA telemetry is available."""

from contextlib import contextmanager, suppress
from subprocess import DEVNULL, PIPE, Popen, TimeoutExpired
from threading import Lock, Thread
from time import monotonic

import torch

SAMPLE_INTERVAL_MS = 200


@contextmanager
def sample_gpu_utilization(device: torch.device):
    if device.type != "cuda":
        yield lambda *_: {"status": "unavailable", "reason": "CUDA device required"}
        return

    uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    if not uuid:
        yield lambda *_: {"status": "unavailable", "reason": "CUDA device UUID is unavailable"}
        return
    uuid = str(uuid)
    if not uuid.startswith("GPU-"):
        uuid = f"GPU-{uuid}"
    try:
        process = Popen(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
                f"--loop-ms={SAMPLE_INTERVAL_MS}",
            ],
            stdout=PIPE,
            stderr=DEVNULL,
            text=True,
        )
    except OSError as exc:
        reason = str(exc)
        yield lambda *_: {"status": "unavailable", "reason": reason}
        return

    samples: list[tuple[float, float]] = []
    lock = Lock()

    def collect():
        assert process.stdout is not None
        for line in process.stdout:
            with suppress(ValueError):
                percent = float(line)
                if 0 <= percent <= 100:
                    with lock:
                        samples.append((monotonic(), percent))

    def snapshot(started, finished):
        with lock:
            in_trial = [
                {"offset_seconds": when - started, "percent": percent}
                for when, percent in samples
                if started <= when <= finished
            ]
        if in_trial:
            return {"status": "available", "samples": in_trial}
        return {"status": "unavailable", "reason": "no nvidia-smi samples in the trial window"}

    worker = Thread(target=collect, daemon=True)
    worker.start()
    try:
        yield snapshot
    finally:
        with suppress(ProcessLookupError):
            process.terminate()
        try:
            process.wait(timeout=2)
        except TimeoutExpired:
            process.kill()
            process.wait()
        worker.join()
        assert process.stdout is not None
        process.stdout.close()
