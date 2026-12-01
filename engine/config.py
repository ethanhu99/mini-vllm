"""Runtime and model configuration."""

from dataclasses import dataclass


@dataclass(slots=True)
class EngineConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    device: str = "cuda"
    dtype: str = "float16"
    max_model_len: int = 2048
    max_num_seqs: int = 8
    # Baseline only: collection window for the fixed JSON microbatcher.
    batch_wait_seconds: float = 0.01
