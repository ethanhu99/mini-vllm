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
    max_pending_requests: int = 64
    stream_buffer_tokens: int = 32
    use_paged_kv_cache: bool = False
    kv_cache_budget_bytes: int = 448 * 1024**2
