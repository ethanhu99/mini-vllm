"""HTTP request and response schemas."""

from pydantic import BaseModel, Field

from engine.request import FinishReason
from engine.sampling import MAX_SEED


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    chat: bool = Field(default=False, description="Apply the model's single-turn chat template.")
    max_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=0, strict=True)
    top_p: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False, strict=True)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED, strict=True)


class GenerateResponse(BaseModel):
    text: str
    request_id: str
    input_tokens: int
    output_tokens: int
    finish_reason: FinishReason
    latency_ms: float
    tokens_per_second: float
