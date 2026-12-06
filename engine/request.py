"""Per-request generation state."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from engine.model_runner import DecodeState, PagedDecodeState


FinishReason = Literal["eos", "length", "cancelled"]


class RequestStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    FAILED = auto()


@dataclass(slots=True)
class InferenceRequest:
    request_id: str
    prompt_token_ids: list[int] = field(default_factory=list)
    output_token_ids: list[int] = field(default_factory=list)
    status: RequestStatus = RequestStatus.WAITING
    prompt: str = ""
    max_tokens: int = 128
    temperature: float = 0.0
    deadline: float | None = None
    # An admitted request is in prefill until its decode state is available.
    decode_state: DecodeState | PagedDecodeState | None = None
    finish_reason: str | None = None
    top_k: int | None = None
    top_p: float | None = None
    seed: int | None = None
    chat: bool = False

    def start(self) -> None:
        if self.status is not RequestStatus.WAITING:
            raise ValueError(f"cannot start sequence in {self.status.name} state")
        self.status = RequestStatus.RUNNING

    def finish(self) -> None:
        if self.status is not RequestStatus.RUNNING:
            raise ValueError(f"cannot finish sequence in {self.status.name} state")
        self.status = RequestStatus.FINISHED

    def fail(self) -> None:
        """Mark a queued or running request as failed."""
        if self.status not in (RequestStatus.WAITING, RequestStatus.RUNNING):
            raise ValueError(f"cannot fail sequence in {self.status.name} state")
        self.status = RequestStatus.FAILED
