"""Per-request generation state."""

from dataclasses import dataclass, field
from enum import Enum, auto


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass(slots=True)
class Sequence:
    request_id: str
    prompt_token_ids: list[int]
    output_token_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING

    def start(self) -> None:
        if self.status is not SequenceStatus.WAITING:
            raise ValueError(f"cannot start sequence in {self.status.name} state")
        self.status = SequenceStatus.RUNNING

    def finish(self) -> None:
        if self.status is not SequenceStatus.RUNNING:
            raise ValueError(f"cannot finish sequence in {self.status.name} state")
        self.status = SequenceStatus.FINISHED
