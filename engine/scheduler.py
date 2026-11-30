"""FIFO scheduler for request sequences."""

from collections import deque

from engine.request import Sequence


class Scheduler:
    """Select waiting requests in arrival order."""

    def __init__(self, max_num_seqs: int = 8) -> None:
        if max_num_seqs < 1:
            raise ValueError("max_num_seqs must be at least 1")
        self.max_num_seqs = max_num_seqs
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []

    def add_request(self, sequence: Sequence) -> None:
        if any(item.request_id == sequence.request_id for item in self.waiting + deque(self.running)):
            raise ValueError(f"request_id {sequence.request_id!r} is already scheduled")
        self.waiting.append(sequence)

    def schedule(self) -> tuple[Sequence, ...]:
        while self.waiting and len(self.running) < self.max_num_seqs:
            sequence = self.waiting.popleft()
            sequence.start()
            self.running.append(sequence)
        return tuple(self.running)

    def complete(self, request_id: str) -> Sequence:
        for index, sequence in enumerate(self.running):
            if sequence.request_id == request_id:
                sequence.finish()
                return self.running.pop(index)
        raise ValueError(f"request_id {request_id!r} is not running")
