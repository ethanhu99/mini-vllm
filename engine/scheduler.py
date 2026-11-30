"""FIFO scheduler for request sequences."""

from collections import deque

from engine.request import InferenceRequest


class Scheduler:
    """Select waiting requests in arrival order."""

    def __init__(self, max_batch_size: int = 8) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be at least 1")
        self.max_batch_size = max_batch_size
        self.waiting: deque[InferenceRequest] = deque()
        self.running: list[InferenceRequest] = []

    def add_request(self, request: InferenceRequest) -> None:
        if any(item.request_id == request.request_id for item in self.waiting + deque(self.running)):
            raise ValueError(f"request_id {request.request_id!r} is already scheduled")
        self.waiting.append(request)

    def schedule(self) -> tuple[InferenceRequest, ...]:
        while self.waiting and len(self.running) < self.max_batch_size:
            request = self.waiting.popleft()
            request.start()
            self.running.append(request)
        return tuple(self.running)

    def complete(self, request_id: str) -> InferenceRequest:
        for index, request in enumerate(self.running):
            if request.request_id == request_id:
                request.finish()
                return self.running.pop(index)
        raise ValueError(f"request_id {request_id!r} is not running")

    def fail(self, request_id: str) -> InferenceRequest:
        for index, request in enumerate(self.running):
            if request.request_id == request_id:
                request.fail()
                return self.running.pop(index)
        raise ValueError(f"request_id {request_id!r} is not running")
