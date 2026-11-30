from engine.request import InferenceRequest, RequestStatus
from engine.scheduler import Scheduler


def test_scheduler_preserves_fifo_order():
    scheduler = Scheduler(max_batch_size=1)
    first = InferenceRequest("first", [1])
    second = InferenceRequest("second", [2])
    scheduler.add_request(first)
    scheduler.add_request(second)

    assert scheduler.schedule() == (first,)
    assert first.status is RequestStatus.RUNNING
    scheduler.complete("first")
    assert scheduler.schedule() == (second,)
