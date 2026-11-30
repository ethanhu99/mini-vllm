from engine.request import Sequence, SequenceStatus
from engine.scheduler import Scheduler


def test_scheduler_preserves_fifo_order():
    scheduler = Scheduler(max_num_seqs=1)
    first = Sequence("first", [1])
    second = Sequence("second", [2])
    scheduler.add_request(first)
    scheduler.add_request(second)

    assert scheduler.schedule() == (first,)
    assert first.status is SequenceStatus.RUNNING
    scheduler.complete("first")
    assert scheduler.schedule() == (second,)
