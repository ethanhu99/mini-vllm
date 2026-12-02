"""Allocates fixed-size cache blocks to requests."""

from dataclasses import dataclass, field
from threading import Lock

from cache.block_table import BlockTable

DEFAULT_BLOCK_SIZE = 16


@dataclass(slots=True)
class Reservation:
    token_budget: int
    num_tokens: int = 0
    identity: object = field(default_factory=object, init=False, repr=False)


class BlockManager:
    """Reserve physical blocks and track committed tokens on the cache owner thread."""

    def __init__(self, num_blocks: int = 1024, block_size: int = DEFAULT_BLOCK_SIZE) -> None:
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free = list(range(num_blocks - 1, -1, -1))
        self._reservations: dict[str, Reservation] = {}
        self._occupancy_lock = Lock()
        self.table = BlockTable()

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def reserved_blocks(self) -> int:
        return self.num_blocks - self.free_blocks

    @property
    def live_tokens(self) -> int:
        return sum(reservation.num_tokens for reservation in self._reservations.values())

    def occupancy(self) -> dict[str, int]:
        with self._occupancy_lock:
            return {
                "kv_cache_total_blocks": self.num_blocks,
                "kv_cache_free_blocks": self.free_blocks,
                "kv_cache_reserved_blocks": self.reserved_blocks,
                "kv_cache_live_tokens": self.live_tokens,
            }

    def allocate(self, request_id: str, token_count: int) -> tuple[int, ...]:
        """Reserve the request's entire token budget, rounded up to whole blocks."""
        if token_count < 0:
            raise ValueError("token_count cannot be negative")
        if request_id in self._reservations:
            raise ValueError(f"request_id {request_id!r} already has a reservation")
        count = (token_count + self.block_size - 1) // self.block_size
        if count > self.free_blocks:
            raise MemoryError("KV cache block capacity exceeded")
        blocks = tuple(reversed(self._free[-count:])) if count else ()
        self.table.set_blocks(request_id, blocks)
        with self._occupancy_lock:
            if count:
                del self._free[-count:]
            self._reservations[request_id] = Reservation(token_count)
        return blocks

    def num_tokens(self, request_id: str) -> int:
        return self._reservations[request_id].num_tokens

    def validate_reservation(
        self, request_id: str, num_tokens: int, *, identity: object | None = None
    ) -> object:
        reservation = self._reservations.get(request_id)
        if reservation is None or (identity is not None and reservation.identity is not identity):
            raise ValueError(f"stale KV cache reservation for request {request_id!r}")
        if reservation.num_tokens != num_tokens:
            raise ValueError(f"KV cache cached length does not match for request {request_id!r}")
        return reservation.identity

    def append_end(self, request_id: str, token_count: int) -> int:
        if token_count < 1:
            raise ValueError("token_count must be positive")
        reservation = self._reservations[request_id]
        end = reservation.num_tokens + token_count
        if end > reservation.token_budget:
            raise MemoryError("KV cache request token budget exceeded")
        return end

    def append(self, request_id: str, token_count: int) -> None:
        """Commit written tokens within an existing reservation."""
        end = self.append_end(request_id, token_count)
        with self._occupancy_lock:
            self._reservations[request_id].num_tokens = end

    def release(self, request_id: str) -> tuple[int, ...]:
        blocks = self.table.remove(request_id)
        with self._occupancy_lock:
            self._reservations.pop(request_id, None)
            self._free.extend(blocks)
        return blocks
