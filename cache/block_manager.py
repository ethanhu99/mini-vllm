"""Allocates fixed-size cache blocks to requests."""

from math import ceil

from cache.block_table import BlockTable


class BlockManager:
    """Manage a simple pool of reusable logical KV-cache blocks."""

    def __init__(self, num_blocks: int = 1024, block_size: int = 16) -> None:
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self.block_size = block_size
        self._free = list(range(num_blocks - 1, -1, -1))
        self.table = BlockTable()

    def allocate(self, request_id: str, token_count: int) -> tuple[int, ...]:
        if token_count < 0:
            raise ValueError("token_count cannot be negative")
        count = ceil(token_count / self.block_size)
        if count > len(self._free):
            raise MemoryError("KV cache block capacity exceeded")
        blocks = tuple(self._free.pop() for _ in range(count))
        self.table.set_blocks(request_id, blocks)
        return blocks

    def release(self, request_id: str) -> tuple[int, ...]:
        blocks = self.table.remove(request_id)
        self._free.extend(blocks)
        return blocks
