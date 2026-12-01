"""Maps each request's logical block indices to physical KV-cache blocks."""


class BlockTable:
    def __init__(self) -> None:
        self._blocks: dict[str, tuple[int, ...]] = {}

    def set_blocks(self, request_id: str, blocks: tuple[int, ...]) -> None:
        if request_id in self._blocks:
            raise ValueError(f"request_id {request_id!r} already has a block table")
        self._blocks[request_id] = blocks

    def get_blocks(self, request_id: str) -> tuple[int, ...]:
        return self._blocks.get(request_id, ())

    def remove(self, request_id: str) -> tuple[int, ...]:
        return self._blocks.pop(request_id, ())
