"""Request-keyed storage interface for attention key/value tensors."""


class KVCache:
    def __init__(self) -> None:
        # Temporary: store whole request entries until the GPU KV pool provides block storage.
        self._entries: dict[str, tuple[object, object]] = {}

    def set(self, request_id: str, keys: object, values: object) -> None:
        self._entries[request_id] = (keys, values)

    def get(self, request_id: str) -> tuple[object, object] | None:
        return self._entries.get(request_id)

    def free(self, request_id: str) -> None:
        self._entries.pop(request_id, None)
