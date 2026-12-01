"""Present one Qwen forward with dense attention inputs backed by engine KV pages."""

from collections.abc import Sequence

import torch
from torch.profiler import record_function
from transformers.cache_utils import DynamicCache

from cache.kv_cache import KVCache


class QwenPagedCache(DynamicCache):
    """Implement Qwen's cache update hook without keeping dense histories between forwards."""

    def __init__(self, pool: KVCache, request_ids: Sequence[str], lengths: Sequence[int]) -> None:
        super().__init__()
        self.pool = pool
        self.request_ids = request_ids
        self.lengths = lengths
        self.width = max(lengths)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.width

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.width

    def get_mask_sizes(
        self, query_length: int | torch.Tensor, layer_idx: int = 0
    ) -> tuple[int, int]:
        # Older Transformers pass the query positions tensor instead of its length.
        if isinstance(query_length, torch.Tensor):
            query_length = query_length.shape[0]
        return self.width + query_length, 0

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with record_function("paged_kv.write"):
            for row, request_id in enumerate(self.request_ids):
                self.pool.append_layer(
                    request_id,
                    layer_idx,
                    key_states[row].transpose(0, 1),
                    value_states[row].transpose(0, 1),
                )
        if self.width == 0:
            # Prefill already has the complete K/V for this layer in the projections.
            return key_states, value_states

        with record_function("paged_kv.gather"):
            if len(self.request_ids) == 1:
                keys, values = self.pool.gather_layer(self.request_ids[0], layer_idx)
                return keys.transpose(0, 1).unsqueeze(0), values.transpose(0, 1).unsqueeze(0)

            batch, heads, query_length, head_dim = key_states.shape
            shape = (batch, heads, self.width + query_length, head_dim)
            keys, values = key_states.new_zeros(shape), value_states.new_zeros(shape)
            for row, (request_id, length) in enumerate(
                zip(self.request_ids, self.lengths, strict=True)
            ):
                row_keys, row_values = self.pool.gather_layer(request_id, layer_idx)
                start = self.width - length
                keys[row, :, start:] = row_keys.transpose(0, 1)
                values[row, :, start:] = row_values.transpose(0, 1)
            return keys, values
