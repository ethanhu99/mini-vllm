"""Engine-owned, fixed-capacity storage for attention keys and values."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from cache.block_manager import DEFAULT_BLOCK_SIZE, BlockManager

if TYPE_CHECKING:
    from transformers import PretrainedConfig


class KVCache:
    """Store per-request K/V in a shared pool used by one worker and CUDA stream.

    The worker stages one append per layer, gathers that layer's history for attention,
    and commits after a successful forward. It releases the reservation on failure.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        num_blocks: int,
        dtype: torch.dtype,
        device: torch.device | str,
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> None:
        if min(num_layers, num_kv_heads, head_dim) < 1:
            raise ValueError("KV cache layer and head dimensions must be positive")
        self._blocks = BlockManager(num_blocks, block_size)
        self._keys = torch.empty(
            (num_layers, num_blocks, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device,
        ).flatten(1, 2)
        self._values = torch.empty_like(self._keys)
        self._pending: dict[str, dict[int, int]] = {}
        self._slots: dict[str, torch.Tensor] = {}

    @classmethod
    def from_model_config(
        cls,
        config: PretrainedConfig,
        *,
        budget_bytes: int,
        dtype: torch.dtype,
        device: torch.device | str,
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> KVCache:
        """Size whole blocks from the byte budget available for physical K/V tensors."""
        if block_size < 1:
            raise ValueError("block_size must be positive")
        num_layers = config.num_hidden_layers
        num_heads = config.num_attention_heads
        num_kv_heads = getattr(config, "num_key_value_heads", None) or num_heads
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // num_heads
        bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * dtype.itemsize
        num_blocks = budget_bytes // (block_size * bytes_per_token)
        if num_blocks < 1:
            raise ValueError("KV cache budget cannot hold one block")
        return cls(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            num_blocks=num_blocks,
            dtype=dtype,
            device=device,
            block_size=block_size,
        )

    @property
    def storage_bytes(self) -> int:
        return 2 * self._keys.numel() * self._keys.element_size()

    @property
    def free_blocks(self) -> int:
        return self._blocks.free_blocks

    @property
    def capacity_tokens(self) -> int:
        return self._blocks.num_blocks * self._blocks.block_size

    @property
    def reserved_blocks(self) -> int:
        return self._blocks.reserved_blocks

    @property
    def live_tokens(self) -> int:
        return self._blocks.live_tokens

    def occupancy(self) -> dict[str, int]:
        return self._blocks.occupancy()

    def validate_reservation(
        self, request_id: str, num_tokens: int, *, identity: object | None = None
    ) -> object:
        """Check committed length and, for decode, the reservation captured at prefill."""
        return self._blocks.validate_reservation(request_id, num_tokens, identity=identity)

    def reserve(self, request_id: str, token_budget: int) -> None:
        blocks = self._blocks.allocate(request_id, token_budget)
        block_size = self._blocks.block_size
        try:
            # The block table is fixed for this reservation, so every layer can reuse these slots.
            slots = [
                block * block_size + offset for block in blocks for offset in range(block_size)
            ]
            self._slots[request_id] = torch.tensor(
                slots, dtype=torch.long, device=self._keys.device
            )
            self._pending[request_id] = {}
        except (MemoryError, RuntimeError):
            self.release(request_id)
            raise

    @torch.no_grad()
    def append_layer(
        self, request_id: str, layer: int, keys: torch.Tensor, values: torch.Tensor
    ) -> None:
        """Stage new tokens for one layer in [tokens, KV heads, head dimension] order."""
        self._check_layer(layer)
        pending = self._pending[request_id]
        if layer in pending:
            raise ValueError("KV cache layer was already written for this append")
        for tensor in (keys, values):
            if tensor.ndim != 3 or tensor.shape[1:] != self._keys.shape[-2:]:
                raise ValueError("K/V must have shape [tokens, KV heads, head dimension]")
            if tensor.device != self._keys.device or tensor.dtype != self._keys.dtype:
                raise ValueError("K/V must match the pool device and dtype")
        token_count = keys.shape[0]
        if values.shape[0] != token_count or (
            pending and token_count != next(iter(pending.values()))
        ):
            raise ValueError("all layers must append the same number of K/V tokens")

        start = self._blocks.num_tokens(request_id)
        end = self._blocks.append_end(request_id, token_count)
        slots = self._slot_indices(request_id, start, end)
        self._keys[layer].index_copy_(0, slots, keys)
        self._values[layer].index_copy_(0, slots, values)
        pending[layer] = token_count

    def commit(self, request_id: str) -> None:
        pending = self._pending[request_id]
        if len(pending) != self._keys.shape[0]:
            raise ValueError("every KV cache layer must be written before committing")
        self._blocks.append(request_id, next(iter(pending.values())))
        pending.clear()

    def gather_layer(self, request_id: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return dense copies of valid K/V for the layer, including its staged append."""
        self._check_layer(layer)
        end = self._blocks.num_tokens(request_id) + self._pending[request_id].get(layer, 0)
        slots = self._slot_indices(request_id, 0, end)
        return self._keys[layer].index_select(0, slots), self._values[layer].index_select(0, slots)

    def batch_gather_slots(self, request_ids: Sequence[str], num_new_tokens: int) -> torch.Tensor:
        """Build right-aligned gather indices shared by all layers of one forward."""
        ends = [self._blocks.append_end(request_id, num_new_tokens) for request_id in request_ids]
        width = max(ends)
        rows = []
        for request_id, end in zip(request_ids, ends, strict=True):
            slots = self._slot_indices(request_id, 0, end)
            if end < width:
                # Attention masks these slots. Reuse a valid slot from the same row as padding.
                slots = torch.cat((slots[:1].expand(width - end), slots))
            rows.append(slots)
        return torch.stack(rows)

    def gather_layer_batch(
        self, layer: int, batch_slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather one layer's staged histories as [batch, KV heads, sequence, head dim]."""
        self._check_layer(layer)
        slots = batch_slots.flatten()
        shape = (*batch_slots.shape, *self._keys.shape[-2:])
        keys = self._keys[layer].index_select(0, slots).view(shape).transpose(1, 2)
        values = self._values[layer].index_select(0, slots).view(shape).transpose(1, 2)
        return keys, values

    def release(self, request_id: str) -> None:
        self._pending.pop(request_id, None)
        self._slots.pop(request_id, None)
        self._blocks.release(request_id)

    def _check_layer(self, layer: int) -> None:
        if not 0 <= layer < self._keys.shape[0]:
            raise IndexError("KV cache layer out of range")

    def _slot_indices(self, request_id: str, start: int, end: int) -> torch.Tensor:
        return self._slots[request_id][start:end]
