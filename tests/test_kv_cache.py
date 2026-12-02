import pytest
import torch
from transformers import Qwen2Config

from cache.kv_cache import KVCache


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
        ),
    ]
)
def device(request):
    return torch.device(request.param)


def make_cache(device, *, num_blocks=4):
    return KVCache(
        num_layers=2,
        num_kv_heads=2,
        head_dim=3,
        num_blocks=num_blocks,
        dtype=torch.float32,
        device=device,
        block_size=4,
    )


def test_pool_sizes_whole_blocks_using_model_kv_heads(device):
    config = Qwen2Config(
        hidden_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    block_bytes = 2 * 2 * 2 * 6 * 2 * 16
    budget = 3 * block_bytes + block_bytes - 1
    cache = KVCache.from_model_config(
        config,
        budget_bytes=budget,
        dtype=torch.float16,
        device=device,
    )
    assert cache.free_blocks == 3
    assert cache.storage_bytes == 3 * block_bytes
    with pytest.raises(ValueError, match="cannot hold one block"):
        KVCache.from_model_config(
            config,
            budget_bytes=block_bytes - 1,
            dtype=torch.float16,
            device=device,
        )


def test_full_reservation_and_failed_appends_are_atomic(device):
    cache = make_cache(device, num_blocks=2)
    cache.reserve("first", 4)
    with pytest.raises(ValueError, match="already has a reservation"):
        cache.reserve("first", 4)
    with pytest.raises(MemoryError, match="block capacity"):
        cache.reserve("second", 5)
    assert cache.free_blocks == 1
    cache.reserve("second", 3)
    assert cache.reserved_blocks == 2

    keys = torch.ones((4, 2, 3), device=device)
    with pytest.raises(MemoryError, match="request token budget"):
        cache.append_layer("second", 0, keys, keys)
    assert cache.gather_layer("second", 0)[0].shape[0] == 0
    cache.append_layer("second", 0, keys[:3], -keys[:3])
    with pytest.raises(ValueError, match="same number"):
        cache.append_layer("second", 1, keys[:2], keys[:2])
    with pytest.raises(ValueError, match="every KV cache layer"):
        cache.commit("second")
    assert cache.live_tokens == 0
    assert cache.gather_layer("second", 1)[0].shape[0] == 0

    cache.release("second")
    cache.release("second")
    assert cache.free_blocks == 1
    cache.reserve("replacement", 4)
    assert cache.gather_layer("replacement", 0)[0].shape[0] == 0
    with pytest.raises(KeyError):
        cache.gather_layer("second", 0)
    cache.release("first")
    cache.release("replacement")
    assert cache.free_blocks == 2


def test_gather_preserves_order_across_fragmented_blocks_and_reuse(device):
    cache = make_cache(device)
    for request_id in ("left", "middle", "right"):
        cache.reserve(request_id, 4)
    cache.release("left")
    cache.release("right")
    cache.reserve("fragmented", 12)

    middle = torch.full((4, 2, 3), -10.0, device=device)
    for layer in range(2):
        cache.append_layer("middle", layer, middle, middle)
    cache.commit("middle")
    keys = torch.arange(72, dtype=torch.float32, device=device).reshape(12, 2, 3)
    for start, end in ((0, 3), (3, 5), (5, 8), (8, 12)):
        cache.append_layer("fragmented", 0, keys[start:end], -keys[start:end])
        staged_keys, staged_values = cache.gather_layer("fragmented", 0)
        torch.testing.assert_close(staged_keys, keys[:end])
        torch.testing.assert_close(staged_values, -keys[:end])
        assert cache.gather_layer("fragmented", 1)[0].shape[0] == start
        cache.append_layer("fragmented", 1, keys[start:end] + 100, -keys[start:end] - 100)
        cache.commit("fragmented")
        assert cache.live_tokens == end + 4

    torch.testing.assert_close(cache.gather_layer("fragmented", 1)[0], keys + 100)
    torch.testing.assert_close(cache.gather_layer("middle", 1)[0], middle)
    cache.release("fragmented")
    cache.reserve("reuse", 12)
    for layer in range(2):
        cache.append_layer("reuse", layer, middle[:1], middle[:1])
    cache.commit("reuse")
    torch.testing.assert_close(cache.gather_layer("reuse", 0)[0], middle[:1])
    torch.testing.assert_close(staged_keys, keys)
    cache.release("middle")
    cache.release("reuse")
    assert cache.live_tokens == cache.reserved_blocks == 0
    assert cache.free_blocks == 4


def test_batched_gather_right_aligns_fragmented_histories_with_staged_tokens(device):
    cache = make_cache(device, num_blocks=3)
    cache.reserve("temporary", 4)
    cache.reserve("short", 4)
    cache.release("temporary")
    cache.reserve("long", 8)
    short = torch.full((2, 2, 3), -7.0, device=device)
    long = torch.arange(30, dtype=torch.float32, device=device).reshape(5, 2, 3)
    histories = {"short": short, "long": long}
    for request_id, history in histories.items():
        for layer in range(2):
            cache.append_layer(request_id, layer, history[:-1] + layer, -history[:-1])
        cache.commit(request_id)

    slots = cache.batch_gather_slots(("short", "long"), 1)
    for layer in range(2):
        for request_id, history in histories.items():
            cache.append_layer(request_id, layer, history[-1:] + layer, -history[-1:])
        keys, values = cache.gather_layer_batch(layer, slots)
        short_padded = short[[0, 0, 0, 0, 1]]
        expected = torch.stack((short_padded, long)).transpose(1, 2)
        torch.testing.assert_close(keys, expected + layer)
        torch.testing.assert_close(values, -expected)
