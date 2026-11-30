from cache.kv_cache import KVCache


def test_kv_cache_stores_and_frees_request_tensors():
    cache = KVCache()
    entry = (object(), object())
    cache.set("request", *entry)
    assert cache.get("request") == entry
    cache.free("request")
    assert cache.get("request") is None
