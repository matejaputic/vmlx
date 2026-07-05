import mlx.core as mx

from vmlx_engine.models.minimax_m3.cache import (
    BatchMiniMaxM3SparseCache,
    MiniMaxM3SparseCache,
)


def _cache(length: int, value: float) -> MiniMaxM3SparseCache:
    cache = MiniMaxM3SparseCache()
    cache.keys = mx.full((1, 2, length, 4), value)
    cache.values = mx.full((1, 2, length, 5), value + 10)
    cache.idx_keys = mx.full((1, 1, length, 3), value + 20)
    cache.offset = length
    cache._idx_offset = length
    return cache


def test_minimax_m3_sparse_cache_merge_preserves_idx_keys_and_extracts_sparse_cache():
    batch = MiniMaxM3SparseCache.merge([_cache(2, 1), _cache(5, 2)])

    assert isinstance(batch, BatchMiniMaxM3SparseCache)
    assert batch.keys.shape == (2, 2, 5, 4)
    assert batch.values.shape == (2, 2, 5, 5)
    assert batch.idx_keys.shape == (2, 1, 5, 3)
    assert batch._idx == 5
    assert batch.left_padding.tolist() == [3, 0]

    extracted = batch.extract(0)
    assert isinstance(extracted, MiniMaxM3SparseCache)
    assert extracted.keys.shape == (1, 2, 2, 4)
    assert extracted.values.shape == (1, 2, 2, 5)
    assert extracted.idx_keys.shape == (1, 1, 2, 3)
    assert extracted.offset == 2


def test_batch_minimax_m3_update_index_writes_current_kv_append_range():
    batch = MiniMaxM3SparseCache.merge([_cache(2, 1), _cache(5, 2)])
    batch.update_and_fetch(mx.ones((2, 2, 1, 4)), mx.ones((2, 2, 1, 5)))

    idx_history = batch.update_index(mx.full((2, 1, 1, 3), 7))

    assert batch._idx == 6
    assert idx_history.shape == (2, 1, 6, 3)
    assert batch.idx_keys[:, :, 5:6, :].tolist() == mx.full((2, 1, 1, 3), 7).tolist()


def test_minimax_m3_sparse_cache_update_index_overallocates_like_kv_cache():
    cache = MiniMaxM3SparseCache()

    for i in range(3):
        cache.update_and_fetch(
            mx.full((1, 2, 1, 4), i, dtype=mx.float32),
            mx.full((1, 2, 1, 5), i + 10, dtype=mx.float32),
        )
        idx_history = cache.update_index(
            mx.full((1, 1, 1, 3), i + 20, dtype=mx.float32)
        )
        assert idx_history.shape == (1, 1, i + 1, 3)

    # idx_keys should not be reallocated/concatenated to exact length every
    # token; it should keep the same 256-token slab capacity as KVCache.
    assert cache.offset == 3
    assert cache.keys.shape[2] == cache.step
    assert cache.idx_keys.shape[2] == cache.step
    assert cache.state[2].shape == (1, 1, 3, 3)
    assert cache._idx_offset == 3
