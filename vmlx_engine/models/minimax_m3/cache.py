# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 (minimax_m3_vl) MSA dual-cache for the vMLX runtime.

M3 attention is GQA on every layer, with a block-sparse selection (MSA) added on
the sparse layers (3-59; layers 0-2 are full attention). The sparse layers carry
TWO append-only caches in lockstep:

  * the standard GQA KV cache         keys/values  [B, n_kv(=4), S, head_dim(=128)]
  * the Lightning-Indexer key cache   idx_keys     [B, 1, S, index_dim(=128)]

The indexer scores idx_q (current step) against ALL cached idx_keys, max-pools per
128-token block, and selects top-k blocks; the main branch then attends the
selected K/V blocks. SELECTION IS RECOMPUTED EACH STEP from idx_keys — it is never
cached. So the only persistent state is (keys, values, idx_keys), all three
append-only and the same length. Blocks are anchored to ABSOLUTE position
(block = pos // 128), so the cache is append-only / trim-and-replay only: never
shift, rotate, or evict mid-stream (that would move block boundaries and corrupt
selection). Trimming to N tokens slices all three on the sequence axis — which is
exactly what L1 prefix matching and L2 disk restore need.

This mirrors the composite-cache precedent of DeepseekV4Cache / ZayaCCACache: a
custom cache object plus a `cache_data` tuple type the prefix/paged/disk tiers
serialize. M3 is the simplest of the three (one extra tensor, no compressor pool,
no conv/SSM state, no per-layer heterogeneity beyond dense-vs-sparse).

cache_data tuple types contributed by this module (see block_disk_store.py):
  ("minimax_m3", keys_slice, values_slice, idx_keys_slice)   — sparse layer
  dense layers (0-2) reuse the standard ("kv", keys, values) KVCache tuple.

Created by Jinho Jang (eric@jangq.ai).
"""

from __future__ import annotations

from typing import Any, List

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache, KVCache, dynamic_roll

CACHE_TUPLE_TAG = "minimax_m3"


class MiniMaxM3SparseCache(KVCache):
    """KVCache + an append-only indexer-key cache (idx_keys).

    Subclasses the stock KVCache so the K/V half inherits the exact
    update_and_fetch / trim / step-growth semantics the runtime already relies
    on; we add a parallel idx_keys buffer that grows in lockstep and rides
    through the same serialization path.
    """

    def __init__(self):
        super().__init__()
        self.idx_keys: mx.array | None = None
        self._idx_offset = 0

    # ── indexer-key side (called by the attention layer each step) ──
    def update_index(self, idx_k: mx.array) -> mx.array:
        """Append this step's idx_k [B, 1, T, D] and return the full idx history.

        Mirror ``KVCache.update_and_fetch``'s over-allocation policy instead of
        concatenating on every generated token.  Per-token concatenation recopied
        the entire Lightning-Indexer history each decode step, making long M3
        streams start around ~20 tok/s then fall toward ~5 tok/s as ``idx_keys``
        grew.  The K/V side already grows in 256-token slabs; idx_keys must do
        the same so all three append-only lanes remain aligned without O(n²)
        realloc/copy overhead.
        """
        T = idx_k.shape[2]
        prev = max(0, int(self.offset) - int(T))
        target_offset = int(self.offset)
        if target_offset <= 0:
            target_offset = prev + T

        if self.idx_keys is None or target_offset > self.idx_keys.shape[2]:
            B, H, _, D = idx_k.shape
            existing = 0 if self.idx_keys is None else self.idx_keys.shape[2]
            needed = target_offset - existing
            n_steps = (self.step + max(T, needed) - 1) // self.step
            new_idx = mx.zeros((B, H, n_steps * self.step, D), idx_k.dtype)
            if self.idx_keys is not None:
                if prev % self.step != 0:
                    self.idx_keys = self.idx_keys[..., :prev, :]
                self.idx_keys = mx.concatenate([self.idx_keys, new_idx], axis=2)
            else:
                self.idx_keys = new_idx

        self.idx_keys[..., prev:target_offset, :] = idx_k
        self._idx_offset = target_offset
        # Return idx_keys sliced to the CURRENT KV offset. The attention forward now
        # calls cache.update_and_fetch(k, v) BEFORE the indexer (upstream ordering),
        # so self.offset is already the post-append length and this slice equals the
        # full appended idx history -> Sk matches SDPA's K. Keeps update_index, the
        # indexer scoring, and `state` serialization all consistent on self.offset
        # (the 'return full' variant desynced serialization and broke coherence).
        return self.idx_keys[..., : target_offset, :]

    # ── serialization: expose the 3-tensor slice the disk tiers pack ──
    @property
    def state(self):  # type: ignore[override]
        k, v = super().state
        idx = None if self.idx_keys is None else self.idx_keys[..., : self.offset, :]
        return k, v, idx

    @state.setter
    def state(self, v):
        if len(v) == 3:
            keys, values, idx = v
            KVCache.state.fset(self, (keys, values))
            self.idx_keys = idx
            self._idx_offset = 0 if idx is None else idx.shape[2]
        else:
            KVCache.state.fset(self, v)

    def to_cache_data(self) -> tuple:
        """The tuple the L1/L2 tiers persist (see block_disk_store contract)."""
        k, v, idx = self.state
        return (CACHE_TUPLE_TAG, k, v, idx)

    @property
    def nbytes(self):  # type: ignore[override]
        base = super().nbytes
        if self.idx_keys is None:
            return base
        return base + self.idx_keys.nbytes

    def trim(self, n: int) -> int:  # type: ignore[override]
        """Trim the last `n` tokens from BOTH caches (prefix-match downgrade).

        Append-only invariant: K/V and idx_keys are the same length, so the same
        trim count applies to all three. Returns the number actually trimmed.
        """
        trimmed = super().trim(n)
        if self.idx_keys is not None and trimmed:
            self.idx_keys = self.idx_keys[..., : self.offset, :]
            self._idx_offset = self.offset
        return trimmed

    @classmethod
    def merge(cls, caches):
        return BatchMiniMaxM3SparseCache.merge(caches)


class BatchMiniMaxM3SparseCache(BatchKVCache):
    """BatchKVCache variant that keeps MiniMax-M3 idx_keys aligned with K/V."""

    def __init__(self, left_padding: List[int]):
        super().__init__(left_padding)
        self.idx_keys: mx.array | None = None

    def update_index(self, idx_k: mx.array) -> mx.array:
        """Append idx_k into the K/V range already reserved by update_and_fetch."""
        T = idx_k.shape[2]
        prev = self._idx - T
        if prev < 0:
            prev = 0
        if self.idx_keys is None or self.idx_keys.shape[2] < self._idx:
            B, H, _, D = idx_k.shape
            target = self.keys.shape[2] if self.keys is not None else self._idx
            new_idx = mx.zeros((B, H, target, D), idx_k.dtype)
            if self.idx_keys is not None:
                old = self.idx_keys[..., :prev, :]
                new_idx[..., :old.shape[2], :] = old
            self.idx_keys = new_idx
        self.idx_keys[..., prev:self._idx, :] = idx_k
        return self.idx_keys[..., : self._idx, :]

    @property
    def state(self):  # type: ignore[override]
        k, v = self.keys, self.values
        idx = self.idx_keys
        if self._idx < k.shape[2]:
            k = k[..., : self._idx, :]
            v = v[..., : self._idx, :]
            idx = None if idx is None else idx[..., : self._idx, :]
        return k, v, idx, self.offset, self.left_padding

    @state.setter
    def state(self, value):
        if len(value) == 5:
            self.keys, self.values, self.idx_keys, self.offset, self.left_padding = value
            self._idx = self.keys.shape[2]
        else:
            # Defensive compatibility with plain BatchKVCache states.
            self.idx_keys = None
            BatchKVCache.state.fset(self, value)

    def finalize(self):
        if self._right_padding is not None:
            padding = self._right_padding
            if self.keys is not None:
                self.keys = dynamic_roll(self.keys, padding[:, None], axis=2)
                self.values = dynamic_roll(self.values, padding[:, None], axis=2)
            if self.idx_keys is not None:
                self.idx_keys = dynamic_roll(self.idx_keys, padding[:, None], axis=2)
            self.offset -= padding
            self.left_padding += padding
            self._right_padding = None

    def filter(self, batch_indices):
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
            self.values = self.values[batch_indices]
        if self.idx_keys is not None:
            self.idx_keys = self.idx_keys[batch_indices]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]

        min_left_pad = self.left_padding.min().item()
        if min_left_pad > 0:
            if self.keys is not None:
                self.keys = self.keys[..., min_left_pad:, :]
                self.values = self.values[..., min_left_pad:, :]
            if self.idx_keys is not None:
                self.idx_keys = self.idx_keys[..., min_left_pad:, :]
            self._idx -= min_left_pad
            self.left_padding -= min_left_pad

    def extend(self, other):
        if self.keys is None and other.keys is None:
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return

        max_idx = max(self._idx, other._idx)
        L1 = L2 = 0
        if self.keys is not None:
            _, H, L1, D = self.keys.shape
            M = self.values.shape[3]
        if other.keys is not None:
            _, H, L2, D = other.keys.shape
            M = other.values.shape[3]
        max_size = max(L1, L2)

        I = J = None
        for c in (self, other):
            if c.idx_keys is not None:
                I = c.idx_keys.shape[1]
                J = c.idx_keys.shape[3]
                break

        def pad(c):
            k, v, idx = c.keys, c.values, getattr(c, "idx_keys", None)
            if k is None:
                Bc = c.offset.shape[0]
                k = mx.array([]).reshape(Bc, H, 0, D)
                v = mx.array([]).reshape(Bc, H, 0, M)
            if idx is None and I is not None and J is not None:
                idx = mx.array([]).reshape(k.shape[0], I, 0, J)
            left = max_idx - c._idx
            right = max_size - k.shape[2] - left
            if right < 0:
                k = k[..., :right, :]
                v = v[..., :right, :]
                if idx is not None:
                    idx = idx[..., :right, :]
                right = 0
            if left != 0 or right != 0:
                pad_width = [(0, 0), (0, 0), (left, right), (0, 0)]
                k = mx.pad(k, pad_width)
                v = mx.pad(v, pad_width)
                if idx is not None:
                    idx = mx.pad(idx, pad_width)
            left_padding = c.left_padding + left
            return k, v, idx, c.offset, left_padding

        padded = [pad(self), pad(other)]
        self.keys, self.values, self.offset, self.left_padding = map(
            mx.concatenate,
            zip(*[(k, v, off, lp) for k, v, _idx, off, lp in padded]),
        )
        idx_parts = [item[2] for item in padded]
        self.idx_keys = None if any(part is None for part in idx_parts) else mx.concatenate(idx_parts)
        self._idx = max_idx

    def extract(self, idx):
        cache = MiniMaxM3SparseCache()
        if self.keys is None:
            return cache
        padding = self.left_padding[idx].item()
        cache.keys = mx.contiguous(self.keys[idx:idx + 1, :, padding:self._idx])
        cache.values = mx.contiguous(self.values[idx:idx + 1, :, padding:self._idx])
        if self.idx_keys is not None:
            cache.idx_keys = mx.contiguous(self.idx_keys[idx:idx + 1, :, padding:self._idx])
        cache.offset = cache.keys.shape[2]
        cache._idx_offset = 0 if cache.idx_keys is None else cache.idx_keys.shape[2]
        return cache

    @classmethod
    def merge(cls, caches):
        lengths = [c.size() for c in caches]
        max_length = max(lengths)
        if max_length == 0:
            return cls([0] * len(caches))

        padding = [max_length - l for l in lengths]
        B = len(caches)
        H = max(c.keys.shape[1] for c in caches if c.keys is not None)
        Dk = max(c.keys.shape[3] for c in caches if c.keys is not None)
        Dv = max(c.values.shape[3] for c in caches if c.values is not None)
        dt = next(iter(c.keys.dtype for c in caches if c.keys is not None))
        idx_sources = [c.idx_keys for c in caches if getattr(c, "idx_keys", None) is not None]

        keys = mx.zeros((B, H, max_length, Dk), dtype=dt)
        values = mx.zeros((B, H, max_length, Dv), dtype=dt)
        idx_keys = None
        if idx_sources:
            Hi = max(idx.shape[1] for idx in idx_sources)
            Di = max(idx.shape[3] for idx in idx_sources)
            dti = idx_sources[0].dtype
            idx_keys = mx.zeros((B, Hi, max_length, Di), dtype=dti)

        for i, (p, c) in enumerate(zip(padding, caches)):
            if c.keys is None:
                continue
            end = p + int(c.offset)
            keys[i:i + 1, :, p:end] = c.keys[..., : int(c.offset), :]
            values[i:i + 1, :, p:end] = c.values[..., : int(c.offset), :]
            if idx_keys is not None and getattr(c, "idx_keys", None) is not None:
                idx_keys[i:i + 1, :, p:end] = c.idx_keys[..., : int(c.offset), :]

        cache = cls(padding)
        cache.keys = keys
        cache.values = values
        cache.idx_keys = idx_keys
        cache.offset += max_length
        cache._idx = max_length
        return cache

    @property
    def nbytes(self):
        total = super().nbytes
        if self.idx_keys is not None:
            total += self.idx_keys.nbytes
        return total


def restore_minimax_m3_sparse(keys, values, idx) -> MiniMaxM3SparseCache:
    """Rebuild a sparse-layer cache from a persisted ("minimax_m3", ...) tuple."""
    c = MiniMaxM3SparseCache()
    c.state = (keys, values, idx)
    return c


def clone_minimax_m3_sparse(
    cache: Any,
    length: int | None = None,
    *,
    copy_fn=None,
    require_idx_keys: bool = True,
) -> MiniMaxM3SparseCache | None:
    """Clone/slice a MiniMax-M3 sparse cache without dropping idx_keys.

    Generic KV cache helpers see MiniMaxM3SparseCache as a KVCache subclass and
    usually copy only ``(keys, values)``. That corrupts M3 reuse because sparse
    block selection is recomputed from ``idx_keys`` every step. This helper is
    the single safe way for prefix/disk/snapshot paths to rebuild the cache.
    """
    new_cache = MiniMaxM3SparseCache()
    keys = getattr(cache, "keys", None)
    values = getattr(cache, "values", None)
    if keys is None or values is None:
        return new_cache

    idx_keys = getattr(cache, "idx_keys", None)
    if idx_keys is None and require_idx_keys:
        return None

    try:
        candidates = [int(getattr(cache, "offset", 0) or keys.shape[-2])]
        candidates.extend([int(keys.shape[-2]), int(values.shape[-2])])
        if idx_keys is not None:
            candidates.append(int(idx_keys.shape[-2]))
        if length is not None:
            candidates.append(int(length))
        target = min(candidates)
    except Exception:
        return None
    if target < 0:
        return None

    def _slice(value):
        if value is None:
            return None
        sliced = value[..., :target, :]
        return copy_fn(sliced) if copy_fn is not None else sliced

    new_cache.state = (_slice(keys), _slice(values), _slice(idx_keys))
    new_cache.offset = target
    new_cache._idx_offset = 0 if new_cache.idx_keys is None else target
    return new_cache


def truncate_minimax_m3_cache(cache: list, length: int) -> None:
    """Roll a MiniMax-M3 cache list back to an absolute token length.

    Speculative verification appends a draft chain to every target layer, then
    must keep only the accepted prefix. Dense layers are stock KVCache; sparse
    MSA layers override ``trim`` so the K/V and idx_keys streams remain aligned.
    """
    if length < 0:
        raise ValueError("cache truncate length must be non-negative")
    for entry in cache:
        offset = getattr(entry, "offset", None)
        trim = getattr(entry, "trim", None)
        if offset is None or trim is None:
            continue
        if length < offset:
            trim(offset - length)


def make_minimax_m3_cache(config) -> list:
    """Per-layer cache list for the whole model.

    Dense/full-attention layers (0-2) → stock KVCache.
    Sparse MSA layers (3-59)          → MiniMaxM3SparseCache.

    Driven by `sparse_attention_config.sparse_attention_freq` (or moe_layer_freq
    as a proxy), matching the converter/probe layer dispatch.
    """
    tc = getattr(config, "text_config", config)
    n_layers = tc["num_hidden_layers"] if isinstance(tc, dict) else tc.num_hidden_layers
    sca = (tc.get("sparse_attention_config", {}) if isinstance(tc, dict)
           else getattr(tc, "sparse_attention_config", {})) or {}
    freq = sca.get("sparse_attention_freq")
    if freq is None:
        moe = tc.get("moe_layer_freq") if isinstance(tc, dict) else getattr(tc, "moe_layer_freq", None)
        freq = moe if moe is not None else [0, 0, 0] + [1] * (n_layers - 3)
    return [MiniMaxM3SparseCache() if freq[i] else KVCache() for i in range(n_layers)]
