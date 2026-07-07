"""Regression guards for MiniMax-M3 prefix-cache hit storage."""

import inspect

from vmlx_engine import scheduler


def test_minimax_m3_cache_hit_skips_sync_clean_reprefill_before_response_close():
    """Cache-hit requests must not block stream close on clean re-prefill.

    MiniMax-M3 MSA cache extensions are correctness-sensitive, but doing a
    clean prompt-boundary re-prefill synchronously after a cache hit delays the
    final streaming response close. Cache-hit requests should keep the existing
    shorter prefix entry and skip extension until an async path exists.
    """

    src = inspect.getsource(scheduler.Scheduler._process_batch_responses)

    assert "MiniMax-M3 prefix cache store skipped" in src
    assert "for cache-hit request" in src
    assert "avoiding synchronous clean" in src
    assert "prompt-boundary re-prefill before" in src
    assert "response close" in src
    assert "_m3_cache_hit_store_skipped" in src
    assert "request._extracted_cache = None" in src
    assert "after cache-hit tail replay" not in src
