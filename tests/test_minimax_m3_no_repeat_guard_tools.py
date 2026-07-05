# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 tool turns should not use generated no-repeat ngram by default."""

import logging

from vmlx_engine.request import Request, SamplingParams
from vmlx_engine.scheduler import Scheduler


def _scheduler():
    sched = object.__new__(Scheduler)
    sched._uses_m3_msa_cache = True
    sched._long_repetition_context = False
    return sched


def _request(**attrs):
    req = Request(
        request_id="chatcmpl-test-request",
        prompt="prompt",
        sampling_params=SamplingParams(repetition_penalty=1.0),
    )
    for k, v in attrs.items():
        setattr(req, k, v)
    return req


def _processor_kinds(processors):
    return [getattr(p, "_vmlx_kind", None) for p in (processors or [])]


def test_m3_no_repeat_guard_disabled_for_tool_request_by_default(monkeypatch, caplog):
    monkeypatch.delenv("VMLX_M3_NO_REPEAT_NGRAM", raising=False)
    caplog.set_level(logging.INFO, logger="vmlx_engine.scheduler")
    sched = _scheduler()
    req = _request(
        _vmlx_tools_present=True,
        _vmlx_template_tools=[{"function": {"name": "ask"}}],
    )

    processors = sched._request_logits_processors(req, [1, 2, 3])

    assert processors is None
    assert Scheduler._m3_no_repeat_ngram_size(req) == 0
    assert "request_id=chatcmpl-test-request" in caplog.text
    assert "tools=True" in caplog.text
    assert "tool_names=ask" in caplog.text
    assert "no_repeat_ngram=disabled" in caplog.text


def test_m3_no_repeat_guard_still_active_for_non_tool_request_by_default(monkeypatch):
    monkeypatch.delenv("VMLX_M3_NO_REPEAT_NGRAM", raising=False)
    sched = _scheduler()
    req = _request()

    processors = sched._request_logits_processors(req, [1, 2, 3])

    assert "no_repeat_ngram" in _processor_kinds(processors)
    assert Scheduler._m3_no_repeat_ngram_size(req) == 12


def test_m3_no_repeat_guard_env_override_applies_to_tool_request(monkeypatch):
    monkeypatch.setenv("VMLX_M3_NO_REPEAT_NGRAM", "7")
    sched = _scheduler()
    req = _request(_vmlx_tools_present=True)

    processors = sched._request_logits_processors(req, [1, 2, 3])

    assert "no_repeat_ngram" in _processor_kinds(processors)
    assert Scheduler._m3_no_repeat_ngram_size(req) == 7


def test_m3_no_repeat_guard_env_zero_disables_all(monkeypatch):
    monkeypatch.setenv("VMLX_M3_NO_REPEAT_NGRAM", "0")
    sched = _scheduler()
    req = _request()

    processors = sched._request_logits_processors(req, [1, 2, 3])

    assert processors is None
    assert Scheduler._m3_no_repeat_ngram_size(req) == 0
