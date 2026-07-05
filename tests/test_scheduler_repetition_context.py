from types import SimpleNamespace

import mlx.core as mx

from vmlx_engine.scheduler import Scheduler


def test_generated_only_logits_processor_trims_prefill_prompt_context():
    seen = []

    def processor(tokens, logits):
        seen.append(list(tokens))
        return logits

    wrapped = Scheduler._wrap_generated_only_logits_processor(
        processor, skip_prefix_tokens=4
    )

    assert wrapped([10, 11, 12, 13, 14], "logits") == "logits"
    assert wrapped([10, 11, 12, 13, 14, 15], "logits") == "logits"

    # First decode step keeps the final prompt token. Later steps keep that
    # final prompt token plus generated tokens, matching mlx_lm.generate_step.
    assert seen == [[14], [14, 15]]


def test_generated_only_logits_processor_preserves_one_token_when_skip_is_too_large():
    seen = []

    def processor(tokens, logits):
        seen.append(list(tokens))
        return logits

    wrapped = Scheduler._wrap_generated_only_logits_processor(
        processor, skip_prefix_tokens=99
    )

    wrapped([1, 2, 3], "logits")

    assert seen == [[3]]


def test_no_repeat_ngram_processor_masks_token_that_would_repeat_ngram():
    processor = Scheduler._make_no_repeat_ngram_logits_processor(4)
    logits = mx.zeros((1, 128))

    out = processor([10, 11, 12, 99, 10, 11, 12], logits)
    mx.eval(out)

    assert float(out[0, 99].item()) == float("-inf")
    assert float(out[0, 98].item()) == 0.0


def test_minimax_m3_no_repeat_env_parsing(monkeypatch):
    monkeypatch.delenv("VMLX_M3_NO_REPEAT_NGRAM", raising=False)
    assert Scheduler._m3_no_repeat_ngram_size() == 12

    monkeypatch.setenv("VMLX_M3_NO_REPEAT_NGRAM", "0")
    assert Scheduler._m3_no_repeat_ngram_size() == 0

    monkeypatch.setenv("VMLX_M3_NO_REPEAT_NGRAM", "1")
    assert Scheduler._m3_no_repeat_ngram_size() == 1

    monkeypatch.setenv("VMLX_M3_NO_REPEAT_NGRAM", "bad")
    assert Scheduler._m3_no_repeat_ngram_size() == 12


def test_minimax_m3_requests_get_generated_no_repeat_guard(monkeypatch):
    sched = object.__new__(Scheduler)
    sched._long_repetition_context = False
    sched._uses_m3_msa_cache = True
    monkeypatch.setenv("VMLX_M3_NO_REPEAT_NGRAM", "7")
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(repetition_penalty=1.0)
    )

    processors = Scheduler._request_logits_processors(sched, request, [1, 2, 3, 4])

    assert processors is not None
    assert any(
        getattr(processor, "_vmlx_kind", None) == "no_repeat_ngram"
        and getattr(processor, "_vmlx_ngram_size", None) == 7
        for processor in processors
    )


def test_minimax_m3_no_repeat_guard_can_be_disabled(monkeypatch):
    sched = object.__new__(Scheduler)
    sched._long_repetition_context = False
    sched._uses_m3_msa_cache = True
    monkeypatch.setenv("VMLX_M3_NO_REPEAT_NGRAM", "0")
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(repetition_penalty=1.0)
    )

    assert Scheduler._request_logits_processors(sched, request, [1, 2, 3, 4]) is None
