# SPDX-License-Identifier: Apache-2.0
"""Regression: MiniMax-M3 streaming must end with a finish_reason chunk.

When a reasoning parser is active (e.g. minimax_m3) and the model terminates
by emitting a stop/EOS token, the terminating engine chunk decodes to empty
``delta_text`` (stop tokens produce no visible text).  The streaming
completion loop must still emit a terminal chunk carrying
``finish_reason`` — otherwise strict OpenAI clients see a stream that ends
without ``finish_reason`` (the exact symptom reported against MiniMax-M3
after the no-repeat-ngram guard made the model terminate cleanly on a stop
token instead of running to ``max_tokens``).

The pre-existing ``else: continue`` branch in ``stream_chat_completion``
swallowed that finish chunk whenever a reasoning parser was configured,
because ``content_was_emitted`` was already True so none of the post-stream
fallback finish chunks fired either.

This test pins the contract: a content stream followed by an empty-delta
finish chunk must produce a chunk with non-null ``finish_reason`` matching
the engine's ``output.finish_reason``.
"""

import json

import pytest

from vmlx_engine.api.models import ChatCompletionRequest, Message
from vmlx_engine.engine.base import GenerationOutput
from vmlx_engine.reasoning.minimax_m3_parser import MiniMaxM3ReasoningParser


@pytest.mark.asyncio
async def test_reasoning_parser_stream_emits_finish_reason_on_empty_stop_delta(
    monkeypatch,
):
    from types import SimpleNamespace

    from vmlx_engine import server

    # Content deltas, then a terminating chunk with empty delta_text (the
    # stop/EOS token case) and finish_reason="stop".
    deltas = ["Hello", " world", ""]
    finish_reasons = [None, None, "stop"]

    class _Engine:
        tokenizer = SimpleNamespace(
            has_thinking=False,
            # apply_chat_template used by _template_completes_thinking /
            # _template_always_thinks precheck; return plain text with no
            # thinking markers so think_in_template resolves to False.
            apply_chat_template=lambda msgs, **kw: "user\n",
        )

        def __init__(self):
            self.aborted = []

        async def stream_chat(self, *, messages, **kwargs):
            text = ""
            for i, d in enumerate(deltas):
                text += d
                yield GenerationOutput(
                    text=text,
                    new_text=d,
                    tokens=[i],
                    prompt_tokens=5,
                    completion_tokens=i + 1,
                    finished=(i == len(deltas) - 1),
                    finish_reason=finish_reasons[i],
                )

        async def abort_request(self, request_id):
            self.aborted.append(request_id)
            return True

    engine = _Engine()
    monkeypatch.setattr(server, "_default_timeout", 5.0)
    monkeypatch.setattr(server, "_model_name", "MiniMax-M3")
    monkeypatch.setattr(server, "_model_path", None)
    # A reasoning parser MUST be active so request_parser is truthy and the
    # buggy `else` branch (parser active + empty delta_text) is exercised.
    monkeypatch.setattr(server, "_reasoning_parser", MiniMaxM3ReasoningParser())
    monkeypatch.setattr(server, "_tool_call_parser", None)
    monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", True)

    request = ChatCompletionRequest(
        model="MiniMax-M3",
        messages=[Message(role="user", content="hi")],
        stream=True,
    )

    lines = []
    async for line in server.stream_chat_completion(
        engine,
        [m.model_dump(exclude_none=True) for m in request.messages],
        request,
        fastapi_request=None,
    ):
        lines.append(line)

    chunks = [
        json.loads(line.removeprefix("data: "))
        for line in lines
        if line.startswith("data: ") and line.strip() != "data: [DONE]"
    ]

    # Visible content was emitted.
    content_chunks = [
        c
        for c in chunks
        if c.get("choices") and c["choices"][0].get("delta", {}).get("content")
    ]
    assert content_chunks, "content deltas must be emitted"

    # At least one chunk must carry a non-null finish_reason.
    finish_reasons_seen = [
        c["choices"][0].get("finish_reason")
        for c in chunks
        if c.get("choices") and c["choices"][0].get("finish_reason")
    ]
    assert finish_reasons_seen == ["stop"], (
        f"stream must end with finish_reason='stop', got {finish_reasons_seen}; "
        f"chunks={chunks}"
    )