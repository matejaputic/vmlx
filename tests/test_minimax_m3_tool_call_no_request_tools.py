# SPDX-License-Identifier: Apache-2.0
"""Regression: MiniMax-M3 native tool calls must be parsed even when the
request carries NO tools, as long as the server was started with
``--enable-auto-tool-choice --tool-call-parser minimax_m3``.

Symptom (reported 2026-07-03): with reasoning enabled (high) and a request
like "Can we think about redis?" (no tools), the model emitted its built-in
``<invoke name="ask">`` clarification tool call wrapped in MiniMax-M3's
namespace separator token (``]<]minimax[>[``). The streaming path gated
tool-call buffering on ``tool_call_active = _stream_tools_available`` which
was False (no request tools), so no buffering/parsing happened and the raw
XML (including the namespace token) leaked to the client as visible content.
The client then reported "Tool not found" because it could not reconcile
the leaked markup.

Root cause: streaming was inconsistent with the non-streaming path
(``_parse_tool_calls_with_parser`` always uses the configured server parser).
Fix: ``tool_call_active`` is True whenever a server tool parser is configured
(``_server_tool_parser_configured``), and MiniMax-M3's ``<invoke`` marker
and ``]<]minimax[>[`` namespace token are registered in
``_TOOL_CALL_MARKERS`` so streaming buffering triggers reliably in both the
content and reasoning channels.
"""

import json

import pytest

from vmlx_engine.api.models import ChatCompletionRequest, Message
from vmlx_engine.engine.base import GenerationOutput
from vmlx_engine.reasoning.minimax_m3_parser import MiniMaxM3ReasoningParser
from vmlx_engine.tool_parsers.minimax_m3_tool_parser import NS_TOKEN

# Model emits reasoning prose, a visible answer, then a native M3 tool call
# (<invoke> wrapped in the namespace separator token) — even though the
# request supplied no tools.
_FULL = (
    " The user is asking about Redis. I should clarify.\n\n"
    " I'd be happy to discuss Redis!" + NS_TOKEN + "\n " + NS_TOKEN
    + '<invoke\n name="ask">' + NS_TOKEN + "<questions>" + NS_TOKEN
    + "<item>" + NS_TOKEN + "<id>topic" + NS_TOKEN + "</id>" + NS_TOKEN
    + "</item>" + NS_TOKEN + "</questions>" + NS_TOKEN
    + "\n </invoke>\n " + NS_TOKEN
)


def _chunked(text: str, n: int = 8):
    """Yield (delta, finished) tuples splitting ``text`` into ~n-token chunks."""
    toks = text.split(" ")
    acc = ""
    for t in toks:
        prev = acc
        acc = (acc + " " + t) if acc else t
        yield (acc[len(prev):] if prev else acc), False
    yield "", True


class _StubEngine:
    tokenizer = None

    def __init__(self):
        self.aborted = []

    async def stream_chat(self, *, messages, **kwargs):
        for delta, finished in _chunked(_FULL):
            yield GenerationOutput(
                text=delta if delta else "",
                new_text=delta if delta else "",
                tokens=[0],
                prompt_tokens=10,
                completion_tokens=1,
                finished=finished,
                finish_reason="stop" if finished else None,
            )

    async def abort_request(self, request_id):
        self.aborted.append(request_id)
        return True


@pytest.mark.asyncio
async def test_m3_tool_call_parsed_when_request_has_no_tools(monkeypatch):
    from vmlx_engine import server

    engine = _StubEngine()
    monkeypatch.setattr(server, "_default_timeout", 5.0)
    monkeypatch.setattr(server, "_model_name", "MiniMax-M3")
    monkeypatch.setattr(server, "_model_path", None)
    monkeypatch.setattr(server, "_reasoning_parser", MiniMaxM3ReasoningParser())
    monkeypatch.setattr(server, "_tool_call_parser", "minimax_m3")
    monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", False)
    monkeypatch.setattr(server, "_enable_auto_tool_choice", True)

    request = ChatCompletionRequest(
        model="MiniMax-M3",
        messages=[Message(role="user", content="Can we think about redis?")],
        stream=True,
        # NO tools in request — the regression condition.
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

    # The tool call must surface as a proper tool_calls delta (NOT raw XML).
    tool_calls = []
    finish_reason = None
    for c in chunks:
        if not c.get("choices"):
            continue
        ch = c["choices"][0]
        if ch.get("delta", {}).get("tool_calls"):
            tool_calls.extend(ch["delta"]["tool_calls"])
        if ch.get("finish_reason"):
            finish_reason = ch["finish_reason"]

    # A parsed tool call with name "ask" must be present.
    named = [
        tc for tc in tool_calls
        if tc.get("function", {}).get("name")
    ]
    assert any(tc["function"]["name"] == "ask" for tc in named), (
        f"expected a parsed 'ask' tool call, got tool_calls={tool_calls}"
    )

    # finish_reason must be "tool_calls".
    assert finish_reason == "tool_calls", (
        f"expected finish_reason='tool_calls', got {finish_reason!r}"
    )

    # No raw MiniMax-M3 markup must leak into content or reasoning deltas.
    content = "".join(
        c["choices"][0]["delta"].get("content") or ""
        for c in chunks
        if c.get("choices") and c["choices"][0].get("delta")
    )
    reasoning = "".join(
        c["choices"][0]["delta"].get("reasoning") or ""
        for c in chunks
        if c.get("choices") and c["choices"][0].get("delta")
    )
    assert NS_TOKEN not in content, (
        f"namespace token leaked into content: {content!r}"
    )
    assert "<invoke" not in content, (
        f"<invoke leaked into content: {content!r}"
    )
    assert NS_TOKEN not in reasoning, (
        f"namespace token leaked into reasoning: {reasoning!r}"
    )


@pytest.mark.asyncio
async def test_m3_markers_registered_for_streaming_detection():
    """The M3 namespace token and <invoke element must be in the marker list
    so streaming buffering triggers in both content and reasoning channels."""
    from vmlx_engine.server import (
        _TOOL_CALL_MARKERS,
        _has_tool_marker_or_partial_suffix,
        _text_ends_with_tool_marker,
    )

    assert NS_TOKEN in _TOOL_CALL_MARKERS
    assert "<invoke" in _TOOL_CALL_MARKERS

    # Content channel (anywhere match): a tail carrying the NS token triggers.
    assert _has_tool_marker_or_partial_suffix("answer" + NS_TOKEN)
    # Reasoning channel (tail-only): the NS token at the growing tail triggers.
    assert _text_ends_with_tool_marker(NS_TOKEN)
    assert _text_ends_with_tool_marker(NS_TOKEN + "<invoke")


def test_server_tool_parser_configured_reflects_cli_state():
    from vmlx_engine import server

    # The helper must report True exactly when a parser is configured and not
    # explicitly disabled — this is what makes streaming parse tool calls even
    # for requests without tools.
    saved = (server._tool_call_parser, server._tool_call_parser_disabled_explicitly)
    try:
        server._tool_call_parser = "minimax_m3"
        server._tool_call_parser_disabled_explicitly = False
        assert server._server_tool_parser_configured() is True

        server._tool_call_parser_disabled_explicitly = True
        assert server._server_tool_parser_configured() is False

        server._tool_call_parser = None
        server._tool_call_parser_disabled_explicitly = False
        assert server._server_tool_parser_configured() is False
    finally:
        server._tool_call_parser, server._tool_call_parser_disabled_explicitly = saved


def test_m3_namespace_token_stripped_from_streaming_deltas():
    """The MiniMax-M3 namespace separator token must never leak to the client as
    visible text in streaming deltas. The tool parser strips it during
    post-stream parsing, but as a safety net (split-across-delta edge cases,
    raw-view clients) it must also be stripped per-delta."""
    from vmlx_engine.api.utils import strip_marker_tokens_delta
    from vmlx_engine.tool_parsers.minimax_m3_tool_parser import NS_TOKEN

    assert strip_marker_tokens_delta(NS_TOKEN) == ""
    assert strip_marker_tokens_delta("answer" + NS_TOKEN + "<invoke>") == "answer<invoke>"
    assert strip_marker_tokens_delta("a" + NS_TOKEN + "b") == "ab"
    # Normal text (including think-tag content) must be preserved.
    assert strip_marker_tokens_delta(" hello world ") == " hello world "
    assert "探讨" in strip_marker_tokens_delta("探讨内容")
