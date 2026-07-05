# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 thinking streaming regressions."""

import json
from types import SimpleNamespace

import pytest

from vmlx_engine.api.models import ChatCompletionRequest, Message
from vmlx_engine.engine.base import GenerationOutput
from vmlx_engine.reasoning.minimax_m3_parser import MiniMaxM3ReasoningParser


def _sse_json_chunks(lines):
    return [
        json.loads(line.removeprefix("data: "))
        for line in lines
        if line.startswith("data: ") and line.strip() != "data: [DONE]"
    ]


def _content_deltas(chunks):
    out = []
    for c in chunks:
        if c.get("choices"):
            delta = c["choices"][0].get("delta") or {}
            if delta.get("content"):
                out.append(delta["content"])
    return out


def _reasoning_deltas(chunks):
    out = []
    for c in chunks:
        if c.get("choices"):
            delta = c["choices"][0].get("delta") or {}
            reasoning = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning:
                out.append(reasoning)
    return out


def _setup_minimax_m3(monkeypatch):
    import vmlx_engine.model_config_registry as registry
    from vmlx_engine import server

    class _Registry:
        def lookup(self, _model_key):
            return SimpleNamespace(
                family_name="minimax_m3",
                model_type="minimax_m3",
                think_in_template=True,
            )

    monkeypatch.setattr(registry, "get_model_config_registry", lambda: _Registry())
    monkeypatch.setattr(server, "_default_timeout", 5.0)
    monkeypatch.setattr(server, "_model_name", "MiniMax-M3")
    monkeypatch.setattr(server, "_model_path", None)
    monkeypatch.setattr(server, "_reasoning_parser", MiniMaxM3ReasoningParser())
    monkeypatch.setattr(server, "_tool_call_parser", None)
    monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", True)
    return server


class _Tokenizer:
    has_thinking = False

    def apply_chat_template(self, msgs, **kw):
        return "user\n<mm:think>"


class _Engine:
    tokenizer = _Tokenizer()

    def __init__(self, streams):
        self.streams = list(streams)
        self.stream_kwargs = []
        self.aborted = []

    async def stream_chat(self, *, messages, **kwargs):
        self.stream_kwargs.append(kwargs)
        stream = self.streams.pop(0)
        text = ""
        for i, item in enumerate(stream):
            if len(item) == 4:
                delta, completion_tokens, finished, finish_reason = item
            else:
                delta, completion_tokens, finished = item
                finish_reason = "stop" if finished else None
            text += delta
            yield GenerationOutput(
                text=text,
                new_text=delta,
                tokens=[i],
                prompt_tokens=5,
                completion_tokens=completion_tokens,
                finished=finished,
                finish_reason=finish_reason,
            )

    async def abort_request(self, request_id):
        self.aborted.append(request_id)
        return True


@pytest.mark.asyncio
async def test_minimax_m3_thinking_streams_visible_content_without_fallback(monkeypatch):
    server = _setup_minimax_m3(monkeypatch)
    engine = _Engine([
        [
            ("Thinking", 1, False, None),
            ("</mm:think>", 2, False, None),
            ("Hello", 3, False, None),
            (" world", 4, True, "stop"),
        ]
    ])
    request = ChatCompletionRequest(
        model="MiniMax-M3",
        messages=[Message(role="user", content="hi")],
        stream=True,
        max_tokens=10,
        enable_thinking=True,
        chat_template_kwargs={"thinking_mode": "enabled"},
    )

    lines = []
    async for line in server.stream_chat_completion(
        engine,
        [m.model_dump(exclude_none=True) for m in request.messages],
        request,
        fastapi_request=None,
        max_tokens=10,
        chat_template_kwargs={"thinking_mode": "enabled"},
    ):
        lines.append(line)

    chunks = _sse_json_chunks(lines)
    assert _reasoning_deltas(chunks) == ["Thinking"]
    assert _content_deltas(chunks) == ["Hello", " world"]
    assert len(engine.stream_kwargs) == 1, "visible first-pass content must not trigger fallback"


@pytest.mark.asyncio
async def test_minimax_m3_fallback_does_not_run_when_budget_exhausted(monkeypatch):
    server = _setup_minimax_m3(monkeypatch)
    engine = _Engine([
        [("Still reasoning", 10, True, "length")],
        [("SHOULD NOT RUN", 1, True, "stop")],
    ])
    request = ChatCompletionRequest(
        model="MiniMax-M3",
        messages=[Message(role="user", content="hi")],
        stream=True,
        max_tokens=10,
        enable_thinking=True,
        chat_template_kwargs={"thinking_mode": "enabled"},
    )

    lines = []
    async for line in server.stream_chat_completion(
        engine,
        [m.model_dump(exclude_none=True) for m in request.messages],
        request,
        fastapi_request=None,
        max_tokens=10,
        chat_template_kwargs={"thinking_mode": "enabled"},
    ):
        lines.append(line)

    assert len(engine.stream_kwargs) == 1
    assert "SHOULD NOT RUN" not in "".join(lines)
    finish_reasons = [
        c["choices"][0].get("finish_reason")
        for c in _sse_json_chunks(lines)
        if c.get("choices") and c["choices"][0].get("finish_reason")
    ]
    assert "length" in finish_reasons


@pytest.mark.asyncio
async def test_minimax_m3_fallback_uses_remaining_budget_and_dedupes_cumulative(monkeypatch):
    server = _setup_minimax_m3(monkeypatch)
    engine = _Engine([
        [("Reasoning only", 3, True, "length")],
        [("Answer", 1, False, None), ("Answer text", 2, True, "stop")],
    ])
    request = ChatCompletionRequest(
        model="MiniMax-M3",
        messages=[Message(role="user", content="hi")],
        stream=True,
        max_tokens=10,
        enable_thinking=True,
        chat_template_kwargs={"thinking_mode": "enabled"},
    )

    lines = []
    async for line in server.stream_chat_completion(
        engine,
        [m.model_dump(exclude_none=True) for m in request.messages],
        request,
        fastapi_request=None,
        max_tokens=10,
        chat_template_kwargs={"thinking_mode": "enabled"},
    ):
        lines.append(line)

    assert len(engine.stream_kwargs) == 2
    assert engine.stream_kwargs[1]["max_tokens"] == 7
    chunks = _sse_json_chunks(lines)
    assert _content_deltas(chunks) == ["Answer", " text"]


@pytest.mark.asyncio
async def test_minimax_m3_tools_do_not_buffer_normal_content_with_function_text(monkeypatch):
    server = _setup_minimax_m3(monkeypatch)
    engine = _Engine([
        [
            ("Thinking", 1, False, None),
            ("</mm:think>", 2, False, None),
            ("Redis internals mention <function pointers> in C.", 8, True, "stop"),
        ]
    ])
    tools = [
        {
            "type": "function",
            "function": {
                "name": "ask",
                "description": "Ask one question",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    request = ChatCompletionRequest(
        model="MiniMax-M3",
        messages=[Message(role="user", content="hi")],
        stream=True,
        max_tokens=20,
        enable_thinking=True,
        chat_template_kwargs={"thinking_mode": "enabled"},
        tools=tools,
    )

    lines = []
    async for line in server.stream_chat_completion(
        engine,
        [m.model_dump(exclude_none=True) for m in request.messages],
        request,
        fastapi_request=None,
        max_tokens=20,
        chat_template_kwargs={"thinking_mode": "enabled"},
        tools=tools,
    ):
        lines.append(line)

    chunks = _sse_json_chunks(lines)
    assert _content_deltas(chunks) == [
        "Redis internals mention <function pointers> in C."
    ]
    assert "tool_calls" not in "".join(lines)


@pytest.mark.asyncio
async def test_minimax_m3_inline_partial_tool_marker_fragment_does_not_stall(monkeypatch):
    server = _setup_minimax_m3(monkeypatch)
    engine = _Engine([
        [
            ("Thinking", 1, False, None),
            ("</mm:think>", 2, False, None),
            ("This prose has an inline fragment <to", 6, False, None),
            ("ol_call but it is not XML at line start.", 12, True, "stop"),
        ]
    ])
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a command",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    request = ChatCompletionRequest(
        model="MiniMax-M3",
        messages=[Message(role="user", content="hi")],
        stream=True,
        max_tokens=20,
        enable_thinking=True,
        chat_template_kwargs={"thinking_mode": "enabled"},
        tools=tools,
    )

    lines = []
    async for line in server.stream_chat_completion(
        engine,
        [m.model_dump(exclude_none=True) for m in request.messages],
        request,
        fastapi_request=None,
        max_tokens=20,
        chat_template_kwargs={"thinking_mode": "enabled"},
        tools=tools,
    ):
        lines.append(line)

    chunks = _sse_json_chunks(lines)
    assert _content_deltas(chunks) == [
        "This prose has an inline fragment <to",
        "ol_call but it is not XML at line start.",
    ]
    assert "tool_calls" not in "".join(lines)
