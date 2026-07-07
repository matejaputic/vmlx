# SPDX-License-Identifier: Apache-2.0
"""Regression tests for streaming tool-call placeholder emission."""

import json
from types import SimpleNamespace

import pytest

import vmlx_engine.server as server
from vmlx_engine.api.models import ChatCompletionRequest, FunctionCall, Message, ToolCall
from vmlx_engine.engine.base import GenerationOutput


_TOOL = {
    "type": "function",
    "function": {
        "name": "write",
        "description": "Write a file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
}


def _json_chunks(lines):
    chunks = []
    for line in lines:
        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            chunks.append(json.loads(line.removeprefix("data: ")))
    return chunks


def _tool_call_deltas(chunks):
    return [
        tc
        for chunk in chunks
        for choice in chunk.get("choices", [])
        for tc in (choice.get("delta") or {}).get("tool_calls") or []
    ]


@pytest.fixture(autouse=True)
def _stream_tool_test_globals(monkeypatch):
    monkeypatch.setattr(server, "_default_timeout", 5.0)
    monkeypatch.setattr(server, "_model_name", "minimax-m3-test")
    monkeypatch.setattr(server, "_model_path", None)
    monkeypatch.setattr(server, "_reasoning_parser", None)
    monkeypatch.setattr(server, "_tool_call_parser", "minimax_m3")
    monkeypatch.setattr(server, "_tool_call_parser_disabled_explicitly", False)


class _Engine:
    tokenizer = SimpleNamespace(has_thinking=False)

    def __init__(self, text: str):
        self.text = text

    async def stream_chat(self, *, messages, **kwargs):
        yield GenerationOutput(
            text=self.text,
            new_text=self.text,
            prompt_tokens=4,
            completion_tokens=8,
            finished=True,
            finish_reason="stop",
        )


async def _collect_stream(text: str):
    request = ChatCompletionRequest(
        model="minimax-m3-test",
        messages=[Message(role="user", content="please write a file")],
        stream=True,
        tools=[_TOOL],
    )
    lines = []
    async for line in server.stream_chat_completion(
        _Engine(text),
        [m.model_dump(exclude_none=True) for m in request.messages],
        request,
        fastapi_request=None,
        tools=[_TOOL],
    ):
        lines.append(line)
    return _json_chunks(lines)


@pytest.mark.asyncio
async def test_real_minimax_m3_tool_call_streams_no_empty_placeholder():
    chunks = await _collect_stream(
        '<tool_call>\n<invoke name="write">\n'
        '<path>./haiku.txt</path>\n<content>Hello</content>\n'
        '</invoke>\n</tool_call>'
    )

    tool_calls = _tool_call_deltas(chunks)
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "write"
    assert tool_calls[0]["function"]["arguments"]
    assert all((tc.get("function") or {}).get("name") for tc in tool_calls)
    assert [
        choice.get("finish_reason")
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason")
    ] == ["tool_calls"]


@pytest.mark.asyncio
async def test_normal_final_answer_with_tools_streams_no_tool_calls():
    chunks = await _collect_stream("Haiku written to `./haiku.txt`.")

    assert _tool_call_deltas(chunks) == []
    assert [
        choice.get("finish_reason")
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason")
    ] == ["stop"]


@pytest.mark.asyncio
async def test_empty_name_parsed_tool_call_is_filtered(monkeypatch):
    def fake_parse(_text, _request):
        return "visible fallback", [
            ToolCall(
                id="call_empty",
                type="function",
                function=FunctionCall(name="", arguments="{}"),
            )
        ]

    monkeypatch.setattr(server, "_parse_tool_calls_with_parser", fake_parse)

    chunks = await _collect_stream("<tool_call></tool_call>")

    assert _tool_call_deltas(chunks) == []
    assert [
        choice.get("delta", {}).get("content")
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("delta", {}).get("content")
    ] == ["visible fallback"]


def test_stream_chat_completion_source_has_no_empty_tool_call_placeholder():
    import inspect

    source = inspect.getsource(server.stream_chat_completion)
    assert '"function": {"name": "", "arguments": ""}' not in source
    assert "_stream_tool_call_start_id" not in source
