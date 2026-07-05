# SPDX-License-Identifier: Apache-2.0

from vmlx_engine.server import _streaming_tool_start_name


def test_streaming_tool_start_name_minimax_invoke():
    text = '<tool_call>\n<invoke name="write"><path>./x</path>'
    assert _streaming_tool_start_name(text) == "write"


def test_streaming_tool_start_name_waits_until_name_visible():
    assert _streaming_tool_start_name('<tool_call>\n<invoke na') is None
    assert _streaming_tool_start_name('<tool_call>\n<invoke name="') is None
    assert _streaming_tool_start_name('<tool_call>\n<invoke name="writ') is None


def test_streaming_tool_start_name_strips_minimax_namespace_token():
    text = ']<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name="ask">'
    assert _streaming_tool_start_name(text) == "ask"
