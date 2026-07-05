# SPDX-License-Identifier: Apache-2.0
"""Regression: MiniMax-M3 tool parser must robustly recover the model's
intended argument structure from XML the model emits with common structural
mistakes.

Observed in production (pi session 2026-07-03 run-08, MiniMax-M3-Medium
JANG_2L): the model emits Anthropic-style ``<invoke>`` XML but frequently

  * forgets to close an outer ``<item>`` (the question) while the inner
    ``<item>``/``</item>`` pairs for array elements are present, and
  * uses a wrong array-element tag name (``<option>`` instead of ``<item>``)
    for some elements.

The strict parser bailed on the missing close tag (``_next_tag`` returned
``None``), which made ``_children`` return nothing and the whole value
collapsed to a raw XML *string* passed as the argument. That string failed
client-side JSON-schema validation, the model received a confusing error
showing JSON it did not recognize as its own output, and it looped retrying
different (also-malformed) shapes.

These tests pin the recovery: the parser must reconstruct the intended
nested list/object structure from the model's recoverable mistakes, while
leaving already-correct XML parsing unchanged.
"""

import json

from vmlx_engine.tool_parsers.minimax_m3_tool_parser import MiniMaxM3ToolParser


def _args(parser: MiniMaxM3ToolParser, xml: str) -> dict:
    out = parser.extract_tool_calls(xml)
    assert out.tools_called, f"expected a tool call, got content={out.content!r}"
    assert len(out.tool_calls) == 1
    return json.loads(out.tool_calls[0]["arguments"])


def test_recovers_missing_close_item_tag():
    """The model forgot ``</item>`` for the question object. Without recovery
    the whole ``questions`` value became a raw XML string."""
    p = MiniMaxM3ToolParser(None)
    xml = (
        '<invoke name="ask">\n'
        "<questions><item><id>Q1</id><label>Execution model</label>"
        "<prompt>What is the core execution model decision?</prompt>"
        "<options>"
        "<item><value>event loop</value><label>Event loop</label></item>"
        "<item><value>thread pool</value><label>Thread pool</label></item>"
        "</options>"
        "<allowOther>true</allowOther>"
        # NOTE: no closing </item> for the question — model mistake
        "</questions>\n"
        "</invoke>"
    )
    args = _args(p, xml)
    assert isinstance(args["questions"], list)
    q = args["questions"][0]
    assert q["id"] == "Q1"
    assert q["label"] == "Execution model"
    assert q["allowOther"] is True
    assert isinstance(q["options"], list)
    assert q["options"][0]["value"] == "event loop"
    assert q["options"][1]["value"] == "thread pool"


def test_recovers_wrong_array_element_tag_name():
    """The model used ``<option>`` for one array element instead of ``<item>``.
    With 2+ ``<item>`` siblings present, array intent is unambiguous; the
    stray tag must be treated as an array element, not collapse the array to
    an object (which would drop most elements via last-wins)."""
    p = MiniMaxM3ToolParser(None)
    xml = (
        '<invoke name="ask">\n'
        "<questions><item><id>Q1</id>"
        "<options>"
        "<item><value>a</value></item>"
        "<item><value>b</value></item>"
        "<option><value>c</value></option>"
        "<item><value>d</value></item>"
        "</options>"
        "</item></questions>\n"
        "</invoke>"
    )
    args = _args(p, xml)
    opts = args["questions"][0]["options"]
    assert [o["value"] for o in opts] == ["a", "b", "c", "d"], opts


def test_correct_nested_structure_unchanged():
    """Already-correct nested XML must parse exactly as before (regression
    guard for the recovery logic)."""
    p = MiniMaxM3ToolParser(None)
    xml = (
        '<invoke name="ask">\n'
        "<questions><item><id>Q1</id><label>Execution model</label>"
        "<prompt>What is the core execution model?</prompt>"
        "<options>"
        "<item><value>event loop</value><label>Event loop</label></item>"
        "<item><value>thread pool</value><label>Thread pool</label></item>"
        "</options>"
        "<allowOther>true</allowOther>"
        "</item></questions>\n"
        "</invoke>"
    )
    args = _args(p, xml)
    q = args["questions"][0]
    assert q["id"] == "Q1"
    assert q["prompt"] == "What is the core execution model?"
    assert q["allowOther"] is True
    assert [o["value"] for o in q["options"]] == ["event loop", "thread pool"]


def test_scalar_array_of_items_unchanged():
    """A simple ``<items><item>a</item><item>b</item></items>`` array of
    scalars must still parse to a list of strings."""
    p = MiniMaxM3ToolParser(None)
    xml = (
        '<invoke name="pick">\n'
        "<choices><item>red</item><item>blue</item></choices>\n"
        "</invoke>"
    )
    args = _args(p, xml)
    assert args["choices"] == ["red", "blue"]


def test_object_with_item_field_not_misparsed_as_array():
    """A single ``<item>`` child mixed with other tags is ambiguous; the
    conservative path treats it as an object (field named ``item``), NOT a
    one-element array. This preserves valid object input that happens to have
    a field literally named ``item``."""
    p = MiniMaxM3ToolParser(None)
    xml = (
        '<invoke name="order">\n'
        "<line><item>apple</item><quantity>3</quantity></line>\n"
        "</invoke>"
    )
    args = _args(p, xml)
    # Conservative: object with an "item" field — not a list. This documents
    # the boundary: a single <item> sibling does NOT imply array intent.
    # ("3" coerces to int 3 via the parser's scalar coercion.)
    assert args["line"] == {"item": "apple", "quantity": 3}
