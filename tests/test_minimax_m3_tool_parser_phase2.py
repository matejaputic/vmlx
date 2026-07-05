# SPDX-License-Identifier: Apache-2.0
import json
import logging

from vmlx_engine.tool_parsers.minimax_m3_tool_parser import MiniMaxM3ToolParser


ASK_SCHEMA = {
    "type": "object",
    "required": ["questions"],
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "label", "prompt", "options"],
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string"},
                    "prompt": {"type": "string"},
                    "allowOther": {"type": "boolean"},
                    "options": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["value", "label"],
                            "properties": {
                                "value": {"type": "string"},
                                "label": {"type": "string"},
                                "description": {"type": "string"},
                            },
                        },
                    },
                },
            },
        }
    },
}


def _request(*tools):
    return {
        "request_id": "chatcmpl-test123",
        "route": "/v1/chat/completions",
        "tools": [
            {"type": "function", "function": {"name": name, "parameters": schema}}
            for name, schema in tools
        ],
    }


def _args(xml: str, request: dict | None = None) -> dict:
    out = MiniMaxM3ToolParser(None).extract_tool_calls(xml, request=request)
    assert out.tools_called
    return json.loads(out.tool_calls[0]["arguments"])


def test_schema_aware_ask_nested_arrays_parse_valid_json():
    xml = (
        '<tool_call><invoke name="ask">'
        '<questions><item><id>Q1</id><label>Choice</label><prompt>Pick one</prompt>'
        '<options>'
        '<item><value>a</value><label>A</label></item>'
        '<item><value>b</value><label>B</label></item>'
        '</options><allowOther>true</allowOther></item></questions>'
        '</invoke></tool_call>'
    )
    args = _args(xml, _request(("ask", ASK_SCHEMA)))
    assert isinstance(args["questions"], list)
    assert args["questions"][0]["allowOther"] is True
    assert [o["value"] for o in args["questions"][0]["options"]] == ["a", "b"]


def test_schema_aware_singleton_questions_object_coerces_to_array():
    xml = (
        '<invoke name="ask">'
        '<questions><id>Q1</id><label>Choice</label><prompt>Pick one</prompt>'
        '<options><item><value>a</value><label>A</label></item></options>'
        '</questions></invoke>'
    )
    args = _args(xml, _request(("ask", ASK_SCHEMA)))
    assert isinstance(args["questions"], list)
    assert args["questions"][0]["id"] == "Q1"
    assert args["questions"][0]["options"][0]["label"] == "A"


def test_schema_aware_questions_item_wrapper_plus_siblings_coerces_to_array_item():
    xml = (
        '<invoke name="ask">'
        '<questions><item><id>Q1</id><label>Choice</label><prompt>Pick one</prompt></item>'
        '<options><item><value>a</value><label>A</label></item></options>'
        '<allowOther>true</allowOther></questions>'
        '</invoke>'
    )
    args = _args(xml, _request(("ask", ASK_SCHEMA)))
    q = args["questions"][0]
    assert q["id"] == "Q1"
    assert q["allowOther"] is True
    assert q["options"][0]["value"] == "a"


def test_schema_string_preserves_xml_looking_write_content():
    schema = {
        "type": "object",
        "required": ["path", "content"],
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
    }
    content = 'if x:\n    print("<tag>not an arg</tag>")\n<html>ok</html>'
    xml = f'<invoke name="write"><path>/tmp/x.py</path><content>{content}</content></invoke>'
    args = _args(xml, _request(("write", schema)))
    assert args["content"] == content


def test_parser_observability_logs_request_id_tool_names_and_args_debug(monkeypatch, caplog):
    monkeypatch.setenv("VMLINUX_DEBUG_M3_TOOL_PARSER", "1")
    caplog.set_level(logging.INFO)
    xml = '<invoke name="ask"><questions><id>Q1</id></questions></invoke>'
    _args(xml, _request(("ask", ASK_SCHEMA)))
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "request_id=chatcmpl-test123" in text
    assert "parser=minimax_m3" in text
    assert "tools=['ask']" in text
    assert "candidate=0" in text
    assert '"questions"' in text


def test_missing_question_label_is_synthesized_for_client_rendering_and_logged(caplog):
    caplog.set_level(logging.INFO)
    xml = (
        '<invoke name="ask"><questions><item><id>redis-arch</id>'
        '<prompt>Which aspect of Redis architecture?</prompt>'
        '<options><item><value>a</value><label>A</label></item></options>'
        '</item></questions></invoke>'
    )
    args = _args(xml, _request(("ask", ASK_SCHEMA)))
    assert args["questions"][0]["label"] == "Which aspect of Redis architecture"
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "warning_summaries=" in text
    assert "synthesized missing required label" in text
