# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 tool call parser for vmlx-engine.

M3's chat template emits Anthropic-style XML where the PARAMETER NAME IS THE TAG
(not a ``name=`` attribute), wrapped in ``<tool_call>...</tool_call>``, with a
literal namespace separator token (``]<]minimax[>[``) prefixed before every
element. Reasoning is emitted in ``<mm:think>...</mm:think>``.

This parser is schema-aware when request tool schemas are available: declared
arrays are always returned as lists, declared strings preserve XML-looking inner
text as opaque text, and common MiniMax-M3 singleton/wrapper mistakes are
repaired with debug-observable warnings.
"""

import json
import logging
import os
import re
from collections.abc import Sequence
from typing import Any

from .abstract_tool_parser import (
    ExtractedToolCallInformation,
    ToolParser,
    ToolParserManager,
    generate_tool_id,
)

logger = logging.getLogger(__name__)

# Namespace separator token the M3 template prefixes before every element.
NS_TOKEN = "]<]minimax[>["

_TOOLCALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
# Lenient: <tool_call> opened but truncated before </tool_call> (hit max_tokens).
_TOOLCALL_OPEN_RE = re.compile(r"<tool_call>(.*?)(?=</tool_call>|$)", re.DOTALL)
_INVOKE_RE = re.compile(
    r"""<invoke\s+name=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))\s*>(.*?)</invoke>""",
    re.DOTALL,
)
_MM_THINK_RE = re.compile(r"<mm:think>.*?</mm:think>", re.DOTALL)
_OPEN_TAG_RE = re.compile(r"<([A-Za-z_][\w\-.:]*)\s*>")


def _debug_enabled() -> bool:
    return os.environ.get("VMLINUX_DEBUG_M3_TOOL_PARSER", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
        "debug",
    }


def _truncate(value: Any, limit: int = 800) -> str:
    """Format debug values without truncating when M3 parser debug is enabled.

    These logs are opt-in via ``VMLINUX_DEBUG_M3_TOOL_PARSER`` and are used to
    diagnose streaming stalls caused by exact marker sequences.  Truncating the
    tail hides the bytes needed for RCA, so preserve the full string.
    ``limit`` is kept for call-site compatibility but intentionally ignored.
    """
    text = value if isinstance(value, str) else repr(value)
    return text.replace("\n", "\\n")


def _schema_type(schema: Any) -> str | None:
    if not isinstance(schema, dict):
        return None
    typ = schema.get("type")
    if isinstance(typ, list):
        for t in ("object", "array", "string", "integer", "number", "boolean"):
            if t in typ:
                return t
        return typ[0] if typ else None
    if isinstance(typ, str):
        return typ
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    return None


def _coerce(value: str) -> Any:
    value = value.strip()
    if value == "":
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return value


def _coerce_typed(value: str, schema: dict[str, Any] | None, warnings: list[str], path: str) -> Any:
    typ = _schema_type(schema)
    raw = value.strip()
    if typ == "string":
        if "<" in raw and ">" in raw:
            warnings.append(f"{path}: schema says string; preserved XML-looking body as opaque text")
        return raw
    if typ == "boolean":
        lowered = raw.lower()
        if lowered in {"true", "1", "yes", "y", "on"}:
            if lowered != raw:
                warnings.append(f"{path}: coerced scalar to boolean")
            return True
        if lowered in {"false", "0", "no", "n", "off"}:
            if lowered != raw:
                warnings.append(f"{path}: coerced scalar to boolean")
            return False
        parsed = _coerce(raw)
        return bool(parsed) if not isinstance(parsed, str) else parsed
    if typ == "integer":
        try:
            out = int(raw)
            warnings.append(f"{path}: coerced scalar to integer")
            return out
        except Exception:
            return _coerce(raw)
    if typ == "number":
        try:
            out = float(raw)
            warnings.append(f"{path}: coerced scalar to number")
            return out
        except Exception:
            return _coerce(raw)
    return _coerce(raw)


def _next_tag(s: str, pos: int):
    """Return (tag, inner, end) for the next top-level ``<tag>...</tag>`` at/after
    ``pos``, with correct nesting of same-named tags.

    Recovery: when the matching close tag is missing, implicitly close at EOF so
    the recoverable inner structure can still be parsed.
    """
    m = _OPEN_TAG_RE.search(s, pos)
    if not m:
        return None
    tag = m.group(1)
    open_tag = "<" + tag + ">"
    close_tag = "</" + tag + ">"
    depth = 1
    scan = m.end()
    while True:
        nxt_open = s.find(open_tag, scan)
        nxt_close = s.find(close_tag, scan)
        if nxt_close == -1:
            return (tag, s[m.end():], len(s))
        if nxt_open != -1 and nxt_open < nxt_close:
            depth += 1
            scan = nxt_open + len(open_tag)
        else:
            depth -= 1
            scan = nxt_close + len(close_tag)
            if depth == 0:
                return (tag, s[m.end():nxt_close], scan)


def _children(s: str):
    """Yield all top-level (tag, inner) pairs in ``s``."""
    pos = 0
    out = []
    while True:
        nxt = _next_tag(s, pos)
        if nxt is None:
            break
        tag, inner, end = nxt
        out.append((tag, inner))
        pos = end
    return out


def _parse_value(inner: str) -> Any:
    kids = _children(inner)
    if not kids:
        return _coerce(inner)
    item_count = sum(1 for tag, _ in kids if tag == "item")
    if item_count >= 2:
        return [_parse_value(ci) for _, ci in kids]
    if item_count == 1 and all(tag == "item" for tag, _ in kids):
        return [_parse_value(kids[0][1])]
    obj: dict[str, Any] = {}
    for tag, ci in kids:
        obj[tag] = _parse_value(ci)
    return obj


def _parse_expected(inner: str, schema: dict[str, Any] | None, warnings: list[str], path: str) -> Any:
    typ = _schema_type(schema)
    if typ == "object":
        return _parse_expected_object(inner, schema or {}, warnings, path)
    if typ == "array":
        return _parse_expected_array(inner, schema or {}, warnings, path)
    return _coerce_typed(inner, schema, warnings, path)


def _parse_expected_object(inner: str, schema: dict[str, Any], warnings: list[str], path: str) -> dict[str, Any] | Any:
    kids = _children(inner)
    if not kids:
        return _coerce_typed(inner, schema, warnings, path)
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    obj: dict[str, Any] = {}
    seen: set[str] = set()
    for tag, ci in kids:
        prop_schema = props.get(tag) if isinstance(props, dict) else None
        if tag in seen and _schema_type(prop_schema) != "array":
            warnings.append(f"{path}.{tag}: repeated sibling for non-array property; using last value")
        seen.add(tag)
        if _schema_type(prop_schema) == "array" and tag in obj:
            # Repeated <foo> when schema says foo is array: append parsed singleton(s).
            warnings.append(f"{path}.{tag}: repeated sibling tags resolved as schema array")
            next_val = _parse_expected_array(ci, prop_schema or {}, warnings, f"{path}.{tag}")
            obj[tag].extend(next_val if isinstance(next_val, list) else [next_val])
        elif prop_schema is not None:
            obj[tag] = _parse_expected(ci, prop_schema, warnings, f"{path}.{tag}")
        else:
            obj[tag] = _parse_value(ci)
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    if (
        "label" in required
        and "label" not in obj
        and isinstance(props.get("label"), dict)
        and _schema_type(props.get("label")) == "string"
    ):
        label_source = obj.get("prompt") if isinstance(obj.get("prompt"), str) else obj.get("id")
        if isinstance(label_source, str) and label_source.strip():
            synthesized = re.split(r"[\r\n.?!]", label_source.strip(), maxsplit=1)[0].strip()
            obj["label"] = synthesized[:48] or label_source.strip()[:48]
            warnings.append(f"{path}.label: synthesized missing required label from {'prompt' if isinstance(obj.get('prompt'), str) else 'id'}")
    for key in required:
        if isinstance(key, str) and key not in obj:
            warnings.append(f"{path}: required field missing: {key}")
    return obj


def _parse_expected_array(inner: str, schema: dict[str, Any], warnings: list[str], path: str) -> list[Any]:
    item_schema = schema.get("items") if isinstance(schema.get("items"), dict) else None
    kids = _children(inner)
    if not kids:
        warnings.append(f"{path}: scalar coerced to one-element array")
        return [_parse_expected(inner, item_schema, warnings, f"{path}[0]")]

    item_kids = [(tag, ci) for tag, ci in kids if tag == "item"]
    non_item_kids = [(tag, ci) for tag, ci in kids if tag != "item"]
    if item_kids and not non_item_kids:
        if len(item_kids) == 1:
            warnings.append(f"{path}: singleton <item> wrapper unwrapped as one-element array")
        return [
            _parse_expected(ci, item_schema, warnings, f"{path}[{i}]")
            for i, (_, ci) in enumerate(item_kids)
        ]

    if item_kids and non_item_kids and _schema_type(item_schema) == "object":
        # Common bad shape for an array of objects:
        # <questions><item>object-fields</item><options>...</options></questions>
        warnings.append(f"{path}: mixed <item> wrapper and sibling fields coerced to one object array item")
        merged: dict[str, Any] = {}
        first_item = _parse_expected_object(item_kids[0][1], item_schema or {}, warnings, f"{path}[0]")
        if isinstance(first_item, dict):
            merged.update(first_item)
        props = item_schema.get("properties") if isinstance(item_schema, dict) and isinstance(item_schema.get("properties"), dict) else {}
        for tag, ci in non_item_kids:
            prop_schema = props.get(tag) if isinstance(props, dict) else None
            merged[tag] = _parse_expected(ci, prop_schema, warnings, f"{path}[0].{tag}") if prop_schema is not None else _parse_value(ci)
        return [merged]

    if _schema_type(item_schema) == "object":
        warnings.append(f"{path}: singleton object coerced to one-element array")
        return [_parse_expected_object(inner, item_schema or {}, warnings, f"{path}[0]")]

    warnings.append(f"{path}: non-<item> children coerced to array elements according to schema")
    return [
        _parse_expected(ci, item_schema, warnings, f"{path}[{i}]")
        for i, (_, ci) in enumerate(kids)
    ]


def _args_from_invoke(body: str, schema: dict[str, Any] | None = None, warnings: list[str] | None = None) -> dict[str, Any]:
    warnings = warnings if warnings is not None else []
    params_schema = schema if isinstance(schema, dict) else None
    if _schema_type(params_schema) == "object":
        parsed = _parse_expected_object(body, params_schema or {}, warnings, "arguments")
        return parsed if isinstance(parsed, dict) else {}
    args: dict[str, Any] = {}
    for tag, inner in _children(body):
        args[tag] = _parse_value(inner)
    return args


def _schema_by_tool_name(request: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(request, dict):
        return out
    for tool in request.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name") if isinstance(fn, dict) else None
        params = fn.get("parameters") if isinstance(fn, dict) else None
        if isinstance(name, str) and isinstance(params, dict):
            out[name] = params
    return out


@ToolParserManager.register_module(["minimax_m3"])
class MiniMaxM3ToolParser(ToolParser):
    """Tool call parser for MiniMax-M3 (tag-named-parameter XML)."""

    SUPPORTS_NATIVE_TOOL_FORMAT = True

    def _strip_noise(self, text: str) -> str:
        text = text.replace(NS_TOKEN, "")
        text = _MM_THINK_RE.sub("", text)
        return text

    def _invokes_to_calls(self, search_space: str, request: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        schemas = _schema_by_tool_name(request)
        request_id = request.get("request_id") if isinstance(request, dict) else None
        route = request.get("route") if isinstance(request, dict) else None
        debug = _debug_enabled()
        for idx, m in enumerate(_INVOKE_RE.finditer(search_space)):
            name = (m.group(1) or m.group(2) or m.group(3) or "").strip()
            raw_body = m.group(4)
            if not name:
                logger.info("MiniMax-M3 tool parser: request_id=%s route=%s candidate=%s empty tool name skipped", request_id or "<unknown>", route or "<unknown>", idx)
                continue
            warnings: list[str] = []
            schema = schemas.get(name)
            args = _args_from_invoke(raw_body, schema=schema, warnings=warnings)
            if debug:
                logger.info(
                    "MiniMax-M3 tool parser debug: request_id=%s route=%s parser=minimax_m3 candidate=%s name=%s raw=%s args=%s warnings=%s",
                    request_id or "<unknown>", route or "<unknown>", idx, name, _truncate(raw_body), _truncate(json.dumps(args, ensure_ascii=False)), warnings,
                )
            else:
                logger.info(
                    "MiniMax-M3 tool parser: request_id=%s route=%s parser=minimax_m3 candidate=%s name=%s args_keys=%s warnings=%s warning_summaries=%s",
                    request_id or "<unknown>", route or "<unknown>", idx, name, sorted(args.keys()) if isinstance(args, dict) else type(args).__name__, len(warnings), warnings[:5],
                )
            calls.append(
                {
                    "id": generate_tool_id(),
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                }
            )
        return calls

    def extract_tool_calls(
        self, model_output: str, request: dict[str, Any] | None = None
    ) -> ExtractedToolCallInformation:
        cleaned = self._strip_noise(model_output)
        request_id = request.get("request_id") if isinstance(request, dict) else None
        route = request.get("route") if isinstance(request, dict) else None
        tools = sorted(_schema_by_tool_name(request).keys())
        marker_positions = [m.start() for m in re.finditer(r"<tool_call>|<invoke", cleaned)]
        logger.info(
            "MiniMax-M3 tool parser: request_id=%s route=%s parser=minimax_m3 raw_len=%s tools=%s markers=%s",
            request_id or "<unknown>", route or "<unknown>", len(model_output or ""), tools, marker_positions[:10],
        )
        if _debug_enabled():
            logger.info(
                "MiniMax-M3 tool parser debug: request_id=%s route=%s raw_snippet=%s",
                request_id or "<unknown>", route or "<unknown>", _truncate(cleaned),
            )

        if "<invoke" not in cleaned:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=cleaned
            )

        blocks = _TOOLCALL_RE.findall(cleaned)
        if blocks:
            search_space = "\n".join(blocks)
        else:
            open_blocks = _TOOLCALL_OPEN_RE.findall(cleaned)
            search_space = "\n".join(open_blocks) if open_blocks else cleaned

        tool_calls = self._invokes_to_calls(search_space, request=request)
        if not tool_calls:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=cleaned
            )

        if blocks:
            content = _TOOLCALL_RE.sub("", cleaned).strip()
        else:
            content = re.sub(r"<tool_call>.*$", "", cleaned, flags=re.DOTALL).strip()
            content = _INVOKE_RE.sub("", content).strip()
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=tool_calls,
            content=content or None,
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int] | None = None,
        current_token_ids: Sequence[int] | None = None,
        delta_token_ids: Sequence[int] | None = None,
        request: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        cleaned_current = self._strip_noise(current_text)
        if "<tool_call>" in cleaned_current or "<invoke" in cleaned_current:
            return None
        if not delta_text:
            return None
        return {"content": delta_text}
