"""Schema normalization, Mem2ActBench dataset loader, and deterministic value coercion."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any, Mapping

from core.models import Tool

_TYPE_MAP = {
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "str": "string",
    "string": "string",
    "bool": "boolean",
    "boolean": "boolean",
    "dict": "object",
    "object": "object",
    "list": "array",
    "array": "array",
    "null": "null",
    "none": "null",
}

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "hundred": 100,
    "a week": 7, "upcoming week": 7, "next week": 7, "one week": 7,
    "two weeks": 14, "fortnight": 14, "a month": 30,
}


def _clean_schema_node(node: Any) -> Any:
    """Recursively normalize Mem2ActBench schema nodes to valid JSON Schema Draft 2020-12."""
    if not isinstance(node, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in node.items():
        if v is None:
            continue
        if k == "type":
            if isinstance(v, str):
                mapped = _TYPE_MAP.get(v.strip().lower())
                if mapped:
                    out["type"] = mapped
            elif isinstance(v, list):
                mapped_list = [_TYPE_MAP.get(str(x).strip().lower(), str(x)) for x in v if x is not None]
                mapped_list = [x for x in mapped_list if x in _TYPE_MAP.values()]
                if mapped_list:
                    out["type"] = mapped_list
        elif k == "properties" and isinstance(v, Mapping):
            out["properties"] = {str(pk): _clean_schema_node(pv) for pk, pv in v.items()}
        elif k == "items":
            if isinstance(v, Mapping):
                out["items"] = _clean_schema_node(v)
            elif isinstance(v, list):
                out["items"] = [_clean_schema_node(x) for x in v]
        elif k == "required":
            if isinstance(v, list):
                out["required"] = [str(x) for x in v if isinstance(x, str)]
        elif k in ("enum", "default", "description", "minimum", "maximum",
                   "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength",
                   "pattern", "format", "additionalProperties", "minItems", "maxItems"):
            out[k] = deepcopy(v)
    return out


def normalize_mem2act_tool_spec(raw_schema: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a Mem2ActBench target_tool_schema into a valid MCP tool dict."""
    name = str(raw_schema["name"]).strip()
    description = str(raw_schema.get("description") or "").strip()
    params = raw_schema.get("parameters") or {}
    cleaned = _clean_schema_node(params)
    cleaned["type"] = "object"
    props = cleaned.setdefault("properties", {})
    req = cleaned.get("required")
    if isinstance(req, list):
        cleaned["required"] = [r for r in req if r in props]
    else:
        top_req = raw_schema.get("required")
        if isinstance(top_req, list):
            cleaned["required"] = [r for r in top_req if r in props]
        else:
            cleaned["required"] = []
    return {
        "name": name,
        "description": description,
        "inputSchema": cleaned,
    }


_GENERIC_PARAM_NAMES = frozenset(
    {
        "id", "ids", "query", "q", "name", "type", "page", "limit", "offset",
        "count", "size", "status", "value", "text", "url", "code", "filter",
        "sort", "order", "format", "date", "timestamp", "start_date", "end_date",
        "from", "to", "key", "token", "data", "input", "output", "params",
        "parameters", "search", "keyword", "keywords", "category", "tag", "tags",
        "index", "cursor", "fields", "lang", "language", "version", "mode",
        "location",
    }
)


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return s or "tool"


def make_canonical_keys(spec: Mapping[str, Any]) -> dict[str, str]:
    """Build canonical keys: share domain-specific keys, tool-scope generic keys to avoid false FG conflicts."""
    tool_slug = _slug(str(spec.get("name", "tool")))
    props = spec["inputSchema"].get("properties", {})
    out: dict[str, str] = {}
    for prop_name in props:
        norm = prop_name.strip().lower().replace("-", "_").replace(" ", "_")
        if norm in _GENERIC_PARAM_NAMES:
            out[prop_name] = f"{tool_slug}__{norm}"
        else:
            out[prop_name] = norm
    return out


def tool_from_mem2act_schema(raw_schema: Mapping[str, Any]) -> Tool:
    spec = normalize_mem2act_tool_spec(raw_schema)
    return Tool.from_mcp(spec, keys=make_canonical_keys(spec))


def coerce_to_schema(value: Any, schema: Mapping[str, Any]) -> Any:
    """Deterministically coerce an extracted scalar/span value into the target JSON Schema type."""
    target_type = schema.get("type")
    if isinstance(target_type, list):
        target_type = next((t for t in target_type if t != "null"), None)

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        if value in enum_vals:
            return value
        if isinstance(value, str):
            norm = value.strip().lower().replace(" ", "_")
            for ev in enum_vals:
                if isinstance(ev, str) and ev.strip().lower().replace(" ", "_") == norm:
                    return ev

    if target_type == "integer":
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            s = value.strip().lower()
            if s in _NUMBER_WORDS:
                return _NUMBER_WORDS[s]
            m = re.search(r"-?\d+", s)
            if m:
                return int(m.group(0))
        return value

    if target_type == "number":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            s = value.strip().lower().replace(",", "")
            if s in _NUMBER_WORDS:
                return float(_NUMBER_WORDS[s])
            m = re.search(r"-?\d+(?:\.\d+)?", s)
            if m:
                return float(m.group(0))
        return value

    if target_type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            s = value.strip().lower()
            if s in {"true", "yes", "1", "on", "enabled"}:
                return True
            if s in {"false", "no", "0", "off", "disabled"}:
                return False
        return value

    if target_type == "string":
        if value is None:
            return None
        return str(value).strip()

    if target_type == "array":
        if isinstance(value, list):
            item_schema = schema.get("items") if isinstance(schema.get("items"), Mapping) else {}
            return [coerce_to_schema(x, item_schema) for x in value]
        if isinstance(value, str):
            parts = [x.strip() for x in value.split(",") if x.strip()]
            item_schema = schema.get("items") if isinstance(schema.get("items"), Mapping) else {}
            return [coerce_to_schema(x, item_schema) for x in parts]
        return [value]

    return value


def load_mem2act_split(dataset_dir: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load sessions, QA tasks, and deduplicated normalized MCP tool registry from a Mem2ActBench folder."""
    root = Path(dataset_dir)
    conv_path = root / "Mem2ACT_conversation.jsonl"
    qa_path = root / "qa_dataset.jsonl"
    if not conv_path.exists() or not qa_path.exists():
        raise FileNotFoundError(f"Expected Mem2ACT_conversation.jsonl and qa_dataset.jsonl under {root}")

    sessions = [json.loads(line) for line in conv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    qa_tasks = [json.loads(line) for line in qa_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Build deduplicated registry across all unique tool schemas in the split.
    tool_by_name: dict[str, dict[str, Any]] = {}
    for task in qa_tasks:
        spec = normalize_mem2act_tool_spec(task["target_tool_schema"])
        if spec["name"] not in tool_by_name:
            tool_by_name[spec["name"]] = spec

    registry_specs = [tool_by_name[name] for name in sorted(tool_by_name)]
    return sessions, qa_tasks, registry_specs
