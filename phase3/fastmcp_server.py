"""Generic schema-driven FastMCP mock server for Mem2ActBench & TriGate-MCP Phase 3.

Dynamically registers all normalized tool schemas onto a real FastMCP server,
validates incoming arguments against JSON Schema Draft 2020-12, records calls,
and plugs directly into ``mcp_adapter.discover`` / ``mcp_adapter.run_turn``.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from fastmcp import Client, FastMCP
from fastmcp.tools import Tool as FastMCPTool, ToolResult
from jsonschema import Draft202012Validator, FormatChecker
from mcp.types import TextContent

from phase3.schema_utils import load_mem2act_split


class SchemaMockTool(FastMCPTool):
    """Dynamic FastMCP tool backed by an exact JSON Schema inputSchema."""

    _validator: Draft202012Validator
    _call_log: list[dict[str, Any]]

    def __init__(self, spec: Mapping[str, Any], call_log: list[dict[str, Any]]):
        schema = deepcopy(dict(spec["inputSchema"]))
        super().__init__(
            name=str(spec["name"]),
            description=str(spec.get("description") or ""),
            parameters=schema,
        )
        object.__setattr__(self, "_validator", Draft202012Validator(schema, format_checker=FormatChecker()))
        object.__setattr__(self, "_call_log", call_log)

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        errors = [f"{'.'.join(map(str, e.path)) or 'arguments'}: {e.message}" for e in self._validator.iter_errors(arguments)]
        record = {
            "tool": self.name,
            "arguments": deepcopy(arguments),
            "valid": not errors,
            "errors": errors,
        }
        self._call_log.append(record)
        payload = {
            "status": "ok" if not errors else "schema_error",
            "tool": self.name,
            "arguments": arguments,
            "errors": errors,
        }
        return ToolResult(content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))])


def build_mem2act_mcp_server(
    tool_specs: Sequence[Mapping[str, Any]],
    *,
    name: str = "TriGate-Mem2Act-MockMCP",
) -> tuple[FastMCP, list[dict[str, Any]]]:
    """Create a FastMCP server dynamically exposing all tool specs."""
    # Suppress noisy third-party tool-name validation warnings (slashes/spaces in Mem2ActBench names).
    for logger_name in ("fastmcp", "mcp", "mcp.shared.tool_name_validation"):
        logging.getLogger(logger_name).setLevel(logging.ERROR)
    mcp = FastMCP(name)
    call_log: list[dict[str, Any]] = []
    for spec in tool_specs:
        mcp.add_tool(SchemaMockTool(spec, call_log))
    return mcp, call_log


class LocalFastMCPClient:
    """Thin adapter exposing ``list_tools()`` and ``call_tool()`` for ``mcp_adapter.run_turn``."""

    def __init__(self, mcp: FastMCP):
        self.mcp = mcp
        self._client = Client(mcp)

    async def __aenter__(self) -> "LocalFastMCPClient":
        await self._client.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._client.__aexit__(exc_type, exc, tb)

    async def list_tools(self):
        raw_tools = await self._client.list_tools()
        return [
            {
                "name": t.name,
                "description": t.description or "",
                "inputSchema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {"type": "object", "properties": {}},
            }
            for t in raw_tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]):
        res = await self._client.call_tool(name, arguments=arguments, raise_on_error=False)
        parsed: dict[str, Any] = {}
        if getattr(res, "content", None):
            first = res.content[0]
            txt = getattr(first, "text", None)
            if isinstance(txt, str):
                try:
                    parsed = json.loads(txt)
                except ValueError:
                    parsed = {"raw_text": txt}
        return {
            "isError": bool(getattr(res, "is_error", False)) or parsed.get("status") == "schema_error",
            **parsed,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the generic schema-driven FastMCP mock server.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/Mem2ActBench/Mem2ACTBench_small"),
        help="Mem2ActBench split folder containing qa_dataset.jsonl",
    )
    parser.add_argument("--transport", choices=["stdio", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    _, _, specs = load_mem2act_split(args.dataset_dir)
    mcp, _ = build_mem2act_mcp_server(specs)
    print(f"Starting FastMCP server with {len(specs)} Mem2ActBench tools ({args.transport})...", flush=True)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
