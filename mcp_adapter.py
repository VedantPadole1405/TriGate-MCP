"""Bridge to an already connected MCP ClientSession or FastMCP Client.

No SDK import required. Host provides validated extraction, LLM selection,
application authorization, and verification of provider results.
"""
from dataclasses import dataclass, field
from inspect import isawaitable
from time import perf_counter, time
from typing import Any, Callable, Mapping, Iterable
from trigate import Candidate, Context, Scope, Tool, TriGateEngine


@dataclass
class Extraction:
    intent: str
    candidates: Iterable[Candidate]
    # Actual current-user supplied values by tool (not arbitrary model output).
    explicit_by_tool: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    ended_scopes: Iterable[Scope] = ()
    delete_keys: Iterable[tuple[str, Scope]] = ()


async def maybe(value):
    return await value if isawaitable(value) else value


def _get(obj,k,default=None):
    return obj.get(k,default) if isinstance(obj,Mapping) else getattr(obj,k,default)


async def discover(client, configure: Callable[[Any],Tool] = Tool.from_mcp):
    """Official MCP SDK supports cursors. FastMCP often returns a plain list."""
    tools=[]; cursor=None; seen=set()
    while True:
        page=await client.list_tools() if cursor is None else await client.list_tools(cursor=cursor)
        raw=page if isinstance(page,(list,tuple)) else _get(page,'tools')
        if raw is None: raise TypeError('Unsupported list_tools result')
        tools.extend(configure(t) for t in raw)
        cursor=_get(page,'nextCursor') if not isinstance(page,(list,tuple)) else None
        if not cursor: break
        if cursor in seen: raise RuntimeError('Repeated MCP discovery cursor')
        seen.add(cursor)
    if len({t.name for t in tools})!=len(tools): raise ValueError('Duplicate tool names')
    return tools


async def run_turn(client, engine:TriGateEngine, query:str, history:Any, ctx:Context, *,
                   extract:Callable, select:Callable, authorize:Callable, verify_result:Callable,
                   configure:Callable[[Any],Tool]=Tool.from_mcp):
    """Single selected tool per turn; orchestrator loops externally for multi-call tasks.

    extract(query, history, tools, ctx) -> Extraction (host verifies authority)
    select(query, history, tool_views, late_context) -> tool name or None
    authorize(ctx, tool, args) -> bool (host policy, separate from memory policy)
    verify_result(result, tool, args) -> bool (actual validated success)
    Callbacks can be async. They should record model token usage independently.
    Returned metrics omit values/PII. Keep raw arguments/result in trusted application only.
    """
    start=perf_counter(); t=perf_counter(); tools=await discover(client,configure)
    metrics={'discovery_ms':(perf_counter()-t)*1000,'tool_calls':0,'clarifications':0}
    t=perf_counter(); extraction=await maybe(extract(query,history,tools,ctx))
    if not isinstance(extraction,Extraction): raise TypeError('extract must return Extraction')
    metrics['extraction_ms']=(perf_counter()-t)*1000
    turn=engine.process(extraction.intent,extraction.candidates,tools,ctx,
                        ended_scopes=extraction.ended_scopes,delete_keys=extraction.delete_keys)
    metrics.update({f'{k}_ms':v for k,v in turn.timings_ms.items()}); metrics['memory_count']=turn.memory_count
    t=perf_counter(); name=await maybe(select(query,history,turn.tool_views,turn.late_context))
    metrics['selection_ms']=(perf_counter()-t)*1000
    result=None; grounded=None; status='clarify'; selected=next((x for x in tools if x.name==name),None)
    if selected is not None:
        grounded=engine.ground(turn,selected,extraction.explicit_by_tool.get(name,{}))
        metrics['grounding_ms']=grounded.latency_ms
        if grounded.ready:
            if not await maybe(authorize(ctx,selected,grounded.arguments)):
                status='denied'
            else:
                t=perf_counter(); metrics['tool_calls']+=1
                result=await client.call_tool(name,arguments=grounded.arguments)
                metrics['tool_call_ms']=(perf_counter()-t)*1000
                failed=bool(_get(result,'isError',False) or _get(result,'is_error',False))
                success=not failed and bool(await maybe(verify_result(result,selected,grounded.arguments)))
                if success:
                    engine.mark_validated_reuse(grounded,ctx)
                    status='success'
                else: status='tool_error_or_unverified'
    if status=='clarify': metrics['clarifications']=1
    metrics['end_to_end_ms']=(perf_counter()-start)*1000
    # Gate audits contain feature scores and field keys, not stored values.
    return {'status':status,'selected_tool':name,'grounded':grounded,'result':result,
            'decisions':turn.decisions+(grounded.decisions if grounded else []),'metrics':metrics}
