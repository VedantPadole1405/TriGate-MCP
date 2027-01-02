"""Isolated synthetic stateful MCP provider. Never connects to real accounts."""
import argparse, asyncio, json
from pathlib import Path
from jsonschema import Draft202012Validator


def field(t, description, **kw): return {'type':t,'description':description,**kw}
def tool(name, desc, props):
    return {'name':name,'description':desc,'inputSchema':{'type':'object','properties':props,'required':list(props),'additionalProperties':False}}

REGISTRY = [
    tool('book_trip','Create a simulated trip booking.',{'destination':field('string','Travel destination city',minLength=1),'travelers':field('integer','Number of travelers',minimum=1,maximum=12),'cabin_class':field('string','Flight cabin class',enum=['economy','business','first'])}),
    tool('schedule_payment','Schedule a simulated payment, no real funds.',{'recipient':field('string','Payment recipient identifier',minLength=1),'amount':field('integer','Payment amount in whole currency units',minimum=1,maximum=10000),'currency':field('string','Payment currency',enum=['USD','EUR'])}),
    tool('create_event','Create a simulated calendar event.',{'title':field('string','Calendar event title',minLength=1),'date':field('string','Calendar date YYYY-MM-DD',pattern=r'^\d{4}-\d{2}-\d{2}$'),'timezone':field('string','IANA timezone',enum=['America/Phoenix','America/New_York','Europe/London'])}),
]


def apply(path, name, args):
    spec = next((x for x in REGISTRY if x['name']==name),None)
    if spec is None: raise ValueError('Unknown tool')
    Draft202012Validator(spec['inputSchema']).validate(args)
    if name=='create_event':
        from datetime import date
        date.fromisoformat(args['date'])
    path=Path(path); ledger=json.loads(path.read_text()) if path.exists() else []
    ledger.append({'tool':name,'arguments':args})
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(ledger),encoding='utf-8'); tmp.replace(path)
    return {'ok':True,'record_id':len(ledger)}


async def serve(path):
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent
    server=Server('trigate-phase2-mock')
    @server.list_tools()
    async def list_tools(): return [Tool(**x) for x in REGISTRY]
    @server.call_tool()
    async def call_tool(name, arguments):
        return [TextContent(type='text',text=json.dumps(apply(path,name,arguments or {})))]
    async with stdio_server() as (r,w):
        await server.run(r,w,server.create_initialization_options())


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--state',required=True,type=Path); a=p.parse_args()
    asyncio.run(serve(a.state))
