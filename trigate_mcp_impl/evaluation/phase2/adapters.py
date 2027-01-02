"""Nine memory adapters; no silent stand-ins for external systems.
Remote integrations require native services; contract-smoke each pinned version.
"""
import inspect, json, os
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping
from uuid import uuid4

ARMS=('Mem0','Graphiti','Hindsight','Letta','Redis-Agent-Memory','MemOS','Structured-KV','Full-history','Structured-EKV','TriGate-EK','TriGate-R')
# Native adapters that have not passed a native contract/recall smoke remain opt-in.
DEFAULT_ARMS=('Full-history','Structured-KV','Structured-EKV','Mem0','Graphiti','MemOS','TriGate-EK')


def bytes_of(x): return len(json.dumps(x,ensure_ascii=False,default=str,separators=(',',':')).encode())
async def maybe(x): return await x if inspect.isawaitable(x) else x

def plain(x):
    if hasattr(x,'model_dump'): return x.model_dump(mode='json')
    if isinstance(x,(list,tuple)): return [plain(y) for y in x]
    if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
    return x


class Adapter:
    def set_tools(self, tools):
        """Native memory systems ingest original text; the shared reader uses routed schemas."""
        pass
    def add(self,msg,now): raise NotImplementedError
    def retrieve(self,query,now): raise NotImplementedError
    def snapshot(self) -> Mapping[str, object]: return {'stored_records':None,'serialized_records_bytes':None,'embedding_calls':None,'embedding_tokens':None}
    async def setup(self) -> object: pass
    def close(self) -> object: pass


class History(Adapter):
    def __init__(self): self.data=[]
    def add(self,msg,now): self.data.append(msg); return {'internal_input_tokens':0,'internal_output_tokens':0,'internal_model_calls':0}
    def retrieve(self,query,now): return list(self.data)
    def snapshot(self): return {'stored_records':len(self.data),'serialized_records_bytes':bytes_of(self.data),'embedding_calls':0,'embedding_tokens':0}


class Extracted(Adapter):
    def __init__(self, p1, client, args, tools):
        self.p1 = p1
        self.client = client
        self.args = args
        self.tools = tools
        self.prior = []
        self.previous = {}

    def set_tools(self, tools):
        self.tools = list(tools)

    def extract(self, msg):
        params = inspect.signature(
            self.p1.extract_all
        ).parameters

        kwargs = {}

        if "previous" in params:
            kwargs["previous"] = self.previous

        event = self.p1.extract_all(
            self.client,
            self.args.model,
            self.tools,
            self.prior,
            msg,
            **kwargs
        )

        self.prior.append(msg)

        for candidate in event["extracted"]["candidates"]:
            if (
                candidate["key"] != "__unmapped__"
                and candidate["evidence"] != "ambiguous"
            ):
                self.previous[candidate["key"]] = candidate["value"]

        return event


class FullRegistryForgetGate:
    """Delegate to the original FG with the authoritative catalog.

    A temporary route is NOT a schema change or a revocation. Keeping the
    complete catalog here preserves D_S and mandatory lifecycle semantics.
    This wrapper performs no new gate logic and no embedding/model calls.
    """
    def __init__(self, original, full_tools):
        self.original = original
        self.full_tools = tuple(full_tools)

    def decide(self, m, x, tools, *args, **kwargs):
        return self.original.decide(m, x, self.full_tools, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.original, name)


class LegacyTriGate(Extracted):
    def __init__(self,p1,client,args,tools,case_id):
        super().__init__(p1,client,args,tools)
        self.inner=p1.TriArm(client,args.embedding_model,'TriGate-R',case_id,tools,ig_threshold=args.ig_threshold)
        cfg=self.inner.engine.config
        if not (cfg.enable_IG and cfg.enable_FG and cfg.enable_OG and cfg.rules_only and not cfg.no_memory):
            raise RuntimeError('Expected legacy TriGate-R rule-based gates')
        self.inner.engine.fg=FullRegistryForgetGate(self.inner.engine.fg, tools)
        self.last_audit={}

    def set_tools(self, tools):
        super().set_tools(tools)
        self.inner.tools=self.tools

    def add(self,msg,now):
        event=self.extract(msg)
        info=self.inner.add(msg,event,now)
        self.last_audit={'extracted':event.get('extracted'), 'gate_audit':info.get('audit',{})}
        return info

    def retrieve(self,query,now):
        context,audit=self.inner.retrieve(query,now)
        self.last_audit={'gate_audit':audit,'retrieved_context':context}
        return context

    def snapshot(self): return self.inner.snapshot()
    def close(self): return self.inner.close()


class KV(Extracted):
    """Strong latest-value schema-aware baseline using exactly the W-Key extractor."""
    def __init__(self,*a): super().__init__(*a); self.data={}
    def add(self,msg,now):
        event=self.extract(msg)
        for c in event['extracted']['candidates']:
            k,v=c['key'],c['value']
            if not c['quote'] or c['quote'] not in msg or not 0<=c['confidence']<=1: continue
            if not any(f.key==k and t.accepts(f,v) for t in self.tools for f in t.fields): continue
            if c['evidence']=='ambiguous': self.data.pop(k,None)
            else: self.data[k]=v
        # V2 usage is combined extraction + review. Do not assume one call.
        calls=event.get('model_calls', event.get('internal_model_calls'))
        if calls is None and isinstance(event.get('review_model_calls'),int):
            calls=1+event['review_model_calls']
        if calls is None and 'previous' not in inspect.signature(self.p1.extract_all).parameters:
            calls=1
        return {'internal_input_tokens':event['usage']['input_tokens'],'internal_output_tokens':event['usage']['output_tokens'],'internal_model_calls':calls}
    def retrieve(self,query,now):
        return {t.name:{'argument_hints':{f.name:self.data[f.key] for f in t.fields if f.key in self.data and t.accepts(f,self.data[f.key])}} for t in self.tools}
    def snapshot(self): return {'stored_records':len(self.data),'serialized_records_bytes':bytes_of(self.data),'embedding_calls':0,'embedding_tokens':0}


class Mem0(Adapter):
    def __init__(self,p1,args,path): self.inner=p1.Mem0Arm(path,args.model,args.embedding_model,args.top_k)
    def add(self,msg,now): return self.inner.add(msg,None,now)
    def retrieve(self,query,now): return self.inner.retrieve(query,now)[0]
    def snapshot(self): return self.inner.snapshot()
    def close(self): return self.inner.close()


class GraphitiAdapter(Adapter):
    def __init__(self,uid,args):
        from graphiti_core import Graphiti  # type: ignore[import-not-found]
        self.g=Graphiti(os.environ['NEO4J_URI'],os.environ['NEO4J_USER'],os.environ['NEO4J_PASSWORD']);self.uid=uid;self.k=args.top_k;self.i=0
    async def setup(self): await self.g.build_indices_and_constraints()
    async def add(self, msg, now):
        from graphiti_core.nodes import EpisodeType

        self.i += 1

        result = await self.g.add_episode(
            name=f"{self.uid}_{self.i}",
            episode_body=f"User: {msg}",
            source=EpisodeType.message,
            source_description="User conversation history",
            reference_time=datetime.fromtimestamp(
                now, timezone.utc
            ),
            group_id=self.uid
        )

        return {
            "extracted_nodes": len(result.nodes),
            "extracted_edges": len(result.edges)
        }
    async def retrieve(self,query,now):
        edges=await self.g.search(query,group_ids=[self.uid],num_results=self.k)
        return [{'fact':e.fact,'valid_at':str(e.valid_at) if e.valid_at else None,'invalid_at':str(e.invalid_at) if e.invalid_at else None} for e in edges]
    async def close(self): await self.g.close()


class HindsightAdapter(Adapter):
    def __init__(self,uid,args):
        from hindsight_client import Hindsight  # type: ignore[import-not-found]
        self.h=Hindsight(base_url=os.environ['HINDSIGHT_URL'],api_key=os.getenv('HINDSIGHT_API_KEY'));self.uid=uid
        self.h.create_bank(bank_id=uid,name=uid)
    def add(self,msg,now): self.h.retain(bank_id=self.uid,content=msg,timestamp=datetime.fromtimestamp(now,timezone.utc),retain_async=False);return {}
    def retrieve(self,query,now): return [r.text for r in self.h.recall(bank_id=self.uid,query=query,max_tokens=4096,budget='mid').results]
    def close(self):
        if callable(getattr(self.h,'close',None)): self.h.close()


class LettaAdapter(Adapter):
    """Native experimental Letta AI Memory SDK: core block + archival search."""
    def __init__(self,uid,args):
        from .letta_memory import Memory  # type: ignore[import-not-found]
        self.uid=uid; self.m=Memory(subject_id=uid);self.k=args.top_k
        self.m.initialize_memory(label='facts',description='Remember user facts, preferences, corrections and distinctions relevant to later requests.',value='',char_limit=10000)
    def add(self, msg, now):

        response = self.m.learn_messages(
            [{"role": "user", "content": msg}],
            skip_vector_storage=False
        )

        usage = getattr(response, "usage", None)

        return {
            "internal_input_tokens": getattr(
                usage, "prompt_tokens", None
            ),
            "internal_output_tokens": getattr(
                usage, "completion_tokens", None
            ),
            "internal_model_calls": None
        }
    def retrieve(self,query,now):
        hits=self.m.search(self.uid,query=query)
        if not isinstance(hits,(list,tuple)): raise TypeError('Review Letta SDK search result for pinned version')
        return {'core_memory':plain(self.m.get_memory('facts',prompt_formatted=True)),'archival':plain(hits[:self.k])}


class RedisAdapter(Adapter):
    """Native Redis Agent Memory V0.15.2."""

    def __init__(self, uid, args):

        from agent_memory_client import (
            MemoryAPIClient,
            MemoryClientConfig
        )
        from agent_memory_client.models import MemoryRecord, MemoryTypeEnum

        self.MemoryRecord = MemoryRecord
        self.memory_type = MemoryTypeEnum.SEMANTIC

        self.r = MemoryAPIClient(
            MemoryClientConfig(
                base_url=os.environ["REDIS_AGENT_MEMORY_URL"]
            )
        )

        self.uid = uid
        self.k = args.top_k

    async def add(self, msg, now):

        record = self.MemoryRecord(
            id=str(uuid4()),
            text=msg,
            user_id=self.uid,
            memory_type=self.memory_type
        )

        await self.r.create_long_term_memory([record])

        return {}

    async def retrieve(self, query, now):

        hits = await self.r.search_long_term_memory(
            text=query,
            user_id={"eq": self.uid},
            limit=self.k
        )

        for memory in hits.memories:
            if memory.user_id != self.uid:
                raise RuntimeError(
                    "Redis memory isolation violation"
                )

        return [m.text for m in hits.memories]

    async def close(self):
        await self.r.close()


class MemOSAdapter(Adapter):
    """Native MemOS OSS product HTTP API, synchronous ingestion."""
    def __init__(self,uid,args):
        import httpx
        self.uid=uid;self.k=args.top_k
        headers={'Authorization':'Bearer '+os.environ['MEMOS_API_KEY']} if os.getenv('MEMOS_API_KEY') else {}
        self.http=httpx.Client(base_url=os.environ['MEMOS_URL'].rstrip('/')+'/',headers=headers,timeout=120)
    def post(self,path,payload):
        r=self.http.post('product/'+path,json=payload);r.raise_for_status();d=r.json()
        if isinstance(d,dict) and (d.get('success') is False or d.get('code') not in (None,0,200,'0','200')): raise RuntimeError('MemOS reported an API error')
        return d
    def add(self,msg,now):
        self.post('add',{'user_id':self.uid,'writable_cube_ids':[self.uid],'messages':[{'role':'user','content':msg}],'async_mode':'sync'});return {}
    def retrieve(self,query,now):
        d=self.post('search',{'user_id':self.uid,'readable_cube_ids':[self.uid],'query':query})
        # Return native data, not an artificial replacement or gold-filtered facts.
        return d.get('data',d) if isinstance(d,dict) else d
    def close(self): self.http.close()


async def create(arm,p1,client,args,tools,path):
    uid='p2_'+uuid4().hex
    if arm=='Full-history': a=History()
    elif arm=='Structured-KV': a=KV(p1,client,args,tools)
    elif arm in ('TriGate-EK','Structured-EKV'):
        from .ek_adapter import EKAdapter
        from copy import copy
        local=copy(args);local.ek_structured_control=arm=='Structured-EKV'
        a=EKAdapter(p1,client,local,tools,uid,full_catalog=tools)
    elif arm=='TriGate-R': a=LegacyTriGate(p1,client,args,tools,uid)
    elif arm=='Mem0': a=Mem0(p1,args,path)
    elif arm=='Graphiti': a=GraphitiAdapter(uid,args)
    elif arm=='Hindsight': a=HindsightAdapter(uid,args)
    elif arm=='Letta': a=LettaAdapter(uid,args)
    elif arm=='Redis-Agent-Memory': a=RedisAdapter(uid,args)
    elif arm=='MemOS': a=MemOSAdapter(uid,args)
    else: raise ValueError(arm)
    if hasattr(a,'setup'): await maybe(a.setup())
    return a
