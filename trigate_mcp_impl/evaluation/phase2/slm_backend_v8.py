"""TriGate-SLM v8: tool-independent ingestion and delayed schema binding.
Additive backend for the existing Phase 2 replay runner; no LLM or gold access.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from importlib.metadata import version, PackageNotFoundError
import inspect, json
from .slm_encoders import shared_models, EncoderSession, HYPOTHESES, progress
from .slm_memory_v8 import OpenMemory
from .slm_memory_v7 import jsonable
from .slm_open_facts_v8 import OPEN_LABELS
from .slm_delayed_binding_v8 import DelayedBinding, FAMILIES, ROLE_MARGIN, FACT_CAP, NOTE_CAP, NOTE_CHARS

ZERO={'internal_input_tokens':0,'internal_output_tokens':0,'internal_model_calls':0}

class TriGateSLMBackendV8:
    def __init__(self,*,full_catalog,path,top_k,ig_threshold,models=None):
        if not full_catalog or top_k<1:raise ValueError('Nonempty registry and positive top_k required')
        self.catalog=tuple(full_catalog);self.by_name={t.name:t for t in self.catalog}
        if len(self.by_name)!=len(self.catalog):raise ValueError('Duplicate tool names')
        self.tools=();self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True)
        self.enc=EncoderSession(models if models is not None else shared_models())
        self.memory=OpenMemory(self.catalog,self.enc,ig_threshold)
        self.retrieval=DelayedBinding(self.memory,self.enc,self.catalog,top_k)
        self.last_audit={};self.closed=False;self.write_count=0;self.query_count=0
        self.metadata={'variant':'TriGate-SLM-P2-v8-delayed-binding','models':self.enc.models.metadata() if hasattr(self.enc.models,'metadata') else {'mock':True},
                       'gate_config':jsonable(asdict(self.memory.config)),'hypotheses':HYPOTHESES,'open_labels':list(OPEN_LABELS),
                       'retrieval_policy':{'role_families':[sorted(g) for g in FAMILIES],'role_margin':ROLE_MARGIN,'fact_pool':FACT_CAP,
                           'note_cap':NOTE_CAP,'note_characters':NOTE_CHARS,'top_k':top_k},
                       'write_policy':'tool-independent literal scalar facts + governed evidence; synthetic contextual schemas only',
                       'query_policy':'active original OG, then per-tool role matching and exact target schema/OG validation; no write-back',
                       'storage':'case-local original MemoryStore; logical serialized bytes; no physical database/RAM claim',
                       'routing':'external frozen Phase 2 shortlist; no internal routing; no target schema passed to write extraction',
                       'usage':'no generative calls in memory path; separate common reader and historical router costs',
                       'source_sha256':{p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('slm_*.py')}}
        for name,obj in [('IG',self.memory.engine.ig),('FG',self.memory.engine.fg),('OG',self.memory.engine.og),('core_engine',self.memory.engine)]:
            self.metadata['source_sha256'][name]=sha256(Path(inspect.getfile(type(obj))).read_bytes()).hexdigest()
        versions={}
        for package in ('torch','transformers','gliner','sentence-transformers','huggingface-hub','numpy','jsonschema'):
            try:versions[package]=version(package)
            except PackageNotFoundError:versions[package]=None
        self.metadata['package_versions']=versions
        (self.path/'slm_backend_metadata.json').write_text(json.dumps(self.metadata,indent=2,default=str),encoding='utf-8')
    def _open(self):
        if self.closed:raise RuntimeError('Closed SLM state')
    def set_tools(self,tools):
        self._open();names=[t.name for t in tools]
        if len(set(names))!=len(names) or not set(names)<=self.by_name.keys():raise ValueError('Invalid routed tools')
        self.tools=tuple(self.by_name[n] for n in names)
    def add(self,msg,now):
        self._open();before=self.enc.encoder_ms;start=perf_counter();self.write_count+=1
        progress(f'v8 write {self.write_count} started')
        attrs,gates=self.memory.ingest_message(msg,now)
        self.last_audit={'slm_attribution':attrs,'gate_audit':gates,'encoder_ms_delta':self.enc.encoder_ms-before,
                         'memory_path_wall_ms':(perf_counter()-start)*1000,'encoder_metrics':self.enc.metrics(),
                         'open_fact_proposals':sum(len(a.get('proposals',[])) for a in attrs),'write_schema_binding':False}
        progress(f'v8 write {self.write_count} complete: {(perf_counter()-start)*1000:.0f} ms')
        return dict(ZERO)
    def retrieve(self,query,now):
        self._open();before=self.enc.encoder_ms;start=perf_counter();self.query_count+=1
        progress(f'v8 delayed binding {self.query_count} started')
        context,gates,retrieved,bound=self.retrieval.retrieve(query,self.tools,now)
        self.last_audit={'gate_audit':gates,'retrieved_context':context,'encoder_ms_delta':self.enc.encoder_ms-before,
            'memory_path_wall_ms':(perf_counter()-start)*1000,'encoder_metrics':self.enc.metrics(),
            'active_memory_values':[{'key':m.key,'value':m.value} for m in self.memory.visible() if self.memory.usable(m,now) and self.memory.provenance.get(m.key,{}).get('kind')=='open_fact'],
            'retrieved_open_facts':retrieved,'delayed_binding_values':bound}
        progress(f'v8 delayed binding {self.query_count} complete: {(perf_counter()-start)*1000:.0f} ms; next: shared reader')
        return context,dict(ZERO)
    def snapshot(self):
        self._open();return self.memory.snapshot()
    def close(self):
        if not self.closed:
            (self.path/'slm_backend_metrics.json').write_text(json.dumps({'metrics':self.enc.metrics(),'snapshot':self.memory.snapshot()},indent=2),encoding='utf-8')
            self.memory.clear();self.closed=True

def create_phase2_backend(*,full_catalog,path,top_k,ig_threshold):
    return TriGateSLMBackendV8(full_catalog=full_catalog,path=path,top_k=top_k,ig_threshold=ig_threshold)
