"""Reconstructed Phase 2 TriGate-SLM backend. Existing runner stays untouched."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from importlib.metadata import version, PackageNotFoundError
import json
from .slm_encoders import shared_models, EncoderSession, HYPOTHESES, progress
from .slm_schema_binding import SchemaBinder, DOMAINS, SHARED_FIELDS
from .slm_extractor_v7 import Extractor
from .slm_memory_v7 import ScopedMemory, jsonable
from .slm_retrieval_v7 import HierarchicalRetrieval

ZERO={'internal_input_tokens':0,'internal_output_tokens':0,'internal_model_calls':0}

class TriGateSLMBackend:
    def __init__(self,*,full_catalog,path,top_k,ig_threshold,models=None):
        if not full_catalog or top_k<1:raise ValueError('Nonempty registry and positive top_k required')
        self.catalog=tuple(full_catalog); self.by_name={t.name:t for t in self.catalog}
        if len(self.by_name)!=len(self.catalog):raise ValueError('Duplicate tool names')
        self.tools=();self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True)
        self.enc=EncoderSession(models if models is not None else shared_models())
        self.binder=SchemaBinder(self.catalog,self.enc)
        self.extractor=Extractor(self.binder,self.enc)
        self.memory=ScopedMemory(self.binder,self.enc,ig_threshold)
        self.retrieval=HierarchicalRetrieval(self.memory,self.binder,self.enc,top_k)
        self.last_audit={}; self.closed=False; self.write_count=0; self.query_count=0
        self.metadata={'variant':'TriGate-SLM-P2-v7-evidence','models':self.enc.models.metadata() if hasattr(self.enc.models,'metadata') else {'mock':True},
                       'config':jsonable(asdict(self.memory.config)),'domain_prototypes':DOMAINS,'domain_tags':self.binder.tags,
                       'hypotheses':HYPOTHESES,'shared_keys':sorted(SHARED_FIELDS),'top_k':top_k,'max_source_snippets':6,
                       'source_evidence_policy':{'max_excerpts':8,'max_characters':3200,'max_linked_clause_characters':1600,
                         'query_similarity':.72,'lexical_similarity':.60,'domain_tool_similarity':.78,
                         'clear_on_correction_or_negation':True,'unbound_source_only':True,
                         'allow_ownership_uncertain_evidence':True,'weak_self_minimum':.25,
                         'relative_competing_margin':.15,'allow_partial_linked_clause':True,
                         'no_forced_structured_binding':True},
                       'storage':'case-local original MemoryStore; logical payload bytes, not physical RAM or Postgres',
                       'source_sha256':{p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('slm_*.py')},
                       'routing':'original Phase 2 frozen external per-event shortlist; no internal Stage-0 routing',
                       'usage':'no generative model invoked by this backend; router/reader excluded from memory usage'}
        # Hash the actual gate implementation, including whichever local version is installed.
        import inspect
        for name,obj in [('IG',self.memory.engine.ig),('FG',self.memory.engine.fg),('OG',self.memory.engine.og),('core_engine',self.memory.engine)]:
            p=Path(inspect.getfile(type(obj)));self.metadata['source_sha256'][name]=sha256(p.read_bytes()).hexdigest()
        for mod in ('core.models','core.config','core.embeddings','memory.memory_store','memory.parameter_matcher'):
            import importlib
            p=Path(importlib.import_module(mod).__file__)
            self.metadata['source_sha256'][mod]=sha256(p.read_bytes()).hexdigest()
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
        # Use original frozen objects (do not accept a modified schema for the same ID).
        self.tools=tuple(self.by_name[n] for n in names)
    def add(self,msg,now):
        self._open(); before=self.enc.encoder_ms; start=perf_counter()
        self.write_count+=1; progress(f'Write {self.write_count} started')
        batches,attr,_=self.extractor.extract(msg,self.tools,self.memory.entity_by_domain,self.memory.visible())
        gates=self.memory.ingest(batches,now)
        self.last_audit={'slm_attribution':attr,'gate_audit':gates,'encoder_ms_delta':self.enc.encoder_ms-before,
                         'memory_path_wall_ms':(perf_counter()-start)*1000,'encoder_metrics':self.enc.metrics(),
                         'source_evidence_counts':{'linked':len(self.memory.sources),
                          'notes':sum(p['kind']=='note' for p in self.memory.provenance.values())}}
        progress(f'Write {self.write_count} complete: {(perf_counter()-start)*1000:.0f} ms')
        return dict(ZERO)
    def retrieve(self,query,now):
        self._open();before=self.enc.encoder_ms;start=perf_counter()
        self.query_count+=1; progress(f'Retrieval {self.query_count} started')
        context,gates=self.retrieval.retrieve(query,self.tools,now)
        self.last_audit={'gate_audit':gates,'retrieved_context':context,'encoder_ms_delta':self.enc.encoder_ms-before,
                         'memory_path_wall_ms':(perf_counter()-start)*1000,'encoder_metrics':self.enc.metrics(),
                         'source_evidence_counts':{'linked':len(self.memory.sources),
                          'notes':sum(p['kind']=='note' for p in self.memory.provenance.values())},
                         'active_memory_values':[{'key':m.key,'value':m.value} for m in self.memory.visible()
                             if m.active and self.memory.config.fresh(m,now) and m.identity not in self.memory.store._conflicts]}
        progress(f'Retrieval {self.query_count} complete: {(perf_counter()-start)*1000:.0f} ms; next: shared reader')
        return context,dict(ZERO)
    def snapshot(self):
        self._open();return self.memory.snapshot()
    def close(self):
        if not self.closed:
            # Persist instrumentation only, not source text or user embeddings.
            meta={'metrics':self.enc.metrics(),'snapshot':self.memory.snapshot()}
            (self.path/'slm_backend_metrics.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
            self.memory.clear();self.closed=True

def create_phase2_backend(*,full_catalog,path,top_k,ig_threshold):
    return TriGateSLMBackend(full_catalog=full_catalog,path=path,top_k=top_k,ig_threshold=ig_threshold)
