"""Local encoder-only models. No API client, generation, or hidden fallback."""
from __future__ import annotations
from functools import lru_cache
from collections import OrderedDict
from time import perf_counter
import os

NLI_MODEL = 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli'
NER_MODEL = 'urchade/gliner_medium-v2.1'
BGE_MODEL = 'BAAI/bge-m3'
# Reconstructed wording; the original Phase 3 hypothesis text was unavailable.
HYPOTHESES = {
    'other': 'The statement describes someone other than the current speaker, not the speaker\'s own facts or request.',
    'hyp': 'The statement is hypothetical, conditional, an example, or an imagined situation rather than an actual user commitment.',
    'update': 'The speaker explicitly corrects, replaces, or updates a previously stated fact or preference.',
    'self': 'The speaker states a real fact, preference, constraint, or intended action for their own task.',
    'negated': 'The statement denies or rejects a value rather than asserting that value as true.',
}

def progress(message):
    if os.getenv('TRIGATE_SLM_PROGRESS','0') == '1':
        print('[SLM] '+message, flush=True)


class LocalModels:
    """Weights shared across cases; no user-text cache in this object."""
    def __init__(self, device='auto'):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from gliner import GLiNER
        from sentence_transformers import SentenceTransformer
        from huggingface_hub import snapshot_download
        self.torch = torch
        self.device = 'cuda' if device == 'auto' and torch.cuda.is_available() else ('cpu' if device == 'auto' else device)
        if self.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable. Install the matching CUDA PyTorch wheel or use TRIGATE_SLM_DEVICE=cpu.')
        half = self.device.startswith('cuda') and os.getenv('TRIGATE_SLM_FP16','0') == '1'
        ner_half = half and os.getenv('TRIGATE_SLM_NER_FP16','0') == '1'
        self.batch_size = int(os.getenv('TRIGATE_SLM_EMBED_BATCH','4' if self.device.startswith('cuda') else '16'))
        if self.batch_size < 1: raise ValueError('TRIGATE_SLM_EMBED_BATCH must be positive')
        self.precisions = {'nli':'fp16' if half else 'fp32', 'ner':'fp16' if ner_half else 'fp32', 'bge':'fp16' if half else 'fp32'}
        self.precision = 'mixed' if len(set(self.precisions.values()))>1 else next(iter(self.precisions.values()))
        progress(f'Device={self.device}, precisions={self.precisions}, embedding batch={self.batch_size}')
        # Resolve actual revisions and log immutable snapshot directory names.
        self.revisions = {}
        def resolve(repo, env):
            requested = os.getenv(env) or None
            path = snapshot_download(repo_id=repo, revision=requested, max_workers=1,
                ignore_patterns=['*.h5','*.msgpack','*.onnx','onnx/*','*.tflite','openvino/*','*.ot','*.gguf','*.safetensors.index.json'] if repo != BGE_MODEL else ['*.h5','*.msgpack','*.onnx','onnx/*','openvino/*','*.tflite','*.ot','*.gguf'])
            from pathlib import Path
            self.revisions[repo] = Path(path).name
            return path
        nli_path = resolve(NLI_MODEL, 'TRIGATE_NLI_REVISION')
        ner_path = resolve(NER_MODEL, 'TRIGATE_GLINER_REVISION')
        bge_path = resolve(BGE_MODEL, 'TRIGATE_BGE_REVISION')
        progress('Loading DeBERTa')
        self.tokenizer = AutoTokenizer.from_pretrained(nli_path)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(nli_path)
        if half: self.nli_model.half()
        self.nli_model.to(self.device).eval()
        labels = {str(v).lower(): int(k) for k, v in self.nli_model.config.id2label.items()}
        if 'entailment' not in labels:
            # The verified model card explicitly defines entailment index 0.
            if self.nli_model.config.num_labels != 3:
                raise RuntimeError('Unrecognized NLI label layout')
            self.entailment = 0
        else:
            self.entailment = labels['entailment']
        progress('Loading GLiNER')
        self.ner_model = GLiNER.from_pretrained(ner_path)
        if ner_half: self.ner_model.half()
        self.ner_model.to(self.device).eval()
        progress('Loading BGE-M3')
        # Convert on CPU before transfer, avoiding a transient FP32 GPU allocation.
        self.bge = SentenceTransformer(bge_path, device='cpu', trust_remote_code=False)
        self.bge.max_seq_length = min(self.bge.max_seq_length, 512)
        if half: self.bge.half()
        self.bge.to(self.device).eval()
        self.static_vectors = OrderedDict()
        self.static_domain_tags = OrderedDict()
        progress('Encoder models ready')

    def nli(self, premise):
        pairs = list(HYPOTHESES.items())
        batch = self.tokenizer([premise]*len(pairs), [h for _,h in pairs], padding=True,
                               truncation=True, max_length=512, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            prob = self.nli_model(**batch).logits.float().softmax(-1)[:,self.entailment].cpu().tolist()
        return dict(zip((k for k,_ in pairs), prob))

    def entities(self, clause, labels):
        result=[]
        labels=sorted(set(labels))
        # GLiNER label capacity is bounded. No gold schema is passed.
        with self.torch.inference_mode():
            for i in range(0,len(labels),24):
                result.extend(self.ner_model.predict_entities(clause, labels[i:i+24], threshold=.40))
        return result

    def vectors(self, texts):
        if not texts: return []
        with self.torch.inference_mode():
            v = self.bge.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        return [row.astype('float32') for row in v]

    def tokens(self, texts):
        # Embedding input tokens, including special tokens, bounded by actual model limit.
        batch=self.bge.tokenizer(texts, truncation=True, max_length=self.bge.max_seq_length, add_special_tokens=True)
        return sum(len(ids) for ids in batch['input_ids'])

    def sync(self):
        if self.device.startswith('cuda'): self.torch.cuda.synchronize(self.device)

    def metadata(self):
        return {'models':dict(self.revisions),'device':self.device,'precision':self.precision,
                'bge_max_seq_length':self.bge.max_seq_length, 'per_model_precision':dict(self.precisions), 'embedding_batch_size':self.batch_size,
                'gpu_allocated_bytes':int(self.torch.cuda.memory_allocated(self.device)) if self.device.startswith('cuda') else None}

@lru_cache(maxsize=1)
def shared_models():
    return LocalModels(os.getenv('TRIGATE_SLM_DEVICE','auto'))

class EncoderSession:
    """Case-local cache and counters. Only declared static schema strings shared."""
    def __init__(self, models):
        self.models=models; self.cache=OrderedDict(); self.alias={}
        self.static=set(); self.embedding_calls=0; self.embedding_tokens=0
        self.logical_calls=0; self.cache_hits=0; self.nli_calls=0; self.ner_calls=0
        self.encoder_ms=0.; self.max_cache=4096

    def _timed(self, fn, *args):
        start=perf_counter(); out=fn(*args)
        if hasattr(self.models,'sync'): self.models.sync()
        self.encoder_ms+=(perf_counter()-start)*1000
        return out

    def nli(self,s):
        self.nli_calls+=1; return self._timed(self.models.nli,s)
    def entities(self,s,labels):
        self.ner_calls+=1; return self._timed(self.models.entities,s,labels)

    def register_static(self, strings):
        self.static.update(self.alias.get(str(s),str(s)) for s in strings)

    def prewarm(self, strings, *, static=False):
        items=list(dict.fromkeys(self.alias.get(str(s),str(s)) for s in strings))
        if static: self.static.update(items)
        shared=getattr(self.models,'static_vectors',{})
        missing=[]
        for s in items:
            if s in self.cache: continue
            if s in self.static and s in shared: self.cache[s]=shared[s]
            else: missing.append(s)
        # Bounded chunks keep working memory predictable. Static prewarm may
        # be large; report progress without logging user text.
        for start in range(0,len(missing),32):
            batch=missing[start:start+32]
            if static and len(missing)>32 and (start==0 or start%128==0):
                progress(f'Static embeddings {start}/{len(missing)}')
            values=self._timed(self.models.vectors,batch)
            if len(values)!=len(batch): raise RuntimeError('Encoder returned wrong embedding count')
            self.embedding_calls+=1
            if self.embedding_tokens is not None:
                count=self.models.tokens(batch) if hasattr(self.models,'tokens') else None
                self.embedding_tokens = self.embedding_tokens+count if count is not None else None
            for s,v in zip(batch,values):
                self.cache[s]=v
                if s in self.static: shared[s]=v
        if static and len(missing)>32: progress(f'Static embeddings {len(missing)}/{len(missing)}')
        while len(self.cache)>self.max_cache: self.cache.popitem(last=False)
        if isinstance(shared,OrderedDict):
            while len(shared)>8192: shared.popitem(last=False)

    def vector(self,s):
        s=self.alias.get(str(s),str(s)); self.logical_calls+=1
        if s in self.cache: self.cache_hits+=1
        else: self.prewarm([s])
        v=self.cache[s]; self.cache.move_to_end(s); return v

    def similarity(self,a,b):
        # Same normalized cosine convention as core.embeddings.Similarity.
        import numpy as np
        x,y=np.asarray(self.vector(a)),np.asarray(self.vector(b))
        denom=float(np.linalg.norm(x)*np.linalg.norm(y))
        if not denom: raise ValueError('Zero embedding')
        return (1+max(-1.,min(1.,float(np.dot(x,y))/denom)))/2

    def clear(self): self.cache.clear(); self.alias.clear(); self.static.clear()
    def metrics(self):
        return {'encoder_ms':self.encoder_ms,'nli_calls':self.nli_calls,'ner_calls':self.ner_calls,
                'embedding_calls':self.embedding_calls,'embedding_tokens':self.embedding_tokens,
                'embedding_logical_calls':self.logical_calls,'embedding_cache_hits':self.cache_hits,
                'embedding_cache_entries':len(self.cache),'embedding_cache_payload_bytes':sum(getattr(v,'nbytes',len(v)*4) for v in self.cache.values())}
