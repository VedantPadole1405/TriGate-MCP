"""BGE-M3 and lazy DeBERTa for controlled source-memory experiments.
Uses the installed encoder inference methods, not the GLiNER loader.
No generative models, no shared conversation cache.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from collections import OrderedDict
import os
from .slm_encoders import LocalModels, BGE_MODEL, NLI_MODEL, progress

class RagModels(LocalModels):
    def __init__(self, device):
        import torch
        from sentence_transformers import SentenceTransformer
        self.torch = torch
        self.device = 'cuda' if device == 'auto' and torch.cuda.is_available() else ('cpu' if device == 'auto' else device)
        if self.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        self.half = self.device.startswith('cuda') and os.getenv('TRIGATE_SLM_FP16','0') == '1'
        self.batch_size = int(os.getenv('TRIGATE_SLM_EMBED_BATCH','4' if self.device.startswith('cuda') else '16'))
        if self.batch_size < 1: raise ValueError('Invalid embedding batch size')
        self.revisions = {}; self.static_vectors = OrderedDict(); self.static_domain_tags = OrderedDict()
        self.nli_model = None
        progress(f'RAG encoder device={self.device}, half={self.half}, batch={self.batch_size}')
        path = self.resolve(BGE_MODEL, 'TRIGATE_BGE_REVISION')
        self.bge = SentenceTransformer(path, device='cpu', trust_remote_code=False)
        self.bge.max_seq_length = min(self.bge.max_seq_length, 512)
        if self.half: self.bge.half()
        self.bge.to(self.device).eval()

    def resolve(self, repo, env):
        from huggingface_hub import snapshot_download
        path = snapshot_download(repo_id=repo, revision=os.getenv(env) or None, max_workers=1,
            local_files_only=os.getenv('TRIGATE_RAG_OFFLINE','0') == '1',
            ignore_patterns=['*.h5','*.msgpack','*.onnx','onnx/*','*.tflite','openvino/*','*.ot','*.gguf'])
        self.revisions[repo] = Path(path).name
        return path

    def ensure_nli(self):
        if self.nli_model is not None: return
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        path = self.resolve(NLI_MODEL, 'TRIGATE_NLI_REVISION')
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        if self.half: model.half()
        model.to(self.device).eval()
        labels = {str(v).lower():int(k) for k,v in model.config.id2label.items()}
        if 'entailment' not in labels and model.config.num_labels != 3:
            raise RuntimeError('Unknown NLI label layout')
        self.entailment = labels.get('entailment',0)
        self.nli_model = model

    def nli(self, premise):
        self.ensure_nli()
        return super().nli(premise)

    def entities(self, *args):
        raise RuntimeError('GLiNER is deliberately disabled in source RAG controls')

    def metadata(self):
        precision = 'fp16' if self.half else 'fp32'
        return {'models':dict(self.revisions),'device':self.device,'bge_precision':precision,
                'nli_precision':precision if self.nli_model is not None else None,
                'bge_max_seq_length':self.bge.max_seq_length,'embedding_batch_size':self.batch_size,
                'gpu_allocated_bytes':int(self.torch.cuda.memory_allocated(self.device)) if self.device.startswith('cuda') else None,
                'gliner_loaded':False}

@lru_cache(maxsize=1)
def rag_models():
    return RagModels(os.getenv('TRIGATE_SLM_DEVICE','auto'))
