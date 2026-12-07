"""Numerically stable sigmoid, normalized cosine and optional neural embeddings."""
from __future__ import annotations
from typing import Callable, Sequence
from math import exp, sqrt, isfinite


def sigmoid(z: float) -> float:
    return 1/(1+exp(-z)) if z >= 0 else exp(z)/(1+exp(z))


class Similarity:
    """S(a,b): normalized cosine. Per-operation cache; no long-lived PII cache."""
    def __init__(self, embed: Callable[[str], Sequence[float]]):
        self.embed = embed
        self.cache: dict[str, tuple[float, ...]] = {}

    def vector(self, s: str):
        if s not in self.cache:
            v = tuple(float(x) for x in self.embed(s))
            if not v or not all(isfinite(x) for x in v):
                raise ValueError('Invalid embedding')
            n = sqrt(sum(x*x for x in v))
            if not n:
                raise ValueError('Zero embedding')
            self.cache[s] = tuple(x/n for x in v)
        return self.cache[s]

    def __call__(self, a: str, b: str) -> float:
        u, v = self.vector(a), self.vector(b)
        if len(u) != len(v):
            raise ValueError('Embedding dimensions differ')
        return (1+max(-1., min(1., sum(x*y for x,y in zip(u,v)))))/2


def weighted(w, features, bias):
    return sigmoid(sum(a*b for a,b in zip(w,features))+bias)


def sentence_transformer_embedder(model_name='sentence-transformers/all-MiniLM-L6-v2'):
    """Optional local neural embeddings; first use may download model weights."""
    from importlib import import_module
    SentenceTransformer = import_module('sentence_transformers').SentenceTransformer
    model=SentenceTransformer(model_name)
    return lambda s: model.encode(s,normalize_embeddings=True).tolist()
